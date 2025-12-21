"""Orchestrator Agent - Main supervisor for multi-agent system"""
from typing import Literal
from typing_extensions import TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command
from app.agents.state import AgentState
from app.utils.constants import (
    SUPERVISOR_LLM,
    SUPERVISOR_LLM_TEMPERATURE,
)


def make_supervisor_node(llm: BaseChatModel, members: list[str]) -> callable:
    """
    Create a supervisor node that routes between agents
    
    Args:
        llm: Language model for routing decisions
        members: List of agent names to route to
        
    Returns:
        Supervisor node function
    """
    options = members
    
    system_prompt = (
        "You are a supervisor routing queries to specialized agents.\n\n"
        "Agents:\n"
        "- `gtfs_agent`: Public transit (buses, trains, subways, routes, stops, schedules)\n"
        "- `gbfs_supervisor`: Bikeshare (bike stations, bike availability, docks, Citi Bike) - manages GBFS sub-agents\n"
        "- `summary_agent`: Formats results after data agents complete\n\n"
        "ROUTING:\n"
        "- Bike/bikeshare queries → `gbfs_supervisor`\n"
        "- Transit queries → `gtfs_agent`\n"
        "- After data agent completes → `summary_agent`\n\n"
        "Response format: JSON with `next` (agent name) and `task` (instructions)."
    )
    
    # Create Literal type for router options
    # Hardcode the options since we know them
    RouterNext = Literal["gtfs_agent", "gbfs_supervisor", "summary_agent"]
    
    class Router(TypedDict):
        """Router decision structure"""
        next: RouterNext
        task: str
    
    def supervisor_node(state: AgentState):
        """An LLM-based router with keyword-based fallback"""
        messages = [
            {"role": "system", "content": system_prompt},
        ]
        
        # Add current state information
        user_query = state.get("user_query", "")
        
        # If user_query is empty, try to extract from messages (fallback)
        if not user_query or user_query.strip() == "":
            messages = state.get("messages", [])
            # Find the last human message
            for msg in reversed(messages):
                # Handle both message objects and dict-like messages
                content = None
                if hasattr(msg, "content"):
                    content = msg.content
                elif isinstance(msg, dict):
                    content = msg.get("content", "")
                    msg_type = msg.get("type", "")
                    # Only extract from human messages
                    if msg_type != "human":
                        continue
                
                if content and str(content).strip():
                    user_query = str(content).strip()
                    break
        
        user_query_lower = user_query.lower()
        gtfs_result = state.get("gtfs_result")
        gbfs_result = state.get("gbfs_result")
        summary_result = state.get("summary_result")
        
        # Explicit keyword-based routing for bike-related queries (before LLM decision)
        # This ensures bike queries ALWAYS route to gbfs_agent
        bike_keywords = [
            'bike', 'bikeshare', 'bike share', 'bike-share', 'bike station', 'bike stations',
            'bike dock', 'bike docks', 'bike availability', 'bikes available', 'available bikes',
            'citi bike', 'bikeshare system', 'bike system', 'bike rental', 'bike rental system',
            'docking station', 'docking stations', 'bike capacity', 'bike utilization',
            'free-floating', 'dockless', 'vehicle status', 'station status', 'station information'
        ]
        
        transit_keywords = [
            'bus', 'buses', 'train', 'trains', 'subway', 'subways', 'metro', 'transit route',
            'transit routes', 'bus route', 'bus routes', 'train route', 'train routes',
            'transit stop', 'transit stops', 'bus stop', 'bus stops', 'train stop', 'train stops',
            'transit schedule', 'bus schedule', 'train schedule', 'transit trip', 'transit trips',
            'fare', 'fares', 'pricing', 'headway', 'frequency', 'service pattern', 'service patterns'
        ]
        
        # Check if query has bike keywords (only if no results yet)
        has_bike_keywords = any(keyword in user_query_lower for keyword in bike_keywords)
        has_transit_keywords = any(keyword in user_query_lower for keyword in transit_keywords)
        
        # Build context message
        context = f"User Query: {user_query}\n\n"
        
        # Add keyword detection hint for LLM (only for fresh queries)
        if not gtfs_result and not gbfs_result and not summary_result:
            if has_bike_keywords:
                context += f"KEYWORD DETECTION: Query contains bike-related keywords. This should route to `gbfs_supervisor`.\n\n"
            elif has_transit_keywords:
                context += f"KEYWORD DETECTION: Query contains transit-related keywords. This should route to `gtfs_agent`.\n\n"
        
        # Include results but truncate if too long to avoid context limit issues
        MAX_RESULT_LENGTH = 500  # Limit result context to 500 chars
        
        if gtfs_result:
            result_str = str(gtfs_result)
            if len(result_str) > MAX_RESULT_LENGTH:
                result_str = result_str[:MAX_RESULT_LENGTH] + "... (truncated)"
            context += f"GTFS Agent Result: {result_str}\n\n"
        
        if gbfs_result:
            result_str = str(gbfs_result)
            if len(result_str) > MAX_RESULT_LENGTH:
                result_str = result_str[:MAX_RESULT_LENGTH] + "... (truncated)"
            context += f"GBFS Agent Result: {result_str}\n\n"
        
        if summary_result:
            result_str = str(summary_result)
            if len(result_str) > MAX_RESULT_LENGTH:
                result_str = result_str[:MAX_RESULT_LENGTH] + "... (truncated)"
            context += f"Summary Agent Result: {result_str}\n\n"
        
        # Check for retry scenario
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 3)
        next_agent_from_state = state.get("next_agent")
        
        if next_agent_from_state == "gtfs_agent" and retry_count > 0:
            # GTFS agent requested a retry
            context += f"Status: GTFS agent requested retry (attempt {retry_count}/{max_retries}). Route back to GTFS agent.\n"
        elif next_agent_from_state in ["gbfs_supervisor", "gbfs_data_agent", "gbfs_analyze_agent"] and retry_count > 0:
            # GBFS sub-agent requested a retry
            context += f"Status: GBFS agent requested retry (attempt {retry_count}/{max_retries}). Route back to GBFS supervisor.\n"
        elif not gtfs_result and not gbfs_result and not summary_result:
            context += "Status: No results yet. Need to start with appropriate data agent (gtfs_agent or gbfs_supervisor).\n"
        elif (gtfs_result or gbfs_result) and not summary_result:
            # Check if result has an error and we can retry
            result = gtfs_result or gbfs_result
            agent_name = "GTFS" if gtfs_result else "GBFS"
            if (result.get("error") and 
                retry_count < max_retries and
                result.get("retry_attempt")):
                context += f"Status: {agent_name} agent execution failed (attempt {retry_count}/{max_retries}). Route back to {agent_name.lower()}_agent for retry.\n"
            else:
                context += f"Status: {agent_name} agent completed. Need to route to summary agent.\n"
        elif (gtfs_result or gbfs_result) and summary_result:
            context += "Status: Data agent and summary agent completed. Route to summary_agent for final response.\n"
        
        messages.append({"role": "user", "content": context})
        
        # Get routing decision from LLM
        response = llm.with_structured_output(Router).invoke(messages)
        goto = response["next"]
        task_instruction = response.get("task", "")
        
        # Override LLM decision with keyword-based routing if:
        # 1. No results yet (fresh query)
        # 2. Query has clear bike keywords
        # 3. LLM incorrectly routed to gtfs_agent or summary_agent
        if not gtfs_result and not gbfs_result and not summary_result:
            if has_bike_keywords and not has_transit_keywords:
                # If query has bike keywords and no transit keywords, ALWAYS route to gbfs_supervisor
                goto = "gbfs_supervisor"
                task_instruction = f"Analyze the bikeshare data to answer: {user_query}. The GBFS supervisor will coordinate fetching and analyzing the data."
            elif has_bike_keywords and goto == "gtfs_agent":
                # Force route to gbfs_supervisor if LLM incorrectly chose gtfs_agent for bike query
                goto = "gbfs_supervisor"
                task_instruction = f"Analyze the bikeshare data to answer: {user_query}. The GBFS supervisor will coordinate fetching and analyzing the data."
        
        # Handle delegation count to prevent infinite loops
        delegation_count = state.get("metadata", {}).get("delegation_count", 0) + 1
        MAX_DELEGATIONS = 10
        
        if delegation_count > MAX_DELEGATIONS:
            # Route to summary_agent instead of FINISH
            goto = "summary_agent"
            task_instruction = "Maximum workflow steps reached. Provide a final response to the user."
        
        # Update state with next agent and task
        metadata = state.get("metadata", {})
        metadata["delegation_count"] = delegation_count
        metadata["last_task"] = task_instruction
        
        return Command(
            goto=goto,
            update={
                "next_agent": goto,
                "current_task": task_instruction,
                "metadata": metadata,
            }
        )
    
    return supervisor_node


def get_orchestrator_llm(model: str = None) -> BaseChatModel:
    """Get appropriate LLM for orchestrator based on model name.
    Uses SUPERVISOR_LLM from environment/config for routing decisions.
    
    Args:
        model: Optional supervisor model name. If not provided, uses SUPERVISOR_LLM from constants.
    """
    supervisor_model = model or SUPERVISOR_LLM
    
    # Determine provider based on supervisor model name
    if supervisor_model.startswith("gpt") or supervisor_model.startswith("o1"):
        return ChatOpenAI(
            model_name=supervisor_model,
            temperature=SUPERVISOR_LLM_TEMPERATURE,
        )
    elif supervisor_model.startswith("claude"):
        return ChatAnthropic(
            model=supervisor_model,
            temperature=SUPERVISOR_LLM_TEMPERATURE,
        )
    elif supervisor_model.startswith("gemini"):
        return ChatGoogleGenerativeAI(
            model=supervisor_model,
            temperature=SUPERVISOR_LLM_TEMPERATURE,
        )
    else:
        # Default to OpenAI if model name doesn't match known patterns
        return ChatOpenAI(
            model_name=supervisor_model,
            temperature=SUPERVISOR_LLM_TEMPERATURE,
        )

