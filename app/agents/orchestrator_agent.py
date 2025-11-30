"""Orchestrator Agent - Main supervisor for multi-agent system"""
from typing import Literal
from typing_extensions import TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import Command
from app.agents.state import AgentState
from app.utils.constants import MAIN_LLM_TEMPERATURE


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
        "You are a supervisor orchestrating a multi-agent system for GTFS transit data analysis. "
        "You manage two specialized agents:\n"
        "- `gtfs_agent`: Generates Python code to query GTFS data and executes it, returning structured JSON results\n"
        "- `summary_agent`: Summarizes GTFS agent results and can create visualizations\n\n"
        "Given a user query, analyze what needs to be done:\n"
        "1. If the query requires GTFS data analysis or code generation, route to `gtfs_agent`\n"
        "2. Once GTFS agent has completed and returned results, route to `summary_agent` to generate a user-friendly response\n"
        "3. If the query doesn't require GTFS analysis, route directly to `summary_agent`\n\n"
        "Your response must be a JSON object with two fields:\n"
        "- `next`: The agent to route to next (one of: {options})\n"
        "- `task`: Explicit instructions for what the selected agent should do\n\n"
        "Always route to gtfs_agent first for data queries, then to summary_agent after gtfs_agent completes. "
        "The summary_agent will handle the final response formatting."
    )
    
    # Create Literal type for router options
    # Hardcode the options since we know them
    RouterNext = Literal["gtfs_agent", "summary_agent"]
    
    class Router(TypedDict):
        """Router decision structure"""
        next: RouterNext
        task: str
    
    def supervisor_node(state: AgentState):
        """An LLM-based router"""
        messages = [
            {"role": "system", "content": system_prompt},
        ]
        
        # Add current state information
        user_query = state.get("user_query", "")
        gtfs_result = state.get("gtfs_result")
        summary_result = state.get("summary_result")
        
        # Build context message
        context = f"User Query: {user_query}\n\n"
        
        if gtfs_result:
            context += f"GTFS Agent Result: {gtfs_result}\n\n"
        
        if summary_result:
            context += f"Summary Agent Result: {summary_result}\n\n"
        
        # Check for retry scenario
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 3)
        next_agent_from_state = state.get("next_agent")
        
        if next_agent_from_state == "gtfs_agent" and retry_count > 0:
            # GTFS agent requested a retry
            context += f"Status: GTFS agent requested retry (attempt {retry_count}/{max_retries}). Route back to GTFS agent.\n"
        elif not gtfs_result and not summary_result:
            context += "Status: No results yet. Need to start with GTFS agent.\n"
        elif gtfs_result and not summary_result:
            # Check if GTFS result has an error and we can retry
            if (gtfs_result.get("error") and 
                retry_count < max_retries and
                gtfs_result.get("retry_attempt")):
                context += f"Status: GTFS agent execution failed (attempt {retry_count}/{max_retries}). Route back to GTFS agent for retry.\n"
            else:
                context += "Status: GTFS agent completed. Need to route to summary agent.\n"
        elif gtfs_result and summary_result:
            context += "Status: Both agents completed. Route to summary_agent for final response.\n"
        
        messages.append({"role": "user", "content": context})
        
        # Get routing decision
        response = llm.with_structured_output(Router).invoke(messages)
        goto = response["next"]
        task_instruction = response.get("task", "")
        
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


def get_orchestrator_llm(model: str) -> BaseChatModel:
    """Get appropriate LLM for orchestrator based on model name"""
    if model.startswith("gpt") or model.startswith("o1"):
        return ChatOpenAI(
            model_name=model,
            temperature=MAIN_LLM_TEMPERATURE,
        )
    elif model.startswith("claude"):
        return ChatAnthropic(
            model=model,
            temperature=MAIN_LLM_TEMPERATURE,
        )
    elif model.startswith("gemini"):
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=MAIN_LLM_TEMPERATURE,
        )
    else:
        # Default to OpenAI
        return ChatOpenAI(
            model_name="gpt-4o",
            temperature=MAIN_LLM_TEMPERATURE,
        )

