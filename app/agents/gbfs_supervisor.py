"""GBFS Supervisor - Routes between GBFS data and analyze agents"""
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


def make_gbfs_supervisor_node(llm: BaseChatModel = None) -> callable:
    """
    Create a GBFS supervisor node that routes between GBFS sub-agents
    
    Args:
        llm: Language model for routing decisions (optional, uses default if not provided)
        
    Returns:
        GBFS supervisor node function
    """
    # Use provided LLM or get default
    if llm is None:
        llm = get_gbfs_supervisor_llm()
    
    system_prompt = (
        "You are a GBFS supervisor routing tasks to GBFS sub-agents.\n\n"
        "Agents:\n"
        "- `gbfs_data_agent`: Fetches GBFS data from feeds and saves to files\n"
        "- `gbfs_analyze_agent`: Generates code to analyze saved GBFS data files\n\n"
        "ROUTING:\n"
        "- If no data files exist → `gbfs_data_agent`\n"
        "- If data files exist but no analysis → `gbfs_analyze_agent`\n"
        "- If analysis complete → return to main supervisor\n\n"
        "Response format: JSON with `next` (agent name) and `task` (instructions)."
    )
    
    # Create Literal type for router options
    RouterNext = Literal["gbfs_data_agent", "gbfs_analyze_agent", "FINISH"]
    
    class Router(TypedDict):
        """Router decision structure"""
        next: RouterNext
        task: str
    
    def gbfs_supervisor_node(state: AgentState):
        """GBFS supervisor that routes between data and analyze agents"""
        messages = [
            {"role": "system", "content": system_prompt},
        ]
        
        # Get state information
        user_query = state.get("user_query", "")
        gbfs_data_result = state.get("gbfs_data_result")
        gbfs_analyze_result = state.get("gbfs_analyze_result")
        next_agent_from_state = state.get("next_agent")
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 3)
        last_error = state.get("last_error")
        
        # Check if we need to retry (respect next_agent if set for retries)
        if next_agent_from_state == "gbfs_analyze_agent" and retry_count < max_retries and last_error:
            # Explicit retry requested - route back to analyze agent
            return Command(
                goto="gbfs_analyze_agent",
                update={
                    "next_agent": "gbfs_analyze_agent",
                    "current_task": f"Retry code generation (attempt {retry_count + 1}/{max_retries}). Fix the error: {last_error[:200]}",
                }
            )
        
        # Check if analysis result is successful (has answer and no error)
        analysis_successful = (
            gbfs_analyze_result and 
            gbfs_analyze_result.get("answer") is not None and
            not gbfs_analyze_result.get("error")
        )
        
        # Check if analysis failed but is retryable
        analysis_failed_retryable = (
            gbfs_analyze_result and
            gbfs_analyze_result.get("answer") is None and
            gbfs_analyze_result.get("error") and
            retry_count < max_retries
        )
        
        # Build context message
        context = f"User Query: {user_query}\n\n"
        
        # Check what's been completed
        if not gbfs_data_result:
            context += "Status: No GBFS data files fetched yet. Need to route to gbfs_data_agent.\n"
        elif analysis_failed_retryable:
            context += f"Status: GBFS analysis failed (attempt {retry_count + 1}/{max_retries}). Error: {gbfs_analyze_result.get('error', 'Unknown error')[:200]}. Need to retry with gbfs_analyze_agent.\n"
        elif not analysis_successful:
            file_count = gbfs_data_result.get("file_count", 0)
            context += f"Status: GBFS data files fetched ({file_count} files). Need to route to gbfs_analyze_agent to analyze the data.\n"
        else:
            context += "Status: Both data fetching and analysis complete. Ready to return to main supervisor.\n"
        
        messages.append({"role": "user", "content": context})
        
        # Get routing decision from LLM
        try:
            response = llm.with_structured_output(Router).invoke(messages)
            goto = response["next"]
            task_instruction = response.get("task", "")
        except Exception as e:
            # Fallback routing logic
            if not gbfs_data_result:
                goto = "gbfs_data_agent"
                task_instruction = "Fetch GBFS data from feeds and save to temporary files."
            elif analysis_failed_retryable:
                goto = "gbfs_analyze_agent"
                task_instruction = f"Retry code generation (attempt {retry_count + 1}/{max_retries}). Fix the error: {gbfs_analyze_result.get('error', 'Unknown error')[:200]}"
            elif not analysis_successful:
                goto = "gbfs_analyze_agent"
                task_instruction = "Generate code to analyze the saved GBFS data files."
            else:
                goto = "FINISH"
                task_instruction = "Analysis complete."
        
        # Override with explicit logic if needed
        if not gbfs_data_result:
            goto = "gbfs_data_agent"
            task_instruction = "Fetch GBFS data from feeds and save to temporary files."
        elif analysis_failed_retryable:
            goto = "gbfs_analyze_agent"
            task_instruction = f"Retry code generation (attempt {retry_count + 1}/{max_retries}). Fix the error: {gbfs_analyze_result.get('error', 'Unknown error')[:200]}"
        elif not analysis_successful:
            goto = "gbfs_analyze_agent"
            task_instruction = "Generate code to analyze the saved GBFS data files."
        else:
            # Both complete, combine results and return to main supervisor
            return Command(
                goto="FINISH",
                update={
                    "gbfs_result": {
                        "answer": gbfs_analyze_result.get("answer"),
                        "additional_info": gbfs_analyze_result.get("additional_info"),
                        "data_files": gbfs_data_result.get("files", []),
                    },
                    "next_agent": "FINISH",  # Return to main supervisor, which will route to summary_agent
                }
            )
        
        # Update state with next agent and task
        return Command(
            goto=goto,
            update={
                "next_agent": goto,
                "current_task": task_instruction,
            }
        )
    
    return gbfs_supervisor_node


def get_gbfs_supervisor_llm(model: str = None) -> BaseChatModel:
    """Get appropriate LLM for GBFS supervisor based on model name"""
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
        # Default to OpenAI
        return ChatOpenAI(
            model_name="gpt-4o-mini",
            temperature=SUPERVISOR_LLM_TEMPERATURE,
        )

