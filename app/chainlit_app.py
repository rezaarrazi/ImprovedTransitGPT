"""Chainlit UI application with streaming support"""
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

import chainlit as cl
from chainlit.input_widget import Select, Switch, TextInput
import os
import time
import logging
import json
from typing import Dict, Any
import httpx
from app.core.memory import CheckpointMemory
from app.core.visualization import VisualizationHandler
from app.utils.constants import (
    FILE_MAPPING,
    AVAILABLE_LLMS,
    DEFAULT_GBFS_URL,
    DEFAULT_MAIN_LLM,
    SUPERVISOR_LLM,
    SUMMARY_LLM,
    MODERATION_LLM,
)
from langchain_core.messages import HumanMessage, SystemMessage


# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global state
user_sessions: Dict[str, Dict[str, Any]] = {}


def get_user_session() -> Dict[str, Any]:
    """Get or create user session"""
    user_id = cl.user_session.get("id", "default")
    if user_id not in user_sessions:
        user_sessions[user_id] = {
            "gtfs_feed": list(FILE_MAPPING.keys())[0] if FILE_MAPPING else None,
            "model": AVAILABLE_LLMS[0] if AVAILABLE_LLMS else DEFAULT_MAIN_LLM,
            "supervisor_model": SUPERVISOR_LLM,
            "summary_model": SUMMARY_LLM,
            "moderation_model": MODERATION_LLM,
            "allow_viz": False,
            "retry_code": True,
            "gbfs_url": DEFAULT_GBFS_URL,
            "memory": CheckpointMemory(),
        }
    return user_sessions[user_id]


async def init_gtfs_feed(session_id: str, gtfs_feed: str) -> bool:
    """
    Initialize GTFS feed for a session via API.
    Returns True if successful, False otherwise.
    """
    try:
        api_base_url = os.getenv("API_BASE_URL", "http://localhost:8000")
        api_url = f"{api_base_url}/api/gtfs/init"
        
        init_payload = {
            "session_id": session_id,
            "gtfs_feed": gtfs_feed,
        }
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(api_url, json=init_payload)
            if response.status_code == 200:
                result = response.json()
                if result.get("success"):
                    logger.info(f"GTFS feed '{gtfs_feed}' initialized successfully for session {session_id}")
                    return True
                else:
                    logger.warning(f"GTFS initialization failed: {result.get('error', 'Unknown error')}")
                    return False
            else:
                error_text = await response.aread()
                logger.error(f"GTFS initialization API request failed with status {response.status_code}: {error_text.decode()}")
                return False
    except Exception as e:
        logger.error(f"Error initializing GTFS feed: {e}", exc_info=True)
        return False


@cl.on_chat_start
async def on_chat_start():
    """Initialize chat settings form"""
    # Get default values
    default_gtfs = list(FILE_MAPPING.keys())[0] if FILE_MAPPING else None
    default_model = AVAILABLE_LLMS[0] if AVAILABLE_LLMS else DEFAULT_MAIN_LLM
    
    # Find initial indices for selects
    gtfs_values = list(FILE_MAPPING.keys()) if FILE_MAPPING else []
    gtfs_initial_index = 0
    if default_gtfs and default_gtfs in gtfs_values:
        gtfs_initial_index = gtfs_values.index(default_gtfs)
    
    model_initial_index = 0
    if default_model and default_model in AVAILABLE_LLMS:
        model_initial_index = AVAILABLE_LLMS.index(default_model)
    
    # Find initial indices for other models
    supervisor_initial_index = 0
    if SUPERVISOR_LLM in AVAILABLE_LLMS:
        supervisor_initial_index = AVAILABLE_LLMS.index(SUPERVISOR_LLM)
    
    summary_initial_index = 0
    if SUMMARY_LLM in AVAILABLE_LLMS:
        summary_initial_index = AVAILABLE_LLMS.index(SUMMARY_LLM)
    
    moderation_initial_index = 0
    if MODERATION_LLM in AVAILABLE_LLMS:
        moderation_initial_index = AVAILABLE_LLMS.index(MODERATION_LLM)
    
    # Create chat settings
    settings = await cl.ChatSettings(
        [
            Select(
                id="gtfs_feed",
                label="GTFS Feed",
                values=gtfs_values if gtfs_values else ["No feeds available"],
                initial_index=gtfs_initial_index,
                tooltip="Select a GTFS feed to analyze",
            ),
            TextInput(
                id="gbfs_url",
                label="GBFS URL",
                initial=DEFAULT_GBFS_URL,
                tooltip="GBFS discovery file URL (e.g., https://gbfs.citibikenyc.com/gbfs/2.3/gbfs.json)",
            ),
            Select(
                id="model",
                label="Main LLM Model (GTFS/GBFS Agents)",
                values=AVAILABLE_LLMS if AVAILABLE_LLMS else [DEFAULT_MAIN_LLM],
                initial_index=model_initial_index,
                tooltip="Select the language model for main agents (GTFS/GBFS)",
            ),
            Select(
                id="supervisor_model",
                label="Supervisor Model",
                values=AVAILABLE_LLMS if AVAILABLE_LLMS else [SUPERVISOR_LLM],
                initial_index=supervisor_initial_index,
                tooltip="Model for supervisor/orchestrator routing decisions",
            ),
            Select(
                id="summary_model",
                label="Summary Model",
                values=AVAILABLE_LLMS if AVAILABLE_LLMS else [SUMMARY_LLM],
                initial_index=summary_initial_index,
                tooltip="Model for summary agent (formats results)",
            ),
            Select(
                id="moderation_model",
                label="Moderation Model",
                values=AVAILABLE_LLMS if AVAILABLE_LLMS else [MODERATION_LLM],
                initial_index=moderation_initial_index,
                tooltip="Model for moderation agent (query filtering)",
            ),
            Switch(
                id="allow_viz",
                label="Allow Visualization",
                initial=False,
                tooltip="Enable visualization generation along with code",
            ),
            Switch(
                id="retry_code",
                label="Retry Code on Failure",
                initial=True,
                tooltip="Automatically retry code generation if it fails",
            ),
        ]
    ).send()
    
    # Initialize session with default values
    session = get_user_session()
    user_id = cl.user_session.get("id", "default")
    
    if default_gtfs:
        session["gtfs_feed"] = default_gtfs
    if default_model:
        session["model"] = default_model
    session["supervisor_model"] = SUPERVISOR_LLM
    session["summary_model"] = SUMMARY_LLM
    session["moderation_model"] = MODERATION_LLM
    session["allow_viz"] = False
    session["retry_code"] = True
    session["gbfs_url"] = DEFAULT_GBFS_URL
    
    # Initialize GTFS feed via API
    if default_gtfs:
        await init_gtfs_feed(user_id, default_gtfs)


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming messages"""
    session = get_user_session()
    user_input = message.content
    
    # Track steps for all agents by run_id
    agent_steps: Dict[str, cl.Step] = {}
    
    # Track which run_id belongs to which agent (for matching tool events)
    agent_run_ids: Dict[str, str] = {}  # Key: run_id, Value: langgraph_node
    
    # Track Python code executed by gbfs_analyze_agent tools
    gbfs_analyze_code: Dict[str, str] = {}  # Key: agent run_id, Value: code
    
    # Track tool results for gbfs_analyze_agent
    gbfs_analyze_results: Dict[str, str] = {}  # Key: agent run_id, Value: result content
    
    # Track Python code executed by gtfs_agent tools
    gtfs_agent_code: Dict[str, str] = {}  # Key: agent run_id, Value: code
    
    # Track tool results for gtfs_agent
    gtfs_agent_results: Dict[str, str] = {}  # Key: agent run_id, Value: result content
    
    # Stream multi-agent graph events via API (validation and initialization handled by API)
    try:
        # Get API base URL from environment or use default
        api_base_url = os.getenv("API_BASE_URL", "http://localhost:8000")
        api_url = f"{api_base_url}/api/chat/stream"
        
        # Get session settings for API request
        gtfs_feed = session.get("gtfs_feed", "SFMTA")
        model = session.get("model", DEFAULT_MAIN_LLM)
        allow_viz = session.get("allow_viz", False)
        retry_code = session.get("retry_code", True)
        
        # Initialize summary message for streaming (but don't send it yet)
        summary_msg = cl.Message(content="")
        # Don't send yet - wait for first step to be created
        
        # Track summary for streaming
        full_summary = ""
        
        # Track if we've sent the summary message
        summary_sent = False
        
        # Get session ID for API request
        user_id = cl.user_session.get("id", "default")
        
        # Prepare API request payload
        request_payload = {
            "message": user_input,
            "session_id": user_id,
            "model": model,
            "gtfs_feed": gtfs_feed,
            "allow_viz": allow_viz,
            "retry_code": retry_code,
            "supervisor_model": session.get("supervisor_model"),
            "summary_model": session.get("summary_model"),
            "moderation_model": session.get("moderation_model"),
            "gbfs_url": session.get("gbfs_url", DEFAULT_GBFS_URL),
        }
        
        # Stream events from API and capture summary as it's generated
        logger.debug(f"Calling API: {api_url} with payload: {request_payload}")
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream("POST", api_url, json=request_payload) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise Exception(f"API request failed with status {response.status_code}: {error_text.decode()}")
                
                # Parse NDJSON stream - API sends on_chat_model_stream, on_chain_start, and on_chain_end events
                buffer = ""
                async for chunk in response.aiter_bytes():
                    buffer += chunk.decode("utf-8", errors="ignore")
                    
                    # Process complete lines (NDJSON format)
                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        if not line.strip():
                            continue
                        
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse event JSON: {e}, line: {line[:100]}")
                            continue
                        
                        # Handle error events
                        if event.get("event") == "error":
                            error_msg = event.get("error", "Unknown error")
                            if not summary_sent:
                                await summary_msg.send()
                                summary_sent = True
                            summary_msg.content = f"Error: {error_msg}"
                            await summary_msg.update()
                            logger.error(f"API error: {error_msg}")
                            return
                        
                        # Get event metadata
                        event_type = event.get("event", "")
                        metadata = event.get("metadata", {})
                        langgraph_node = metadata.get("langgraph_node", "")
                        run_id = event.get("run_id")
                        checkpoint_ns = metadata.get("checkpoint_ns", "")
                        
                        # Handle on_tool_start events to capture Python code for gbfs_analyze_agent and gtfs_agent
                        if event_type == "on_tool_start":
                            tool_name = event.get("name", "")
                            if tool_name == "execute_python_code":
                                # Extract code from tool input
                                data = event.get("data", {})
                                tool_input = data.get("input", {})
                                code = tool_input.get("code", "")
                                
                                # Match parent_ids to find the agent run_id
                                # The last id is the direct parent, so iterate in reverse
                                parent_ids = event.get("parent_ids", [])
                                agent_run_id = None
                                agent_type = None
                                
                                # Look through parent_ids in reverse (last is direct parent)
                                for parent_id in reversed(parent_ids):
                                    if parent_id in agent_run_ids:
                                        agent_type = agent_run_ids[parent_id]
                                        if agent_type in ["gbfs_analyze_agent", "gtfs_agent"]:
                                            agent_run_id = parent_id
                                            break
                                
                                # Store code based on agent type
                                if agent_run_id and agent_type:
                                    if agent_type == "gbfs_analyze_agent":
                                        gbfs_analyze_code[agent_run_id] = code
                                    elif agent_type == "gtfs_agent":
                                        gtfs_agent_code[agent_run_id] = code
                                elif "gbfs_analyze_agent" in checkpoint_ns:
                                    # Fallback: store by checkpoint_ns agent ID and match later
                                    gbfs_analyze_code["_latest_gbfs_analyze"] = code
                                elif "gtfs_agent" in checkpoint_ns:
                                    # Fallback: store by checkpoint_ns agent ID and match later
                                    gtfs_agent_code["_latest_gtfs_agent"] = code
                        
                        # Handle on_tool_end events to capture tool results for gbfs_analyze_agent and gtfs_agent
                        if event_type == "on_tool_end":
                            tool_name = event.get("name", "")
                            if tool_name == "execute_python_code":
                                # Extract tool output
                                data = event.get("data", {})
                                tool_output = data.get("output", {})
                                
                                # Get content from tool output (could be dict or string)
                                result_content = ""
                                if isinstance(tool_output, dict):
                                    result_content = tool_output.get("content", "")
                                elif isinstance(tool_output, str):
                                    result_content = tool_output
                                
                                # Try to extract additional_info from the result if it's a string representation of dict
                                if result_content and result_content.startswith("{") and result_content.endswith("}"):
                                    try:
                                        import ast
                                        result_dict = ast.literal_eval(result_content)
                                        if isinstance(result_dict, dict):
                                            # Prefer additional_info, fallback to answer
                                            result_content = result_dict.get("additional_info", "") or str(result_dict.get("answer", ""))
                                    except:
                                        pass
                                
                                # Match parent_ids to find the agent run_id
                                parent_ids = event.get("parent_ids", [])
                                agent_run_id = None
                                agent_type = None
                                
                                # Look through parent_ids in reverse (last is direct parent)
                                for parent_id in reversed(parent_ids):
                                    if parent_id in agent_run_ids:
                                        agent_type = agent_run_ids[parent_id]
                                        if agent_type in ["gbfs_analyze_agent", "gtfs_agent"]:
                                            agent_run_id = parent_id
                                            break
                                
                                # Store the result based on agent type
                                if agent_run_id and agent_type and result_content:
                                    if agent_type == "gbfs_analyze_agent":
                                        gbfs_analyze_results[agent_run_id] = result_content
                                    elif agent_type == "gtfs_agent":
                                        gtfs_agent_results[agent_run_id] = result_content
                                elif result_content:
                                    # Fallback: store as latest based on checkpoint_ns
                                    if "gbfs_analyze_agent" in checkpoint_ns:
                                        gbfs_analyze_results["_latest_gbfs_analyze"] = result_content
                                    elif "gtfs_agent" in checkpoint_ns:
                                        gtfs_agent_results["_latest_gtfs_agent"] = result_content
                        
                        # Handle on_chain_start events for all agents
                        if event_type == "on_chain_start" and langgraph_node:
                            # Skip empty langgraph_node (root graph)
                            if langgraph_node == "":
                                continue
                            
                            # Create step based on agent type
                            step_name = langgraph_node.replace("_", " ").title()
                            
                            step = cl.Step(
                                name=step_name,
                                type="tool" if "agent" in langgraph_node else "llm",
                                show_input=False,
                            )
                            
                            # Enter the context manager - step is sent to client
                            await step.__aenter__()
                            if run_id:
                                agent_steps[run_id] = step
                                # Track which agent this run_id belongs to
                                agent_run_ids[run_id] = langgraph_node
                        
                        # Handle on_chain_end events for all agents
                        elif event_type == "on_chain_end" and langgraph_node and run_id and run_id in agent_steps:
                            step = agent_steps[run_id]
                            data = event.get("data", {})
                            output = data.get("output", {})
                            
                            # Format output based on agent type
                            if langgraph_node == "moderation_agent":
                                # Only show decision and reason
                                if isinstance(output, dict) and "decision" in output and "reason" in output:
                                    decision = output.get("decision", "")
                                    reason = output.get("reason", "")
                                    step.output = f"**Decision:** {decision}\n\n**Reason:** {reason}"
                                else:
                                    step.output = ""
                            
                            elif langgraph_node == "supervisor":
                                # Show routing decision
                                if isinstance(output, dict) and "next" in output:
                                    next_agent = output.get("next", "")
                                    task = output.get("task", "")
                                    step.output = f"**Next Agent:** {next_agent}\n\n**Task:** {task}"
                                elif isinstance(output, str):
                                    step.output = f"**Next:** {output}"
                                else:
                                    step.output = ""
                            
                            elif langgraph_node == "gbfs_supervisor":
                                # Show GBFS routing decision
                                if isinstance(output, dict) and "next" in output:
                                    next_agent = output.get("next", "")
                                    task = output.get("task", "")
                                    step.output = f"**Next Agent:** {next_agent}\n\n**Task:** {task}"
                                elif isinstance(output, str):
                                    step.output = f"**Next:** {output}"
                                else:
                                    step.output = ""
                            
                            elif langgraph_node == "gbfs_data_agent":
                                # Show data fetching result
                                if isinstance(output, dict) and "messages" in output:
                                    messages = output.get("messages", [])
                                    # Extract AI message content
                                    for msg in messages:
                                        if isinstance(msg, dict) and msg.get("type") == "ai":
                                            content = msg.get("content", "")
                                            if content:
                                                step.output = content
                                                break
                                else:
                                    step.output = ""
                            
                            elif langgraph_node == "gbfs_analyze_agent":
                                # Show only Python code and final result (no JSON)
                                output_parts = []
                                
                                # Try to find Python code - check direct run_id match first
                                code = None
                                if run_id in gbfs_analyze_code:
                                    code = gbfs_analyze_code.pop(run_id)
                                elif "_latest_gbfs_analyze" in gbfs_analyze_code:
                                    # Fallback: use the latest stored code
                                    code = gbfs_analyze_code.pop("_latest_gbfs_analyze")
                                
                                # Add Python code if we found it
                                if code:
                                    output_parts.append(f"**Python Code:**\n```python\n{code}\n```")
                                
                                # Extract final AI message content (preferred) or tool result
                                result_content = None
                                
                                # First, try to get result from tool output
                                if run_id in gbfs_analyze_results:
                                    result_content = gbfs_analyze_results.pop(run_id)
                                elif "_latest_gbfs_analyze" in gbfs_analyze_results:
                                    result_content = gbfs_analyze_results.pop("_latest_gbfs_analyze")
                                
                                # If no tool result, extract from AI message
                                if not result_content and isinstance(output, dict) and "messages" in output:
                                    messages = output.get("messages", [])
                                    # Find the last AI message (most recent result)
                                    for msg in reversed(messages):
                                        if isinstance(msg, dict) and msg.get("type") == "ai":
                                            content = msg.get("content", "")
                                            if content and content.strip():
                                                result_content = content
                                                break
                                
                                # Add result if we found it
                                if result_content:
                                    if output_parts:
                                        output_parts.append(f"**Result:**\n{result_content}")
                                    else:
                                        output_parts.append(result_content)
                                
                                step.output = "\n\n".join(output_parts) if output_parts else ""
                            
                            elif langgraph_node == "gtfs_agent":
                                # Show only Python code and final result (no JSON)
                                output_parts = []
                                
                                # Try to find Python code - check direct run_id match first
                                code = None
                                if run_id in gtfs_agent_code:
                                    code = gtfs_agent_code.pop(run_id)
                                elif "_latest_gtfs_agent" in gtfs_agent_code:
                                    # Fallback: use the latest stored code
                                    code = gtfs_agent_code.pop("_latest_gtfs_agent")
                                
                                # Add Python code if we found it
                                if code:
                                    output_parts.append(f"**Python Code:**\n```python\n{code}\n```")
                                
                                # Extract final AI message content (preferred) or tool result
                                result_content = None
                                
                                # First, try to get result from tool output
                                if run_id in gtfs_agent_results:
                                    result_content = gtfs_agent_results.pop(run_id)
                                elif "_latest_gtfs_agent" in gtfs_agent_results:
                                    result_content = gtfs_agent_results.pop("_latest_gtfs_agent")
                                
                                # If no tool result, extract from AI message
                                if not result_content and isinstance(output, dict) and "messages" in output:
                                    messages = output.get("messages", [])
                                    # Find the last AI message (most recent result)
                                    for msg in reversed(messages):
                                        if isinstance(msg, dict) and msg.get("type") == "ai":
                                            content = msg.get("content", "")
                                            if content and content.strip():
                                                result_content = content
                                                break
                                
                                # Add result if we found it
                                if result_content:
                                    if output_parts:
                                        output_parts.append(f"**Result:**\n{result_content}")
                                    else:
                                        output_parts.append(result_content)
                                
                                step.output = "\n\n".join(output_parts) if output_parts else ""
                            
                            else:
                                # Default: show output as JSON if it's a dict, otherwise as string
                                if isinstance(output, dict):
                                    step.output = json.dumps(output, indent=2)
                                elif isinstance(output, str):
                                    step.output = output
                                else:
                                    step.output = str(output)
                            
                            # Update the step to send output to client
                            await step.update()
                            # Exit the context manager - step is finalized
                            await step.__aexit__(None, None, None)
                            del agent_steps[run_id]
                            # Clean up agent_run_ids tracking
                            if run_id in agent_run_ids:
                                del agent_run_ids[run_id]
                        
                        # Handle summary agent streaming
                        if event_type == "on_chat_model_stream" and langgraph_node == "summary_agent":
                            # Send summary message when we start streaming (this ensures steps appear above the result)
                            if not summary_sent:
                                await summary_msg.send()
                                summary_sent = True
                            
                            data = event.get("data", {})
                            chunk = data.get("chunk", {})
                            
                            # Extract content from chunk (handle different formats)
                            content = ""
                            if isinstance(chunk, dict):
                                content = chunk.get("content", "")
                            elif hasattr(chunk, "content"):
                                content = chunk.content
                            elif isinstance(chunk, str):
                                content = chunk
                            
                            # Stream token content
                            if content:
                                full_summary += content
                                await summary_msg.stream_token(content)
        
        # Ensure summary message is sent even if no steps were created
        if not summary_sent:
            await summary_msg.send()
            summary_sent = True
        
        logger.debug(f"Finished streaming. Summary length: {len(full_summary)}")
        
        # Clean up any remaining steps
        for step in agent_steps.values():
            try:
                await step.__aexit__(None, None, None)
            except Exception as e:
                logger.warning(f"Error cleaning up step: {e}")
        
        # Check if we got a summary, show error if not
        if not full_summary:
            error_content = "Error: No summary was generated. The agent may have failed to produce a response."
            summary_msg.content = error_content
            await summary_msg.update()
            logger.error("No summary was generated from the API stream")
            # Don't update memory with error message
            return
        
        # Update memory
        session["memory"].add_message("user", user_input)
        session["memory"].add_message("assistant", full_summary)
        
    except Exception as e:
        logger.error(f"Error in on_message: {e}", exc_info=True)
        error_msg = cl.Message(content=f"Error: {str(e)}")
        await error_msg.send()
        
        # Clean up any remaining steps on error
        for step in agent_steps.values():
            try:
                await step.__aexit__(None, None, None)
            except Exception as cleanup_error:
                logger.warning(f"Error cleaning up step on error: {cleanup_error}")


@cl.on_settings_update
async def on_settings_update(settings: Dict[str, Any]):
    """Handle settings updates and sync with API"""
    session = get_user_session()
    user_id = cl.user_session.get("id", "default")
    
    # Track if GTFS feed changed
    gtfs_feed_changed = False
    old_gtfs_feed = session.get("gtfs_feed")
    
    # Update local session
    if "gtfs_feed" in settings:
        new_gtfs_feed = settings["gtfs_feed"]
        if new_gtfs_feed != old_gtfs_feed:
            gtfs_feed_changed = True
        session["gtfs_feed"] = new_gtfs_feed
    
    if "model" in settings:
        session["model"] = settings["model"]
    
    if "supervisor_model" in settings:
        session["supervisor_model"] = settings["supervisor_model"]
    
    if "summary_model" in settings:
        session["summary_model"] = settings["summary_model"]
    
    if "moderation_model" in settings:
        session["moderation_model"] = settings["moderation_model"]
    
    if "allow_viz" in settings:
        session["allow_viz"] = settings["allow_viz"]
    
    if "retry_code" in settings:
        session["retry_code"] = settings["retry_code"]
    
    if "gbfs_url" in settings:
        session["gbfs_url"] = settings["gbfs_url"]
    
    # Initialize GTFS feed if it changed
    if gtfs_feed_changed and session.get("gtfs_feed"):
        await init_gtfs_feed(user_id, session["gtfs_feed"])
    
    # Send configuration update to API
    try:
        api_base_url = os.getenv("API_BASE_URL", "http://localhost:8000")
        api_url = f"{api_base_url}/api/config"
        
        config_payload = {
            "session_id": user_id,
            "gtfs_feed": session.get("gtfs_feed"),
            "model": session.get("model"),
            "supervisor_model": session.get("supervisor_model"),
            "summary_model": session.get("summary_model"),
            "moderation_model": session.get("moderation_model"),
            "allow_viz": session.get("allow_viz"),
            "retry_code": session.get("retry_code"),
            "gbfs_url": session.get("gbfs_url"),
        }
        
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(api_url, json=config_payload)
            if response.status_code != 200:
                result = response.json()
                logger.warning(f"Failed to update API configuration: {result.get('error', 'Unknown error')}")
            else:
                logger.debug("Configuration updated successfully in API")
    except Exception as e:
        logger.error(f"Error updating API configuration: {e}", exc_info=True)

