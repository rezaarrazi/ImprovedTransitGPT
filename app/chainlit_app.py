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
        
        # Initialize summary message for streaming
        summary_msg = cl.Message(content="")
        await summary_msg.send()
        
        # Track results for visualization
        gtfs_result = None
        gbfs_result = None
        summary_result = ""
        full_summary = ""
        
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
                
                # Parse NDJSON stream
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
                        
                        # Process event (same logic as before)
                        event_type = event.get("event", "")
                        event_name = event.get("name", "")
                        metadata = event.get("metadata", {})
                        langgraph_node = metadata.get("langgraph_node", "")
                        
                        # Capture summary_result from summary_agent's on_chain_stream event
                        # This event contains the full state with summary_result
                        if event_type == "on_chain_stream" and langgraph_node == "summary_agent":
                            chunk = event.get("data", {}).get("chunk", {})
                            if isinstance(chunk, dict):
                                summary_from_chunk = chunk.get("summary_result")
                                if summary_from_chunk and summary_from_chunk != full_summary:
                                    # Stream the summary (either new content or full replacement)
                                    if not full_summary:
                                        # First time - stream the entire summary
                                        full_summary = summary_from_chunk
                                        summary_msg.content = full_summary
                                        await summary_msg.update()
                                        logger.debug(f"Set summary from stream chunk: {len(full_summary)} chars")
                                    elif len(summary_from_chunk) > len(full_summary):
                                        # New content added - stream the difference
                                        new_content = summary_from_chunk[len(full_summary):]
                                        full_summary = summary_from_chunk
                                        await summary_msg.stream_token(new_content)
                                        logger.debug(f"Streamed additional {len(new_content)} chars")
                        
                        # Also try to capture from on_chat_model_stream events (if agent streams internally)
                        elif event_type == "on_chat_model_stream" and langgraph_node == "summary_agent":
                            data = event.get("data", {})
                            chunk = data.get("chunk")
                            
                            # Extract content from chunk
                            content = None
                            if chunk and hasattr(chunk, 'content'):
                                content = chunk.content
                            elif isinstance(chunk, dict):
                                content = chunk.get("content") or chunk.get("text")
                            elif isinstance(chunk, str):
                                content = chunk
                            
                            # Stream content directly to summary message
                            if content:
                                summary_result += content
                                full_summary += content
                                await summary_msg.stream_token(content)
                                logger.debug(f"Streamed {len(content)} chars from summary agent LLM")
                        
                        # Capture final state when summary_agent completes
                        elif event_type == "on_chain_end" and langgraph_node == "summary_agent":
                            output_data = event.get("data", {}).get("output", {})
                            if isinstance(output_data, dict):
                                # Get summary_result from final state
                                summary_from_state = output_data.get("summary_result")
                                if summary_from_state:
                                    if not full_summary:
                                        # If we didn't stream, use the final result
                                        full_summary = summary_from_state
                                        summary_msg.content = full_summary
                                        await summary_msg.update()
                                        logger.debug(f"Set summary from final state: {len(full_summary)} chars")
                                    elif summary_from_state != full_summary:
                                        # Update if different
                                        full_summary = summary_from_state
                                        summary_msg.content = full_summary
                                        await summary_msg.update()
                        
                        # Capture final state for visualization
                        elif event_type == "on_chain_end" and (event_name == "__end__" or not langgraph_node):
                            output_data = event.get("data", {}).get("output", {})
                            if isinstance(output_data, dict):
                                gtfs_result = output_data.get("gtfs_result")
                                gbfs_result = output_data.get("gbfs_result")
                                # Also capture summary_result if not already captured
                                if not full_summary:
                                    summary_from_state = output_data.get("summary_result")
                                    if summary_from_state:
                                        full_summary = summary_from_state
                                        summary_msg.content = full_summary
                                        await summary_msg.update()
                                        logger.debug(f"Set summary from end state: {len(full_summary)} chars")
        
        logger.debug(f"Finished streaming. Results: gtfs_result={bool(gtfs_result)}, gbfs_result={bool(gbfs_result)}, summary_length={len(summary_result)}")
        
        # Step 3: Visualization (if applicable)
        # Handle both GTFS and GBFS results
        result = gtfs_result or gbfs_result
        if result and isinstance(result, dict) and not result.get("error"):
            viz_data = result
            if viz_data:
                viz_handler = VisualizationHandler()
                display_data = viz_handler.prepare_for_display(viz_data)
                
                # Display visualizations
                for element in display_data.get("elements", []):
                    if element["type"] == "folium_map":
                        await cl.Message(
                            content="",
                            elements=[cl.HTML(name="map.html", content=element["html"])],
                        ).send()
                    elif element["type"] == "plotly":
                        await cl.Message(
                            content="",
                            elements=[cl.Plotly(name="chart", figure=element["figure"])],
                        ).send()
                    elif element["type"] == "matplotlib":
                        await cl.Message(
                            content="",
                            elements=[
                                cl.Image(
                                    name="chart.png",
                                    path=f"data:image/png;base64,{element['image']}"
                                )
                            ],
                        ).send()
                    elif element["type"] == "dataframe":
                        await cl.Message(
                            content="",
                            elements=[cl.Dataframe(name="data", data=element["data"])],
                        ).send()
        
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

