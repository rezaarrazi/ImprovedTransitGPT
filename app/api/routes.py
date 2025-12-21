"""FastAPI routes"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
import json
import asyncio
from app.utils.constants import FILE_MAPPING, AVAILABLE_LLMS
from app.core.gtfs_loader import GTFSLoader
from app.core.code_executor import CodeExecutor
from app.core.memory import CheckpointMemory
from app.agents.multi_agent_graph import MultiAgentGraph
from app.prompts.templates import generate_system_prompt

router = APIRouter()

# In-memory session storage (in production, use Redis or database)
# Key: session_id (from request header or query param), Value: config dict
session_configs: Dict[str, Dict[str, Any]] = {}

# Cache for GTFS loaders per session (key: (session_id, gtfs_feed), value: GTFSLoader)
# This avoids reloading GTFS feeds on every request
gtfs_loader_cache: Dict[tuple, GTFSLoader] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None  # Optional session identifier to retrieve stored config
    model: Optional[str] = None  # Optional if using session config
    gtfs_feed: Optional[str] = None  # Optional if using session config
    allow_viz: Optional[bool] = None
    retry_code: Optional[bool] = None
    supervisor_model: Optional[str] = None
    summary_model: Optional[str] = None
    moderation_model: Optional[str] = None
    gbfs_url: Optional[str] = None


class ConfigRequest(BaseModel):
    """Configuration update request from Chainlit"""
    session_id: Optional[str] = None  # Optional session identifier
    gtfs_feed: Optional[str] = None
    model: Optional[str] = None
    supervisor_model: Optional[str] = None
    summary_model: Optional[str] = None
    moderation_model: Optional[str] = None
    allow_viz: Optional[bool] = None
    retry_code: Optional[bool] = None
    gbfs_url: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    code_output: Optional[Dict[str, Any]] = None
    success: bool
    error: Optional[str] = None


class ConfigResponse(BaseModel):
    success: bool
    message: str
    error: Optional[str] = None


class GTFSInitRequest(BaseModel):
    """Request to initialize GTFS loader for a session"""
    session_id: str
    gtfs_feed: str


class GTFSInitResponse(BaseModel):
    success: bool
    message: str
    error: Optional[str] = None


@router.get("/feeds")
async def get_feeds():
    """Get list of available GTFS feeds"""
    return {"feeds": list(FILE_MAPPING.keys())}


@router.get("/models")
async def get_models():
    """Get list of available LLM models"""
    return {"models": AVAILABLE_LLMS}


@router.post("/config", response_model=ConfigResponse)
async def update_config(request: ConfigRequest):
    """
    Update configuration settings.
    This endpoint validates and stores configuration from Chainlit UI.
    """
    try:
        # Validate GTFS feed if provided
        if request.gtfs_feed and request.gtfs_feed not in FILE_MAPPING:
            return ConfigResponse(
                success=False,
                message="Invalid GTFS feed",
                error=f"GTFS feed '{request.gtfs_feed}' not found. Available feeds: {list(FILE_MAPPING.keys())}"
            )
        
        # Validate model if provided
        if request.model and request.model not in AVAILABLE_LLMS:
            return ConfigResponse(
                success=False,
                message="Invalid model",
                error=f"Model '{request.model}' not available. Available models: {AVAILABLE_LLMS}"
            )
        
        # Validate other models if provided
        if request.supervisor_model and request.supervisor_model not in AVAILABLE_LLMS:
            return ConfigResponse(
                success=False,
                message="Invalid supervisor model",
                error=f"Supervisor model '{request.supervisor_model}' not available."
            )
        
        if request.summary_model and request.summary_model not in AVAILABLE_LLMS:
            return ConfigResponse(
                success=False,
                message="Invalid summary model",
                error=f"Summary model '{request.summary_model}' not available."
            )
        
        if request.moderation_model and request.moderation_model not in AVAILABLE_LLMS:
            return ConfigResponse(
                success=False,
                message="Invalid moderation model",
                error=f"Moderation model '{request.moderation_model}' not available."
            )
        
        # Store configuration for session if session_id provided
        if request.session_id:
            # Update or create session config
            if request.session_id not in session_configs:
                session_configs[request.session_id] = {}
            
            # Check if GTFS feed is changing for this session
            old_gtfs_feed = session_configs[request.session_id].get("gtfs_feed")
            
            # Update only provided fields
            if request.gtfs_feed is not None:
                session_configs[request.session_id]["gtfs_feed"] = request.gtfs_feed
                
                # If GTFS feed changed, invalidate old loader cache entries for this session
                if old_gtfs_feed and old_gtfs_feed != request.gtfs_feed:
                    old_cache_key = (request.session_id, old_gtfs_feed)
                    if old_cache_key in gtfs_loader_cache:
                        del gtfs_loader_cache[old_cache_key]
            if request.model is not None:
                session_configs[request.session_id]["model"] = request.model
            if request.supervisor_model is not None:
                session_configs[request.session_id]["supervisor_model"] = request.supervisor_model
            if request.summary_model is not None:
                session_configs[request.session_id]["summary_model"] = request.summary_model
            if request.moderation_model is not None:
                session_configs[request.session_id]["moderation_model"] = request.moderation_model
            if request.allow_viz is not None:
                session_configs[request.session_id]["allow_viz"] = request.allow_viz
            if request.retry_code is not None:
                session_configs[request.session_id]["retry_code"] = request.retry_code
            if request.gbfs_url is not None:
                session_configs[request.session_id]["gbfs_url"] = request.gbfs_url
        
        # Configuration is valid (settings are applied per-request in chat/stream)
        # This endpoint validates and optionally stores the configuration
        return ConfigResponse(
            success=True,
            message="Configuration validated successfully" + (f" and stored for session {request.session_id}" if request.session_id else "")
        )
    
    except Exception as e:
        return ConfigResponse(
            success=False,
            message="Error validating configuration",
            error=str(e)
        )


@router.post("/gtfs/init", response_model=GTFSInitResponse)
async def init_gtfs(request: GTFSInitRequest):
    """
    Initialize GTFS loader for a session.
    This endpoint loads and caches the GTFS feed so it doesn't need to be reloaded on every message.
    """
    try:
        # Validate feed exists
        if request.gtfs_feed not in FILE_MAPPING:
            return GTFSInitResponse(
                success=False,
                message="Invalid GTFS feed",
                error=f"GTFS feed '{request.gtfs_feed}' not found. Available feeds: {list(FILE_MAPPING.keys())}"
            )
        
        # Get feed info from FILE_MAPPING
        feed_info = FILE_MAPPING[request.gtfs_feed]
        
        # Check if loader already exists in cache
        cache_key = (request.session_id, request.gtfs_feed)
        if cache_key in gtfs_loader_cache:
            return GTFSInitResponse(
                success=True,
                message=f"GTFS feed '{request.gtfs_feed}' already loaded for session {request.session_id}"
            )
        
        # Initialize new loader
        loader = GTFSLoader(
            gtfs=request.gtfs_feed,
            gtfs_path=feed_info["file_loc"],
            distance_unit=feed_info["distance_unit"],
        )
        
        if not loader.load_feed():
            return GTFSInitResponse(
                success=False,
                message="Failed to load GTFS feed",
                error=f"Failed to load GTFS feed: {request.gtfs_feed}"
            )
        
        loader.load_all_tables()
        
        # Cache the loader for this session
        gtfs_loader_cache[cache_key] = loader
        
        return GTFSInitResponse(
            success=True,
            message=f"GTFS feed '{request.gtfs_feed}' loaded and cached successfully for session {request.session_id}"
        )
    
    except Exception as e:
        return GTFSInitResponse(
            success=False,
            message="Error initializing GTFS feed",
            error=str(e)
        )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint (placeholder - actual implementation in Chainlit)"""
    # This is a placeholder - actual chat logic is in Chainlit
    return ChatResponse(
        response="Chat functionality is available through the Chainlit UI",
        success=True,
    )


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Stream chat events for debugging.
    This endpoint streams the same events that Chainlit receives via WebSocket.
    Use this to inspect the event structure in Postman or other HTTP clients.
    """
    
    def recursive_serialize(obj, max_depth=5, current_depth=0):
        """Recursively serialize objects to JSON-serializable format"""
        if current_depth > max_depth:
            return str(obj)
        
        # Handle basic types
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        
        # Handle dicts
        if isinstance(obj, dict):
            return {k: recursive_serialize(v, max_depth, current_depth + 1) for k, v in obj.items()}
        
        # Handle lists/tuples
        if isinstance(obj, (list, tuple)):
            return [recursive_serialize(v, max_depth, current_depth + 1) for v in obj]
        
        # Handle objects with .content or .name (like AIMessageChunk, ToolMessage, etc.)
        if hasattr(obj, "content") or hasattr(obj, "name"):
            result = {}
            if hasattr(obj, "content"):
                result["content"] = recursive_serialize(getattr(obj, "content"), max_depth, current_depth + 1)
            if hasattr(obj, "name"):
                result["name"] = recursive_serialize(getattr(obj, "name"), max_depth, current_depth + 1)
            # Add any other relevant attributes
            for attr in ["additional_kwargs", "id", "tool_calls", "tool_call_chunks", "response_metadata", "tool_call_id", "args", "type"]:
                if hasattr(obj, attr):
                    result[attr] = recursive_serialize(getattr(obj, attr), max_depth, current_depth + 1)
            return result
        
        # Handle objects with __dict__ (custom classes)
        if hasattr(obj, "__dict__"):
            return {k: recursive_serialize(v, max_depth, current_depth + 1) for k, v in obj.__dict__.items() if not k.startswith("_")}
        
        # Fallback: string representation
        return str(obj)
    
    def _filter_event_for_frontend(event):
        """
        Filter events to only include what's needed for the frontend.
        This reduces payload size and focuses on relevant events.
        """
        if not isinstance(event, dict):
            return event
        
        event_type = event.get("event", "")
        event_name = event.get("name", "")
        metadata = event.get("metadata", {})
        langgraph_node = metadata.get("langgraph_node", "")
        
        # Always include summary_agent events (needed for streaming)
        if langgraph_node == "summary_agent":
            # For token-level streaming, extract content from on_chat_model_stream events
            if event_type == "on_chat_model_stream":
                data = event.get("data", {})
                chunk = data.get("chunk")
                
                # Extract token content from chunk
                token_content = None
                if chunk:
                    if hasattr(chunk, "content"):
                        token_content = chunk.content
                    elif isinstance(chunk, dict):
                        token_content = chunk.get("content") or chunk.get("text", "")
                    elif isinstance(chunk, str):
                        token_content = chunk
                
                # Return simplified event with just the token content for streaming
                filtered_event = {
                    "event": event_type,
                    "name": event_name,
                    "data": {
                        "content": token_content or "",
                    },
                    "metadata": {
                        "langgraph_node": langgraph_node,
                        "langgraph_step": metadata.get("langgraph_step"),
                    },
                }
                if "run_id" in event:
                    filtered_event["run_id"] = event["run_id"]
                return filtered_event
            
            # For other summary_agent events, keep full event but simplify metadata
            filtered_event = {
                "event": event_type,
                "name": event_name,
                "data": event.get("data", {}),
                "metadata": {
                    "langgraph_node": langgraph_node,
                    "langgraph_step": metadata.get("langgraph_step"),
                },
            }
            # Add run_id if present (useful for tracking)
            if "run_id" in event:
                filtered_event["run_id"] = event["run_id"]
            return filtered_event
        
        # Include final state events (for visualization and final results)
        if event_type == "on_chain_end" and (event_name == "__end__" or not langgraph_node):
            # Keep essential data for final state
            filtered_event = {
                "event": event_type,
                "name": event_name,
                "data": {
                    "output": event.get("data", {}).get("output", {})
                },
                "metadata": {
                    "langgraph_node": langgraph_node,
                },
            }
            return filtered_event
        
        # Filter out verbose events from other agents (keep only essential info)
        # For moderation, supervisor, and other agents, only keep completion events
        if event_type == "on_chain_end":
            # Keep minimal info for other agent completions
            filtered_event = {
                "event": event_type,
                "name": event_name,
                "metadata": {
                    "langgraph_node": langgraph_node,
                },
            }
            # Only include output if it's small (avoid large tool outputs)
            output = event.get("data", {}).get("output", {})
            if isinstance(output, dict) and len(str(output)) < 1000:
                filtered_event["data"] = {"output": output}
            return filtered_event
        
        # Filter out streaming events from non-summary agents (too verbose)
        if event_type in ["on_chat_model_stream", "on_tool_start", "on_tool_end", "on_chain_start"]:
            # Only keep if it's from summary_agent (already handled above)
            # or if it's a critical event
            if langgraph_node in ["summary_agent"]:
                return event
            # Skip verbose streaming from other agents
            return None
        
        # Keep other events but simplify them
        filtered_event = {
            "event": event_type,
            "name": event_name,
            "metadata": {
                "langgraph_node": langgraph_node,
            },
        }
        return filtered_event
    
    def filter_event_for_frontend(event):
        """
        Filter events to only include on_chat_model_stream events from summary_agent.
        This enables per-token streaming of the summary response.
        """        
        if not isinstance(event, dict):
            return None
        
        event_type = event.get("event", "")
        metadata = event.get("metadata", {})
        
        # Only allow on_chat_model_stream events from summary_agent
        if event_type == "on_chat_model_stream":
            # Check if this is from summary_agent by looking at checkpoint_ns or langgraph_checkpoint_ns
            checkpoint_ns = metadata.get("checkpoint_ns", "")
            langgraph_checkpoint_ns = metadata.get("langgraph_checkpoint_ns", "")
            
            is_summary_agent = (
                "summary_agent" in checkpoint_ns or 
                "summary_agent" in langgraph_checkpoint_ns
            )
            
            if is_summary_agent:
                # Extract token content from chunk to check if it's empty
                data = event.get("data", {})
                chunk = data.get("chunk", {})
                
                # Handle different chunk formats
                content = None
                if isinstance(chunk, dict):
                    content = chunk.get("content", "")
                elif hasattr(chunk, "content"):
                    content = chunk.content
                elif isinstance(chunk, str):
                    content = chunk
                
                # Filter out events with empty content
                if content != "":
                    # Simplify chunk to only include id, type, and content
                    simplified_chunk = {}
                    if isinstance(chunk, dict):
                        if "id" in chunk:
                            simplified_chunk["id"] = chunk["id"]
                        if "type" in chunk:
                            simplified_chunk["type"] = chunk["type"]
                        simplified_chunk["content"] = content
                    else:
                        # If chunk is not a dict, just include content
                        simplified_chunk["content"] = content
                    
                    # Return event with simplified structure
                    simplified_event = {
                        "event": event_type,
                        "data": {
                            "chunk": simplified_chunk
                        },
                        "run_id": event.get("run_id"),
                        "metadata": {
                            "langgraph_node": "summary_agent"
                        },
                        "parent_ids": event.get("parent_ids", [])
                    }
                    return simplified_event
        elif event_type == "on_chain_start":
            langgraph_node = metadata.get("langgraph_node", "")
            
            # Handle data - it might be a dict or list
            data = event.get("data", {})
            messages = []
            
            if isinstance(data, dict):
                input_data = data.get("input", {})
                if isinstance(input_data, dict):
                    # Check if input has "messages" key
                    if "messages" in input_data:
                        messages = input_data.get("messages", [])
                    else:
                        # Input is directly a dict (might be a single message or state)
                        # Try to treat it as a single message if it has message-like fields
                        if "content" in input_data or "type" in input_data:
                            messages = [input_data]
                elif isinstance(input_data, list):
                    # Input is directly a list of messages
                    messages = input_data

            simplified_messages = []
            for message in messages:
                if isinstance(message, dict):
                    content = message.get("content", "")
                    # Filter out messages with empty string content
                    if content != "":
                        simplified_messages.append({
                            "id": message.get("id", ""),
                            "type": message.get("type", ""),
                            "content": content
                        })

            simplified_event = {
                "event": event_type,
                "data": {
                    "input": {
                        "messages": simplified_messages
                    }
                },
                "run_id": event.get("run_id"),
                "metadata": {
                    "langgraph_node": langgraph_node
                },
                "parent_ids": event.get("parent_ids", [])
            }
            return simplified_event
        elif event_type == "on_chain_end":
            langgraph_node = metadata.get("langgraph_node", "")
            
            # Handle data - it might be a dict or list
            data = event.get("data", {})
            output_data = data.get("output", {}) if isinstance(data, dict) else {}
            
            simplified_output = {}
            
            if isinstance(output_data, str):
                # Case 2: Simple string output (e.g., "supervisor")
                simplified_output = output_data
            elif isinstance(output_data, dict):
                # Case 1 or 3: Dictionary output
                if "messages" in output_data:
                    # Case 3: Output has messages array
                    messages = output_data.get("messages", [])
                    simplified_messages = []
                    for message in messages:
                        if isinstance(message, dict):
                            content = message.get("content", "")
                            # Filter out messages with empty string content
                            if content != "":
                                simplified_messages.append({
                                    "id": message.get("id", ""),
                                    "type": message.get("type", ""),
                                    "content": content
                                })
                    simplified_output = {
                        "messages": simplified_messages
                    }
                else:
                    # Case 1: Output has other keys (e.g., "decision", "reason")
                    # Simplify by keeping only essential fields
                    simplified_output = {}
                    for key, value in output_data.items():
                        if key in ["decision", "reason", "next", "task"]:
                            simplified_output[key] = value
            elif isinstance(output_data, list):
                # Output is directly a list of messages
                simplified_messages = []
                for message in output_data:
                    if isinstance(message, dict):
                        content = message.get("content", "")
                        # Filter out messages with empty string content
                        if content != "":
                            simplified_messages.append({
                                "id": message.get("id", ""),
                                "type": message.get("type", ""),
                                "content": content
                            })
                simplified_output = {
                    "messages": simplified_messages
                }
            
            simplified_event = {
                "event": event_type,
                "data": {
                    "output": simplified_output
                },
                "run_id": event.get("run_id"),
                "metadata": {
                    "langgraph_node": langgraph_node
                },
                "parent_ids": event.get("parent_ids", [])
            }
            return simplified_event
        else:
            if event_type not in ["on_chat_model_start", "on_chat_model_end", "on_parser_start", "on_parser_end", "on_chain_stream"]:
                return event
            else:
                return None
    
    async def event_generator():
        try:
            # Get configuration from session or request
            config = {}
            if request.session_id and request.session_id in session_configs:
                # Merge session config with request (request takes precedence)
                config = session_configs[request.session_id].copy()
            
            # Override with request values if provided
            gtfs_feed = request.gtfs_feed or config.get("gtfs_feed")
            model = request.model or config.get("model")
            allow_viz = request.allow_viz if request.allow_viz is not None else config.get("allow_viz", False)
            retry_code = request.retry_code if request.retry_code is not None else config.get("retry_code", True)
            supervisor_model = request.supervisor_model or config.get("supervisor_model")
            summary_model = request.summary_model or config.get("summary_model")
            moderation_model = request.moderation_model or config.get("moderation_model")
            gbfs_url = request.gbfs_url or config.get("gbfs_url")
            
            # Validate required fields
            if not gtfs_feed:
                error_event = {
                    "event": "error",
                    "error": "GTFS feed is required. Please provide it in the request or configure it via /api/config",
                    "error_type": "ValueError"
                }
                yield f"{json.dumps(error_event)}\n"
                return
            
            if not model:
                error_event = {
                    "event": "error",
                    "error": "Model is required. Please provide it in the request or configure it via /api/config",
                    "error_type": "ValueError"
                }
                yield f"{json.dumps(error_event)}\n"
                return
            
            # Validate feed exists
            if gtfs_feed not in FILE_MAPPING:
                error_event = {
                    "event": "error",
                    "error": f"GTFS feed '{gtfs_feed}' not found. Available feeds: {list(FILE_MAPPING.keys())}",
                    "error_type": "ValueError"
                }
                yield f"{json.dumps(error_event)}\n"
                return
            
            # Get GTFS loader from cache (must be initialized via /api/gtfs/init first)
            # Use session_id if provided, otherwise use a default key
            cache_key = (request.session_id or "default", gtfs_feed)
            
            if cache_key not in gtfs_loader_cache:
                error_event = {
                    "event": "error",
                    "error": f"GTFS feed '{gtfs_feed}' not initialized for session. Please call /api/gtfs/init first.",
                    "error_type": "NotInitializedError"
                }
                yield f"{json.dumps(error_event)}\n"
                return
            
            # Reuse cached loader
            loader = gtfs_loader_cache[cache_key]
            
            code_executor = CodeExecutor(FILE_MAPPING, current_loader=loader)
            memory = CheckpointMemory()
            
            system_prompt = generate_system_prompt(
                loader=loader,
                allow_viz=allow_viz,
            )
            
            # Get max retries from request
            max_retries = 3 if retry_code else 0
            
            multi_agent_graph = MultiAgentGraph(
                model=model,
                system_prompt=system_prompt,
                code_executor=code_executor,
                allow_viz=allow_viz,
                summary_model=summary_model,
                supervisor_model=supervisor_model,
                moderation_model=moderation_model,
                max_retries=max_retries,
                gbfs_url=gbfs_url,
            )
            
            # Stream events with filtering for frontend
            event_count = 0
            async for event in multi_agent_graph.astream_events(request.message):
                event_count += 1
                
                # Serialize event for JSON output
                serializable_event = recursive_serialize(event)
                
                # Filter event for frontend (only on_chat_model_stream from summary_agent)
                filtered_event = filter_event_for_frontend(serializable_event)
                
                # Skip filtered out events (None)
                if filtered_event is None:
                    continue
                
                # Add event number for easier debugging
                filtered_event["_event_number"] = event_count
                
                # Yield as JSON line - flush immediately for per-token streaming
                json_line = f"{json.dumps(filtered_event, default=str)}\n"
                yield json_line
                
                # Small delay to ensure proper streaming
                await asyncio.sleep(0.001)
                
        except Exception as e:
            import traceback
            error_event = {
                "event": "error",
                "error": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc()
            }
            yield f"{json.dumps(error_event)}\n"
    
    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",  # Newline-delimited JSON
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering if behind nginx
        }
    )
