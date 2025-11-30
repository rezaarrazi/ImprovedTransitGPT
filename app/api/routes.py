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


class ChatRequest(BaseModel):
    message: str
    model: str
    gtfs_feed: str
    allow_viz: bool = False
    retry_code: bool = True


class ChatResponse(BaseModel):
    response: str
    code_output: Optional[Dict[str, Any]] = None
    success: bool
    error: Optional[str] = None


@router.get("/feeds")
async def get_feeds():
    """Get list of available GTFS feeds"""
    return {"feeds": list(FILE_MAPPING.keys())}


@router.get("/models")
async def get_models():
    """Get list of available LLM models"""
    return {"models": AVAILABLE_LLMS}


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
    
    def recursive_serialize(obj, max_depth=3, current_depth=0):
        """Recursively serialize objects to JSON-serializable format"""
        if current_depth > max_depth:
            return str(obj)
            
        if isinstance(obj, dict):
            return {k: recursive_serialize(v, max_depth, current_depth + 1) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [recursive_serialize(item, max_depth, current_depth + 1) for item in obj]
        elif isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        elif hasattr(obj, 'content'):
            # Handle message chunks and similar objects
            try:
                content = obj.content
                return {
                    "type": type(obj).__name__,
                    "content": recursive_serialize(content, max_depth, current_depth + 1),
                    "repr": str(obj)[:200]
                }
            except Exception:
                return {"type": type(obj).__name__, "repr": str(obj)[:200]}
        elif hasattr(obj, '__dict__'):
            return {
                "type": type(obj).__name__,
                "dict": recursive_serialize(obj.__dict__, max_depth, current_depth + 1),
                "repr": str(obj)[:200]
            }
        else:
            return {"type": type(obj).__name__, "repr": str(obj)[:200]}
    
    async def event_generator():
        try:
            # Validate feed exists
            if request.gtfs_feed not in FILE_MAPPING:
                error_event = {
                    "event": "error",
                    "error": f"GTFS feed '{request.gtfs_feed}' not found. Available feeds: {list(FILE_MAPPING.keys())}",
                    "error_type": "ValueError"
                }
                yield f"{json.dumps(error_event)}\n"
                return
            
            # Get feed info from FILE_MAPPING
            feed_info = FILE_MAPPING[request.gtfs_feed]
            
            # Initialize components (same as Chainlit does)
            loader = GTFSLoader(
                gtfs=request.gtfs_feed,
                gtfs_path=feed_info["file_loc"],
                distance_unit=feed_info["distance_unit"],
            )
            
            if not loader.load_feed():
                error_event = {
                    "event": "error",
                    "error": f"Failed to load GTFS feed: {request.gtfs_feed}",
                    "error_type": "LoadError"
                }
                yield f"{json.dumps(error_event)}\n"
                return
            
            loader.load_all_tables()
            
            code_executor = CodeExecutor(FILE_MAPPING, current_loader=loader)
            memory = CheckpointMemory()
            
            system_prompt = generate_system_prompt(
                loader=loader,
                allow_viz=request.allow_viz,
            )
            
            # Get max retries from request
            max_retries = 3 if request.retry_code else 0
            
            multi_agent_graph = MultiAgentGraph(
                model=request.model,
                system_prompt=system_prompt,
                code_executor=code_executor,
                allow_viz=request.allow_viz,
                max_retries=max_retries,
            )
            
            # Stream events (same as Chainlit does)
            event_count = 0
            async for event in multi_agent_graph.astream_events(request.message):
                event_count += 1
                
                # Serialize event for JSON output
                serializable_event = recursive_serialize(event)
                
                # Add event number for easier debugging
                serializable_event["_event_number"] = event_count
                
                # Yield as JSON line
                yield f"{json.dumps(serializable_event, default=str)}\n"
                await asyncio.sleep(0)  # Yield control
                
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
        media_type="application/x-ndjson"  # Newline-delimited JSON
    )
