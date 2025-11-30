"""Chainlit UI application with streaming support"""
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

import chainlit as cl
from chainlit.input_widget import Select, Switch
import os
import time
import logging
import json
from typing import Dict, Any
from app.core.gtfs_loader import GTFSLoader
from app.core.code_executor import CodeExecutor
from app.core.memory import CheckpointMemory
from app.core.visualization import VisualizationHandler
from app.agents.transit_agent import TransitAgent
from app.agents.moderation_agent import ModerationAgent
from app.agents.summary_agent import SummaryAgent
from app.prompts.templates import generate_system_prompt
from app.utils.constants import FILE_MAPPING, AVAILABLE_LLMS
from app.prompts.system_prompts import MODERATION_LLM_BLOCK_RESPONSE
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
            "model": AVAILABLE_LLMS[0] if AVAILABLE_LLMS else "gpt-4o",
            "allow_viz": False,
            "retry_code": True,
            "loader": None,
            "code_executor": None,
            "memory": CheckpointMemory(),
            "transit_agent": None,
        }
    return user_sessions[user_id]


async def initialize_components(session: Dict[str, Any]):
    """Initialize GTFS loader and code executor"""
    gtfs_feed = session["gtfs_feed"]
    if not gtfs_feed or gtfs_feed not in FILE_MAPPING:
        return False
    
    feed_info = FILE_MAPPING[gtfs_feed]
    
    # Load GTFS feed
    try:
        loader = GTFSLoader(
            gtfs=gtfs_feed,
            gtfs_path=feed_info["file_loc"],
            distance_unit=feed_info["distance_unit"],
        )
        if not loader.load_feed():
            return False
        
        loader.load_all_tables()
        session["loader"] = loader
        
        # Initialize code executor
        code_executor = CodeExecutor(FILE_MAPPING, current_loader=loader)
        session["code_executor"] = code_executor
        
        # Generate system prompt
        system_prompt = generate_system_prompt(loader, session["allow_viz"])
        
        # Initialize transit agent
        transit_agent = TransitAgent(
            model=session["model"],
            system_prompt=system_prompt,
            code_executor=code_executor,
            memory=session["memory"],
            allow_viz=session["allow_viz"],
        )
        session["transit_agent"] = transit_agent
        
        return True
    except Exception as e:
        await cl.Message(content=f"Error initializing components: {str(e)}").send()
        return False


@cl.on_chat_start
async def on_chat_start():
    """Initialize chat settings form"""
    # Get default values
    default_gtfs = list(FILE_MAPPING.keys())[0] if FILE_MAPPING else None
    default_model = AVAILABLE_LLMS[0] if AVAILABLE_LLMS else "gpt-4o"
    
    # Find initial indices for selects
    gtfs_values = list(FILE_MAPPING.keys()) if FILE_MAPPING else []
    gtfs_initial_index = 0
    if default_gtfs and default_gtfs in gtfs_values:
        gtfs_initial_index = gtfs_values.index(default_gtfs)
    
    model_initial_index = 0
    if default_model and default_model in AVAILABLE_LLMS:
        model_initial_index = AVAILABLE_LLMS.index(default_model)
    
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
            Select(
                id="model",
                label="LLM Model",
                values=AVAILABLE_LLMS if AVAILABLE_LLMS else ["gpt-4o"],
                initial_index=model_initial_index,
                tooltip="Select the language model to use",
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
    if default_gtfs:
        session["gtfs_feed"] = default_gtfs
    if default_model:
        session["model"] = default_model
    session["allow_viz"] = False
    session["retry_code"] = True


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming messages"""
    session = get_user_session()
    user_input = message.content
    
    # Initialize components on first message
    if not session.get("transit_agent"):
        # Initialize components
        init_step = cl.Step(name="Initialize GTFS Feed", type="tool")
        await init_step.__aenter__()
        init_step.input = f"Initializing GTFS feed: {session.get('gtfs_feed', 'Unknown')}"
        await init_step.update()
        
        if not await initialize_components(session):
            init_step.output = "Error: Could not initialize GTFS feed. Please check your configuration."
            init_step.is_error = True
            await init_step.update()
            await init_step.__aexit__(None, None, None)
            return
        
        init_step.output = "GTFS feed initialized successfully"
        await init_step.update()
        await init_step.__aexit__(None, None, None)
    
    # Step 1: Moderation
    moderation_step = cl.Step(name="Moderation", type="tool")
    await moderation_step.__aenter__()
    moderation_step.input = f"Checking query: {user_input}"
    await moderation_step.update()
    
    moderation_agent = ModerationAgent()
    is_allowed = await moderation_agent.check(user_input)
    
    if not is_allowed:
        moderation_step.output = "Query blocked"
        moderation_step.is_error = True
        await moderation_step.update()
        await moderation_step.__aexit__(None, None, None)
        await cl.Message(content=MODERATION_LLM_BLOCK_RESPONSE).send()
        return
    
    moderation_step.output = "Query allowed"
    await moderation_step.update()
    await moderation_step.__aexit__(None, None, None)
    
    # Step 2: Code Generation and Execution
    code_generation_step = cl.Step(name="Generating Code", type="tool")
    await code_generation_step.__aenter__()
    
    transit_agent = session["transit_agent"]
    generated_code = ""
    final_agent_response = ""
    execution_result = None
    
    try:
        # Stream agent events and capture final response
        logger.debug(f"Starting to stream events for user input: {user_input[:100]}")
        event_count = 0
        async for event in transit_agent.astream_events(user_input):
            event_count += 1
            event_type = event.get("event", "")
            event_name = event.get("name", "")
            
            # Log all events for debugging
            logger.debug(f"Event #{event_count}: type={event_type}, name={event_name}")
            logger.debug(f"Event keys: {list(event.keys())}")
            
            # Log full event structure for first few events
            if event_count <= 5:
                try:
                    event_str = json.dumps(event, default=str, indent=2)
                    logger.debug(f"Event #{event_count} full structure:\n{event_str[:500]}")
                except Exception as e:
                    logger.debug(f"Could not serialize event #{event_count}: {e}")
            
            # Handle LLM streaming - check multiple event types like aio-ai-rag
            # Note: LangGraph uses "on_chat_model_stream" for streaming
            if event_type == "on_chat_model_stream" or event_type == "on_llm_stream" or event_type == "llm":
                logger.debug(f"LLM stream event detected: {event_type}")
                # Extract content from different possible locations
                data = event.get("data", {})
                
                # Log full data structure for first few LLM events
                if event_count <= 3:
                    try:
                        # Try to serialize, but handle non-serializable objects
                        def safe_serialize(obj):
                            if hasattr(obj, '__dict__'):
                                return str(obj)
                            return obj
                        data_str = json.dumps(data, default=safe_serialize, indent=2)
                        logger.debug(f"LLM event #{event_count} data structure:\n{data_str[:2000]}")
                    except Exception as e:
                        logger.debug(f"Could not serialize data: {e}, data type: {type(data)}")
                        # Try to get string representation
                        logger.debug(f"Data repr: {repr(data)[:500]}")
                
                chunk = data.get("chunk")
                
                # Log chunk details
                if event_count <= 3:
                    logger.debug(f"Chunk type: {type(chunk)}, chunk repr: {repr(chunk)[:300] if chunk else 'None'}")
                    if chunk:
                        logger.debug(f"Chunk dir: {[x for x in dir(chunk) if not x.startswith('_')][:20]}")
                
                # Try multiple ways to extract content
                content = None
                
                # Method 1: chunk is an object with content attribute (AIMessageChunk, etc.)
                if chunk and hasattr(chunk, 'content'):
                    try:
                        content = chunk.content
                        # Content can be empty string during streaming, which is normal
                        if content is not None:  # Allow empty strings
                            logger.debug(f"Method 1 (object.content): content length={len(content) if content else 0}")
                    except Exception as e:
                        logger.debug(f"Error getting chunk.content: {e}")
                
                # Method 2: chunk is a dict with content/text
                if not content and isinstance(chunk, dict):
                    content = chunk.get("content") or chunk.get("text") or chunk.get("delta", {}).get("content")
                    if content:
                        logger.debug(f"Method 2 (dict): content={content[:50]}")
                
                # Method 3: chunk is a string
                if not content and isinstance(chunk, str):
                    content = chunk
                    logger.debug(f"Method 3 (string): content={content[:50]}")
                
                # Method 4: content directly in data
                if not content:
                    content = data.get("content") or data.get("text")
                    if content:
                        logger.debug(f"Method 4 (data.content): content={content[:50]}")
                
                # Method 5: content directly in event
                if not content:
                    content = event.get("content") or event.get("text")
                    if content:
                        logger.debug(f"Method 5 (event.content): content={content[:50]}")
                
                # Method 6: Check for delta structure (some LLMs use this)
                if not content and isinstance(data.get("delta"), dict):
                    content = data["delta"].get("content") or data["delta"].get("text")
                    if content:
                        logger.debug(f"Method 6 (delta): content={content[:50]}")
                
                # Method 7: Try to get content from chunk if it's a message-like object
                if not content and chunk:
                    # Try common message attributes
                    for attr in ['text', 'message', 'response', 'output']:
                        if hasattr(chunk, attr):
                            try:
                                val = getattr(chunk, attr)
                                if val and isinstance(val, str):
                                    content = val
                                    logger.debug(f"Method 7 (chunk.{attr}): content={content[:50]}")
                                    break
                            except Exception:
                                pass
                
                # Capture content (but don't stream it - it will be shown in the tool step)
                if content is not None:  # Allow empty strings to pass through
                    generated_code += content
                    final_agent_response += content
                    if content:  # Only log non-empty content
                        logger.debug(f"Captured token: {content[:50]}, total length: {len(generated_code)}")
                else:
                    # Only log warning for first few events to avoid spam
                    if event_count <= 5:
                        logger.warning(f"No content found in LLM stream event #{event_count}. Event keys: {list(event.keys())}, Data keys: {list(data.keys()) if isinstance(data, dict) else 'not a dict'}")
            
            # Handle final agent response
            elif event_type == "on_chain_end":
                logger.debug(f"Chain end event: name={event_name}")
                # Capture final messages from agent
                output_data = event.get("data", {}).get("output", {})
                logger.debug(f"Output data type: {type(output_data)}, keys: {list(output_data.keys()) if isinstance(output_data, dict) else 'not a dict'}")
                
                if isinstance(output_data, dict) and "messages" in output_data:
                    messages = output_data["messages"]
                    logger.debug(f"Found {len(messages)} messages in output")
                    if messages:
                        final_msg = messages[-1]
                        logger.debug(f"Final message type: {type(final_msg)}")
                        
                        # Extract content from message (could be object or string)
                        msg_content = None
                        if isinstance(final_msg, str):
                            # Message is serialized as string, extract content
                            # Format: "content='...' additional_kwargs={} ..." or just the content itself
                            import re
                            # Try multiple patterns to extract content
                            # Pattern 1: content='...' (with escaped quotes)
                            content_match = re.search(r"content='((?:[^'\\]|\\.)*)'", final_msg)
                            if content_match:
                                # Unescape the content
                                import codecs
                                msg_content = codecs.decode(content_match.group(1), 'unicode_escape')
                            else:
                                # Pattern 2: content="..." (with double quotes)
                                content_match = re.search(r'content="((?:[^"\\]|\\.)*)"', final_msg)
                                if content_match:
                                    import codecs
                                    msg_content = codecs.decode(content_match.group(1), 'unicode_escape')
                                else:
                                    # Pattern 3: Check if the string itself looks like content (starts with ```python or similar)
                                    if final_msg.strip().startswith('```') or '```python' in final_msg:
                                        msg_content = final_msg
                                    else:
                                        # Fallback: try to find content= pattern more flexibly
                                        # Look for content= followed by quoted string
                                        match = re.search(r"content\s*=\s*['\"](.*?)['\"]", final_msg, re.DOTALL)
                                        if match:
                                            import codecs
                                            msg_content = codecs.decode(match.group(1), 'unicode_escape')
                                        else:
                                            # Last resort: use the whole string
                                            msg_content = final_msg
                        elif hasattr(final_msg, 'content'):
                            msg_content = final_msg.content
                        elif isinstance(final_msg, dict):
                            msg_content = final_msg.get('content', '')
                        
                        if msg_content:
                            final_agent_response = msg_content
                            logger.debug(f"Final response length: {len(final_agent_response)}")
                            if not generated_code:
                                generated_code = final_agent_response
                                logger.debug(f"Set generated_code from final message")
            
            # Handle tool calls
            elif event_type == "on_tool_start":
                tool_name = event.get("name", "Unknown Tool")
                logger.debug(f"Tool start: {tool_name}")
                
                # Extract tool input/arguments
                tool_input = event.get("data", {}).get("input", {})
                logger.debug(f"Tool input: {tool_input}")
                
                tool_step = cl.Step(name=tool_name, type="tool", parent_id=code_generation_step.id)
                await tool_step.__aenter__()
                
                # If this is the execute_python_code tool, capture and display the code
                if tool_name == "execute_python_code" or "execute_python_code" in str(tool_name).lower():
                    # Extract code from tool input
                    code_arg = ""
                    if isinstance(tool_input, dict):
                        code_arg = tool_input.get("code", "")
                    elif isinstance(tool_input, str):
                        code_arg = tool_input
                    
                    if code_arg:
                        # Store the actual generated code
                        if not generated_code or len(code_arg) > len(generated_code):
                            generated_code = code_arg
                            logger.debug(f"Captured generated code from tool call: {len(code_arg)} chars")
                        
                        # Display the code in the tool step input (this is what the user wants to see)
                        # Extract Python code if it's wrapped in markdown
                        display_code = code_arg
                        if "```python" in code_arg:
                            import re
                            code_matches = re.findall(r"```python\n(.*?)```", code_arg, re.DOTALL)
                            if code_matches:
                                display_code = code_matches[0].strip()
                        
                        tool_step.input = f"```python\n{display_code}\n```"
                        logger.debug(f"Displaying code in tool step: {len(display_code)} chars")
                    else:
                        tool_step.input = f"Executing {tool_name}..."
                else:
                    tool_step.input = f"Executing {tool_name}..."
                    if isinstance(tool_input, dict):
                        tool_step.input += f"\n\nInput: {json.dumps(tool_input, indent=2)[:500]}"
                
                await tool_step.update()
                session["current_tool_step"] = tool_step
            
            elif event_type == "on_tool_end":
                tool_name = event.get("name", "Unknown Tool")
                logger.debug(f"Tool end: {tool_name}")
                tool_step = session.get("current_tool_step")
                if tool_step:
                    output = event.get("data", {}).get("output", "")
                    logger.debug(f"Tool output type: {type(output)}, value: {str(output)[:200]}")
                    if isinstance(output, dict):
                        output = output.get("content", str(output))
                    tool_step.output = str(output)[:500]  # Limit output length
                    await tool_step.update()
                    await tool_step.__aexit__(None, None, None)
                    session.pop("current_tool_step", None)
            else:
                # Log unhandled event types
                logger.debug(f"Unhandled event type: {event_type}, name: {event_name}")
        
        logger.debug(f"Finished streaming. Total events: {event_count}")
        logger.debug(f"Generated code length: {len(generated_code)}, Final response length: {len(final_agent_response)}")
        
        # Extract Python code from generated_code if it contains markdown blocks
        python_code = generated_code
        if "```python" in generated_code:
            import re
            code_matches = re.findall(r"```python\n(.*?)```", generated_code, re.DOTALL)
            if code_matches:
                python_code = code_matches[0].strip()
        
        # Finalize code generation step - display the generated code
        if python_code and python_code.strip():
            # Display the Python code in the step
            code_generation_step.input = f"```python\n{python_code}\n```"
            code_generation_step.output = "Code generated successfully"
        elif generated_code:
            # If we have generated_code but no Python code, show the full response
            code_generation_step.input = generated_code
            code_generation_step.output = "Response generated"
        else:
            code_generation_step.input = final_agent_response or "Agent response received"
            code_generation_step.output = "Response generated"
        await code_generation_step.update()
        await code_generation_step.__aexit__(None, None, None)
        
        # Execute code if present
        if generated_code and "```python" in generated_code:
            exec_result = transit_agent.code_executor.execute(generated_code)
            execution_result = exec_result
        
        # Step 3: Visualization (if applicable)
        if execution_result and execution_result.get("eval_success"):
            viz_data = execution_result.get("code_output")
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
        
        # Step 4: Summary
        summary_msg = cl.Message(content="")
        await summary_msg.send()
        
        summary_agent = SummaryAgent()
        
        # Stream summary token-by-token
        summarized_eval = None
        if execution_result:
            from app.utils.helpers import summarize_large_output
            from app.utils.constants import MAX_ROWS, MAX_CHARS
            summarized_eval = summarize_large_output(
                execution_result.get("code_output"), 
                MAX_ROWS, 
                MAX_CHARS
            )
        
        from app.prompts.system_prompts import SUMMARY_LLM_SYSTEM_PROMPT, SUMMARY_LLM_USER_PROMPT
        user_prompt = SUMMARY_LLM_USER_PROMPT.format(
            question=user_input,
            response=generated_code or final_agent_response or "No code generated",
            evaluation=summarized_eval or "",
            success=execution_result.get("eval_success", False) if execution_result else False,
            error=execution_result.get("error_message", "") if execution_result else "",
        )
        
        messages = [
            SystemMessage(content=SUMMARY_LLM_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        
        # Stream summary response token-by-token using stream_token
        full_summary = ""
        logger.debug("Starting summary generation")
        try:
            chunk_count = 0
            async for chunk in summary_agent.llm.astream(messages):
                chunk_count += 1
                logger.debug(f"Summary chunk #{chunk_count}: type={type(chunk)}")
                if hasattr(chunk, 'content'):
                    token = chunk.content
                    if token:
                        full_summary += token
                        logger.debug(f"Streaming summary token: {token[:50]}, total length: {len(full_summary)}")
                        await summary_msg.stream_token(token)
                else:
                    # Handle AIMessageChunk or other chunk types
                    content = getattr(chunk, 'content', None)
                    if content:
                        full_summary += content
                        logger.debug(f"Streaming summary content: {content[:50]}, total length: {len(full_summary)}")
                        await summary_msg.stream_token(content)
            logger.debug(f"Summary generation complete. Total chunks: {chunk_count}, Final length: {len(full_summary)}")
        except Exception as e:
            logger.error(f"Error during summary generation: {e}", exc_info=True)
            # If streaming fails, show the agent response directly
            if not full_summary:
                fallback_content = final_agent_response or generated_code or "Response generated successfully."
                summary_msg.content = fallback_content
                await summary_msg.update()
                full_summary = fallback_content
            else:
                error_note = f"\n\n(Note: Summary generation encountered an issue: {str(e)})"
                full_summary += error_note
                await summary_msg.stream_token(error_note)
        
        # Update memory
        session["memory"].add_message("user", user_input)
        session["memory"].add_message("assistant", full_summary)
        
    except Exception as e:
        logger.error(f"Error in on_message: {e}", exc_info=True)
        error_msg = cl.Message(content=f"Error: {str(e)}")
        await error_msg.send()


@cl.on_settings_update
async def on_settings_update(settings: Dict[str, Any]):
    """Handle settings updates"""
    session = get_user_session()
    needs_reinit = False
    
    if "gtfs_feed" in settings:
        session["gtfs_feed"] = settings["gtfs_feed"]
        needs_reinit = True
    
    if "model" in settings:
        session["model"] = settings["model"]
        # If agent exists, update model without full reinit
        if session.get("transit_agent"):
            session["transit_agent"].model = settings["model"]
            session["transit_agent"].llm = session["transit_agent"]._get_llm()
        else:
            needs_reinit = True
    
    if "allow_viz" in settings:
        session["allow_viz"] = settings["allow_viz"]
        needs_reinit = True
    
    if "retry_code" in settings:
        session["retry_code"] = settings["retry_code"]
    
    # Reinitialize components if needed
    if needs_reinit:
        await initialize_components(session)

