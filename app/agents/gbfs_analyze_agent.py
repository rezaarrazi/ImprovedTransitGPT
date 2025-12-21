"""GBFS Analyze Agent - Generates code to analyze GBFS data files"""
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from app.agents.state import AgentState
from app.prompts.system_prompts import MAIN_LLM_USER_PROMPT, RETRY_PROMPT
from app.utils.constants import MAIN_LLM_TEMPERATURE, MAIN_LLM_RETRY_TEMPERATURE
from app.prompts.few_shot import generate_dynamic_few_shot
from app.tools.sandbox_tool import create_execute_python_code
from app.core.code_executor import CodeExecutor
import json
import re
import os
import tempfile


def get_file_structure_info(file_path: str) -> str:
    """
    Get structure information for a GBFS data file based on its filename pattern.
    
    Args:
        file_path: Path to the JSON file
        
    Returns:
        String describing the file structure
    """
    filename = os.path.basename(file_path)
    
    # Map filename patterns to their structures
    station_object_fields = (
        "Station object fields: 'station_id' (str), 'name' (str), 'lat' (float), 'lon' (float), "
        "'capacity' (int), 'region_id' (str), 'short_name' (str), 'rental_uris' (dict, optional), "
        "'distance_meters' (float, only in nearby_stations)"
    )
    
    station_status_fields = (
        "Station status object fields: 'station_id' (str), 'num_bikes_available' (int), "
        "'num_docks_available' (int), 'is_renting' (bool), 'is_returning' (bool), "
        "'is_installed' (bool), 'last_reported' (int, timestamp)"
    )
    
    if filename.startswith("nearby_stations_"):
        return (
            "Structure: {\n"
            "  'nearby_stations': [list of station objects],\n"
            "  'count': int,\n"
            "  'search_location': {'lat': float, 'lon': float},\n"
            "  'radius_meters': float\n"
            "}\n"
            f"{station_object_fields}\n"
            "Access: data['nearby_stations'] to get the list of stations."
        )
    elif filename.startswith("station_info_"):
        if filename.endswith("_all.json"):
            return (
                "Structure: {\n"
                "  'data': {'stations': [list of station objects]},\n"
                "  'last_updated': int,\n"
                "  'ttl': int\n"
                "}\n"
                f"{station_object_fields}\n"
                "Access: data['data']['stations'] to get the list of stations."
            )
        else:
            return (
                "Structure: {\n"
                "  'station': {station object},\n"
                "  'metadata': int,\n"
                "  'ttl': int\n"
                "}\n"
                f"{station_object_fields}\n"
                "Access: data['station'] to get the station object."
            )
    elif filename.startswith("station_status_"):
        if filename.endswith("_all.json"):
            return (
                "Structure: {\n"
                "  'data': {'stations': [list of station status objects]},\n"
                "  'last_updated': int,\n"
                "  'ttl': int\n"
                "}\n"
                f"{station_status_fields}\n"
                "Access: data['data']['stations'] to get the list of station statuses."
            )
        else:
            return (
                "Structure: {\n"
                "  'station': {station status object},\n"
                "  'metadata': int,\n"
                "  'ttl': int\n"
                "}\n"
                f"{station_status_fields}\n"
                "Access: data['station'] to get the station status object."
            )
    elif filename.startswith("vehicle_status_"):
        if filename.endswith("_all.json"):
            return (
                "Structure: {\n"
                "  'data': {'vehicles': [list] or 'bikes': [list]},\n"
                "  'last_updated': int,\n"
                "  'ttl': int\n"
                "}\n"
                "Access: data['data'].get('vehicles', data['data'].get('bikes', [])) to get the list of vehicles/bikes."
            )
        else:
            return (
                "Structure: {\n"
                "  'vehicle': {vehicle object},\n"
                "  'metadata': int,\n"
                "  'ttl': int\n"
                "}\n"
                "Access: data['vehicle'] to get the vehicle object."
            )
    elif filename == "system_info.json":
        return (
            "Structure: {\n"
            "  'data': {system information object},\n"
            "  'last_updated': int,\n"
            "  'ttl': int\n"
            "}\n"
            "Access: data['data'] to get the system information object."
        )
    else:
        return "Structure: Unknown. Check the file using json.load() and inspect the keys."


class GBFSAnalyzeAgent:
    """Agent responsible for generating code to analyze GBFS data files"""
    
    def __init__(
        self,
        model: str,
        system_prompt: str,
        code_executor: CodeExecutor,
        allow_viz: bool = False,
        max_retries: int = 3,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.code_executor = code_executor
        self.allow_viz = allow_viz
        self.max_retries = max_retries
        
        self.llm = self._get_llm()
        self.tools = self._get_tools()
        self.agent = self._create_agent()
    
    def _should_retry(self, error_message: str) -> bool:
        """Determine if an error is retryable"""
        if not error_message:
            return False
        
        # Don't retry on timeout errors
        if "TimeoutError" in error_message or "timed out" in error_message.lower():
            return False
        
        # Retry on other errors
        return True
    
    def _get_llm(self, use_retry_temperature: bool = False):
        """Get appropriate LLM based on model name"""
        temperature = MAIN_LLM_RETRY_TEMPERATURE if use_retry_temperature else MAIN_LLM_TEMPERATURE
        
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            return ChatOpenAI(
                model_name=self.model,
                temperature=temperature,
            )
        elif self.model.startswith("claude"):
            return ChatAnthropic(
                model=self.model,
                temperature=temperature,
            )
        elif self.model.startswith("gemini"):
            return ChatGoogleGenerativeAI(
                model=self.model,
                temperature=temperature,
            )
        else:
            # Default to OpenAI
            return ChatOpenAI(
                model_name="gpt-4o",
                temperature=temperature,
            )
    
    def _get_tools(self):
        """Get all available tools - only sandbox tool (no GBFS tools)"""
        tools = []
        
        # Add sandbox execution tool with code_executor bound
        sandbox_tool = create_execute_python_code(code_executor=self.code_executor)
        tools.append(sandbox_tool)
        
        return tools
    
    def _create_agent(self, use_retry_temperature: bool = False):
        """Create LangGraph ReAct agent"""
        llm = self._get_llm(use_retry_temperature=use_retry_temperature)
        return create_agent(llm, tools=self.tools)
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Generate code to read and analyze saved GBFS files.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with gbfs_analyze_result containing analysis results
        """
        user_query = state.get("user_query", "")
        current_task = state.get("current_task", "")
        messages = state.get("messages", [])
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", self.max_retries)
        last_error = state.get("last_error")
        gbfs_data_result = state.get("gbfs_data_result")
        
        # Check if this is a retry attempt
        is_retry = retry_count > 0 and last_error
        
        # Get file paths from gbfs_data_result
        file_paths = []
        temp_dir = os.path.join(tempfile.gettempdir(), "gbfs_data")
        if gbfs_data_result:
            file_paths = gbfs_data_result.get("files", [])
            temp_dir = gbfs_data_result.get("temp_directory", temp_dir)
        
        # Get few-shot examples
        few_shot_examples = await generate_dynamic_few_shot(
            user_query,
            method="sentence_transformer",
            allow_viz=self.allow_viz,
        )
        
        # Build user prompt with file information including structure
        file_info = ""
        if file_paths:
            file_info = f"\n\nAvailable GBFS data files in {temp_dir}:\n"
            for file_path in file_paths:
                file_info += f"- {file_path}\n"
            
            # Add file structure information
            file_info += "\n\nFile Structure Information:\n"
            for file_path in file_paths:
                filename = os.path.basename(file_path)
                structure_info = get_file_structure_info(file_path)
                file_info += f"\n{filename}:\n{structure_info}\n"
            
            file_info += "\n\nIMPORTANT: Always use the correct keys as shown above. Use .get() method for safe dictionary access."
        
        # Format user prompt with examples
        if is_retry:
            user_prompt = RETRY_PROMPT.format(error=last_error)
            user_prompt += f"\n\nOriginal query: {user_query}\n\n"
            user_prompt += MAIN_LLM_USER_PROMPT.format(
                user_query=user_query + file_info,
                examples=few_shot_examples,
            )
        else:
            user_prompt = MAIN_LLM_USER_PROMPT.format(
                user_query=user_query + file_info,
                examples=few_shot_examples,
            )
        
        # Add task instruction if provided
        if current_task:
            user_prompt = f"{current_task}\n\n{user_prompt}"
        
        # Build messages for agent
        agent_messages = []
        
        # Add system prompt (should instruct to read from files)
        agent_messages.append(SystemMessage(content=self.system_prompt))
        
        # Add chat history (excluding system messages)
        for msg in messages:
            if not isinstance(msg, SystemMessage):
                agent_messages.append(msg)
        
        # Add user prompt
        agent_messages.append(HumanMessage(content=user_prompt))
        
        try:
            # Use retry temperature if this is a retry
            agent = self._create_agent(use_retry_temperature=is_retry)
            
            # Run agent
            result = await agent.ainvoke({"messages": agent_messages})
            
            # Extract messages and check for errors
            code_response = ""
            tool_error = None
            extracted_code = None
            
            if result.get("messages"):
                # Check all messages for errors and extract code
                for msg in result["messages"]:
                    # Check if this is a ToolMessage with an error
                    if isinstance(msg, ToolMessage):
                        content = msg.content if hasattr(msg, 'content') else str(msg)
                        # Check if tool message contains error indicators
                        error_indicators = ['error', 'exception', 'failed', 'keyerror', 'typeerror', 
                                          'valueerror', 'attributeerror', 'nameerror', 'indexerror']
                        if any(keyword in str(content).lower() for keyword in error_indicators):
                            tool_error = str(content)
                    
                    # Extract code from AI messages
                    if isinstance(msg, AIMessage):
                        content = msg.content if hasattr(msg, 'content') else str(msg)
                        code_response = content
                        
                        # Try to extract Python code from the message
                        if "```python" in content:
                            # Extract code block
                            code_blocks = re.findall(r"```python\n(.*?)```", content, re.DOTALL)
                            if code_blocks:
                                extracted_code = code_blocks[0]
                
                # If no code_response but we have messages, get the last one
                if not code_response and result["messages"]:
                    final_message = result["messages"][-1]
                    if isinstance(final_message, AIMessage):
                        code_response = final_message.content
                    else:
                        code_response = str(final_message.content) if hasattr(final_message, 'content') else str(final_message)
            
            # Determine if we have an error that needs retry
            error_message = None
            has_error = False
            
            # Priority 1: Check for tool error (from ToolMessage)
            if tool_error:
                error_message = tool_error
                has_error = True
            # Priority 2: Check if code was executed and failed
            elif "```python" in code_response:
                # Code was generated, execute it
                exec_result = self.code_executor.execute(code_response)
                
                if not exec_result.get("eval_success"):
                    error_message = exec_result.get("error_message", "Unknown error")
                    has_error = True
                else:
                    # Success - process normally
                    code_output = exec_result.get("code_output")
                    
                    # Format as structured JSON
                    if isinstance(code_output, dict):
                        structured_json = code_output
                    else:
                        structured_json = {
                            "answer": str(code_output),
                            "additional_info": "",
                        }
                    
                    # Success! Reset retry count
                    return {
                        **state,
                        "messages": messages + [
                            HumanMessage(content=user_query),
                            AIMessage(content=code_response),
                        ],
                        "gbfs_analyze_result": structured_json,
                        "error": None,
                        "retry_count": 0,
                        "last_error": None,
                    }
            # Priority 3: Check if AI message indicates an error (no code generated but error mentioned)
            elif code_response:
                # Check if the response mentions an error
                error_indicators = ['error', 'exception', 'failed', 'keyerror', 'typeerror', 
                                  'valueerror', 'attributeerror', 'nameerror', 'indexerror']
                if any(keyword in code_response.lower() for keyword in error_indicators):
                    # Try to extract error from the message
                    # Look for patterns like "Error: ..." or "Exception: ..."
                    error_match = re.search(r'(?:Error|Exception|Failed)[:\s]+(.+?)(?:\n|$)', code_response, re.IGNORECASE)
                    if error_match:
                        error_message = error_match.group(1)
                        has_error = True
            
            # Handle errors - trigger retry if applicable
            if has_error and error_message:
                # Check if error is retryable and we haven't exceeded max retries
                if (self._should_retry(error_message) and 
                    retry_count < max_retries):
                    
                    # Prepare for retry
                    new_retry_count = retry_count + 1
                    structured_json = {
                        "answer": None,
                        "additional_info": f"Code execution failed (attempt {new_retry_count}/{max_retries}). Retrying with new code...",
                        "error": error_message,
                        "retry_attempt": new_retry_count,
                    }
                    
                    return {
                        **state,
                        "messages": messages + [
                            HumanMessage(content=user_query),
                            AIMessage(content=code_response or f"Error occurred: {error_message}"),
                        ],
                        "gbfs_analyze_result": structured_json,
                        "error": error_message,
                        "retry_count": new_retry_count,
                        "last_error": error_message,
                        "next_agent": "gbfs_analyze_agent",  # Route back for retry
                    }
                else:
                    # No more retries or error is not retryable
                    structured_json = {
                        "answer": None,
                        "additional_info": f"Code execution failed after {retry_count + 1} attempt(s): {error_message}",
                        "error": error_message,
                    }
                    
                    return {
                        **state,
                        "messages": messages + [
                            HumanMessage(content=user_query),
                            AIMessage(content=code_response or f"Error: {error_message}"),
                        ],
                        "gbfs_analyze_result": structured_json,
                        "error": error_message,
                        "retry_count": retry_count,
                        "last_error": error_message,
                    }
            
            # No error detected - handle normal text-only response
            structured_json = {
                "answer": code_response,
                "additional_info": "",
            }
            
            return {
                **state,
                "messages": messages + [
                    HumanMessage(content=user_query),
                    AIMessage(content=code_response),
                ],
                "gbfs_analyze_result": structured_json,
                "error": None,
                "retry_count": 0,
                "last_error": None,
            }
            
        except Exception as e:
            # Error occurred during agent processing
            error_msg = str(e)
            structured_json = {
                "answer": None,
                "additional_info": f"Error during GBFS analyze agent processing: {error_msg}",
                "error": error_msg,
            }
            
            return {
                **state,
                "gbfs_analyze_result": structured_json,
                "error": error_msg,
                "retry_count": retry_count,
                "last_error": error_msg,
            }

