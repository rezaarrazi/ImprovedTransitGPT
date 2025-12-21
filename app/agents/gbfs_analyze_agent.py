"""GBFS Analyze Agent - Generates code to analyze GBFS data files"""
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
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
        
        # Build user prompt with file information
        file_info = ""
        if file_paths:
            file_info = f"\n\nAvailable GBFS data files in {temp_dir}:\n"
            for file_path in file_paths:
                file_info += f"- {file_path}\n"
            file_info += "\nRead these files using json.load() or pd.read_json() to analyze the data."
        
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
            
            # Extract final message content
            code_response = ""
            if result.get("messages"):
                final_message = result["messages"][-1]
                if isinstance(final_message, AIMessage):
                    code_response = final_message.content
                else:
                    code_response = str(final_message.content) if hasattr(final_message, 'content') else str(final_message)
            
            # Execute code if it contains Python code blocks
            execution_result = None
            structured_json = None
            
            if "```python" in code_response:
                exec_result = self.code_executor.execute(code_response)
                execution_result = exec_result
                
                if exec_result.get("eval_success"):
                    code_output = exec_result.get("code_output")
                    
                    # Format as structured JSON
                    if isinstance(code_output, dict):
                        structured_json = code_output
                    else:
                        # If output is not a dict, wrap it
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
                else:
                    # Execution failed - check if we should retry
                    error_message = exec_result.get("error_message", "Unknown error")
                    
                    # Check if error is retryable and we haven't exceeded max retries
                    if (self._should_retry(error_message) and 
                        retry_count < max_retries):
                        
                        # Prepare for retry
                        new_retry_count = retry_count + 1
                        structured_json = {
                            "answer": None,
                            "additional_info": f"Code execution failed (attempt {new_retry_count}/{max_retries}). Retrying...",
                            "error": error_message,
                            "retry_attempt": new_retry_count,
                        }
                        
                        return {
                            **state,
                            "messages": messages + [
                                HumanMessage(content=user_query),
                                AIMessage(content=code_response),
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
                                AIMessage(content=code_response),
                            ],
                            "gbfs_analyze_result": structured_json,
                            "error": error_message,
                            "retry_count": retry_count,
                            "last_error": error_message,
                        }
            else:
                # No code generated - text-only response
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

