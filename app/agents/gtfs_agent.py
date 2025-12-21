"""GTFS Agent - Specialized agent for GTFS data queries"""
from typing import Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from app.agents.state import AgentState
from app.prompts.system_prompts import MAIN_LLM_USER_PROMPT, RETRY_PROMPT
from app.utils.constants import MAIN_LLM_RETRY_TEMPERATURE
from app.prompts.few_shot import generate_dynamic_few_shot
from app.tools.gtfs_tools import get_gtfs_tools
from app.tools.sandbox_tool import create_execute_python_code
from app.core.code_executor import CodeExecutor
from app.utils.constants import MAIN_LLM_TEMPERATURE
import json
import re


class GTFSAgent:
    """Specialized agent for GTFS data queries and code generation"""
    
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
        
        # Get feed from code_executor's loader
        self.feed = None
        if code_executor.current_loader and hasattr(code_executor.current_loader, 'feed'):
            self.feed = code_executor.current_loader.feed
        
        self.llm = self._get_llm()
        self.tools = self._get_tools()
        self.agent = self._create_agent()
    
    def _should_retry(self, error_message: str) -> bool:
        """Determine if an error is retryable"""
        if not error_message:
            return False
        
        # Don't retry on timeout errors - they're usually not fixable by code changes
        if "TimeoutError" in error_message or "timed out" in error_message.lower():
            return False
        
        # Don't retry on missing result variable - this is a fundamental issue
        if "result variable is assigned" in error_message:
            return True  # Actually, this might be fixable
        
        # Retry on other errors (syntax, logic, data issues)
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
        """Get all available tools"""
        tools = []
        
        # Add GTFS tools with feed bound
        tools.extend(get_gtfs_tools(feed=self.feed))
        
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
        Process user query and generate structured JSON result with automatic retry logic
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with gtfs_result
        """
        user_query = state.get("user_query", "")
        current_task = state.get("current_task", "")
        messages = state.get("messages", [])
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", self.max_retries)
        last_error = state.get("last_error")
        
        # Check if this is a retry attempt
        is_retry = retry_count > 0 and last_error
        
        # Get few-shot examples (now async)
        few_shot_examples = await generate_dynamic_few_shot(
            user_query,
            method="sentence_transformer",
            allow_viz=self.allow_viz,
        )
        
        # Format user prompt with examples
        if is_retry:
            # Use retry prompt with error information
            user_prompt = RETRY_PROMPT.format(error=last_error)
            user_prompt += f"\n\nOriginal query: {user_query}\n\n"
            user_prompt += MAIN_LLM_USER_PROMPT.format(
                user_query=user_query,
                examples=few_shot_examples,
            )
        else:
            # Normal prompt
            user_prompt = MAIN_LLM_USER_PROMPT.format(
                user_query=user_query,
                examples=few_shot_examples,
            )
        
        # Add task instruction if provided
        if current_task:
            user_prompt = f"{current_task}\n\n{user_prompt}"
        
        # Build messages for agent
        agent_messages = []
        
        # Add system prompt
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
                        "gtfs_result": structured_json,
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
                        "gtfs_result": structured_json,
                        "error": error_message,
                        "retry_count": new_retry_count,
                        "last_error": error_message,
                        "next_agent": "gtfs_agent",  # Route back for retry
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
                        "gtfs_result": structured_json,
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
                "gtfs_result": structured_json,
                "error": None,
                "retry_count": 0,
                "last_error": None,
            }
            
        except Exception as e:
            # Error occurred during agent processing
            error_msg = str(e)
            structured_json = {
                "answer": None,
                "additional_info": f"Error during GTFS agent processing: {error_msg}",
                "error": error_msg,
            }
            
            return {
                **state,
                "gtfs_result": structured_json,
                "error": error_msg,
                "retry_count": retry_count,
                "last_error": error_msg,
            }

