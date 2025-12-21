"""Summary agent for generating user-friendly responses"""
from typing import Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.agents import create_agent
from app.agents.state import AgentState
from app.prompts.system_prompts import (
    SUMMARY_LLM_SYSTEM_PROMPT,
    SUMMARY_LLM_USER_PROMPT,
    MODERATION_LLM_BLOCK_RESPONSE,
)
from app.utils.constants import SUMMARY_LLM, SUMMARY_LLM_TEMPERATURE
from app.utils.helpers import summarize_large_output
from app.utils.constants import MAX_CHARS, MAX_ROWS
from app.tools.visualization_tools import get_visualization_tools
from app.core.visualization import VisualizationHandler


class SummaryAgent:
    """Agent that summarizes code execution results with visualization capabilities"""
    
    def __init__(self, model: str = None):
        self.model = model or SUMMARY_LLM
        self.llm = self._get_llm()
        self.tools = get_visualization_tools()
        self.agent = self._create_agent()
        self.viz_handler = VisualizationHandler()
    
    def _get_llm(self):
        """Get appropriate LLM based on model name"""
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            return ChatOpenAI(
                model_name=self.model,
                temperature=SUMMARY_LLM_TEMPERATURE,
                streaming=True,
            )
        elif self.model.startswith("claude"):
            return ChatAnthropic(
                model=self.model,
                temperature=SUMMARY_LLM_TEMPERATURE,
            )
        else:
            # Default to OpenAI
            return ChatOpenAI(
                model_name="gpt-4o-mini",
                temperature=SUMMARY_LLM_TEMPERATURE,
                streaming=True,
            )
    
    def _create_agent(self):
        """Create LangGraph ReAct agent with visualization tools"""
        return create_agent(self.llm, tools=self.tools)
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Process GTFS result and generate user-friendly summary
        
        Args:
            state: Current agent state with gtfs_result
            
        Returns:
            Updated state with summary_result
        """
        # Check if moderation failed
        moderation_passed = state.get("moderation_passed", True)
        if moderation_passed is False:
            # Query was blocked, return blocked message
            blocked_message = MODERATION_LLM_BLOCK_RESPONSE
            messages = state.get("messages", [])
            return {
                **state,
                "messages": messages + [AIMessage(content=blocked_message)],
                "summary_result": blocked_message,
                "error": None,
            }
        
        user_query = state.get("user_query", "")
        gtfs_result = state.get("gtfs_result", {})
        gbfs_result = state.get("gbfs_result", {})
        messages = state.get("messages", [])
        current_task = state.get("current_task", "")
        
        # Extract information from GTFS or GBFS result (use whichever is available)
        code_response = ""
        evaluation_result = None
        success = True
        error_message = None
        
        # Check both GTFS and GBFS results
        result = gtfs_result or gbfs_result
        
        if result:
            # Result is structured JSON (works for both GTFS and GBFS)
            answer = result.get("answer", "")
            additional_info = result.get("additional_info", "")
            error = result.get("error")
            
            # Build code response string
            code_response = f"Answer: {answer}\n"
            if additional_info:
                code_response += f"Additional Info: {additional_info}\n"
            
            # Extract visualization data if present
            evaluation_result = result.copy()
            
            if error:
                success = False
                error_message = error
        else:
            success = False
            error_message = "No result available from data agents"
        
        # Summarize large evaluation results
        summarized_eval = summarize_large_output(evaluation_result, MAX_ROWS, MAX_CHARS)
        
        # Build user prompt for summary agent
        user_prompt = SUMMARY_LLM_USER_PROMPT.format(
            question=user_query,
            response=code_response,
            evaluation=summarized_eval,
            success=success,
            error=error_message or "",
        )
        
        # Add task instruction if provided
        if current_task:
            user_prompt = f"{current_task}\n\n{user_prompt}"
        
        # Build messages for agent
        agent_messages = [
            SystemMessage(content=SUMMARY_LLM_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        
        try:
            # Run agent (may use visualization tools)
            result = await self.agent.ainvoke({"messages": agent_messages})
            
            # Extract final message content
            summary_response = ""
            if result.get("messages"):
                final_message = result["messages"][-1]
                if isinstance(final_message, AIMessage):
                    summary_response = final_message.content
                else:
                    summary_response = str(final_message.content) if hasattr(final_message, 'content') else str(final_message)
            
            # Update state
            new_messages = messages + [
                AIMessage(content=summary_response),
            ]
            
            return {
                **state,
                "messages": new_messages,
                "summary_result": summary_response,
                "error": None,
            }
            
        except Exception as e:
            # Error occurred - generate fallback summary
            error_msg = str(e)
            try:
                # Try to generate summary without tools
                messages_fallback = [
                    SystemMessage(content=SUMMARY_LLM_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
                
                full_response = ""
                async for chunk in self.llm.astream(messages_fallback):
                    if hasattr(chunk, 'content'):
                        full_response += chunk.content
                    else:
                        full_response += str(chunk)
                
                return {
                    **state,
                    "messages": messages + [AIMessage(content=full_response)],
                    "summary_result": full_response,
                    "error": None,
                }
            except Exception as fallback_error:
                return {
                    **state,
                    "summary_result": f"Error generating summary: {error_msg}",
                    "error": error_msg,
                }
    
    async def summarize(
        self,
        question: str,
        code_response: str,
        evaluation_result: any,
        success: bool,
        error_message: str = None,
    ) -> str:
        """Generate summary of code execution results (legacy method for backward compatibility)"""
        # Summarize large evaluation results
        summarized_eval = summarize_large_output(evaluation_result, MAX_ROWS, MAX_CHARS)
        
        user_prompt = SUMMARY_LLM_USER_PROMPT.format(
            question=question,
            response=code_response,
            evaluation=summarized_eval,
            success=success,
            error=error_message or "",
        )
        
        messages = [
            SystemMessage(content=SUMMARY_LLM_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        
        # Stream response
        full_response = ""
        async for chunk in self.llm.astream(messages):
            if hasattr(chunk, 'content'):
                full_response += chunk.content
            else:
                full_response += str(chunk)
        
        return full_response

