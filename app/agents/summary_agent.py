"""Summary agent for generating user-friendly responses"""
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from app.prompts.system_prompts import (
    SUMMARY_LLM_SYSTEM_PROMPT,
    SUMMARY_LLM_USER_PROMPT,
)
from app.utils.constants import SUMMARY_LLM, SUMMARY_LLM_TEMPERATURE
from app.utils.helpers import summarize_large_output
from app.utils.constants import MAX_CHARS, MAX_ROWS


class SummaryAgent:
    """Agent that summarizes code execution results"""
    
    def __init__(self, model: str = None):
        self.model = model or SUMMARY_LLM
        self.llm = self._get_llm()
    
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
    
    async def summarize(
        self,
        question: str,
        code_response: str,
        evaluation_result: any,
        success: bool,
        error_message: str = None,
    ) -> str:
        """Generate summary of code execution results"""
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

