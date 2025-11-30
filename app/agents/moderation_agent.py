"""Moderation agent for query filtering"""
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from app.prompts.system_prompts import MODERATION_LLM_SYSTEM_PROMPT
from app.utils.constants import MODERATION_LLM, MODERATION_LLM_TEMPERATURE, MODERATION_LLM_MAX_TOKENS


class ModerationAgent:
    """Agent that moderates user queries"""
    
    def __init__(self, model: str = None):
        self.model = model or MODERATION_LLM
        self.llm = self._get_llm()
    
    def _get_llm(self):
        """Get appropriate LLM based on model name"""
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            return ChatOpenAI(
                model_name=self.model,
                temperature=MODERATION_LLM_TEMPERATURE,
                max_tokens=MODERATION_LLM_MAX_TOKENS,
            )
        elif self.model.startswith("claude"):
            return ChatAnthropic(
                model=self.model,
                temperature=MODERATION_LLM_TEMPERATURE,
                max_tokens=MODERATION_LLM_MAX_TOKENS,
            )
        else:
            # Default to OpenAI
            return ChatOpenAI(
                model_name="gpt-4o",
                temperature=MODERATION_LLM_TEMPERATURE,
                max_tokens=MODERATION_LLM_MAX_TOKENS,
            )
    
    async def check(self, query: str) -> bool:
        """
        Check if query should be allowed
        
        Returns:
            True if allowed, False if blocked
        """
        messages = [
            SystemMessage(content=MODERATION_LLM_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]
        
        response = await self.llm.ainvoke(messages)
        result = response.content.strip().upper()
        
        return "ALLOW" in result and "BLOCK" not in result

