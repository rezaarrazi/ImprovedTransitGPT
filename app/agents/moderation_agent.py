"""Moderation agent for query filtering"""
from typing import Literal
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from app.prompts.system_prompts import MODERATION_LLM_SYSTEM_PROMPT
from app.utils.constants import MODERATION_LLM, MODERATION_LLM_TEMPERATURE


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
            )
        elif self.model.startswith("claude"):
            return ChatAnthropic(
                model=self.model,
                temperature=MODERATION_LLM_TEMPERATURE,
            )
        else:
            # Default to OpenAI
            return ChatOpenAI(
                model_name="gpt-4o",
                temperature=MODERATION_LLM_TEMPERATURE,
            )
    
    async def check(self, query: str) -> bool:
        """
        Check if query should be allowed
        
        Returns:
            True if allowed, False if blocked
        """
        # Handle empty or None queries - default to allow
        if not query or not query.strip():
            return True
        
        # Use structured output for reliable parsing
        ModerationDecision = Literal["ALLOW", "BLOCK"]
        
        class ModerationResponse(TypedDict):
            """Moderation decision structure"""
            decision: ModerationDecision
            reason: str
        
        messages = [
            SystemMessage(content=MODERATION_LLM_SYSTEM_PROMPT),
            HumanMessage(content=query.strip()),
        ]
        
        try:
            # Try structured output first (works with OpenAI and Claude)
            response = await self.llm.with_structured_output(ModerationResponse).ainvoke(messages)
            decision = response.get("decision", "ALLOW").upper()
            return decision == "ALLOW"
        except Exception:
            # Fallback to text parsing if structured output fails
            response = await self.llm.ainvoke(messages)
            result = response.content.strip().upper()
            
            # More robust parsing: check for explicit ALLOW/BLOCK
            if result.startswith("ALLOW") or result == "ALLOW":
                return True
            elif result.startswith("BLOCK") or result == "BLOCK":
                return False
            
            # Default: if unclear, allow (to avoid false positives)
            # Check if result contains block-related words
            block_indicators = ["BLOCK", "REJECT", "DENY", "REFUSE"]
            if any(indicator in result for indicator in block_indicators):
                return False
            
            # Default to allow for safety
            return True

