"""Main LangChain transit agent using LangGraph"""
from typing import Optional, Dict, Any, List
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from app.prompts.system_prompts import MAIN_LLM_USER_PROMPT
from app.prompts.few_shot import generate_dynamic_few_shot_sync
from app.tools.gtfs_tools import get_gtfs_tools
from app.tools.sandbox_tool import create_execute_python_code
from app.core.code_executor import CodeExecutor
from app.core.memory import CheckpointMemory
from app.utils.constants import MAIN_LLM_TEMPERATURE, MAIN_LLM_RETRY_TEMPERATURE


class TransitAgent:
    """Main LangChain agent for GTFS transit analysis"""
    
    def __init__(
        self,
        model: str,
        system_prompt: str,
        code_executor: CodeExecutor,
        memory: CheckpointMemory,
        allow_viz: bool = False,
        max_retries: int = 3,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.code_executor = code_executor
        self.memory = memory
        self.allow_viz = allow_viz
        self.max_retries = max_retries
        # Get feed from code_executor's loader
        self.feed = None
        if code_executor.current_loader and hasattr(code_executor.current_loader, 'feed'):
            self.feed = code_executor.current_loader.feed
        self.llm = self._get_llm()
        self.tools = self._get_tools()
        self.agent = self._create_agent()
    
    def _get_llm(self):
        """Get appropriate LLM based on model name"""
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            return ChatOpenAI(
                model_name=self.model,
                temperature=MAIN_LLM_TEMPERATURE,
            )
        elif self.model.startswith("claude"):
            return ChatAnthropic(
                model=self.model,
                temperature=MAIN_LLM_TEMPERATURE,
            )
        elif self.model.startswith("gemini"):
            return ChatGoogleGenerativeAI(
                model=self.model,
                temperature=MAIN_LLM_TEMPERATURE,
            )
        else:
            # Default to OpenAI
            return ChatOpenAI(
                model_name="gpt-4o",
                temperature=MAIN_LLM_TEMPERATURE,
            )
    
    def _get_tools(self):
        """Get all available tools as plain functions"""
        tools = []
        
        # Add GTFS tools with feed bound
        tools.extend(get_gtfs_tools(feed=self.feed))
        
        # Add sandbox execution tool with code_executor bound
        sandbox_tool = create_execute_python_code(code_executor=self.code_executor)
        tools.append(sandbox_tool)
        
        return tools
    
    def _create_agent(self):
        """Create LangGraph ReAct agent"""
        # create_react_agent automatically handles tool calling
        # System prompt will be passed in messages during invocation
        agent = create_react_agent(self.llm, tools=self.tools)
        return agent
    
    async def run(
        self,
        user_input: str,
        retry_code: bool = True,
    ) -> Dict[str, Any]:
        """
        Run the agent with user input
        
        Returns:
            Dictionary with execution results
        """
        # Get few-shot examples (use sync version for backward compatibility)
        from app.prompts.few_shot import generate_dynamic_few_shot_sync_sync
        few_shot_examples = generate_dynamic_few_shot_sync(
            user_input,
            method="tfidf",  # Use tfidf for sync compatibility
            allow_viz=self.allow_viz,
        )
        
        # Format user prompt with examples
        user_prompt = MAIN_LLM_USER_PROMPT.format(
            user_query=user_input,
            examples=few_shot_examples,
        )
        
        # Get chat history
        chat_history = self.memory.get_messages()
        
        # Build messages for LangGraph agent
        messages = []
        
        # Add system prompt
        messages.append(SystemMessage(content=self.system_prompt))
        
        # Add chat history (excluding system messages)
        for msg in chat_history:
            if not isinstance(msg, SystemMessage):
                messages.append(msg)
        
        # Add user prompt
        messages.append(HumanMessage(content=user_prompt))
        
        # Run agent
        try:
            result = await self.agent.ainvoke({"messages": messages})
            
            # Extract final message content
            if result.get("messages"):
                final_message = result["messages"][-1]
                if isinstance(final_message, AIMessage):
                    code_response = final_message.content
                else:
                    code_response = str(final_message.content) if hasattr(final_message, 'content') else str(final_message)
            else:
                code_response = ""
            
            # Execute code if it contains Python code blocks
            execution_result = None
            if "```python" in code_response:
                exec_result = self.code_executor.execute(code_response)
                execution_result = exec_result
            
            return {
                "code_response": code_response,
                "execution_result": execution_result,
                "agent_output": result,
            }
            
        except Exception as e:
            return {
                "code_response": "",
                "execution_result": None,
                "error": str(e),
            }
    
    async def astream_events(self, user_input: str):
        """Stream agent events for real-time UI updates"""
        few_shot_examples = generate_dynamic_few_shot_sync(
            user_input,
            method="tfidf",  # Use tfidf for sync compatibility
            allow_viz=self.allow_viz,
        )
        
        user_prompt = MAIN_LLM_USER_PROMPT.format(
            user_query=user_input,
            examples=few_shot_examples,
        )
        
        # Get chat history
        chat_history = self.memory.get_messages()
        
        # Build messages for LangGraph agent
        messages = []
        
        # Add system prompt
        messages.append(SystemMessage(content=self.system_prompt))
        
        # Add chat history (excluding system messages)
        for msg in chat_history:
            if not isinstance(msg, SystemMessage):
                messages.append(msg)
        
        # Add user prompt
        messages.append(HumanMessage(content=user_prompt))
        
        # Stream events from LangGraph agent
        async for event in self.agent.astream_events(
            {"messages": messages},
            version="v2",
        ):
            yield event

