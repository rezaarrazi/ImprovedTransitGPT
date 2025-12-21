"""GBFS Data Agent - Fetches GBFS data and saves to files"""
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain.agents import create_agent
from app.agents.state import AgentState
from app.tools.gbfs_tools import get_gbfs_tools
from app.utils.constants import DEFAULT_GBFS_URL, MAIN_LLM_TEMPERATURE
import re
import os
import tempfile


class GBFSDataAgent:
    """Agent responsible for fetching GBFS data from feeds and saving to files"""
    
    def __init__(
        self,
        model: str,
        gbfs_url: str = None,
    ):
        self.model = model
        self.gbfs_url = gbfs_url or DEFAULT_GBFS_URL
        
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
        """Get all available tools - only GBFS tools (no sandbox)"""
        return get_gbfs_tools(gbfs_url=self.gbfs_url)
    
    def _create_agent(self):
        """Create LangGraph ReAct agent"""
        return create_agent(self.llm, tools=self.tools)
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for GBFS data agent"""
        return """You are a GBFS data fetching agent. Your role is to:
1. Use GBFS tools to fetch data from GBFS feeds based on the user's query
2. Tools automatically save data to temporary JSON files in /tmp/gbfs_data/
3. Return information about which files were saved and their paths

Available GBFS tools:
- get_station_info: Fetch station information (saves to station_info_*.json)
- get_station_status: Fetch real-time station status (saves to station_status_*.json)
- get_vehicle_status: Fetch vehicle/bike status (saves to vehicle_status_*.json)
- get_system_info: Fetch system information (saves to system_info.json)
- find_stations_nearby: Find stations near a location (saves to nearby_stations_*.json)
- get_vehicle_types: Fetch vehicle type definitions
- get_system_hours: Fetch system hours (v2.3 only)
- get_system_calendar: Fetch system calendar (v2.3 only)
- get_system_regions: Fetch system regions
- get_system_pricing_plans: Fetch pricing plans
- get_system_alerts: Fetch system alerts
- get_gbfs_versions: Fetch GBFS version information

When you call a tool, it will save the data to a file and return the file path.
Your response should summarize which data files were fetched and saved."""
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Process user query and fetch GBFS data, saving to files.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with gbfs_data_result containing file paths
        """
        user_query = state.get("user_query", "")
        current_task = state.get("current_task", "")
        messages = state.get("messages", [])
        
        # Build user prompt
        user_prompt = f"Fetch GBFS data needed to answer: {user_query}"
        if current_task:
            user_prompt = f"{current_task}\n\n{user_prompt}"
        
        # Build messages for agent
        agent_messages = []
        
        # Add system prompt
        agent_messages.append(SystemMessage(content=self._get_system_prompt()))
        
        # Add chat history (excluding system messages)
        for msg in messages:
            if not isinstance(msg, SystemMessage):
                agent_messages.append(msg)
        
        # Add user prompt
        agent_messages.append(HumanMessage(content=user_prompt))
        
        try:
            # Run agent
            result = await self.agent.ainvoke({"messages": agent_messages})
            
            # Extract final message content
            response = ""
            if result.get("messages"):
                final_message = result["messages"][-1]
                if isinstance(final_message, AIMessage):
                    response = final_message.content
                else:
                    response = str(final_message.content) if hasattr(final_message, 'content') else str(final_message)
            
            # Extract file paths from response
            file_paths = []
            temp_dir = os.path.join(tempfile.gettempdir(), "gbfs_data")
            if os.path.exists(temp_dir):
                file_paths = [os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.endswith('.json')]
            
            # Create result structure
            structured_json = {
                "files": file_paths,
                "file_count": len(file_paths),
                "response": response,
                "temp_directory": temp_dir,
            }
            
            return {
                **state,
                "messages": messages + [
                    HumanMessage(content=user_query),
                    AIMessage(content=response),
                ],
                "gbfs_data_result": structured_json,
                "error": None,
            }
            
        except Exception as e:
            # Error occurred during agent processing
            error_msg = str(e)
            structured_json = {
                "files": [],
                "file_count": 0,
                "response": None,
                "error": error_msg,
            }
            
            return {
                **state,
                "gbfs_data_result": structured_json,
                "error": error_msg,
            }

