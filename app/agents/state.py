"""State schema for multi-agent system"""
from typing import List, Optional, Dict, Any, Literal
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """State schema for multi-agent orchestration"""
    # Original user query
    user_query: str
    
    # Task instruction from orchestrator
    current_task: Optional[str] = None
    
    # GTFS agent result (structured JSON)
    gtfs_result: Optional[Dict[str, Any]] = None
    
    # GBFS sub-agent results
    gbfs_data_result: Optional[Dict[str, Any]] = None  # Files saved, paths, etc.
    gbfs_analyze_result: Optional[Dict[str, Any]] = None  # Analysis results
    
    # GBFS agent result (structured JSON) - final combined result
    gbfs_result: Optional[Dict[str, Any]] = None
    
    # Summary agent result
    summary_result: Optional[str] = None
    
    # Next agent to route to
    next_agent: Optional[Literal["gtfs_agent", "gbfs_supervisor", "gbfs_data_agent", "gbfs_analyze_agent", "summary_agent", "FINISH"]] = None
    
    # Error information
    error: Optional[str] = None
    
    # Metadata (execution info, etc.)
    metadata: Dict[str, Any] = {}
    
    # Retry tracking
    retry_count: int = 0
    max_retries: int = 3
    last_error: Optional[str] = None
    
    # Moderation result
    moderation_passed: bool = True

