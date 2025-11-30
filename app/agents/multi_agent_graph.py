"""Multi-Agent Graph - Composes all agents into a single workflow"""
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from app.agents.state import AgentState
from app.agents.orchestrator_agent import make_supervisor_node, get_orchestrator_llm
from app.agents.gtfs_agent import GTFSAgent
from app.agents.summary_agent import SummaryAgent
from app.agents.moderation_agent import ModerationAgent


class MultiAgentGraph:
    """Multi-agent system for GTFS transit analysis"""
    
    def __init__(
        self,
        model: str,
        system_prompt: str,
        code_executor,
        allow_viz: bool = False,
        summary_model: str = None,
        max_retries: int = 3,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.code_executor = code_executor
        self.allow_viz = allow_viz
        self.summary_model = summary_model
        self.max_retries = max_retries
        
        # Initialize agents
        self.gtfs_agent = GTFSAgent(
            model=model,
            system_prompt=system_prompt,
            code_executor=code_executor,
            allow_viz=allow_viz,
            max_retries=max_retries,
        )
        
        self.summary_agent = SummaryAgent(model=summary_model)
        
        # Initialize moderation agent
        self.moderation_agent = ModerationAgent(model=model)
        
        # Create orchestrator LLM
        orchestrator_llm = get_orchestrator_llm(model)
        
        # Create supervisor node
        members = ["gtfs_agent", "summary_agent"]
        self.supervisor_node = make_supervisor_node(orchestrator_llm, members)
        
        # Build graph
        self.graph = self._build_graph()
        self.compiled_graph = self.graph.compile()
    
    def _build_graph(self) -> StateGraph:
        """Build the multi-agent graph"""
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("moderation_agent", self.moderation_node)
        graph.add_node("supervisor", self.supervisor_node)
        graph.add_node("gtfs_agent", self.gtfs_agent.process)
        graph.add_node("summary_agent", self.summary_agent.process)
        
        # Add edges
        graph.add_edge(START, "moderation_agent")
        
        # Moderation routes to supervisor (if passed) or summary_agent (if blocked)
        graph.add_conditional_edges(
            "moderation_agent",
            lambda state: "supervisor" if state.get("moderation_passed", True) else "summary_agent",
            {
                "supervisor": "supervisor",
                "summary_agent": "summary_agent",
            }
        )
        
        # Supervisor routes to agents only (summary_agent is the only path to END)
        graph.add_conditional_edges(
            "supervisor",
            lambda state: state.get("next_agent", "summary_agent"),
            {
                "gtfs_agent": "gtfs_agent",
                "summary_agent": "summary_agent",
            }
        )
        
        # Agents return to supervisor
        graph.add_edge("gtfs_agent", "supervisor")
        graph.add_edge("summary_agent", END)
        
        return graph
    
    async def moderation_node(self, state: AgentState) -> AgentState:
        """
        Moderation node that checks if user query should be allowed
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with moderation_passed flag
        """
        user_query = state.get("user_query", "")
        
        # If user_query is empty, try to extract from messages
        if not user_query or user_query.strip() == "":
            messages = state.get("messages", [])
            # Find the last human message
            for msg in reversed(messages):
                # Handle both message objects and dict-like messages
                content = None
                if hasattr(msg, "content"):
                    content = msg.content
                elif isinstance(msg, dict):
                    content = msg.get("content", "")
                    msg_type = msg.get("type", "")
                    # Only extract from human messages
                    if msg_type != "human":
                        continue
                
                if content and str(content).strip():
                    user_query = str(content).strip()
                    break
        
        # If still empty, default to allowing (to avoid blocking valid but empty states)
        if not user_query or user_query.strip() == "":
            return {
                **state,
                "moderation_passed": True,
            }
        
        # Check moderation
        is_allowed = await self.moderation_agent.check(user_query)
        
        # Update state
        return {
            **state,
            "moderation_passed": is_allowed,
        }
    
    async def run(self, user_input: str, messages: list = None) -> dict:
        """
        Run the multi-agent system with user input
        
        Args:
            user_input: User query
            messages: Optional conversation history
            
        Returns:
            Final state with results
        """
        # Initialize state (MessagesState is a TypedDict, so use dict syntax)
        initial_state: AgentState = {
            "messages": messages or [HumanMessage(content=user_input)],
            "user_query": user_input,
            "current_task": None,
            "gtfs_result": None,
            "summary_result": None,
            "next_agent": None,
            "error": None,
            "metadata": {},
            "retry_count": 0,
            "max_retries": self.max_retries,
            "last_error": None,
            "moderation_passed": None,  # Will be set by moderation_agent
        }
        
        # Run graph
        result = await self.compiled_graph.ainvoke(initial_state)
        return result
    
    async def astream_events(self, user_input: str, messages: list = None):
        """
        Stream events from the multi-agent system
        
        Args:
            user_input: User query
            messages: Optional conversation history
            
        Yields:
            Events from the graph execution
        """
        # Initialize state (MessagesState is a TypedDict, so use dict syntax)
        initial_state: AgentState = {
            "messages": messages or [HumanMessage(content=user_input)],
            "user_query": user_input,
            "current_task": None,
            "gtfs_result": None,
            "summary_result": None,
            "next_agent": None,
            "error": None,
            "metadata": {},
            "retry_count": 0,
            "max_retries": self.max_retries,
            "last_error": None,
            "moderation_passed": None,  # Will be set by moderation_agent
        }
        
        # Stream events
        async for event in self.compiled_graph.astream_events(
            initial_state,
            version="v2",
        ):
            yield event

