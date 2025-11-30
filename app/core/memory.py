"""Memory management using LangGraph checkpoints"""
from typing import Dict, Any, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver


class CheckpointMemory:
    """Memory system using LangGraph checkpoints"""
    
    def __init__(self):
        self.checkpointer = InMemorySaver()
        self.chat_history: List[BaseMessage] = []
    
    def save_checkpoint(self, checkpoint_id: str, messages: List[BaseMessage]):
        """Save checkpoint with messages"""
        # Store messages in chat history
        self.chat_history = messages
    
    def load_checkpoint(self, checkpoint_id: str) -> Optional[List[BaseMessage]]:
        """Load checkpoint messages"""
        return self.chat_history.copy() if self.chat_history else None
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a message to chat history"""
        if role == "user":
            message = HumanMessage(content=content)
        elif role == "assistant":
            message = AIMessage(content=content)
        else:
            return
        
        if metadata:
            message.additional_kwargs = metadata
        
        self.chat_history.append(message)
    
    def get_messages(self) -> List[BaseMessage]:
        """Get all messages as LangChain BaseMessage objects"""
        return self.chat_history.copy()
    
    def get_chat_history(self) -> List[Dict[str, Any]]:
        """Get chat history as dictionaries"""
        return [self._message_to_dict(msg) for msg in self.chat_history]
    
    def clear(self):
        """Clear all memory"""
        self.chat_history = []
    
    def _message_to_dict(self, message: BaseMessage) -> Dict[str, Any]:
        """Convert BaseMessage to dictionary"""
        return {
            "role": "user" if isinstance(message, HumanMessage) else "assistant",
            "content": message.content,
            "metadata": getattr(message, "metadata", {})
        }
    
    def _dict_to_message(self, msg_dict: Dict[str, Any]) -> BaseMessage:
        """Convert dictionary to BaseMessage"""
        if msg_dict["role"] == "user":
            return HumanMessage(content=msg_dict["content"])
        else:
            return AIMessage(content=msg_dict["content"])

