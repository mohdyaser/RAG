"""
LangGraph agent state definition.
"""
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State that flows through the LangGraph agent."""
    # User's original query
    query: str
    # Conversation history from the session
    conversation_history: list[dict]
    # Retrieved chunks (Chunk model instances)
    retrieved_chunks: list
    # Re-ranked chunks
    reranked_chunks: list
    # Generated answer
    answer: str
    # Citations extracted from context
    citations: list[dict]
    # Router decision: "retrieve", "direct", or "clarify"
    route: str
    # Number of retrieval attempts (for retry logic)
    retrieval_attempts: int
    # Whether the answer passed relevance check
    is_relevant: bool
