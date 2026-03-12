"""
LangGraph agent graph definition.
Defines the agentic RAG workflow as a state graph.

Flow:
    START → route_query → [retrieve → rerank → generate → evaluate] or [direct_answer] or [clarify] → END
                                            ↑_________retry if not relevant_________|
"""
import logging
from langgraph.graph import StateGraph, END
from .state import AgentState
from .nodes import (
    route_query,
    retrieve_node,
    rerank_node,
    generate_node,
    direct_answer_node,
    clarify_node,
    evaluate_node,
)

logger = logging.getLogger(__name__)


def _route_decision(state: dict) -> str:
    """Conditional edge after routing — decides which path to take."""
    route = state.get("route", "retrieve")
    if route == "direct":
        return "direct_answer"
    elif route == "clarify":
        return "clarify"
    return "retrieve"


def _evaluate_decision(state: dict) -> str:
    """Conditional edge after evaluation — retry or finish."""
    if state.get("is_relevant", True):
        return "end"
    # Retry: go back to retrieve with a different attempt
    if state.get("retrieval_attempts", 1) < 2:
        return "retry"
    return "end"


def build_graph() -> StateGraph:
    """Build and compile the LangGraph agentic RAG graph."""

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("route", route_query)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("generate", generate_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("clarify", clarify_node)

    # Set entry point
    graph.set_entry_point("route")

    # Router → conditional branching
    graph.add_conditional_edges(
        "route",
        _route_decision,
        {
            "retrieve": "retrieve",
            "direct_answer": "direct_answer",
            "clarify": "clarify",
        },
    )

    # RAG pipeline: retrieve → rerank → generate → evaluate
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", "evaluate")

    # Evaluate → conditional: end or retry
    graph.add_conditional_edges(
        "evaluate",
        _evaluate_decision,
        {
            "end": END,
            "retry": "retrieve",
        },
    )

    # Direct answer and clarify → end
    graph.add_edge("direct_answer", END)
    graph.add_edge("clarify", END)

    return graph.compile()


# Compile once at module level
_compiled_graph = None


def get_graph():
    """Get or create the compiled graph (singleton)."""
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Compiling LangGraph agent...")
        _compiled_graph = build_graph()
    return _compiled_graph


def run_agent(query: str, conversation_history: list[dict] | None = None) -> dict:
    """
    Run the agentic RAG pipeline.

    Args:
        query: User's question.
        conversation_history: Prior messages [{role, content}].

    Returns:
        dict with 'answer' and 'citations'.
    """
    graph = get_graph()

    initial_state = {
        "query": query,
        "conversation_history": conversation_history or [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "answer": "",
        "citations": [],
        "route": "",
        "retrieval_attempts": 0,
        "is_relevant": False,
    }

    result = graph.invoke(initial_state)

    return {
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
    }
