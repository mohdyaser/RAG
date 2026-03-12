"""
LangGraph agent nodes — individual steps in the agentic RAG pipeline.
"""
import logging
import requests
from django.conf import settings
from rag.retriever import retrieve
from rag.reranker import rerank
from rag.generator import generate

logger = logging.getLogger(__name__)


def route_query(state: dict) -> dict:
    """
    Router node — decides whether to retrieve documents or give a direct answer.
    Uses the LLM to classify the query intent.
    """
    query = state["query"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a query router. Classify the user's query into one of these categories:\n"
                '- "retrieve": The query asks about information that could be found in documents (PDFs about business, reports, stories, etc.)\n'
                '- "direct": The query is a general greeting, small talk, or a question not related to documents\n'
                '- "clarify": The query is too vague or ambiguous to answer\n\n'
                'Respond with ONLY one word: retrieve, direct, or clarify.'
            ),
        },
        {"role": "user", "content": query},
    ]

    try:
        url = f"{settings.OLLAMA_HOST}/api/chat"
        response = requests.post(
            url,
            json={
                "model": settings.OLLAMA_LLM_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.5, "num_predict": 1024, "think": True},
            },
            timeout=120,
        )
        response.raise_for_status()
        decision = response.json().get("message", {}).get("content", "").strip().lower()

        # Parse — only accept valid routes
        if "retrieve" in decision:
            route = "retrieve"
        elif "clarify" in decision:
            route = "clarify"
        else:
            route = "direct"

    except Exception as e:
        logger.warning(f"Router failed, defaulting to retrieve: {e}")
        route = "retrieve"

    logger.info(f"[Router] Query routed to: {route}")
    return {**state, "route": route}


def retrieve_node(state: dict) -> dict:
    """Retriever node — performs vector search."""
    query = state["query"]
    attempts = state.get("retrieval_attempts", 0) + 1

    chunks = retrieve(query)
    logger.info(f"[Retrieve] Got {len(chunks)} chunks (attempt {attempts})")

    return {**state, "retrieved_chunks": chunks, "retrieval_attempts": attempts}


def rerank_node(state: dict) -> dict:
    """Re-ranker node — re-scores and filters chunks."""
    query = state["query"]
    chunks = state.get("retrieved_chunks", [])

    if not chunks:
        return {**state, "reranked_chunks": []}

    top_chunks = rerank(query, chunks)
    logger.info(f"[Rerank] Selected {len(top_chunks)} top chunks")

    return {**state, "reranked_chunks": top_chunks}


def generate_node(state: dict) -> dict:
    """Generator node — produces the final answer with citations."""
    query = state["query"]
    chunks = state.get("reranked_chunks", [])
    history = state.get("conversation_history", [])

    if not chunks:
        return {
            **state,
            "answer": "I don't have any relevant documents to answer this question. "
                      "Please make sure documents have been indexed.",
            "citations": [],
            "is_relevant": True,
        }

    result = generate(query, chunks, history)

    return {
        **state,
        "answer": result["answer"],
        "citations": result["citations"],
        "is_relevant": True,  # Will be checked by evaluator if enabled
    }


def direct_answer_node(state: dict) -> dict:
    """Direct answer node — handles greetings and non-document queries."""
    query = state["query"]
    history = state.get("conversation_history", [])

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant for a document Q&A system. "
                "The user's query doesn't require document retrieval. "
                "Respond naturally and let them know they can ask questions "
                "about the indexed documents."
            ),
        },
    ]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": query})

    try:
        url = f"{settings.OLLAMA_HOST}/api/chat"
        response = requests.post(
            url,
            json={
                "model": settings.OLLAMA_LLM_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 1024, "think": True},
            },
            timeout=180,
        )
        response.raise_for_status()
        answer = response.json().get("message", {}).get("content", "")
    except Exception as e:
        logger.error(f"Direct answer failed: {e}")
        answer = "Hello! I'm a document Q&A assistant. Ask me anything about the indexed documents."

    return {**state, "answer": answer, "citations": [], "is_relevant": True}


def clarify_node(state: dict) -> dict:
    """Clarification node — asks the user to clarify their query."""
    return {
        **state,
        "answer": "Could you please clarify your question? "
                  "I can help you find information from the indexed documents. "
                  "Try asking a more specific question.",
        "citations": [],
        "is_relevant": True,
    }


def evaluate_node(state: dict) -> dict:
    """
    Evaluator node — checks if the generated answer is relevant.
    If not relevant and we haven't retried too many times, routes back to retrieval.
    """
    answer = state.get("answer", "")
    query = state["query"]
    attempts = state.get("retrieval_attempts", 1)

    # Skip evaluation if max retries reached
    if attempts >= 2:
        return {**state, "is_relevant": True}

    # Quick relevance check via LLM
    messages = [
        {
            "role": "system",
            "content": (
                "You are an answer evaluator. Given a question and an answer, "
                "determine if the answer is relevant and adequately addresses the question.\n"
                'Respond with ONLY "yes" or "no".'
            ),
        },
        {
            "role": "user",
            "content": f"Question: {query}\n\nAnswer: {answer}\n\nIs this answer relevant?",
        },
    ]

    try:
        url = f"{settings.OLLAMA_HOST}/api/chat"
        response = requests.post(
            url,
            json={
                "model": settings.OLLAMA_LLM_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.5, "num_predict": 1024, "think": True},
            },
            timeout=120,
        )
        response.raise_for_status()
        verdict = response.json().get("message", {}).get("content", "").strip().lower()
        is_relevant = "yes" in verdict
    except Exception:
        is_relevant = True  # Default to accepting on error

    logger.info(f"[Evaluate] Answer relevant: {is_relevant}")
    return {**state, "is_relevant": is_relevant}
