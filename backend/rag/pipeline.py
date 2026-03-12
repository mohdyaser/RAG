"""
RAG pipeline orchestrator.
Combines retrieval, re-ranking, and generation into a single pipeline call.
"""
import logging
from .retriever import retrieve
from .reranker import rerank
from .generator import generate

logger = logging.getLogger(__name__)


def run_rag_pipeline(
    query: str,
    conversation_history: list[dict] | None = None,
) -> dict:
    """
    Execute the full RAG pipeline:
    1. Retrieve top-20 chunks via vector similarity
    2. Re-rank to top-5 with cross-encoder
    3. Generate answer with LLM + citations

    Args:
        query: User's question.
        conversation_history: Optional prior messages [{role, content}].

    Returns:
        dict with 'answer' and 'citations'.
    """
    # Step 1: Retrieve
    logger.info(f"[RAG] Step 1: Retrieving chunks for: {query[:80]}...")
    chunks = retrieve(query)

    if not chunks:
        logger.warning("[RAG] No chunks retrieved — no documents indexed?")
        return {
            "answer": "I don't have any indexed documents to search. "
                      "Please index some PDF documents first.",
            "citations": [],
        }

    # Step 2: Re-rank
    logger.info(f"[RAG] Step 2: Re-ranking {len(chunks)} chunks...")
    top_chunks = rerank(query, chunks)

    # Step 3: Generate
    logger.info(f"[RAG] Step 3: Generating answer from {len(top_chunks)} chunks...")
    result = generate(query, top_chunks, conversation_history)

    logger.info("[RAG] Pipeline complete.")
    return result
