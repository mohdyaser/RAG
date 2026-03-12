"""
Re-ranking module using a cross-encoder model.
Takes Chunk model instances and re-scores them for relevance.
"""
import logging
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_reranker = None
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
TOP_K_RERANK = 5


def _get_reranker() -> CrossEncoder:
    """Lazy-load the cross-encoder model."""
    global _reranker
    if _reranker is None:
        logger.info(f"Loading re-ranker model: {RERANKER_MODEL}")
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank(query: str, chunks: list, top_k: int = TOP_K_RERANK) -> list:
    """
    Re-rank Chunk model instances using a cross-encoder.

    Args:
        query: The user's query.
        chunks: List of Chunk model instances from retriever.
        top_k: Number of top results to return.

    Returns:
        Top-k Chunk instances sorted by re-ranker score,
        with 'rerank_score' attached as an attribute.
    """
    if not chunks:
        return []

    reranker = _get_reranker()

    pairs = [(query, chunk.content) for chunk in chunks]
    scores = reranker.predict(pairs)

    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)

    ranked = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)

    logger.info(
        f"Re-ranked {len(chunks)} chunks -> top {top_k} "
        f"(best={ranked[0].rerank_score:.3f})"
    )
    return ranked[:top_k]
