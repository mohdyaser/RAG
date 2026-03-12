"""
RAG retrieval module.
Embeds the user query, performs PGVector similarity search,
and returns the top matching Chunk model instances.
"""
import logging
import requests
from django.conf import settings
from pgvector.django import CosineDistance
from api.models import Chunk

logger = logging.getLogger(__name__)

TOP_K_RETRIEVAL = 20


def embed_query(query: str) -> list[float]:
    """Embed a query string using Ollama."""
    url = f"{settings.OLLAMA_HOST}/api/embed"
    response = requests.post(
        url,
        json={"model": settings.OLLAMA_EMBED_MODEL, "input": [query]},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    return data["embeddings"][0]


def retrieve(query: str, top_k: int = TOP_K_RETRIEVAL):
    """
    Embed the query and perform cosine similarity search in PGVector.

    Returns a list of Chunk model instances annotated with 'score'.
    """
    query_embedding = embed_query(query)

    chunks = list(
        Chunk.objects
        .filter(embedding__isnull=False)
        .annotate(score=1 - CosineDistance("embedding", query_embedding))
        .order_by(CosineDistance("embedding", query_embedding))
        [:top_k]
    )

    logger.info(f"Retrieved {len(chunks)} chunks for query (top_k={top_k})")
    return chunks
