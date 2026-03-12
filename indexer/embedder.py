"""
Embedding module — generates embeddings via Ollama's nomic-embed-text-v2-moe.
"""
import os
import logging
import requests

logger = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text-v2-moe")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts using Ollama.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors (each a list of floats).
    """
    url = f"{OLLAMA_HOST}/api/embed"
    payload = {
        "model": EMBED_MODEL,
        "input": texts,
    }

    logger.info(f"Generating embeddings for {len(texts)} texts via {EMBED_MODEL}")

    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()

    embeddings = data.get("embeddings", [])
    if len(embeddings) != len(texts):
        raise ValueError(
            f"Expected {len(texts)} embeddings, got {len(embeddings)}"
        )

    logger.info(
        f"Generated {len(embeddings)} embeddings "
        f"(dim={len(embeddings[0]) if embeddings else '?'})"
    )
    return embeddings
