"""
LLM generation module.
Constructs the prompt with context and generates an answer via Ollama.
"""
import logging
import requests
from django.conf import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.
You MUST base your answers on the provided context chunks. If the context does not contain enough information to answer the question, say so clearly .

For each piece of information you use, cite the source using [Source: filename, Page: N] format.

Guidelines:
- Be accurate and concise.
- Always cite your sources.
- If the context is in Arabic, respond in Arabic. If in English, respond in English.
- If the question cannot be answered from the context, say: "I don't have enough information in the indexed documents to answer this question."
"""


def build_context(chunks: list) -> str:
    """Format Chunk model instances into a context string for the LLM."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        filename = chunk.document.filename
        page = chunk.page_number or "?"
        context_parts.append(
            f"[Chunk {i}] Source: {filename}, Page: {page}\n{chunk.content}"
        )
    return "\n\n---\n\n".join(context_parts)


def extract_citations(chunks: list) -> list[dict]:
    """Extract citation metadata from top Chunk instances."""
    citations = []
    seen = set()
    for chunk in chunks:
        filename = chunk.document.filename
        page = chunk.page_number
        key = (filename, page)
        if key not in seen:
            seen.add(key)
            citations.append({
                "source": filename,
                "page": page,
                "chunk_text": chunk.content[:200] + "...",
            })
    return citations


def generate(
    query: str,
    chunks: list,
    conversation_history: list[dict] | None = None,
) -> dict:
    """
    Generate an answer using Ollama LLM with retrieved context.

    Args:
        query: The user's question.
        chunks: Re-ranked Chunk model instances.
        conversation_history: Optional prior messages [{role, content}].

    Returns:
        dict with 'answer' and 'citations'.
    """
    context = build_context(chunks)
    citations = extract_citations(chunks)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if conversation_history:
        messages.extend(conversation_history)

    user_prompt = f"""Context from indexed documents:

{context}

---

Question: {query}

Please answer the question based on the context above. Cite your sources."""

    messages.append({"role": "user", "content": user_prompt})

    url = f"{settings.OLLAMA_HOST}/api/chat"
    payload = {
        "model": settings.OLLAMA_LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "num_predict": 4096,
            "think": True,
        },
    }

    logger.info(f"Generating answer with {settings.OLLAMA_LLM_MODEL}...")
    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()
    data = response.json()

    answer = data.get("message", {}).get("content", "")
    logger.info(f"Generated answer ({len(answer)} chars)")

    return {
        "answer": answer,
        "citations": citations,
    }
