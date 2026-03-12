"""
Chunking module using Docling's HybridChunker.
Splits DoclingDocument into tokenization-aware chunks with metadata.
"""
import logging
from docling.chunking import HybridChunker
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

# nomic-embed-text-v2-moe max input is 512 tokens
MAX_TOKENS = 450
EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v2-moe"

_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

def chunk_document(doc_result: dict) -> list[dict]:
    """
    Chunk a processed document using Docling's HybridChunker.

    Args:
        doc_result: Dict from processor.process_pdf() containing 'document',
                    'filename', 'file_path', etc.

    Returns:
        List of chunk dicts with keys:
            - content: Chunk text
            - chunk_index: Order within the document
            - page_number: Source page (if available)
            - metadata: {filename, file_path, headings, captions}
    """
    document = doc_result["document"]
    filename = doc_result["filename"]
    file_path = doc_result["file_path"]

    chunker = HybridChunker(
        max_tokens=MAX_TOKENS,
        merge_peers=True,
        tokenizer=_tokenizer,
    )

    chunks = []
    for idx, chunk in enumerate(chunker.chunk(document)):
        # Extract page number from chunk provenance if available
        page_number = None
        if hasattr(chunk, "meta") and chunk.meta:
            prov = getattr(chunk.meta, "doc_items", None)
            if prov:
                for item in prov:
                    prov_list = getattr(item, "prov", None)
                    if prov_list:
                        for p in prov_list:
                            page_number = getattr(p, "page_no", None)
                            if page_number is not None:
                                break
                    if page_number is not None:
                        break

        # Get the contextualized text (includes headings/captions)
        contextualized_text = chunker.contextualize(chunk)

        # Extract headings from chunk metadata
        headings = []
        if hasattr(chunk, "meta") and chunk.meta:
            hdrs = getattr(chunk.meta, "headings", None)
            if hdrs:
                headings = list(hdrs)

        chunks.append({
            "content": contextualized_text,
            "chunk_index": idx,
            "page_number": page_number,
            "metadata": {
                "filename": filename,
                "file_path": file_path,
                "headings": headings,
            },
        })

    logger.info(
        f"Chunked {filename} into {len(chunks)} chunks "
        f"(max_tokens={MAX_TOKENS})"
    )
    return chunks
