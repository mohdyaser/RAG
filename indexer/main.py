"""
Document Indexer — CLI entry point.
Processes PDF files, chunks them, generates embeddings, and stores in PGVector.

Usage:
    python main.py /path/to/pdf_or_directory
"""
import sys
import os
import logging
import argparse

from processor import process_pdf, process_directory
from chunker import chunk_document
from embedder import embed_texts
from store import store_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("indexer")

# Batch size for embedding calls
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))


def index_document(doc_result: dict) -> str:
    """
    Full indexing pipeline for a single document:
    1. Chunk with Docling HybridChunker
    2. Generate embeddings via Ollama
    3. Store in PGVector

    Returns the document UUID.
    """
    filename = doc_result["filename"]

    # Step 1: Chunk
    logger.info(f"[1/3] Chunking {filename}...")
    chunks = chunk_document(doc_result)
    if not chunks:
        logger.warning(f"No chunks produced for {filename}, skipping.")
        return None

    # Step 2: Embed (in batches)
    logger.info(f"[2/3] Embedding {len(chunks)} chunks from {filename}...")
    all_embeddings = []
    texts = [c["content"] for c in chunks]
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        batch_embeddings = embed_texts(batch)
        all_embeddings.extend(batch_embeddings)

    # Attach embeddings to chunks
    for chunk, embedding in zip(chunks, all_embeddings):
        chunk["embedding"] = embedding

    # Step 3: Store
    logger.info(f"[3/3] Storing {len(chunks)} chunks from {filename}...")
    doc_id = store_document(doc_result, chunks)

    logger.info(f"Indexed {filename} — {len(chunks)} chunks, doc_id={doc_id}")
    return doc_id
 

def main():
    parser = argparse.ArgumentParser(
        description="Index PDF documents into PGVector for RAG.",
    )
    parser.add_argument(
        "path",
        help="Path to a PDF file or a directory containing PDF files.",
    )
    args = parser.parse_args()

    path = args.path
    if os.path.isfile(path) and path.lower().endswith(".pdf"):
        doc_results = [process_pdf(path)]
    elif os.path.isdir(path):
        doc_results = process_directory(path)
    else:
        logger.error(f"Invalid path: {path}. Provide a PDF file or directory.")
        sys.exit(1)

    if not doc_results:
        logger.error("No documents to process.")
        sys.exit(1)

    logger.info(f"Processing {len(doc_results)} document(s)...")

    indexed = 0
    for doc_result in doc_results:
        try:
            doc_id = index_document(doc_result)
            if doc_id:
                indexed += 1
        except Exception as e:
            logger.error(f"Failed to index {doc_result['filename']}: {e}")

    logger.info(f"Done! Indexed {indexed}/{len(doc_results)} document(s).")


if __name__ == "__main__":
    main()
