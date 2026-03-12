"""
Storage module — inserts documents and chunks into PostgreSQL + PGVector.
"""
import os
import sys
import uuid
import logging

# Set up Django environment before importing models
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if backend_dir not in sys.path:
    sys.path.append(backend_dir)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django
django.setup()

from api.models import Document, Chunk

logger = logging.getLogger(__name__)


def store_document(doc_result: dict, chunks_with_embeddings: list[dict]) -> str:
    """
    Store a document and its chunks+embeddings into PGVector using Django ORM.

    Args:
        doc_result: Dict from processor.process_pdf()
        chunks_with_embeddings: List of dicts with 'content', 'chunk_index',
                                'page_number', 'metadata', 'embedding'.

    Returns:
        The document UUID as a string.
    """
    try:
        # Create the Document record
        doc = Document.objects.create(
            filename=doc_result["filename"],
            file_path=doc_result["file_path"],
            total_pages=doc_result.get("num_pages"),
            file_size_bytes=doc_result.get("file_size_bytes"),
        )

        # Batch insert chunks with embeddings
        chunk_instances = []
        for chunk in chunks_with_embeddings:
            chunk_instances.append(Chunk(
                document=doc,
                content=chunk["content"],
                chunk_index=chunk["chunk_index"],
                page_number=chunk.get("page_number"),
                metadata=chunk.get("metadata", {}),
                embedding=chunk["embedding"],
            ))

        Chunk.objects.bulk_create(chunk_instances)

        logger.info(
            f"Stored document {doc_result['filename']} "
            f"({len(chunk_instances)} chunks) with id={doc.id}"
        )
        return str(doc.id)
    except Exception as e:
        logger.error(f"Error storing document {doc_result['filename']}: {e}")
        raise
