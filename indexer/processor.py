"""
Document processor using Docling.
Converts PDF files into structured DoclingDocument objects.
"""
import os
import logging
from pathlib import Path
from docling.document_converter import DocumentConverter

logger = logging.getLogger(__name__)


def process_pdf(pdf_path: str) -> dict:
    """
    Process a single PDF file using Docling.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        dict with keys:
            - document: The DoclingDocument object
            - filename: Original filename
            - file_path: Absolute path
            - file_size_bytes: File size in bytes
    """
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info(f"Processing PDF: {pdf_path.name}")

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    doc = result.document

    num_pages = len(doc.pages) if hasattr(doc, "pages") and doc.pages else None
    logger.info(
        f"Successfully processed {pdf_path.name} — "
        f"{num_pages or '?'} pages extracted"
    )

    return {
        "document": doc,
        "filename": pdf_path.name,
        "file_path": str(pdf_path),
        "file_size_bytes": pdf_path.stat().st_size,
        "num_pages": num_pages,
    }


def process_directory(dir_path: str) -> list[dict]:
    """
    Process all PDF files in a directory.

    Args:
        dir_path: Path to directory containing PDFs.

    Returns:
        List of processed document dicts.
    """
    dir_path = Path(dir_path).resolve()
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    pdf_files = sorted(dir_path.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in {dir_path}")
        return []

    logger.info(f"Found {len(pdf_files)} PDF file(s) in {dir_path}")

    results = []
    for pdf_file in pdf_files:
        try:
            result = process_pdf(str(pdf_file))
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to process {pdf_file.name}: {e}")

    return results
