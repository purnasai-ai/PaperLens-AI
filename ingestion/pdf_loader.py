"""
pdf_loader.py

A small, reusable module for extracting text from PDF files page by page,
using PyMuPDF (fitz).

Usage:
    from pdf_loader import load_pdf

    pages = load_pdf("example.pdf")
    for page in pages:
        print(page["page"], page["text"][:50])
"""

from typing import List, Dict
import fitz  # PyMuPDF


def load_pdf(file_path: str) -> List[Dict[str, str]]:
    """
    Load a PDF file and extract its text content page by page.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        A list of dictionaries, one per page, each shaped like:
            {"page": <page_number_starting_at_1>, "text": "<extracted text>"}

    Raises:
        FileNotFoundError: If the file does not exist or cannot be opened.
        ValueError: If the file cannot be parsed as a PDF.
    """
    pages = []

    # Open the PDF document. fitz.open will raise an exception if the
    # file doesn't exist or isn't a valid PDF.
    try:
        document = fitz.open(file_path)
    except Exception as e:
        raise ValueError(f"Could not open PDF '{file_path}': {e}") from e

    try:
        pages = _extract_pages(document)
    finally:
        # Always close the document to free resources, even if extraction fails.
        document.close()

    return pages


def _extract_pages(document: "fitz.Document") -> List[Dict[str, str]]:
    """
    Iterate over all pages in an open PyMuPDF document and extract text.

    Args:
        document: An open fitz.Document instance.

    Returns:
        List of {"page": page_number, "text": page_text} dictionaries.
    """
    extracted = []

    for index, page in enumerate(document):
        # PyMuPDF uses 0-based indexing internally; expose 1-based page numbers
        # to match how humans typically refer to PDF pages.
        page_number = index + 1

        # "text" mode gives plain text in reading order; good general default.
        text = page.get_text("text")

        extracted.append({
            "page": page_number,
            "text": text.strip()
        })

    return extracted


if __name__ == "__main__":
    # Simple CLI usage: python pdf_loader.py <path_to_pdf>
    import sys
    import json

    if len(sys.argv) != 2:
        print("Usage: python pdf_loader.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    result = load_pdf(pdf_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))