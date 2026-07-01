"""
chunker.py

A small, reusable module for splitting page-level text (as produced by
pdf_loader.py) into smaller overlapping chunks using LangChain's
RecursiveCharacterTextSplitter, while preserving page number metadata.

Usage:
    from pdf_loader import load_pdf
    from chunker import chunk_pages

    pages = load_pdf("example.pdf")
    documents = chunk_pages(pages)

    for doc in documents:
        print(doc.metadata["page"], doc.page_content[:50])
"""

from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# Default chunking parameters, exposed as module-level constants so they
# can be tuned or imported elsewhere without touching function signatures.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def chunk_pages(
    pages: List[Dict[str, str]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split page-level text into smaller chunks, preserving page numbers.

    Args:
        pages: Output from pdf_loader.load_pdf(), i.e. a list of
            {"page": <int>, "text": <str>} dictionaries.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive
            chunks, used to preserve context across chunk boundaries.

    Returns:
        A list of LangChain Document objects, each with:
            - page_content: the chunk's text
            - metadata: {"page": <original page number>}
    """
    splitter = _build_splitter(chunk_size, chunk_overlap)

    all_documents = []
    for page in pages:
        page_documents = _split_single_page(page, splitter)
        all_documents.extend(page_documents)

    return all_documents


def _build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """
    Construct a RecursiveCharacterTextSplitter with the given parameters.

    Kept as its own function so the splitter's configuration (e.g. custom
    separators) can be adjusted in one place without touching call sites.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Default separator list works well for general text; LangChain
        # falls back progressively from paragraph -> sentence -> word -> char.
        length_function=len,
    )


def _split_single_page(
    page: Dict[str, str],
    splitter: RecursiveCharacterTextSplitter,
) -> List[Document]:
    """
    Split a single page's text into chunks and attach page metadata.

    Args:
        page: A single {"page": <int>, "text": <str>} dictionary.
        splitter: A configured RecursiveCharacterTextSplitter instance.

    Returns:
        List of Document objects for this page, with page number preserved
        in metadata.
    """
    page_number = page.get("page")
    text = page.get("text", "")

    # Skip empty pages entirely; nothing meaningful to chunk.
    if not text.strip():
        return []

    chunks = splitter.split_text(text)

    return [
        Document(
            page_content=chunk,
            metadata={"page": page_number}
        )
        for chunk in chunks
    ]


if __name__ == "__main__":
    # Simple CLI usage: python chunker.py <path_to_pdf>
    # Demonstrates chaining pdf_loader -> chunker.
    import sys
    import json

    if len(sys.argv) != 2:
        print("Usage: python chunker.py <path_to_pdf>")
        sys.exit(1)

    from pdf_loader import load_pdf

    pdf_path = sys.argv[1]
    loaded_pages = load_pdf(pdf_path)
    documents = chunk_pages(loaded_pages)

    preview = [
        {"page": doc.metadata["page"], "text": doc.page_content}
        for doc in documents
    ]
    print(json.dumps(preview, indent=2, ensure_ascii=False))