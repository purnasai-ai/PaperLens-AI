"""
embeddings.py

A small, reusable module for creating a HuggingFace embedding model
configured to work with LangChain Document objects (e.g. from chunker.py).

Usage:
    from chunker import chunk_pages
    from embeddings import get_embedding_model

    documents = chunk_pages(pages)
    embedding_model = get_embedding_model()

    # Use the embedding model directly, e.g. to embed document texts:
    texts = [doc.page_content for doc in documents]
    vectors = embedding_model.embed_documents(texts)
"""

from langchain_community.embeddings import HuggingFaceEmbeddings

# Default embedding model name, exposed as a module-level constant so it
# can be reused or overridden elsewhere without touching function signatures.
DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Create and return a HuggingFaceEmbeddings instance.

    Args:
        model_name: Name of the HuggingFace embedding model to load.
            Defaults to "BAAI/bge-small-en-v1.5", a small, fast,
            high-quality general-purpose embedding model.

    Returns:
        A configured HuggingFaceEmbeddings object, ready to be used for
        embedding LangChain Document objects (e.g. via embed_documents()
        or embed_query()).
    """
    return HuggingFaceEmbeddings(model_name=model_name)


if __name__ == "__main__":
    # Simple demonstration: chain pdf_loader -> chunker -> embeddings.
    import sys

    if len(sys.argv) != 2:
        print("Usage: python embeddings.py <path_to_pdf>")
        sys.exit(1)

    from pdf_loader import load_pdf
    from chunker import chunk_pages

    pdf_path = sys.argv[1]
    pages = load_pdf(pdf_path)
    documents = chunk_pages(pages)

    embedding_model = get_embedding_model()

    # Embed just the first document as a quick sanity check.
    if documents:
        sample_vector = embedding_model.embed_query(documents[0].page_content)
        print(f"Embedded {len(documents)} chunks.")
        print(f"Sample embedding length: {len(sample_vector)}")
    else:
        print("No documents to embed.")