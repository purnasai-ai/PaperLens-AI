"""
vector_store.py

A small, reusable module for building, saving, and loading a FAISS vector
store from LangChain Document objects, using an embedding model produced
by embeddings.py.

Usage:
    from chunker import chunk_pages
    from embeddings import get_embedding_model
    from vector_store import build_vector_store, load_vector_store

    documents = chunk_pages(pages)
    embedding_model = get_embedding_model()

    # Build and persist a new index.
    db = build_vector_store(documents, embedding_model)

    # Later, reload the saved index for querying.
    db = load_vector_store(embedding_model)
    results = db.similarity_search("some query")
"""

import os
from typing import List

from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

# Default folder where the FAISS index is persisted on disk.
DEFAULT_INDEX_PATH = "vector_store"


def build_vector_store(
    documents: List[Document],
    embedding_model: HuggingFaceEmbeddings,
    save_path: str = DEFAULT_INDEX_PATH,
) -> FAISS:
    """
    Build a FAISS vector store from Document objects and persist it locally.

    Args:
        documents: List of LangChain Document objects to index (e.g. from
            chunker.chunk_pages()).
        embedding_model: A configured embedding model (e.g. from
            embeddings.get_embedding_model()).
        save_path: Folder path where the FAISS index will be saved.
            Defaults to "vector_store".

    Returns:
        The in-memory FAISS vector store instance (already saved to disk
        as a side effect).
    """
    # Build the FAISS index directly from documents + embedding model.
    vector_db = FAISS.from_documents(documents, embedding_model)

    # Persist the index to disk so it can be reloaded later without
    # re-embedding all documents.
    _save_vector_store(vector_db, save_path)

    return vector_db


def load_vector_store(
    embedding_model: HuggingFaceEmbeddings,
    load_path: str = DEFAULT_INDEX_PATH,
) -> FAISS:
    """
    Load a previously saved FAISS vector store from disk.

    Args:
        embedding_model: The same (or compatible) embedding model used to
            build the index originally. Required so FAISS can embed future
            queries with a matching vector space.
        load_path: Folder path where the FAISS index was saved.
            Defaults to "vector_store".

    Returns:
        The loaded FAISS vector store instance.

    Raises:
        FileNotFoundError: If no index exists at the given path.
    """
    if not os.path.isdir(load_path):
        raise FileNotFoundError(
            f"No vector store found at '{load_path}'. "
            "Build one first with build_vector_store()."
        )

    # allow_dangerous_deserialization is required by recent LangChain
    # versions because loading a FAISS index involves unpickling. This is
    # safe here since we only load indexes we created ourselves.
    return FAISS.load_local(
        load_path,
        embedding_model,
        allow_dangerous_deserialization=True,
    )


def _save_vector_store(vector_db: FAISS, save_path: str) -> None:
    """
    Save a FAISS vector store to disk, creating the folder if needed.

    Args:
        vector_db: The FAISS vector store instance to persist.
        save_path: Folder path to save the index into.
    """
    os.makedirs(save_path, exist_ok=True)
    vector_db.save_local(save_path)


if __name__ == "__main__":
    # Simple demonstration: chain pdf_loader -> chunker -> embeddings -> vector_store.
    import sys

    if len(sys.argv) != 2:
        print("Usage: python vector_store.py <path_to_pdf>")
        sys.exit(1)

    from pdf_loader import load_pdf
    from chunker import chunk_pages
    from embeddings import get_embedding_model

    pdf_path = sys.argv[1]
    pages = load_pdf(pdf_path)
    documents = chunk_pages(pages)
    embedding_model = get_embedding_model()

    db = build_vector_store(documents, embedding_model)
    print(f"Built and saved vector store with {len(documents)} chunks "
          f"to '{DEFAULT_INDEX_PATH}'.")

    # Reload to confirm round-trip works.
    reloaded_db = load_vector_store(embedding_model)
    print("Successfully reloaded vector store from disk.")