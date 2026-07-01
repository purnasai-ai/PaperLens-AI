"""
retriever.py

A small, reusable module for loading a saved FAISS vector store and
retrieving the most relevant LangChain Document objects for a given query.

Usage:
    from embeddings import get_embedding_model
    from retriever import get_retriever, retrieve

    embedding_model = get_embedding_model()
    retriever = get_retriever(embedding_model)

    results = retrieve("What is the refund policy?", retriever)
    for doc in results:
        print(doc.metadata["page"], doc.page_content[:50])
"""

from typing import List

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain_core.vectorstores import VectorStoreRetriever

from retrieval.vector_store import load_vector_store, DEFAULT_INDEX_PATH

# Default retrieval parameters, exposed as module-level constants so they
# can be tuned or imported elsewhere without touching function signatures.
DEFAULT_SEARCH_TYPE = "similarity"
DEFAULT_SEARCH_KWARGS = {"k": 5}


def get_retriever(
    embedding_model: HuggingFaceEmbeddings,
    index_path: str = DEFAULT_INDEX_PATH,
    search_type: str = DEFAULT_SEARCH_TYPE,
    search_kwargs: dict = None,
) -> VectorStoreRetriever:
    """
    Load the saved FAISS vector store and wrap it as a retriever.

    Args:
        embedding_model: The same (or compatible) embedding model used to
            build the index originally (e.g. from embeddings.get_embedding_model()).
        index_path: Folder path where the FAISS index was saved.
            Defaults to "vector_store".
        search_type: The retrieval strategy to use. Defaults to "similarity".
        search_kwargs: Extra keyword arguments for the search strategy.
            Defaults to {"k": 5}, returning the top 5 matches.

    Returns:
        A configured LangChain VectorStoreRetriever instance.
    """
    # Avoid using a mutable default argument directly; fall back here instead.
    if search_kwargs is None:
        search_kwargs = DEFAULT_SEARCH_KWARGS

    vector_db = load_vector_store(embedding_model, index_path)

    return vector_db.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )


def retrieve(query: str, retriever: VectorStoreRetriever) -> List[Document]:
    """
    Retrieve the top relevant Documents for a given query.

    Args:
        query: The natural-language search query.
        retriever: A configured retriever (e.g. from get_retriever()).

    Returns:
        A list of the most relevant LangChain Document objects, ordered
        by relevance.
    """
    return retriever.invoke(query)


if __name__ == "__main__":
    # Simple demonstration: load an existing vector store and run a query.
    import sys

    if len(sys.argv) != 2:
        print('Usage: python retriever.py "<your query>"')
        sys.exit(1)

    from embeddings import get_embedding_model

    user_query = sys.argv[1]

    embedding_model = get_embedding_model()
    retriever = get_retriever(embedding_model)

    results = retrieve(user_query, retriever)

    print(f"Top {len(results)} results for query: '{user_query}'\n")
    for i, doc in enumerate(results, start=1):
        page = doc.metadata.get("page")
        preview = doc.page_content[:200].replace("\n", " ")
        print(f"{i}. [Page {page}] {preview}...")