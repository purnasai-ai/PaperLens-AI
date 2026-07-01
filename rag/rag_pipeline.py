"""
rag_pipeline.py

A small, reusable Retrieval-Augmented Generation (RAG) pipeline that ties
together the FAISS retriever (retriever.py) and Google's Gemini 2.5 Flash
model (via ChatGoogleGenerativeAI) to answer questions grounded strictly
in retrieved document context.

Usage:
    from rag_pipeline import answer_question

    result = answer_question("What is the refund policy?")
    print(result["answer"])
    print(result["source_pages"])

Environment:
    Requires a Google API key available as the GOOGLE_API_KEY environment
    variable (used implicitly by ChatGoogleGenerativeAI).
"""
import os 
from typing import List, Dict, Any

from langchain.schema import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from retrieval.embeddings import get_embedding_model
from retrieval.retriever import get_retriever, retrieve

# Default LLM configuration, exposed as module-level constants so they can
# be tuned or imported elsewhere without touching function signatures.
DEFAULT_MODEL_NAME = "gemini-2.5-flash"
DEFAULT_TEMPERATURE = 0.0


def answer_question(
    query: str,
    model_name: str = DEFAULT_MODEL_NAME,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Dict[str, Any]:
    """
    Answer a question using retrieval-augmented generation over the saved
    FAISS vector store.

    Args:
        query: The natural-language question to answer.
        model_name: Gemini model to use. Defaults to "gemini-2.5-flash".
        temperature: Sampling temperature for the LLM. Defaults to 0.0
            for deterministic, fact-grounded answers.

    Returns:
        A dictionary with:
            - "answer": the model's generated answer (str)
            - "source_pages": sorted list of unique page numbers cited (List[int])
            - "retrieved_chunks": the raw retrieved Document objects (List[Document])
    """
    # Step 1: Retrieve the top relevant chunks for the query.
    chunks = _retrieve_chunks(query)

    # Step 2: Combine the chunks into a single context string.
    context = _build_context(chunks)

    # Step 3: Build a grounded prompt instructing the model on how to answer.
    prompt = _build_prompt(query, context)

    # Step 4: Call Gemini to generate the answer.
    llm = _get_llm(model_name, temperature)
    answer_text = llm.invoke(prompt).content

    # Step 5: Collect the page numbers of the chunks actually used as context.
    source_pages = _extract_source_pages(chunks)

    return {
        "answer": answer_text,
        "source_pages": source_pages,
        "retrieved_chunks": chunks,
    }


def _retrieve_chunks(query: str) -> List[Document]:
    """
    Load the retriever and fetch the top relevant chunks for the query.

    Args:
        query: The natural-language search query.

    Returns:
        List of the top relevant Document objects (k=5, set in retriever.py).
    """
    embedding_model = get_embedding_model()
    retriever = get_retriever(embedding_model)
    return retrieve(query, retriever)


def _build_context(chunks: List[Document]) -> str:
    """
    Combine retrieved chunks into a single context string, labeling each
    chunk with its source page so the model can cite pages accurately.

    Args:
        chunks: List of retrieved Document objects.

    Returns:
        A formatted context string ready to insert into the LLM prompt.
    """
    formatted_chunks = []
    for doc in chunks:
        page = doc.metadata.get("page", "unknown")
        formatted_chunks.append(f"[Page {page}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted_chunks)


def _build_prompt(query: str, context: str) -> str:
    """
    Build the grounded prompt sent to Gemini, instructing it to:
        - Answer only using the provided context.
        - Explicitly say so if the answer isn't in the context.
        - Cite the page numbers used.

    Args:
        query: The user's question.
        context: The combined, page-labeled context string.

    Returns:
        The full prompt string.
    """
    return f"""You are a careful research assistant. Answer the question using ONLY the context below.

Rules:
- Use only information found in the context. Do not use outside knowledge.
- If the answer is not contained in the context, clearly say so instead of guessing.
- When you do answer, cite the page number(s) you used, in the form (Page X).

Context:
{context}

Question:
{query}

Answer:"""


def _get_llm(model_name: str, temperature: float = 0.1):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY not found in environment. "
            "Make sure it is set in your .env or shell."
        )

    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=api_key,  # this forces use of your key
    )


def _extract_source_pages(chunks: List[Document]) -> List[int]:
    """
    Extract a sorted list of unique page numbers from retrieved chunks.

    Args:
        chunks: List of retrieved Document objects.

    Returns:
        Sorted list of unique page numbers.
    """
    pages = {doc.metadata.get("page") for doc in chunks if doc.metadata.get("page") is not None}
    return sorted(pages)


if __name__ == "__main__":
    # Simple CLI usage: python rag_pipeline.py "<your question>"
    import sys

    if len(sys.argv) != 2:
        print('Usage: python rag_pipeline.py "<your question>"')
        sys.exit(1)

    user_query = sys.argv[1]
    result = answer_question(user_query)

    print("Answer:\n")
    print(result["answer"])
    print("\nSource pages:", result["source_pages"])
    print(f"\nRetrieved {len(result['retrieved_chunks'])} chunks.")