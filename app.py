"""
app.py

Streamlit front-end for the PDF RAG pipeline built across:
    ingestion/pdf_loader.py -> ingestion/chunker.py
    -> retrieval/embeddings.py -> retrieval/vector_store.py
    -> retrieval/retriever.py -> rag/rag_pipeline.py

Run with:
    streamlit run app.py
"""

import os
import tempfile

from dotenv import load_dotenv
load_dotenv()

import streamlit as st

# Imports adjusted to your package layout
from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_pages
from retrieval.embeddings import get_embedding_model
from retrieval.vector_store import build_vector_store
from retrieval.retriever import get_retriever, retrieve
from rag.rag_pipeline import (
    _build_context,
    _build_prompt,
    _get_llm,
    _extract_source_pages,
)

# --------------------------------------------------------------------------
# Preset prompts for the four quick-action buttons.
# --------------------------------------------------------------------------
PRESET_QUERIES = {
    "Summarize Paper": "Provide a clear, concise summary of this paper.",
    "Extract Contributions": "What are the key contributions of this paper?",
    "Explain Methodology": "Explain the methodology used in this paper in detail.",
    "Limitations & Future Work": (
        "What are the limitations of this work, and what future work is suggested?"
    ),
}


def main() -> None:
    """Entry point for the Streamlit app."""
    _configure_page()
    _init_session_state()

    st.title("📄 PaperLens AI – Research Paper Assistant")
    st.caption("Upload a PDF, then ask questions or use a quick-action button.")

    _render_upload_section()

    if st.session_state.retriever is not None:
        _render_question_section()
        _render_preset_buttons()
        _render_result_section()
    else:
        st.info("Upload a PDF above to get started.")


# --------------------------------------------------------------------------
# Setup helpers
# --------------------------------------------------------------------------


def _configure_page() -> None:
    """Set Streamlit page-level configuration."""
    st.set_page_config(
        page_title="PaperLens AI – RAG Paper Assistant",
        page_icon="📄",
        layout="centered",
    )


def _init_session_state() -> None:
    """Initialize session state keys used across reruns."""
    defaults = {
        "retriever": None,
        "file_name": None,
        "answer": None,
        "source_pages": None,
        "retrieved_chunks": None,
        "last_query": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# --------------------------------------------------------------------------
# Upload + vector store construction
# --------------------------------------------------------------------------


def _render_upload_section() -> None:
    """Render the PDF upload widget and build the vector store on upload."""
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is None:
        return

    # Avoid rebuilding the vector store on every rerun for the same file.
    if (
        st.session_state.file_name == uploaded_file.name
        and st.session_state.retriever is not None
    ):
        st.success(f"Using already-processed file: **{uploaded_file.name}**")
        return

    with st.spinner(
        "Processing PDF: extracting text, chunking, embedding, indexing..."
    ):
        retriever = _build_pipeline_from_upload(uploaded_file)

    st.session_state.retriever = retriever
    st.session_state.file_name = uploaded_file.name
    # Clear any previous results from a different file.
    st.session_state.answer = None
    st.session_state.source_pages = None
    st.session_state.retrieved_chunks = None

    st.success(f"Processed and indexed: **{uploaded_file.name}**")


def _build_pipeline_from_upload(uploaded_file) -> "VectorStoreRetriever":  # noqa: F821
    """
    Run the full ingestion pipeline on an uploaded file: save to a temp
    path, load, chunk, embed, and build the vector store + retriever.

    Args:
        uploaded_file: The Streamlit UploadedFile object.

    Returns:
        A configured retriever ready for querying.
    """
    # Streamlit gives us an in-memory file; pdf_loader needs a path on disk.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    try:
        pages = load_pdf(tmp_path)
        documents = chunk_pages(pages)
        embedding_model = get_embedding_model()
        build_vector_store(documents, embedding_model)
        retriever = get_retriever(embedding_model)
    finally:
        # Clean up the temp file regardless of success/failure.
        os.remove(tmp_path)

    return retriever


# --------------------------------------------------------------------------
# Question input + preset buttons
# --------------------------------------------------------------------------


def _render_question_section() -> None:
    """Render the free-form question input box."""
    st.subheader("Ask a question")

    query = st.text_input("Your question about the paper:", key="query_input")
    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked and query.strip():
        _run_query(query.strip())


def _render_preset_buttons() -> None:
    """Render the four quick-action buttons in a single row."""
    st.subheader("Quick actions")

    cols = st.columns(4)
    labels = list(PRESET_QUERIES.keys())

    for col, label in zip(cols, labels):
        with col:
            if st.button(label):
                _run_query(PRESET_QUERIES[label])


def _run_query(query: str) -> None:
    with st.spinner("Retrieving context and generating answer..."):
        chunks = retrieve(query, st.session_state.retriever)

        # DEBUG: inspect retrieved chunks in terminal
        for i, doc in enumerate(chunks):
            print(f"Chunk {i+1}")
            print(doc.metadata)
            print(doc.page_content[:300])
            print("-" * 50)

        context = _build_context(chunks)
        prompt = _build_prompt(query, context)
        llm = _get_llm(model_name="gemini-2.5-flash", temperature=0.2)
        answer_text = getattr(llm.invoke(prompt), "content", "No answer returned.")
        print(f"raw answer: repr{answer_text}")       
        source_pages = _extract_source_pages(chunks)

    st.session_state.answer = answer_text
    st.session_state.source_pages = source_pages
    st.session_state.retrieved_chunks = chunks
    st.session_state.last_query = query


# --------------------------------------------------------------------------
# Result rendering
# --------------------------------------------------------------------------


def _render_result_section() -> None:
    """Render the answer, source pages, and retrieved chunks (if any)."""
    if st.session_state.answer is None:
        return

    st.divider()
    st.subheader("Answer")
    st.caption(f"Question: {st.session_state.last_query}")
    st.write(st.session_state.answer)

    st.subheader("Source pages")
    if st.session_state.source_pages:
        page_labels = ", ".join(str(p) for p in st.session_state.source_pages)
        st.write(f"📌 Pages: {page_labels}")
    else:
        st.write("No source pages found.")

    with st.expander("View retrieved chunks"):
        for doc in st.session_state.retrieved_chunks:
            page = doc.metadata.get("page", "unknown")
            st.markdown(f"**Page {page}**")
            st.write(doc.page_content)
            st.markdown("---")


if __name__ == "__main__":
    main()