# test_vector_store.py

from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_pages
from retrieval.embeddings import get_embedding_model
from retrieval.vector_store import build_vector_store, load_vector_store


def main():
    # 1. Choose your test PDF
    pdf_path = "data/Rat sql .pdf"  # keep exactly your filename

    # 2. Load pages
    print(f"Loading PDF from: {pdf_path}")
    pages = load_pdf(pdf_path)
    print(f"Total pages loaded: {len(pages)}")
    print()

    # 3. Chunk pages
    chunk_size = 800
    chunk_overlap = 150
    print(f"Chunking pages with chunk_size={chunk_size}, chunk_overlap={chunk_overlap} ...")
    documents = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Total chunks created: {len(documents)}")
    print()

    if not documents:
        print("No documents to index. Exiting.")
        return

    # 4. Create embedding model
    print("Loading embedding model (BAAI/bge-small-en-v1.5) ...")
    embedding_model = get_embedding_model()
    print("Embedding model loaded.")
    print()

    # 5. Build and save FAISS vector store
    print("Building FAISS vector store...")
    db = build_vector_store(documents, embedding_model)
    print("Vector store built and saved to disk.")
    print()

    # 6. Reload the vector store
    print("Reloading FAISS vector store from disk...")
    reloaded_db = load_vector_store(embedding_model)
    print("Successfully reloaded vector store.")
    print()

    # 7. Run a small similarity search
    sample_query = "What is the main idea of this paper?"
    print(f"Running similarity search for query: {sample_query!r}")
    results = reloaded_db.similarity_search(sample_query, k=3)
    print(f"Top {len(results)} results:\n")

    for i, doc in enumerate(results, start=1):
        page_num = doc.metadata.get("page")
        preview = doc.page_content[:200].replace("\n", " ")
        print(f"Result {i} – Page {page_num}")
        print(preview)
        print()

    # 8. Summary
    print("Summary")
    print("-------")
    print(f"Indexed chunks: {len(documents)}")


if __name__ == "__main__":
    main()