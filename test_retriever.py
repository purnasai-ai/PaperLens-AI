# test_retriever.py

from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_pages
from retrieval.embeddings import get_embedding_model
from retrieval.vector_store import build_vector_store
from retrieval.retriever import get_retriever, retrieve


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

    # 4. Load embedding model
    print("Loading embedding model (BAAI/bge-small-en-v1.5) ...")
    embedding_model = get_embedding_model()
    print("Embedding model loaded.")
    print()

    # 5. Build vector store (this will also save to disk)
    print("Building FAISS vector store...")
    db = build_vector_store(documents, embedding_model)
    print("Vector store built and saved.")
    print()

    # 6. Create retriever from saved vector store
    print("Initializing retriever from saved vector store...")
    retriever = get_retriever(embedding_model)
    print("Retriever ready.")
    print()

    # 7. Run a few test queries
    test_queries = [
        "What is the main idea of this paper?",
        "What model or architecture does the paper propose?",
        "How do they evaluate their approach?"
    ]

    for q in test_queries:
        print("=" * 80)
        print(f"Query: {q}")
        print("-" * 80)

        results = retrieve(q, retriever)
        print(f"Top {len(results)} results:\n")

        for i, doc in enumerate(results, start=1):
            page = doc.metadata.get("page")
            preview = doc.page_content[:200].replace("\n", " ")
            print(f"{i}. [Page {page}] {preview}")
            print()

    # 8. Simple summary
    print("=" * 80)
    print("Test completed.")
    print(f"Indexed chunks: {len(documents)}")


if __name__ == "__main__":
    main()