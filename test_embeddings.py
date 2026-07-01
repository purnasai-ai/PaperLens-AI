# test_embeddings.py

from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_pages
from retrieval.embeddings import get_embedding_model  # adjust path if needed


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
        print("No documents to embed. Exiting.")
        return

    # 4. Create embedding model
    print("Loading embedding model (BAAI/bge-small-en-v1.5) ...")
    embedding_model = get_embedding_model()
    print("Embedding model loaded.")
    print()

    # 5. Embed a few sample chunks
    sample_docs = documents[:5]
    sample_texts = [doc.page_content for doc in sample_docs]

    print(f"Embedding {len(sample_texts)} sample chunks...")
    vectors = embedding_model.embed_documents(sample_texts)
    print("Embeddings generated.")
    print()

    # 6. Inspect one sample embedding
    first_vec = vectors[0]
    dim = len(first_vec)

    print("Sample embedding info")
    print("---------------------")
    print(f"Embedding dimension: {dim}")
    print(f"First 10 values: {first_vec[:10]}")
    print()

    # 7. Optional: show mapping of sample chunks to pages
    print("Sample chunks and their pages:")
    print("------------------------------")
    for i, doc in enumerate(sample_docs, start=1):
        page_num = doc.metadata.get("page")
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"Chunk {i} – Page {page_num}")
        print(preview)
        print()


if __name__ == "__main__":
    main()