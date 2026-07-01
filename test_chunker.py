# test_chunker.py

from ingestion.pdf_loader import load_pdf
from ingestion.chunker import chunk_pages


def main():
    # 1. Point to your sample PDF
    pdf_path = "data/Rat sql .pdf"  # keep this exactly as your file name

    # 2. Load pages using your PDF loader
    print(f"Loading PDF from: {pdf_path}")
    pages = load_pdf(pdf_path)
    print(f"Total pages loaded: {len(pages)}")
    print()

    # 3. Chunk the pages using your chunker
    # Note: chunk_pages signature is (pages, chunk_size=..., chunk_overlap=...)
    chunk_size = 800
    chunk_overlap = 150
    print(f"Chunking pages with chunk_size={chunk_size}, chunk_overlap={chunk_overlap} ...")
    documents = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Total chunks created: {len(documents)}")
    print()

    # 4. Print a preview of the first N chunks
    preview_count = 10
    print(f"Showing first {min(preview_count, len(documents))} chunks:\n")

    for idx, doc in enumerate(documents[:preview_count], start=1):
        page_num = doc.metadata.get("page")
        text = (doc.page_content or "").replace("\n", " ")

        print(f"Chunk {idx} – Page {page_num}")
        print("-" * 50)
        print(text[:200])  # first 200 characters of the chunk
        print()  # blank line between chunks

    # 5. Simple summary
    print("Summary")
    print("-------")
    print(f"Pages:  {len(pages)}")
    print(f"Chunks: {len(documents)}")


if __name__ == "__main__":
    main()