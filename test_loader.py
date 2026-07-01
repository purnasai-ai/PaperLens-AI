from ingestion.pdf_loader import load_pdf

def main():
    pdf_path = "data/Rat sql .pdf"    # or your WGAN paper name

    pages = load_pdf(pdf_path)

    for page in pages:
        page_num = page["page"]
        text = page["text"] or ""
        print(f"Page {page_num}")
        print("-" * 34)
        print(text[:100].replace("\n", " "))
        print()  # blank line for readability

if __name__ == "__main__":
    main()