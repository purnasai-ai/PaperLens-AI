# test_rag_pipeline.py

# test_rag_pipeline.py

import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


print("DEBUG GOOGLE_API_KEY:", os.getenv("GOOGLE_API_KEY") is not None)


from rag.rag_pipeline import answer_question

if __name__ == "__main__":
    question = "What is schema linking?"
    answer, pages, chunks = answer_question(question)
    print("Question:", question)
    print("Answer:", answer)
    print("Source pages:", pages)


def main():
    # 1. Quick check: is GOOGLE_API_KEY set?
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set in the environment.")
        print("Make sure you created a .env file and loaded it (e.g. via python-dotenv or your IDE).")
        return

    # 2. Define a few test questions for your RAT-SQL paper
    test_questions = [
        "What is RAT-SQL, in simple terms?",
        "How does RAT-SQL represent schema relationships?",
        "What datasets were used to evaluate RAT-SQL?",
        "What are the main limitations or challenges mentioned in the paper?"
    ]

    for q in test_questions:
        print("=" * 80)
        print(f"Question: {q}")
        print("=" * 80)

        result = answer_question(q)

        answer = result["answer"]
        source_pages = result["source_pages"]
        retrieved_chunks = result["retrieved_chunks"]

        print("\nAnswer:\n")
        print(answer)
        print("\nSource pages:", source_pages)

        print("\nRetrieved chunks (preview):")
        print("---------------------------")
        for i, doc in enumerate(retrieved_chunks, start=1):
            page = doc.metadata.get("page")
            preview = doc.page_content[:200].replace("\n", " ")
            print(f"{i}. [Page {page}] {preview}")
            print()

    print("=" * 80)
    print("RAG pipeline test completed.")


if __name__ == "__main__":
    main()