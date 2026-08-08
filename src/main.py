"""CLI entrypoint: ask questions about the local document collection from the
terminal. Calls the same llm.answer_query() the Streamlit UI (app.py) uses, so
the RAG pipeline behaves identically in both places.
"""
import db
from config import DOCUMENTS_DIR
from ingest import ingest_documents
from llm import answer_query


def main() -> None:
    db.init_db()

    if db.count_chunks() == 0:
        print(f"Knowledge base is empty - indexing documents from {DOCUMENTS_DIR}...")
        count = ingest_documents()
        print(f"Indexed {count} chunks.\n")

    print("Local RAG Assistant - ask a question, or press Enter on an empty line to quit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            break

        result = answer_query(question)
        print(f"\nAnswer: {result['answer']}")
        if result["sources"]:
            print(
                "Sources: "
                + ", ".join(f"{s['source']} ({s['score']:.2f})" for s in result["sources"])
            )
        if result.get("used_fallback"):
            print("(extractive fallback used - the model's answer didn't pass the quality check)")
        print()


if __name__ == "__main__":
    main()
