"""Runs a fixed set of test questions against the RAG pipeline and reports
whether each one was answered or correctly refused, plus response time.
Writes a Markdown report to docs/test_report.md.
"""
import time

import db
import provider
from config import BASE_DIR
from llm import answer_query

REFUSAL_PHRASE = "couldn't find anything"

# Questions that depend on a document that isn't part of the repo (it is uploaded
# by the user at demo time). They only run when that document is actually indexed,
# so a fresh checkout doesn't report false failures.
# (question, should_be_answerable, required_source_keyword)
OPTIONAL_TEST_CASES = [
    ("How many credits is MATH142?", True, "MATH142"),
    ("What textbook is used in the syllabus?", True, "MATH142"),
]

# (question, should_be_answerable)
TEST_CASES = [
    # Answerable - foundry_local.txt
    ("What is Foundry Local?", True),
    ("Does Foundry Local need an internet connection?", True),
    # Answerable - rag_overview.txt
    ("What are the three steps of RAG?", True),
    ("How does RAG reduce hallucinations?", True),
    # Answerable - sqlite_basics.txt
    ("What is SQLite used for in this project?", True),
    ("Does SQLite need a separate server?", True),
    # Unanswerable / off-topic
    ("Hello", False),
    ("What's the weather like today?", False),
    ("Give me a banana bread recipe.", False),
    ("Who won the last World Cup?", False),
    # Edge cases
    ("", False),
    ("asdkjaslkdj qweqweqwe", False),
    # Cross-lingual (Turkish questions against English documents) - bge-m3 is a
    # multilingual embedding model, so these should retrieve and answer correctly
    # even though no document is in Turkish.
    ("Foundry Local internet baglantisi gerektirir mi?", True),
    ("RAG'in uc adimi nelerdir?", True),
    ("SQLite ayri bir sunucu gerektirir mi?", True),
    ("Bugun hava nasil?", False),
]


def active_test_cases() -> list[tuple[str, bool]]:
    """Base cases plus any optional case whose source document is indexed."""
    indexed = db.list_sources()
    extra = [
        (question, answerable)
        for question, answerable, keyword in OPTIONAL_TEST_CASES
        if any(keyword.lower() in source.lower() for source in indexed)
    ]
    return TEST_CASES + extra


def run() -> None:
    rows = []
    correct = 0

    for question, should_be_answerable in active_test_cases():
        start = time.time()
        try:
            result = answer_query(question if question else " ")
            answer = result["answer"]
        except Exception as e:
            answer = f"ERROR: {e}"
        elapsed = time.time() - start

        was_answered = REFUSAL_PHRASE not in answer.lower()
        passed = was_answered == should_be_answerable
        correct += passed

        rows.append(
            {
                "question": question or "(empty string)",
                "expected": "answerable" if should_be_answerable else "refuse",
                "actual": "answered" if was_answered else "refused",
                "passed": passed,
                "seconds": round(elapsed, 1),
                "answer_preview": answer[:120].replace("\n", " "),
            }
        )
        print(f"[{'PASS' if passed else 'FAIL'}] ({elapsed:.1f}s) {question!r} -> {answer[:80]!r}")

    total = len(rows)
    print(f"\n{correct}/{total} test cases behaved as expected.")

    report_path = BASE_DIR / "docs" / "test_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# RAG Assistant Test Report",
        "",
        f"**Result: {correct}/{total} test cases passed**",
        "",
        f"Model runtime: {provider.describe()}",
        "",
        "| Question | Expected | Actual | Pass | Time (s) | Answer preview |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['question']} | {r['expected']} | {r['actual']} | "
            f"{'✅' if r['passed'] else '❌'} | {r['seconds']} | {r['answer_preview']} |"
        )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    run()
