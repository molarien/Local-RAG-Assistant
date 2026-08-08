"""Answer quality-control checks and a deterministic fallback.

Small local chat models occasionally ignore the "answer only from context" system
prompt instruction, or ramble/repeat themselves. The similarity threshold gate in
llm.answer_query already stops obviously irrelevant questions from reaching the
model at all; this module catches the remaining failure mode - the model *was*
given good context but still produced a bad generation - and falls back to an
extractive answer (built directly from the source chunks, no LLM involved) when
that happens.

Grounding is checked two ways, in priority order:
1. Citation match: does the answer cite one of the actual retrieved sources via
   "[Source: filename]"? Source filenames aren't translated, so this works even
   when the model answers in a different language than the documents (this is a
   Turkish-language RAG assistant answering from English documents, so this
   matters - a purely word-overlap check would flag every correct Turkish answer
   as "ungrounded" just because it doesn't share vocabulary with English source
   text).
2. Word-overlap ratio: used only as a fallback when no citation is present, e.g.
   for the summarization path which doesn't ask for citations.
"""
import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CITATION_RE = re.compile(r"\[Source:\s*([^\]]+)\]", re.IGNORECASE)

MIN_ANSWER_CHARS = 5
MAX_ANSWER_CHARS = 2000
MIN_GROUNDING_RATIO = 0.18
REPEAT_NGRAM_SIZE = 5

FALLBACK_NO_MATCH = "I couldn't find anything in the documents related to that question."


def _tokenize(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if len(t) >= 3]


def _has_repeated_ngram(answer: str, n: int = REPEAT_NGRAM_SIZE) -> bool:
    words = answer.split()
    if len(words) < n * 2:
        return False
    seen = set()
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def cited_sources(answer: str) -> set[str]:
    return {s.strip() for s in _CITATION_RE.findall(answer)}


def grounding_ratio(answer: str, context: str) -> float:
    """Fraction of the answer's meaningful words that also appear in the retrieved
    context. Only meaningful when answer and context are in the same language -
    see module docstring - so this is a fallback signal, not the primary one."""
    answer_tokens = set(_tokenize(answer))
    if not answer_tokens:
        return 0.0
    context_tokens = set(_tokenize(context))
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def looks_like_broken_generation(answer: str, context: str, valid_sources: set[str] | None = None) -> bool:
    stripped = answer.strip()
    if not (MIN_ANSWER_CHARS <= len(stripped) <= MAX_ANSWER_CHARS):
        return True
    if _has_repeated_ngram(stripped):
        return True

    if valid_sources and cited_sources(stripped) & valid_sources:
        return False  # cites a real retrieved source - trust it regardless of answer language

    if grounding_ratio(stripped, context) < MIN_GROUNDING_RATIO:
        return True
    return False


def build_fallback_answer(chunks: list[dict], max_chunks: int = 2) -> str:
    """Deterministic, extractive fallback: picks the longest (usually most
    informative) sentence from each of the top chunks and cites its source. No
    LLM call involved, so this can never itself produce a bad generation."""
    if not chunks:
        return FALLBACK_NO_MATCH

    parts = []
    for chunk in chunks[:max_chunks]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk["content"].strip()) if s.strip()]
        best_sentence = max(sentences, key=len) if sentences else chunk["content"].strip()
        parts.append(f"{best_sentence} [Source: {chunk['source']}]")
    return " ".join(parts)
