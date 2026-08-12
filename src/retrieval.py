import re

import numpy as np

import db
import provider
from config import LEXICAL_BONUS_WEIGHT, TOP_K
from ingest import EMBEDDING_MODEL_KEY, embed_text

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def lexical_score(query: str, text: str) -> float:
    """Keyword-overlap score in [0, 1]. Catches exact-term matches that semantic
    embeddings can miss, especially across languages. Short tokens (<3 chars) are
    ignored so common short words don't dominate the score."""
    query_tokens = {t for t in _TOKEN_RE.findall(query.lower()) if len(t) >= 3}
    if not query_tokens:
        return 0.0

    text_tokens = set(_TOKEN_RE.findall(text.lower()))
    overlap_ratio = len(query_tokens & text_tokens) / len(query_tokens)

    phrase_bonus = 0.2 if query.strip().lower() in text.lower() else 0.0
    return min(1.0, overlap_ratio + phrase_bonus)


def check_embedding_model_matches() -> None:
    """Vectors from two different embedding models are not comparable (different
    dimensions, different vector space), so scoring a query against a database
    built by another model would produce nonsense - or a shape error. Fail with
    an instruction instead."""
    indexed_with = db.get_meta(EMBEDDING_MODEL_KEY)
    current = provider.embedding_model_id()
    if indexed_with and indexed_with != current:
        raise RuntimeError(
            f"The knowledge base was indexed with '{indexed_with}' but this run uses "
            f"'{current}'. Re-index the documents (Re-index documents in the web UI, "
            "or: python src/ingest.py) before asking questions."
        )


def get_top_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    check_embedding_model_matches()

    query_embedding = embed_text(query)
    chunks = db.fetch_all_chunks()

    scored = []
    for chunk in chunks:
        semantic = cosine_similarity(query_embedding, chunk["embedding"])
        lexical = lexical_score(query, chunk["content"])
        # Bonus, not a blend: a query/document language mismatch legitimately
        # produces zero keyword overlap and must not reduce the semantic score.
        hybrid = min(1.0, semantic + LEXICAL_BONUS_WEIGHT * lexical)
        scored.append({
            **chunk,
            "score": hybrid,
            "semantic_score": semantic,
            "lexical_score": lexical,
        })

    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]
