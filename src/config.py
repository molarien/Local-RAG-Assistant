from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "knowledge.db"
DOCUMENTS_DIR = BASE_DIR / "documents"

CHAT_MODEL = "qwen2.5"
EMBEDDING_MODEL = "bge-m3"

CHUNK_SIZE_CHARS = 800
CHUNK_OVERLAP_CHARS = 100
TOP_K = 5

# Below this score, the chat model is never called - a fixed "don't know" answer
# is returned instead. This is the primary anti-hallucination guardrail: it holds
# even if the small local model would otherwise ignore the "say you don't know"
# instruction in the system prompt.
MIN_SIMILARITY = 0.45

# Lexical (keyword-overlap) score is added on top of the semantic (cosine) score
# as a bonus, never a penalty - the combined score can't drop below the semantic
# score alone. This matters because documents here can be a different language
# than the question (bge-m3 handles that cross-lingually via semantics), where
# keyword overlap is legitimately ~0 and must not drag the score down.
LEXICAL_BONUS_WEIGHT = 0.15
