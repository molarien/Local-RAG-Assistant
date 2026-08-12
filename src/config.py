import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "knowledge.db"
DOCUMENTS_DIR = BASE_DIR / "documents"

# Which local model runtime to use: "foundry" (Microsoft Foundry Local) or
# "ollama". Override per run without editing this file:
#   PowerShell:  $env:RAG_PROVIDER = "foundry"
#   bash:        RAG_PROVIDER=foundry python src/main.py
# See src/provider.py and the README for why Ollama is the default here.
PROVIDER = os.getenv("RAG_PROVIDER", "ollama").strip().lower()

# Ollama model names (pulled with `ollama pull <name>`).
OLLAMA_CHAT_MODEL = "qwen2.5"
OLLAMA_EMBEDDING_MODEL = "bge-m3"

# Foundry Local model aliases. An alias is not a fixed file: the Foundry SDK
# resolves it to the variant matching this machine's hardware (CPU/GPU/NPU) and
# downloads it on first use.
FOUNDRY_CHAT_MODEL = "phi-3.5-mini"
FOUNDRY_EMBEDDING_MODEL = "qwen3-embedding-0.6b"

CHUNK_SIZE_CHARS = 800
CHUNK_OVERLAP_CHARS = 100
# Number of chunks retrieved and pasted into the prompt as context. Used by both
# retrieval.get_top_chunks() and llm.answer_query(), so there is a single knob.
TOP_K = 3

# Below this score, the chat model is never called - a fixed "don't know" answer
# is returned instead. This is the primary anti-hallucination guardrail: it holds
# even if the small local model would otherwise ignore the "say you don't know"
# instruction in the system prompt.
MIN_SIMILARITY = 0.45

# Queries shorter than this are treated as empty input and refused without
# calling the embedding or chat model at all.
MIN_QUESTION_CHARS = 3

# Lexical (keyword-overlap) score is added on top of the semantic (cosine) score
# as a bonus, never a penalty - the combined score can't drop below the semantic
# score alone. This matters because documents here can be a different language
# than the question (bge-m3 handles that cross-lingually via semantics), where
# keyword overlap is legitimately ~0 and must not drag the score down.
LEXICAL_BONUS_WEIGHT = 0.15
