# Local RAG Assistant

A fully offline document Q&A assistant. Upload `.txt` or `.pdf` files, index them,
and ask questions — answers are grounded only in your documents, with source
citations. No data leaves your machine.

Built as a local RAG (Retrieval-Augmented Generation) project: retrieve relevant
chunks from a local SQLite store, augment the prompt with them, and generate an
answer with a local LLM served by [Ollama](https://ollama.com).

> Originally planned around Microsoft Foundry Local, but Foundry Local's MSIX
> installer was blocked by an org-managed MDM policy (sideloading disabled via
> Group Policy) on the development machine. Ollama was already installed and
> works the same way architecturally (local embedding model + local chat model),
> so it replaced Foundry Local as the runtime. Everything else — SQLite storage,
> chunking, retrieval, prompt design — follows the original plan.

## Architecture

```
question -> embed (Ollama) -> hybrid semantic+lexical search (SQLite) -> top-k chunks
         -> best score < threshold? -> fixed "don't know" answer (chat model never called)
         -> else: prompt with context -> chat model (Ollama) -> quality check
         -> passes? -> answer + sources   |   fails? -> extractive fallback answer
```

- `src/config.py` — model names, chunk size/overlap, top-k, similarity threshold, hybrid rerank weights
- `src/db.py` — SQLite schema and queries (`chunks` table: id, source, content, embedding)
- `src/ingest.py` — chunking (natural-boundary splitting + overlap), embedding, and storing documents
- `src/retrieval.py` — hybrid retrieval: cosine similarity (semantic) + keyword overlap (lexical), reranked
- `src/qc.py` — answer quality control (grounding-ratio + repetition checks) and deterministic extractive fallback
- `src/llm.py` — RAG answer generation, orchestrates the threshold gate + QC/fallback, plus whole-document summarization
- `src/main.py` — CLI: ask questions from the terminal (auto-indexes on first run if the DB is empty)
- `src/app.py` — Streamlit web UI
- `src/test_qa.py` — automated test suite (see `docs/test_report.md`)

### Anti-hallucination design

Two independent safeguards, since a small local model can't be fully trusted to
follow "only answer from context" on its own:

1. **Similarity threshold gate** (`MIN_SIMILARITY` in `config.py`): if the best
   retrieved chunk scores below the threshold, the chat model is never called —
   a fixed refusal is returned directly. This is also why off-topic questions
   answer almost instantly (no model call) while in-scope questions take a few
   seconds.
2. **Answer quality control** (`src/qc.py`): even when the model *is* called, its
   answer is checked for a minimum "grounding ratio" (how much of the answer's
   wording actually appears in the retrieved context) and for repetition. If the
   answer fails, it's replaced with a deterministic extractive answer built
   directly from the source chunks — no LLM involved, so it can't itself
   hallucinate. The UI/CLI flag when this fallback was used.

Retrieval itself is a **hybrid** of semantic (cosine similarity on embeddings)
and lexical (keyword overlap) scoring, combined with configurable weights
(`SEMANTIC_WEIGHT` / `LEXICAL_WEIGHT`), so exact keyword matches aren't missed
by embedding search alone.

## Setup

1. Install [Ollama](https://ollama.com) and pull the models used by this project:
   ```bash
   ollama pull qwen2.5
   ollama pull bge-m3
   ```
2. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

## Running

### Web UI (Streamlit)

```powershell
.\.venv\Scripts\streamlit.exe run src\app.py
```

Opens at `http://localhost:8501`. From there:

1. Upload `.txt` / `.pdf` files in the sidebar.
2. Click **Re-index documents**.
3. Ask questions in the chat box, or use **Summarize a document** in the
   sidebar for "what is this file about"-style requests.

### CLI

```powershell
.\.venv\Scripts\python.exe src\main.py
```

Indexes `documents/` automatically on first run if the database is empty, then
drops into a question loop. Press Enter on an empty line to quit.

To (re)ingest documents without starting either UI:
```powershell
.\.venv\Scripts\python.exe src\ingest.py
```

## Testing

```powershell
.\.venv\Scripts\python.exe src\test_qa.py
```

Runs a fixed set of answerable and unanswerable questions and writes a pass/fail
report to `docs/test_report.md`. Current result: 14/14. Off-topic and empty
queries now resolve in under a second, since the similarity threshold gate skips
the chat model entirely for them instead of relying on it to refuse correctly.

## Performance

On the development machine (RTX 4050 laptop GPU, 6 GB VRAM; `qwen2.5` chat
model, `bge-m3` embeddings):

- Typical question: ~10–13s

That's slower than the plan's ~1–3s target. The cause is VRAM, not the models
being slow: `qwen2.5` alone uses ~5.1 GB, which barely fits the 6 GB card, so
there's no room left for `bge-m3` (1.2 GB) to stay loaded at the same time —
Ollama evicts and reloads one model every time the other is needed (embedding
the query, then running the chat model). A smaller chat model like `phi3`
(2.2 GB) *does* let both models stay resident and cuts latency to ~2s, but it
was noticeably less reliable in testing — it refused to answer some questions
that were clearly covered in the context, in both English and Turkish. `qwen2.5`
was kept as the default because correctness matters more than speed here; if
your GPU has more VRAM (8 GB+), both models fitting simultaneously would give
you qwen2.5's accuracy at phi3's speed. `CHAT_MODEL` in `src/config.py` can be
changed to try other models.

`fetch_all_chunks()` loads every embedding into memory for similarity scoring
on each query — fine at this document-collection scale, but would need a real
vector index (or SQL-side similarity) if the knowledge base grew to thousands
of chunks.

## Design notes / known limitations

- **Chunking**: paragraphs are split on blank lines; any paragraph longer than
  `CHUNK_SIZE_CHARS` (800 chars) is split at the nearest natural boundary
  (paragraph break, sentence end, other punctuation, then word boundary) rather
  than a raw character cut — this matters for PDFs, since extracted PDF text
  usually has no blank-line breaks between paragraphs. Consecutive chunks share
  a small word-aligned overlap (`CHUNK_OVERLAP_CHARS`) so context isn't lost at
  a chunk boundary.
- **Chunk-level retrieval doesn't suit whole-document questions.** A vague
  question like "what is this file about" has no specific keywords to match
  against, so the right chunks may not rank in the top-k. Use the
  **Summarize a document** feature for that instead — it bypasses retrieval
  and sends the full document to the model.
- **Cross-lingual queries need a multilingual embedding model.** The original
  embedding model (`nomic-embed-text`) is effectively English-only: a Turkish
  question against English documents scored barely above noise for every
  chunk, so nothing was ever retrieved confidently. Switching to `bge-m3`
  (multilingual) fixed this — Turkish questions now correctly retrieve and
  answer from English-language documents.
- **Small/fast chat models refuse unreliably.** `llama3.2:1b` and `phi3`
  both answered "I don't know" at times even when the retrieved context
  clearly contained the answer; `qwen2.5` follows the grounding instructions
  much more reliably and is the default, at the cost of speed (see
  Performance above).
- Re-indexing clears and rebuilds the entire `chunks` table — it's not
  incremental.
