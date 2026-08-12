from pathlib import Path

from pypdf import PdfReader

import db
import provider
from config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS, DOCUMENTS_DIR

# Key under which the embedding model identity is recorded in the database, so
# retrieval can detect vectors produced by a different model - see provider.py.
EMBEDDING_MODEL_KEY = "embedding_model"

SUPPORTED_EXTENSIONS = (".txt", ".pdf")

# Preferred cut points, in priority order, when a paragraph is too big for one
# chunk: paragraph break, sentence end, other punctuation, then plain word
# boundary. Keeps chunks from cutting a word or sentence in half.
_SPLIT_SEPARATORS = ("\n\n", ". ", "? ", "! ", "; ", ": ", ", ", " ")


def extract_text(file_path: Path) -> str:
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return file_path.read_text(encoding="utf-8")


def _find_split_position(text: str, size: int) -> int:
    """Find where to cut `text` at or before `size` chars, preferring a natural
    boundary. Only searches the last ~40% of the window so pieces don't end up
    too small; falls back to a hard cut at `size` if nothing suitable is found."""
    if len(text) <= size:
        return len(text)

    window_start = max(0, int(size * 0.6))
    search_area = text[window_start:size]

    for separator in _SPLIT_SEPARATORS:
        pos = search_area.rfind(separator)
        if pos != -1:
            return window_start + pos + len(separator)

    return size


def _split_oversized(paragraph: str, size: int) -> list[str]:
    pieces = []
    remaining = paragraph
    while len(remaining) > size:
        cut = _find_split_position(remaining, size)
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _trim_leading_partial_word(text: str) -> str:
    """A raw character-count tail (used for overlap) can start mid-word; drop
    everything up to the first space so the overlap text reads cleanly."""
    idx = text.find(" ")
    return text[idx + 1 :] if 0 <= idx < len(text) - 1 else text


def chunk_text(text: str, size: int = CHUNK_SIZE_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()] or [text]

    chunks = []
    current = ""
    for para in paragraphs:
        if len(para) > size:
            # Paragraph itself is too big (common for PDF-extracted text with no
            # blank-line breaks) - split it at natural boundaries instead of a
            # raw character cut.
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_oversized(para, size))
            continue

        if len(current) + len(para) + 1 <= size:
            current = f"{current}\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)

    if overlap and len(chunks) > 1:
        return [
            (_trim_leading_partial_word(chunks[i - 1][-overlap:]) + " " + c) if i > 0 else c
            for i, c in enumerate(chunks)
        ]
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed several texts in one call to the model runtime."""
    if not texts:
        return []
    return provider.get_backend().embed(texts)


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]


def ingest_documents(documents_dir: Path = DOCUMENTS_DIR) -> int:
    db.init_db()

    files = [
        f for f in sorted(documents_dir.iterdir())
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    rows = []
    for file_path in files:
        chunks = chunk_text(extract_text(file_path))
        # One embedding call per document rather than one per chunk - the round
        # trips to the model runtime dominate ingestion time otherwise.
        embeddings = embed_texts(chunks)
        rows.extend(
            (file_path.name, chunk, embedding)
            for chunk, embedding in zip(chunks, embeddings)
        )

    # Replace the old index only once every document embedded successfully. If
    # the model runtime is unavailable, the previous index survives instead of
    # being wiped and left empty.
    db.clear_chunks()
    db.insert_chunks(rows)
    # Record which model produced these vectors; retrieval refuses to score
    # against embeddings from a different model.
    db.set_meta(EMBEDDING_MODEL_KEY, provider.embedding_model_id())
    return len(rows)


if __name__ == "__main__":
    print(f"Using {provider.describe()}")
    count = ingest_documents()
    print(f"Ingested {count} chunks from {DOCUMENTS_DIR}")
    print(f"Total chunks in DB: {db.count_chunks()}")
