import json
import sqlite3

from config import DB_PATH


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    conn = get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding TEXT NOT NULL
        )
        """
    )
    # Small key/value table for facts about the index itself - currently which
    # embedding model produced the vectors, so a query using a different model
    # (i.e. after switching runtime) can be rejected instead of silently
    # comparing incompatible vectors.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def set_meta(key: str, value: str) -> None:
    conn = get_connection()
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()
    conn.close()


def get_meta(key: str) -> str | None:
    conn = get_connection()
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row[0] if row else None


def clear_chunks() -> None:
    conn = get_connection()
    conn.execute("DELETE FROM chunks")
    conn.commit()
    conn.execute("VACUUM")
    conn.close()


def insert_chunk(source: str, content: str, embedding: list[float]) -> None:
    insert_chunks([(source, content, embedding)])


def insert_chunks(rows: list[tuple[str, str, list[float]]]) -> None:
    """Insert (source, content, embedding) rows in one transaction - ingestion
    writes a whole document at a time, and a connection per chunk is wasteful."""
    if not rows:
        return
    conn = get_connection()
    conn.executemany(
        "INSERT INTO chunks (source, content, embedding) VALUES (?, ?, ?)",
        [(source, content, json.dumps(embedding)) for source, content, embedding in rows],
    )
    conn.commit()
    conn.close()


def fetch_all_chunks() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT id, source, content, embedding FROM chunks").fetchall()
    conn.close()
    return [
        {"id": r[0], "source": r[1], "content": r[2], "embedding": json.loads(r[3])}
        for r in rows
    ]


def count_chunks() -> int:
    conn = get_connection()
    n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    conn.close()
    return n


def list_sources() -> list[str]:
    conn = get_connection()
    rows = conn.execute("SELECT DISTINCT source FROM chunks ORDER BY source").fetchall()
    conn.close()
    return [r[0] for r in rows]


def fetch_chunks_by_source(source: str) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, source, content FROM chunks WHERE source = ? ORDER BY id", (source,)
    ).fetchall()
    conn.close()
    return [{"id": r[0], "source": r[1], "content": r[2]} for r in rows]
