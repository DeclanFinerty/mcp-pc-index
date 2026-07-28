"""FTS5 keyword index over text_chunks.chunk_text.

An external-content FTS5 table (`file_fts`) mirroring `text_chunks`, rebuilt from
it on demand — no triggers, so nothing to keep in sync silently. Its rowid is the
chunk id, so results join chunk -> file. Indexing chunks (not whole files) means
the keyword index covers the same set as semantic search: duplicate and data-file
content already dropped by dedup / cleanup have no chunks and so aren't indexed.

Pipeline order:  scour -> extract -> chunk -> dedup -> embed -> fts
Rebuild after any stage that changes text_chunks (chunk / dedup / cleanup).

    uv run fts.py            # create if needed, then rebuild from text_chunks
    uv run fts.py --status   # indexed row count, no changes
"""

from __future__ import annotations

import argparse
from pathlib import Path

from embed import connect, resolve_db_path

CONFIG_PATH = Path(__file__).with_name("config.toml")

CREATE_SQL = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS file_fts USING fts5("
    "chunk_text, content='text_chunks', content_rowid='id', "
    "tokenize='porter unicode61')"
)


def table_exists(conn) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_fts'"
    ).fetchone() is not None


def is_current(conn) -> bool:
    """True if an existing file_fts indexes text_chunks (not an older schema)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='file_fts'"
    ).fetchone()
    return bool(row) and "text_chunks" in row[0]


def row_count(conn) -> int:
    return conn.execute("SELECT count(*) FROM file_fts").fetchone()[0]


def chunk_count(conn) -> int:
    return conn.execute("SELECT count(*) FROM text_chunks").fetchone()[0]


def rebuild(conn) -> None:
    """(Re)build the FTS index from text_chunks in one pass.

    Drops any existing file_fts first, so a schema change (e.g. an older
    file-level index) is replaced cleanly.
    """
    conn.execute("DROP TABLE IF EXISTS file_fts")
    conn.execute(CREATE_SQL)
    conn.execute("INSERT INTO file_fts(file_fts) VALUES('rebuild')")
    conn.commit()


def ensure(conn) -> None:
    """Rebuild file_fts if missing, stale-schema, or empty; cheap no-op otherwise."""
    if not table_exists(conn) or not is_current(conn) or row_count(conn) == 0:
        rebuild(conn)


def main() -> None:
    """CLI entry point: rebuild the FTS index, or report its size."""
    parser = argparse.ArgumentParser(description="Build the FTS5 keyword index.")
    parser.add_argument("--status", action="store_true", help="Print row count, change nothing")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = connect(db_path)
    chunks = chunk_count(conn)
    if args.status:
        if not table_exists(conn):
            print(f"file_fts: not built (run: uv run fts.py) — text_chunks: {chunks:,}")
        elif not is_current(conn):
            print(f"file_fts: STALE SCHEMA (older index) — run: uv run fts.py")
        else:
            rows = row_count(conn)
            flag = "" if rows == chunks else "  ⚠ STALE — run: uv run fts.py"
            print(f"file_fts: {rows:,} rows indexed  (text_chunks: {chunks:,}){flag}")
    else:
        rebuild(conn)
        rows = row_count(conn)
        note = "" if rows == chunks else "  ⚠ mismatch — expected to equal text_chunks"
        print(f"rebuilt file_fts: {rows:,} rows indexed  (text_chunks: {chunks:,}){note}")
    conn.close()


if __name__ == "__main__":
    main()
