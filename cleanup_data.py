"""Cleanup: drop already-indexed data files from the index.

Applies the current data-file rule (extract.is_data_file: JSON, and tabular
CSV/TSV/PSV) to files that were indexed before the rule existed. For each match it
deletes the file's text_chunks and reclassifies its file_contents row as a
`data_file` skip, so it stays out of the search index and won't be re-chunked.
Non-destructive to disk and to the files catalog; idempotent.

    uv run cleanup_data.py            # apply
    uv run cleanup_data.py --dry-run  # preview only, change nothing
"""

from __future__ import annotations

import argparse
import sqlite3
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from extract import is_data_file

CONFIG_PATH = Path(__file__).with_name("config.toml")


def resolve_db_path(config_path: Path, db_override: str | None) -> Path:
    """Return the database path from --db, else config.toml's [scour].db_path."""
    if db_override:
        return Path(db_override).expanduser().resolve()
    with open(config_path, "rb") as f:
        data = tomllib.load(f)
    db_path = Path(data["scour"]["db_path"])
    if not db_path.is_absolute():
        db_path = config_path.parent / db_path
    return db_path


def find_data_files(conn: sqlite3.Connection) -> list[tuple]:
    """Return (file_id, ext) for indexed files that the current rule calls data files."""
    return [
        (fid, ext)
        for fid, ext, text in conn.execute(
            "SELECT f.id, f.extension, fc.extracted_text FROM file_contents fc "
            "JOIN files f ON f.id = fc.file_id WHERE fc.extracted_text IS NOT NULL"
        )
        if is_data_file(ext, text or "")
    ]


def cleanup(conn: sqlite3.Connection, dry_run: bool) -> None:
    """Delete chunks and reclassify file_contents for indexed data files."""
    matches = find_data_files(conn)
    ids = [fid for fid, _ext in matches]
    if not ids:
        print("no indexed data files — nothing to do")
        return

    placeholders = ",".join("?" * len(ids))
    chunks = conn.execute(
        f"SELECT COUNT(*) FROM text_chunks WHERE file_id IN ({placeholders})", ids
    ).fetchone()[0]
    by_ext = Counter(ext for _fid, ext in matches)

    print(f"data files to remove: {len(ids):,}  " + ", ".join(f"{e}:{n}" for e, n in by_ext.most_common()))
    print(f"chunks to delete:     {chunks:,}")

    if dry_run:
        print("\n(dry-run — no changes made)")
        return

    now = datetime.now(timezone.utc).isoformat()
    conn.executemany("DELETE FROM text_chunks WHERE file_id = ?", [(i,) for i in ids])
    conn.executemany(
        "UPDATE file_contents SET extracted_text = NULL, content_hash = NULL, "
        "extraction_method = NULL, skipped_reason = 'data_file', extracted_at = ? "
        "WHERE file_id = ?",
        [(now, i) for i in ids],
    )
    conn.commit()
    print(f"\ndeleted {chunks:,} chunks; reclassified {len(ids):,} files as data_file")


def main() -> None:
    """CLI entry point for the data-file cleanup."""
    parser = argparse.ArgumentParser(description="Remove indexed data files from the index.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be removed")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = sqlite3.connect(db_path)
    cleanup(conn, args.dry_run)
    conn.close()


if __name__ == "__main__":
    main()
