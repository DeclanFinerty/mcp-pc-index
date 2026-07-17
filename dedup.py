"""Dedup stage: collapse identical-content files in the index.

For each group of files sharing a content_hash, keep one canonical copy and delete
the others' text_chunks, so only the canonical is chunked / embedded / searched.
Non-destructive: files and file_contents rows are untouched, and nothing on disk is
changed — only redundant chunks (and their embeddings) are removed.

Canonical = shallowest path (min files.depth), tie-broken by lowest file_id.

Pipeline order:  scour -> extract -> chunk -> dedup -> embed
Idempotent: re-running does nothing once duplicates have no chunks.

    uv run dedup.py            # remove duplicate chunks
    uv run dedup.py --dry-run  # show what would be removed, change nothing
"""

from __future__ import annotations

import argparse
import sqlite3
import tomllib
from pathlib import Path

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


def canonical_and_duplicates(conn: sqlite3.Connection):
    """Return (keepers, duplicates) as lists of (depth, file_id, full_path).

    Groups files by content_hash; within each group of >1, the shallowest path
    (min depth, then min file_id) is the keeper and the rest are duplicates.
    """
    groups: dict[str, list[tuple]] = {}
    for content_hash, fid, depth, path in conn.execute(
        "SELECT fc.content_hash, f.id, f.depth, f.full_path "
        "FROM file_contents fc JOIN files f ON f.id = fc.file_id "
        "WHERE fc.content_hash IS NOT NULL"
    ):
        groups.setdefault(content_hash, []).append((depth, fid, path))

    keepers, duplicates = [], []
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: (m[0], m[1]))  # depth asc, then file_id asc
        keepers.append(members[0])
        duplicates.extend(members[1:])
    return keepers, duplicates


def dedup(conn: sqlite3.Connection, dry_run: bool) -> None:
    """Delete text_chunks for non-canonical duplicate files (or preview with dry_run)."""
    keepers, duplicates = canonical_and_duplicates(conn)
    dup_ids = [fid for _d, fid, _p in duplicates]
    if not dup_ids:
        print("no duplicate content — nothing to do")
        return

    placeholders = ",".join("?" * len(dup_ids))
    chunks = conn.execute(
        f"SELECT COUNT(*) FROM text_chunks WHERE file_id IN ({placeholders})", dup_ids
    ).fetchone()[0]

    print(f"duplicate groups:                {len(keepers):,}")
    print(f"duplicate files (non-canonical): {len(dup_ids):,}")
    print(f"chunks to remove:                {chunks:,}")
    print("\nexamples (keep = shallowest path):")
    for depth, _fid, path in sorted(keepers, key=lambda k: k[0])[:8]:
        print(f"  keep  d{depth}  {path}")

    if dry_run:
        print("\n(dry-run — no changes made)")
        return

    conn.executemany("DELETE FROM text_chunks WHERE file_id = ?", [(i,) for i in dup_ids])
    conn.commit()
    print(f"\ndeleted {chunks:,} duplicate chunks from {len(dup_ids):,} files")


def main() -> None:
    """CLI entry point for the dedup stage."""
    parser = argparse.ArgumentParser(description="Remove duplicate-content chunks from the index.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be removed")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = sqlite3.connect(db_path)
    dedup(conn, args.dry_run)
    conn.close()


if __name__ == "__main__":
    main()
