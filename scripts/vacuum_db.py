"""Compact the libsql database, reclaiming free pages, and optionally rebuild the index.

VACUUM rewrites the whole file. The DiskANN vector index is dropped first: it's the
safe path across libsql's shadow tables, and at this corpus size the index is not
worth its ~10 GB — brute-force cosine over ~20K vectors is ~50 ms, and the DiskANN
index only stores redundant neighbor-vector copies to shave that to ~17 ms. Pass
--rebuild-index to recreate it (worthwhile only for a much larger corpus, roughly
>100K vectors, where full scan crosses ~0.5 s).

    uv run scripts/vacuum_db.py                 # drop index + vacuum (lean DB)
    uv run scripts/vacuum_db.py --rebuild-index # drop + vacuum + rebuild index
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import libsql

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config.toml"
INDEX_NAME = "idx_chunks_vec"


def resolve_db_path() -> Path:
    """Return the database path from config.toml's [scour].db_path."""
    with open(CONFIG_PATH, "rb") as f:
        db_path = Path(tomllib.load(f)["scour"]["db_path"])
    return db_path if db_path.is_absolute() else PROJECT_DIR / db_path


def size_mb(path: Path) -> float:
    """Return the file size in MB."""
    return path.stat().st_size / 1048576


def index_exists(conn) -> bool:
    """Return whether the DiskANN vector index is present."""
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (INDEX_NAME,)
    ).fetchone() is not None


def main() -> None:
    """Drop the vector index, VACUUM, optionally rebuild, and report sizes."""
    parser = argparse.ArgumentParser(description="Compact the index database.")
    parser.add_argument("--rebuild-index", action="store_true",
                        help="Recreate the DiskANN vector index after vacuuming")
    args = parser.parse_args()

    db_path = resolve_db_path()
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path}")

    before = size_mb(db_path)
    print(f"before:        {before:>9,.1f} MB")

    conn = libsql.connect(str(db_path))
    if index_exists(conn):
        conn.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
        conn.commit()
        print(f"dropped vector index {INDEX_NAME}")

    conn.execute("VACUUM")
    conn.commit()
    print(f"after VACUUM:  {size_mb(db_path):>9,.1f} MB")

    if args.rebuild_index:
        conn.execute(
            f"CREATE INDEX {INDEX_NAME} ON text_chunks(libsql_vector_idx(embedding))"
        )
        conn.commit()
        print(f"rebuilt vector index {INDEX_NAME}")
    conn.close()

    after = size_mb(db_path)
    print(f"final:         {after:>9,.1f} MB   (reclaimed {before - after:,.1f} MB)")


if __name__ == "__main__":
    main()
