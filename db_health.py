"""Database health queries for the index: pipeline coverage, extraction and chunk
health, per-file-type dynamics, duplicates, and tables split across chunk boundaries.

Shared by the terminal report here (`uv run db_health.py`) and the HTML report
(`report.py` imports these query functions). Read-only.
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import tomllib
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("config.toml")
SHORT_TEXT_CHARS = 200   # extracted text below this is flagged as suspicious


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


# --------------------------------------------------------------------------- #
# queries — each returns plain data (dicts / lists of tuples)
# --------------------------------------------------------------------------- #
def pipeline_funnel(conn: sqlite3.Connection) -> dict:
    """Return counts at each pipeline stage: scoured -> extracted -> chunked -> embedded."""
    one = lambda sql: conn.execute(sql).fetchone()[0]
    return {
        "files": one("SELECT COUNT(*) FROM files"),
        "content_rows": one("SELECT COUNT(*) FROM file_contents"),
        "extracted": one("SELECT COUNT(*) FROM file_contents WHERE extracted_text IS NOT NULL"),
        "skipped": one("SELECT COUNT(*) FROM file_contents WHERE skipped_reason IS NOT NULL"),
        "chunked_files": one("SELECT COUNT(DISTINCT file_id) FROM text_chunks"),
        "chunks": one("SELECT COUNT(*) FROM text_chunks"),
        "embedded_chunks": one("SELECT COUNT(*) FROM text_chunks WHERE embedding IS NOT NULL"),
    }


def per_type(conn: sqlite3.Connection) -> list[dict]:
    """Return per-extension pipeline dynamics, ordered by file count desc."""
    rows: dict[str, dict] = {}
    for ext, n in conn.execute(
        "SELECT COALESCE(extension, '(none)'), COUNT(*) FROM files GROUP BY extension"
    ):
        rows[ext] = {"ext": ext, "files": n, "extracted": 0, "chunked": 0,
                     "chunks": 0, "avg_tokens": 0.0}
    for ext, n in conn.execute(
        "SELECT COALESCE(f.extension, '(none)'), COUNT(*) "
        "FROM file_contents fc JOIN files f ON f.id = fc.file_id "
        "WHERE fc.extracted_text IS NOT NULL GROUP BY f.extension"
    ):
        rows.setdefault(ext, {"ext": ext, "files": 0, "extracted": 0, "chunked": 0,
                              "chunks": 0, "avg_tokens": 0.0})["extracted"] = n
    for ext, files_c, chunks_c, avg_t in conn.execute(
        "SELECT COALESCE(f.extension, '(none)'), COUNT(DISTINCT tc.file_id), "
        "       COUNT(*), AVG(tc.token_count) "
        "FROM text_chunks tc JOIN files f ON f.id = tc.file_id GROUP BY f.extension"
    ):
        r = rows.setdefault(ext, {"ext": ext, "files": 0, "extracted": 0, "chunked": 0,
                                  "chunks": 0, "avg_tokens": 0.0})
        r["chunked"], r["chunks"], r["avg_tokens"] = files_c, chunks_c, avg_t or 0.0
    return sorted(rows.values(), key=lambda r: r["files"], reverse=True)


def extraction_methods(conn: sqlite3.Connection) -> list[tuple]:
    """Return (method, count) for successful extractions."""
    return conn.execute(
        "SELECT COALESCE(extraction_method, '(none)'), COUNT(*) FROM file_contents "
        "WHERE extracted_text IS NOT NULL GROUP BY extraction_method ORDER BY 2 DESC"
    ).fetchall()


def skipped_reasons(conn: sqlite3.Connection) -> list[tuple]:
    """Return (reason, count) for skipped/failed extractions."""
    return conn.execute(
        "SELECT skipped_reason, COUNT(*) FROM file_contents "
        "WHERE skipped_reason IS NOT NULL GROUP BY skipped_reason ORDER BY 2 DESC"
    ).fetchall()


def short_extractions(conn: sqlite3.Connection) -> list[tuple]:
    """Return files that extracted but produced suspiciously little text, for manual review.

    Only files with non-null text below the threshold — genuine under-extraction
    (e.g. a PDF that yielded a handful of chars). Intentional skips (empty files,
    oversized data files, binaries) have null text and are excluded; their counts
    live in skipped_reasons().
    """
    return conn.execute(
        "SELECT f.id, f.filename, f.full_path, fc.extraction_method, fc.skipped_reason, "
        "       LENGTH(fc.extracted_text) AS chars "
        "FROM file_contents fc JOIN files f ON f.id = fc.file_id "
        "WHERE fc.extracted_text IS NOT NULL AND LENGTH(TRIM(fc.extracted_text)) < ? "
        "ORDER BY chars ASC",
        (SHORT_TEXT_CHARS,),
    ).fetchall()


def token_distribution(conn: sqlite3.Connection) -> dict:
    """Return chunk token-count summary stats and coarse buckets."""
    tokens = [r[0] for r in conn.execute(
        "SELECT token_count FROM text_chunks WHERE token_count IS NOT NULL")]
    if not tokens:
        return {"count": 0}
    edges = [(0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 10**9)]
    buckets = []
    for lo, hi in edges:
        label = f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
        buckets.append((label, sum(1 for t in tokens if lo <= t < hi)))
    return {
        "count": len(tokens),
        "min": min(tokens), "max": max(tokens),
        "median": int(statistics.median(tokens)), "mean": statistics.mean(tokens),
        "oversized": sum(1 for t in tokens if t > 2048),
        "buckets": buckets,
    }


def content_gaps(conn: sqlite3.Connection) -> list[tuple]:
    """Return files with extracted text but zero chunks (chunking gaps)."""
    return conn.execute(
        "SELECT f.id, f.filename, LENGTH(fc.extracted_text) "
        "FROM file_contents fc JOIN files f ON f.id = fc.file_id "
        "WHERE fc.extracted_text IS NOT NULL AND LENGTH(TRIM(fc.extracted_text)) > 0 "
        "  AND NOT EXISTS (SELECT 1 FROM text_chunks tc WHERE tc.file_id = fc.file_id) "
        "ORDER BY 3 DESC"
    ).fetchall()


def duplicate_groups(conn: sqlite3.Connection) -> list[list[tuple]]:
    """Return groups of files sharing a content_hash (exact-content duplicates)."""
    hashes = conn.execute(
        "SELECT content_hash FROM file_contents WHERE content_hash IS NOT NULL "
        "GROUP BY content_hash HAVING COUNT(*) > 1"
    ).fetchall()
    groups = []
    for (h,) in hashes:
        members = conn.execute(
            "SELECT f.id, f.filename, f.full_path FROM file_contents fc "
            "JOIN files f ON f.id = fc.file_id WHERE fc.content_hash = ? ORDER BY f.id",
            (h,),
        ).fetchall()
        groups.append(members)
    return sorted(groups, key=len, reverse=True)


def split_tables(conn: sqlite3.Connection) -> list[tuple]:
    """Return chunks whose <table>/</table> tags are unbalanced (a table split across chunks).

    Counts `<table` (with or without attributes) against `</table>`, and only
    considers files with more than one chunk — a single-chunk file cannot split a
    table across a chunk boundary. Each result: (file_id, filename, chunk_index,
    opens, closes).
    """
    multi = {fid for (fid,) in conn.execute(
        "SELECT file_id FROM text_chunks GROUP BY file_id HAVING COUNT(*) > 1")}
    rows = conn.execute(
        "SELECT tc.file_id, f.filename, tc.chunk_index, tc.chunk_text "
        "FROM text_chunks tc JOIN files f ON f.id = tc.file_id "
        "WHERE tc.chunk_text LIKE '%<table%' OR tc.chunk_text LIKE '%</table>%'"
    ).fetchall()
    out = []
    for file_id, name, idx, text in rows:
        if file_id not in multi:
            continue
        opens = text.count("<table")
        closes = text.count("</table>")
        if opens != closes:
            out.append((file_id, name, idx, opens, closes))
    return out


# --------------------------------------------------------------------------- #
# terminal report
# --------------------------------------------------------------------------- #
def print_report(conn: sqlite3.Connection, full: bool = False) -> None:
    """Print the DB health report to the terminal. Long lists are capped unless full."""
    cap = 10**9 if full else 12

    f = pipeline_funnel(conn)
    print("=== pipeline funnel ===")
    print(f"  scoured files:      {f['files']:>9,}")
    print(f"  extraction rows:    {f['content_rows']:>9,}")
    print(f"  extracted text:     {f['extracted']:>9,}")
    print(f"  skipped / failed:   {f['skipped']:>9,}")
    print(f"  files chunked:      {f['chunked_files']:>9,}")
    print(f"  chunks:             {f['chunks']:>9,}")
    print(f"  chunks embedded:    {f['embedded_chunks']:>9,}")

    print("\n=== per file type (extractable only) ===")
    print(f"  {'ext':<8} {'files':>7} {'extract':>8} {'chunked':>8} {'chunks':>8} {'avg tok':>8}")
    hidden = 0
    for r in per_type(conn):
        if not r["extracted"] and not r["chunks"]:
            hidden += 1
            continue
        print(f"  {r['ext']!s:<8} {r['files']:>7,} {r['extracted']:>8,} "
              f"{r['chunked']:>8,} {r['chunks']:>8,} {r['avg_tokens']:>8.0f}")
    if hidden:
        print(f"  (+ {hidden} file types with no extractable content: images, binaries, data)")

    print("\n=== extraction outcomes ===")
    for method, n in extraction_methods(conn):
        print(f"  {method!s:<26} {n:>7,}")
    for reason, n in skipped_reasons(conn):
        print(f"  skipped: {reason!s:<17} {n:>7,}")

    short = short_extractions(conn)
    print(f"\n=== short extractions ({len(short)}: extracted but < {SHORT_TEXT_CHARS} chars) ===")
    for fid, name, _path, method, _reason, chars in short[:cap]:
        print(f"  [{fid}] {chars:>7,} chars  {method}  {name}")
    if len(short) > cap:
        print(f"  ... and {len(short) - cap} more (--full to list all)")

    td = token_distribution(conn)
    if td["count"]:
        print("\n=== chunk token distribution ===")
        print(f"  min {td['min']}  median {td['median']}  mean {td['mean']:.0f}  "
              f"max {td['max']:,}  (oversized >2048: {td['oversized']:,})")

    gaps = content_gaps(conn)
    if gaps:
        print(f"\n=== content with no chunks ({len(gaps)}) ===")
        for fid, name, chars in gaps[:cap]:
            print(f"  [{fid}] {chars:>9,} chars  {name}")

    groups = duplicate_groups(conn)
    dup_files = sum(len(g) - 1 for g in groups)
    print(f"\n=== duplicate content groups ({len(groups)} groups, {dup_files} removable) ===")
    for g in groups[:cap]:
        print(f"  x{len(g)}  {g[0][1]}")
        for _fid, _name, path in g:
            print(f"        {path}")
    if len(groups) > cap:
        print(f"  ... and {len(groups) - cap} more groups (--full to list all, or see report.html)")

    split = split_tables(conn)
    files_hit = len({s[0] for s in split})
    print(f"\n=== tables split across chunks ({len(split)} chunks, {files_hit} files) ===")
    for fid, name, idx, opens, closes in split[:cap]:
        print(f"  [{fid}] chunk {idx}  open={opens} close={closes}  {name}")
    if len(split) > cap:
        print(f"  ... and {len(split) - cap} more (--full to list all)")


def main() -> None:
    """CLI entry point for the terminal DB health report."""
    parser = argparse.ArgumentParser(description="Print index database health.")
    parser.add_argument("--full", action="store_true", help="List all rows instead of capping")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = sqlite3.connect(db_path)
    print_report(conn, args.full)
    conn.close()


if __name__ == "__main__":
    main()
