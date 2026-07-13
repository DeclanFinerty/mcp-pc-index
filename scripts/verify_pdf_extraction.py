"""Check that OCR'd PDFs captured their full text.

Compares each PDF's stored file_contents.extracted_text against the PDF's own
embedded text layer (via pdfplumber). PDFs with a text layer get a word-coverage
ratio; scanned PDFs (no text layer) can only be eyeballed, so their stored text
is printed.

    uv run scripts/verify_pdf_extraction.py                 # summary of all OCR'd PDFs
    uv run scripts/verify_pdf_extraction.py --file-id 32    # detail for one file
    uv run scripts/verify_pdf_extraction.py --name Coursera # detail by filename substring
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import tomllib
from pathlib import Path

import pdfplumber

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"
WORD_RE = re.compile(r"[A-Za-z0-9]+")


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


def pdf_text_layer(path: str) -> tuple[int, str]:
    """Return (page_count, concatenated embedded text) from the PDF's own text layer."""
    parts = []
    with pdfplumber.open(path) as pdf:
        pages = pdf.pages
        for page in pages:
            parts.append(page.extract_text() or "")
        return len(pages), "\n".join(parts)


def word_coverage(reference: str, candidate: str) -> float:
    """Fraction of distinct reference words that also appear in candidate."""
    ref = {w.lower() for w in WORD_RE.findall(reference)}
    if not ref:
        return 1.0
    cand = {w.lower() for w in WORD_RE.findall(candidate)}
    return len(ref & cand) / len(ref)


def fetch(conn: sqlite3.Connection, file_id: int | None, name: str | None):
    """Return matching (id, full_path, filename, method, reason, text) rows."""
    sql = (
        "SELECT f.id, f.full_path, f.filename, fc.extraction_method, "
        "       fc.skipped_reason, fc.extracted_text "
        "FROM files f JOIN file_contents fc ON fc.file_id = f.id "
        "WHERE f.extension = 'pdf'"
    )
    params: list = []
    if file_id is not None:
        sql += " AND f.id = ?"
        params.append(file_id)
    elif name:
        sql += " AND f.filename LIKE ?"
        params.append(f"%{name}%")
    sql += " ORDER BY f.id"
    return conn.execute(sql, params).fetchall()


def report_one(row) -> None:
    """Print a full comparison for a single PDF."""
    file_id, path, filename, method, reason, stored = row
    stored = stored or ""
    print(f"\n=== [{file_id}] {filename} ===")
    print(f"path:   {path}")
    print(f"method: {method}   skipped_reason: {reason}")
    if not Path(path).exists():
        print("!! file missing on disk — cannot compare")
        return
    try:
        pages, layer = pdf_text_layer(path)
    except Exception as e:
        print(f"!! pdfplumber failed: {e}")
        return
    print(f"pages:  {pages}")
    print(f"stored OCR chars:    {len(stored):,}")
    print(f"text-layer chars:    {len(layer):,}")
    if len(layer.strip()) < 20:
        print("no usable text layer (scanned PDF) — coverage can't be computed; "
              "inspect the stored text below by eye.")
    else:
        cov = word_coverage(layer, stored)
        flag = "OK" if cov >= 0.9 else "LOW" if cov >= 0.6 else "POOR"
        print(f"word coverage (layer words found in OCR): {cov:.1%}  [{flag}]")
        missing = sorted(
            {w.lower() for w in WORD_RE.findall(layer)}
            - {w.lower() for w in WORD_RE.findall(stored)}
        )
        if missing:
            print(f"sample of {min(len(missing), 20)} layer words absent from OCR: "
                  f"{', '.join(missing[:20])}")
    print("\n--- stored OCR text (first 1200 chars) ---")
    print(stored[:1200])


def report_summary(rows) -> None:
    """Print a one-line-per-PDF coverage table across all OCR'd PDFs."""
    print(f"\n=== {len(rows)} PDF(s) with extracted content ===")
    print(f"{'id':>4}  {'pages':>5}  {'stored':>9}  {'layer':>9}  {'cov':>6}  file")
    for file_id, path, filename, method, reason, stored in rows:
        stored = stored or ""
        if not Path(path).exists():
            print(f"{file_id:>4}  {'?':>5}  {len(stored):>9,}  {'MISSING':>9}  {'-':>6}  {filename}")
            continue
        try:
            pages, layer = pdf_text_layer(path)
        except Exception:
            print(f"{file_id:>4}  {'ERR':>5}  {len(stored):>9,}  {'ERR':>9}  {'-':>6}  {filename}")
            continue
        if len(layer.strip()) < 20:
            cov_s = "scan"
        else:
            cov_s = f"{word_coverage(layer, stored):.0%}"
        print(f"{file_id:>4}  {pages:>5}  {len(stored):>9,}  {len(layer):>9,}  {cov_s:>6}  {filename}")


def main() -> None:
    """CLI entry point for PDF extraction verification."""
    parser = argparse.ArgumentParser(description="Verify OCR'd PDF text completeness.")
    parser.add_argument("--file-id", type=int, help="Inspect one file by id")
    parser.add_argument("--name", help="Inspect files whose filename contains this substring")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    rows = fetch(conn, args.file_id, args.name)
    if not rows:
        raise SystemExit("no matching PDF rows in file_contents")

    if args.file_id is not None or args.name:
        for row in rows:
            report_one(row)
    else:
        report_summary(rows)
    conn.close()


if __name__ == "__main__":
    main()
