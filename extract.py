"""Phase 2 Step 1: extract text from indexed files into file_contents."""

from __future__ import annotations

import argparse
import hashlib
import logging
import sqlite3
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

CONFIG_PATH = Path(__file__).with_name("config.toml")
BATCH_SIZE = 100
DATA_THRESHOLD_BYTES = 100 * 1024
BINARY_RATIO = 0.20

# Tier 1 direct-read extensions (stored lowercase, without the dot).
CODE_EXTS = set(
    "py rs go ts js tsx jsx c cpp h hpp sh bash zsh sql tcl lua r pl rb java kt "
    "swift zig nim toml yaml yml ini cfg conf makefile dockerfile cmake".split()
)
DOC_EXTS = set("md txt rst tex adoc org log".split())
DATA_EXTS = set("json xml html css scss sass less graphql proto svg csv tsv".split())
DIRECT_READ_EXTS = CODE_EXTS | DOC_EXTS | DATA_EXTS
# Only these data types are size-gated; the rest are always extracted.
THRESHOLD_EXTS = {"csv", "tsv", "json", "xml"}

# Tier 3 structured-document extensions handled by dedicated parsers.
STRUCTURED_EXTS = {"docx", "ipynb"}

INSERT_SQL = """
INSERT OR REPLACE INTO file_contents
    (file_id, extracted_text, content_hash, extraction_method, skipped_reason, extracted_at)
VALUES (?, ?, ?, ?, ?, ?)
"""

log = logging.getLogger("extract")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def ensure_content_schema(conn: sqlite3.Connection) -> None:
    """Add file_contents.skipped_reason to pre-Phase-2 databases if missing."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(file_contents)")}
    if "skipped_reason" not in cols:
        conn.execute("ALTER TABLE file_contents ADD COLUMN skipped_reason TEXT")
        conn.commit()


def latest_run_id(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT max(id) FROM scour_runs").fetchone()
    if row is None or row[0] is None:
        raise SystemExit("no scour runs in the database (run scour.py first)")
    return row[0]


def is_binary(text: str) -> bool:
    """True when more than BINARY_RATIO of characters are non-text."""
    if not text:
        return False
    nontext = sum(
        1 for ch in text
        if ch == "�" or ord(ch) == 0 or (ord(ch) < 32 and ch not in "\n\r\t")
    )
    return nontext / len(text) > BINARY_RATIO


def extract_direct(path: str, ext: str, size_bytes: int) -> tuple[str | None, str | None, str | None]:
    """Return (text, method, skipped_reason) for one direct-read file."""
    if ext in THRESHOLD_EXTS and size_bytes > DATA_THRESHOLD_BYTES:
        return None, None, "data_file_exceeds_threshold"
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None, None, "file_not_found"
    except PermissionError:
        return None, None, "permission_denied"
    except (IsADirectoryError, OSError) as e:
        return None, None, f"read_error: {e}"
    if is_binary(text):
        return None, None, "binary_detected"
    return text, "direct_read", None


def extract_docx(path: str) -> tuple[str | None, str | None, str | None]:
    """Extract concatenated paragraph text from a .docx file."""
    import docx

    try:
        document = docx.Document(path)
    except FileNotFoundError:
        return None, None, "file_not_found"
    except PermissionError:
        return None, None, "permission_denied"
    except Exception as e:
        return None, None, f"docx_error: {e}"
    text = "\n".join(p.text for p in document.paragraphs)
    return text, "python_docx", None


def extract_ipynb(path: str) -> tuple[str | None, str | None, str | None]:
    """Extract markdown and code cell source from a Jupyter notebook."""
    import nbformat

    try:
        nb = nbformat.read(path, as_version=4)
    except FileNotFoundError:
        return None, None, "file_not_found"
    except PermissionError:
        return None, None, "permission_denied"
    except Exception as e:
        return None, None, f"ipynb_error: {e}"
    parts = []
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            parts.append(cell.source)
        elif cell.cell_type == "code":
            parts.append(f"```\n{cell.source}\n```")
    return "\n\n".join(parts), "nbformat", None


def extract_structured(path: str, ext: str) -> tuple[str | None, str | None, str | None]:
    """Dispatch a Tier 3 file to its parser by extension."""
    if ext == "docx":
        return extract_docx(path)
    if ext == "ipynb":
        return extract_ipynb(path)
    return None, None, f"unsupported_structured_type: {ext}"


def select_tier1(conn: sqlite3.Connection, run_id: int, reextract: bool):
    """Yield (file_id, full_path, extension, size_bytes) for Tier 1 candidates."""
    placeholders = ",".join("?" * len(DIRECT_READ_EXTS))
    sql = (
        "SELECT f.id, f.full_path, f.extension, f.size_bytes "
        "FROM files f LEFT JOIN file_contents fc ON fc.file_id = f.id "
        f"WHERE f.scour_run_id = ? AND f.extension IN ({placeholders})"
    )
    params = [run_id, *sorted(DIRECT_READ_EXTS)]
    if not reextract:
        sql += " AND fc.file_id IS NULL"
    return conn.execute(sql, params)


def run_tier1(conn: sqlite3.Connection, run_id: int, reextract: bool, dry_run: bool) -> None:
    """Extract Tier 1 (direct-read) files into file_contents."""
    rows = select_tier1(conn, run_id, reextract).fetchall()
    log.info("Tier 1: %d candidate files", len(rows))

    if dry_run:
        by_ext: dict[str, int] = {}
        for _, _, ext, _ in rows:
            by_ext[ext] = by_ext.get(ext, 0) + 1
        for ext, n in sorted(by_ext.items(), key=lambda kv: -kv[1]):
            print(f"  {ext:<12} {n:>6,}")
        print(f"  dry-run: {len(rows):,} files would be extracted")
        return

    counts = {"extracted": 0}
    batch: list[tuple] = []
    for file_id, path, ext, size in tqdm(rows, desc="extract tier1", unit="file"):
        text, method, reason = extract_direct(path, ext, size)
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
        else:
            counts["extracted"] += 1
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
        batch.append((file_id, text, content_hash, method, reason, now_iso()))
        if len(batch) >= BATCH_SIZE:
            conn.executemany(INSERT_SQL, batch)
            conn.commit()
            batch.clear()
    if batch:
        conn.executemany(INSERT_SQL, batch)
        conn.commit()

    log.info(
        "Tier 1 done: %d extracted, %d skipped",
        counts["extracted"],
        sum(v for k, v in counts.items() if k != "extracted"),
    )
    for reason, n in sorted(counts.items()):
        if reason != "extracted":
            log.info("  skipped %s: %d", reason, n)


def run_tier3(conn: sqlite3.Connection, run_id: int, reextract: bool, dry_run: bool) -> None:
    """Extract Tier 3 (structured document) files into file_contents."""
    placeholders = ",".join("?" * len(STRUCTURED_EXTS))
    sql = (
        "SELECT f.id, f.full_path, f.extension "
        "FROM files f LEFT JOIN file_contents fc ON fc.file_id = f.id "
        f"WHERE f.scour_run_id = ? AND f.extension IN ({placeholders})"
    )
    params = [run_id, *sorted(STRUCTURED_EXTS)]
    if not reextract:
        sql += " AND fc.file_id IS NULL"
    rows = conn.execute(sql, params).fetchall()
    log.info("Tier 3: %d candidate files", len(rows))

    if dry_run:
        by_ext: dict[str, int] = {}
        for _, _, ext in rows:
            by_ext[ext] = by_ext.get(ext, 0) + 1
        for ext, n in sorted(by_ext.items()):
            print(f"  {ext:<12} {n:>6,}")
        print(f"  dry-run: {len(rows):,} structured files would be extracted")
        return

    counts = {"extracted": 0}
    batch: list[tuple] = []
    for file_id, path, ext in tqdm(rows, desc="extract tier3", unit="file"):
        text, method, reason = extract_structured(path, ext)
        counts["extracted" if not reason else reason] = (
            counts.get("extracted" if not reason else reason, 0) + 1
        )
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
        batch.append((file_id, text, content_hash, method, reason, now_iso()))
        if len(batch) >= BATCH_SIZE:
            conn.executemany(INSERT_SQL, batch)
            conn.commit()
            batch.clear()
    if batch:
        conn.executemany(INSERT_SQL, batch)
        conn.commit()

    extracted = counts.pop("extracted", 0)
    log.info("Tier 3 done: %d extracted, %d skipped", extracted, sum(counts.values()))
    for reason, n in sorted(counts.items()):
        log.info("  skipped %s: %d", reason, n)


def validate_tier1(conn: sqlite3.Connection, run_id: int) -> None:
    """Print Tier 1 validation summary."""
    q = conn.execute
    total_scour = q("SELECT count(*) FROM files WHERE scour_run_id = ?", (run_id,)).fetchone()[0]
    extracted = q(
        "SELECT count(*) FROM file_contents WHERE extracted_text IS NOT NULL"
    ).fetchone()[0]
    print(f"\n=== Tier 1 validation ===")
    print(f"Files with extracted text: {extracted:,} / {total_scour:,} in scour run {run_id}")

    print("\nCoverage by extension (extracted / total in run):")
    placeholders = ",".join("?" * len(DIRECT_READ_EXTS))
    rows = q(
        f"SELECT f.extension, count(*) total, "
        f"       sum(CASE WHEN fc.extracted_text IS NOT NULL THEN 1 ELSE 0 END) done "
        f"FROM files f LEFT JOIN file_contents fc ON fc.file_id = f.id "
        f"WHERE f.scour_run_id = ? AND f.extension IN ({placeholders}) "
        f"GROUP BY f.extension ORDER BY total DESC LIMIT 15",
        [run_id, *sorted(DIRECT_READ_EXTS)],
    ).fetchall()
    for ext, total, done in rows:
        print(f"  {ext:<10} {done or 0:>6,} / {total:>6,}")

    print("\nLargest extracted texts:")
    for name, chars in q(
        "SELECT f.filename, length(fc.extracted_text) c "
        "FROM file_contents fc JOIN files f ON f.id = fc.file_id "
        "WHERE fc.extracted_text IS NOT NULL ORDER BY c DESC LIMIT 10"
    ):
        print(f"  {chars:>9,} chars  {name}")

    print("\nSkipped by reason:")
    skipped = q(
        "SELECT skipped_reason, count(*) c FROM file_contents "
        "WHERE skipped_reason IS NOT NULL GROUP BY skipped_reason ORDER BY c DESC"
    ).fetchall()
    if not skipped:
        print("  (none)")
    for reason, n in skipped:
        print(f"  {n:>6,}  {reason}")


def main() -> None:
    """CLI entry point for text extraction."""
    parser = argparse.ArgumentParser(description="Phase 2 text extraction into file_contents.")
    parser.add_argument("--tier", type=int, choices=(1, 2, 3), help="Run one tier only")
    parser.add_argument("--reextract", action="store_true", help="Re-extract files that already have a row")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be extracted")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = sqlite3.connect(db_path)
    ensure_content_schema(conn)
    run_id = latest_run_id(conn)

    tiers = [args.tier] if args.tier else [1, 2, 3]
    for tier in tiers:
        if tier == 1:
            run_tier1(conn, run_id, args.reextract, args.dry_run)
            if not args.dry_run:
                validate_tier1(conn, run_id)
        elif tier == 3:
            run_tier3(conn, run_id, args.reextract, args.dry_run)
        else:
            log.warning("Tier %d (PDF OCR) not implemented yet", tier)

    conn.close()


if __name__ == "__main__":
    main()
