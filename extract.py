"""Phase 2 Step 1: extract text from indexed files into file_contents."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import logging
import os
import re
import sqlite3
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

CONFIG_PATH = Path(__file__).with_name("config.toml")
BATCH_SIZE = 100
DATA_THRESHOLD_BYTES = 100 * 1024
BINARY_RATIO = 0.20
MIN_CONTENT_CHARS = 4  # stripped content below this can't form a token; skip as empty
TABULAR_DELIMS = (",", "\t", ";")  # delimiters that mark CSV/TSV-style data files

# Tier 2 PDF OCR (Unlimited-OCR). Requires the 'ocr' extra (torch, transformers, pymupdf, ...).
OCR_MODEL = "baidu/Unlimited-OCR"
PDF_RENDER_DPI = 150          # page -> image resolution for the OCR model
OCR_IMAGE_SIZE = 1024
OCR_BASE_SIZE = 1024
OCR_MAX_LENGTH = 32768        # drop to 16384 if VRAM is tight on very large pages
GROUNDING_DET_RE = re.compile(r"<\|det\|>.*?<\|/det\|>", re.DOTALL)
GROUNDING_REF_RE = re.compile(r"<\|ref\|>(.*?)<\|/ref\|>", re.DOTALL)
IMAGE_REF_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")  # markdown image placeholders

# The model prints each block as "<|det|>LABEL [x1,y1,x2,y2]<|/det|>CONTENT".
# Parsing the grounded output (not result.md, which flattens labels away) lets
# us map headings to markdown and drop per-page noise.
GROUNDING_BLOCK_RE = re.compile(
    r"<\|det\|>\s*(?P<label>\w+)[^<]*?<\|/det\|>(?P<body>.*?)(?=<\|det\|>|$)", re.DOTALL
)
OCR_DROP_LABELS = {"page_number", "footer", "header", "image"}  # running heads/footers, empty boxes
OCR_HEADING_LABELS = {"title"}

# Tier 1 direct-read extensions (stored lowercase, without the dot).
CODE_EXTS = set(
    "py rs go ts js tsx jsx c cpp h hpp sh bash zsh sql tcl lua r pl rb java kt "
    "swift zig nim toml yaml yml ini cfg conf makefile dockerfile cmake".split()
)
DOC_EXTS = set("md txt rst tex adoc org".split())
DATA_EXTS = set("json xml html css scss sass less graphql proto svg csv tsv psv".split())
DIRECT_READ_EXTS = CODE_EXTS | DOC_EXTS | DATA_EXTS
# Only these data types are size-gated; the rest are always extracted.
THRESHOLD_EXTS = {"csv", "tsv", "psv", "json", "xml"}
# Structured-data files skipped from the knowledge index: JSON always; CSV/TSV/PSV
# only when they look tabular (see is_data_file).
DATA_FILE_EXTS = {"json"}
TABULAR_EXTS = {"csv", "tsv", "psv"}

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


def is_empty_content(text: str | None) -> bool:
    """True when extracted text is missing, whitespace-only, or too short for a token."""
    return not text or len(text.strip()) < MIN_CONTENT_CHARS


def looks_tabular(text: str) -> bool:
    """True when the sampled lines are consistently delimited (CSV/TSV-style data)."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:30]
    if len(lines) < 5:
        return False
    for delim in TABULAR_DELIMS:
        counts = [ln.count(delim) + 1 for ln in lines]
        common = max(set(counts), key=counts.count)
        if common >= 3 and counts.count(common) >= 0.8 * len(lines):
            return True
    return False


def is_data_file(ext: str | None, text: str) -> bool:
    """True for structured-data files with no prose knowledge: JSON always, and
    CSV/TSV/PSV that are consistently delimited (regardless of size)."""
    if ext in DATA_FILE_EXTS:
        return True
    return ext in TABULAR_EXTS and looks_tabular(text)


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
    if is_data_file(ext, text):
        return None, None, "data_file"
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
    # Join on blank lines so paragraphs are real structural boundaries for the chunker.
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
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
        if reason is None and is_empty_content(text):
            text, method, reason = None, None, "empty_content"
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
        if reason is None and is_empty_content(text):
            text, method, reason = None, None, "empty_content"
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


# --------------------------------------------------------------------------- #
# Tier 2: PDFs via Unlimited-OCR
# --------------------------------------------------------------------------- #
def strip_grounding(text: str) -> str:
    """Remove <|det|> boxes, unwrap <|ref|> spans, drop <PAGE> separators and image refs."""
    text = GROUNDING_DET_RE.sub("", text)
    text = GROUNDING_REF_RE.sub(r"\1", text)
    text = text.replace("<PAGE>", "")   # the model inserts these between pages
    text = IMAGE_REF_RE.sub("", text)   # ![](images/page_0_0.jpg) point at temp files
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def render_pdf_to_images(pdf_path: str, out_dir: str) -> list[str]:
    """Render each PDF page to a PNG (via pymupdf) and return the image paths in order."""
    import fitz  # pymupdf

    doc = fitz.open(pdf_path)
    images = []
    try:
        for i in range(len(doc)):
            pix = doc.load_page(i).get_pixmap(dpi=PDF_RENDER_DPI)
            img_path = os.path.join(out_dir, f"page_{i:04d}.png")
            pix.save(img_path)
            images.append(img_path)
    finally:
        doc.close()
    return images


def load_ocr_model():
    """Load the Unlimited-OCR model and tokenizer onto the GPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(OCR_MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        OCR_MODEL, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16
    ).eval().cuda()
    return model, tokenizer


def grounded_to_markdown(raw: str) -> str:
    """Build clean markdown from the model's grounded output.

    Maps title blocks to markdown headings, drops per-page noise (running
    headers, footers, page numbers, empty image boxes), keeps text, equations
    and captions. Falls back to strip_grounding when no grounded blocks appear.
    """
    blocks = list(GROUNDING_BLOCK_RE.finditer(raw))
    if not blocks:
        return strip_grounding(raw)
    parts = []
    for m in blocks:
        label = m.group("label").lower()
        body = m.group("body").strip()
        if not body or label in OCR_DROP_LABELS:
            continue
        parts.append(f"## {body}" if label in OCR_HEADING_LABELS else body)
    return strip_grounding("\n\n".join(parts))


def ocr_page(model, tokenizer, image_path: str, scratch: str) -> str:
    """OCR one page image and return clean markdown.

    infer() returns None and prints the grounded text to stdout, so we capture
    stdout and parse it. save_results=False skips the per-page result.md/jpg
    writes we no longer read.
    """
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        model.infer(
            tokenizer,
            prompt="<image>document parsing.",
            image_file=image_path,
            output_path=scratch,
            base_size=OCR_BASE_SIZE, image_size=OCR_IMAGE_SIZE, crop_mode=False,
            max_length=OCR_MAX_LENGTH,
            no_repeat_ngram_size=35, ngram_window=128,
            save_results=False,
        )
    return grounded_to_markdown(buf.getvalue())


def ocr_pdf(model, tokenizer, pdf_path: str) -> str | None:
    """OCR one PDF to markdown, one page per infer() call.

    Per-page inference keeps peak VRAM flat regardless of page count; the
    multi-page single-pass path OOM'd on the 8 GB card even for short PDFs.
    """
    with tempfile.TemporaryDirectory() as tmp:
        images = render_pdf_to_images(pdf_path, tmp)
        if not images:
            return None
        parts = [ocr_page(model, tokenizer, image, tmp) for image in images]
        text = "\n\n".join(p for p in parts if p)
        return text or None


def run_tier2(conn: sqlite3.Connection, run_id: int, reextract: bool, dry_run: bool) -> None:
    """Extract PDF text via Unlimited-OCR into file_contents. No fallback: failures are recorded."""
    sql = (
        "SELECT f.id, f.full_path FROM files f "
        "LEFT JOIN file_contents fc ON fc.file_id = f.id "
        "WHERE f.scour_run_id = ? AND f.extension = 'pdf'"
    )
    if not reextract:
        sql += " AND fc.file_id IS NULL"
    rows = conn.execute(sql, (run_id,)).fetchall()
    log.info("Tier 2: %d PDF(s)", len(rows))
    if dry_run:
        print(f"  dry-run: {len(rows):,} PDFs would be OCR'd")
        return
    if not rows:
        return

    # Set before the first torch import so the CUDA allocator picks it up:
    # expandable segments cut fragmentation OOMs on the 8 GB card.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        import torch
    except ImportError as e:
        log.warning("Tier 2 (PDF OCR) needs the 'ocr' extra (uv sync --extra ocr): %s", e)
        return

    model, tokenizer = load_ocr_model()
    extracted = failed = 0
    try:
        for file_id, path in tqdm(rows, desc="extract tier2 (OCR)", unit="pdf"):
            try:
                text = ocr_pdf(model, tokenizer, path)
                if text:
                    method, reason = "unlimited_ocr", None
                    extracted += 1
                else:
                    text, method, reason = None, "ocr_failed", "empty_ocr_output"
                    failed += 1
            except Exception as e:
                text, method, reason = None, "ocr_failed", f"ocr_error: {e}"
                failed += 1
                log.warning("OCR failed on %s: %s", os.path.basename(path), e)
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None
            conn.execute(INSERT_SQL, (file_id, text, content_hash, method, reason, now_iso()))
            conn.commit()                 # per-file: PDFs are large, don't lose progress
            torch.cuda.empty_cache()      # return freed VRAM to the allocator between docs
    finally:
        del model
        torch.cuda.empty_cache()
    log.info("Tier 2 done: %d extracted, %d failed", extracted, failed)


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
        elif tier == 2:
            run_tier2(conn, run_id, args.reextract, args.dry_run)
        elif tier == 3:
            run_tier3(conn, run_id, args.reextract, args.dry_run)

    conn.close()


if __name__ == "__main__":
    main()
