"""Phase 2 Step 2: split extracted text into text_chunks for embedding."""

from __future__ import annotations

import argparse
import logging
import random
import re
import sqlite3
import statistics
import tomllib
from pathlib import Path

from tqdm import tqdm

CONFIG_PATH = Path(__file__).with_name("config.toml")
BATCH_SIZE = 500

TARGET_CHARS = 4000     # ~1000 tokens
OVERLAP_CHARS = 400     # ~100 tokens
MIN_CHARS = 400         # ~100 tokens
MAX_CODE_CHARS = 128000  # ~32K tokens

# Prose-like documents are chunked structurally; everything else is whole-file.
DOCUMENT_EXTS = {"md", "markdown", "rst", "tex", "adoc", "org", "txt", "pdf", "docx", "ipynb"}

HEADER_RE = re.compile(r"^#{1,6}\s", re.MULTILINE)
PARAGRAPH_RE = re.compile(r"\n\s*\n")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

log = logging.getLogger("chunk")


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
# chunking
# --------------------------------------------------------------------------- #
def split_headers(text: str) -> list[str]:
    """Split markdown text into sections, each starting at a header line."""
    starts = [m.start() for m in HEADER_RE.finditer(text)]
    if not starts:
        return [text]
    sections = []
    if starts[0] > 0:
        sections.append(text[: starts[0]])
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        sections.append(text[start:end])
    return sections


def split_words(text: str, target: int) -> list[str]:
    """Pack whitespace-separated words into <=target pieces, never splitting a word."""
    pieces: list[str] = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > target:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def atomize(text: str, target: int) -> list[str]:
    """Break text into units no larger than target: headers → paragraphs → sentences → words."""
    units: list[str] = []
    for section in split_headers(text):
        if len(section) <= target:
            units.append(section)
            continue
        for paragraph in PARAGRAPH_RE.split(section):
            if len(paragraph) <= target:
                units.append(paragraph)
                continue
            for sentence in SENTENCE_RE.split(paragraph):
                if len(sentence) <= target:
                    units.append(sentence)
                else:
                    # Over-target sentence: split below it on word boundaries,
                    # never mid-word.
                    units.extend(split_words(sentence, target))
    return [u for u in (unit.strip() for unit in units) if u]


def pack(units: list[str], target: int, overlap: int, min_size: int) -> list[str]:
    """Combine units into <=target chunks, ending each on a unit boundary.

    Overlap carries whole trailing units (never a mid-sentence character slice),
    up to `overlap` chars, so each chunk's leading overlap begins on a sentence
    (or coarser) boundary.
    """
    sep = "\n"
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        if current and current_len + len(sep) + len(unit) > target:
            chunks.append(sep.join(current))
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                if carry_len + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + len(sep)
            current = carry
            current_len = carry_len
        current.append(unit)
        current_len += len(unit) + len(sep)
    if current:
        chunks.append(sep.join(current))
    if len(chunks) >= 2 and len(chunks[-1]) < min_size:
        chunks[-2] = sep.join((chunks[-2], chunks[-1]))
        chunks.pop()
    return chunks


def chunk_text(text: str, extension: str | None) -> list[str]:
    """Return the ordered chunks for one file's extracted text."""
    if not text or not text.strip():
        return []
    if len(text) <= MIN_CHARS:
        return [text.strip()]
    if extension in DOCUMENT_EXTS:
        chunks = pack(atomize(text, TARGET_CHARS), TARGET_CHARS, OVERLAP_CHARS, MIN_CHARS)
        return chunks or [text[:MAX_CODE_CHARS]]
    return [text[:MAX_CODE_CHARS]]


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def select_files(conn: sqlite3.Connection, rechunk: bool, file_id: int | None):
    """Yield (file_id, extension, extracted_text) for files needing chunking."""
    sql = (
        "SELECT fc.file_id, f.extension, fc.extracted_text "
        "FROM file_contents fc JOIN files f ON f.id = fc.file_id "
        "WHERE fc.extracted_text IS NOT NULL"
    )
    params: list = []
    if file_id is not None:
        sql += " AND fc.file_id = ?"
        params.append(file_id)
    elif not rechunk:
        sql += " AND NOT EXISTS (SELECT 1 FROM text_chunks tc WHERE tc.file_id = fc.file_id)"
    return conn.execute(sql, params).fetchall()


def chunk_all(conn: sqlite3.Connection, rechunk: bool, file_id: int | None) -> int:
    """Chunk selected files into text_chunks. Returns the number of chunks written."""
    if file_id is not None:
        conn.execute("DELETE FROM text_chunks WHERE file_id = ?", (file_id,))
    elif rechunk:
        conn.execute("DELETE FROM text_chunks")
    conn.commit()

    files = select_files(conn, rechunk, file_id)
    log.info("Chunking %d files", len(files))

    written = 0
    batch: list[tuple] = []
    for fid, ext, text in tqdm(files, desc="chunking", unit="file"):
        for index, piece in enumerate(chunk_text(text, ext)):
            batch.append((fid, index, piece, len(piece) // 4))
            written += 1
            if len(batch) >= BATCH_SIZE:
                conn.executemany(
                    "INSERT INTO text_chunks (file_id, chunk_index, chunk_text, token_count) "
                    "VALUES (?, ?, ?, ?)",
                    batch,
                )
                conn.commit()
                batch.clear()
    if batch:
        conn.executemany(
            "INSERT INTO text_chunks (file_id, chunk_index, chunk_text, token_count) "
            "VALUES (?, ?, ?, ?)",
            batch,
        )
        conn.commit()
    log.info("Wrote %d chunks", written)
    return written


# --------------------------------------------------------------------------- #
# stats / validation
# --------------------------------------------------------------------------- #
def print_stats(conn: sqlite3.Connection) -> None:
    """Print chunk counts and the token-size distribution."""
    total = conn.execute("SELECT count(*) FROM text_chunks").fetchone()[0]
    files = conn.execute("SELECT count(DISTINCT file_id) FROM text_chunks").fetchone()[0]
    print(f"\n=== chunk stats ===\nTotal chunks: {total:,}")
    if not total:
        return
    print(f"Files chunked: {files:,}  (avg {total / files:.1f} chunks/file)")

    tokens = [r[0] for r in conn.execute("SELECT token_count FROM text_chunks")]
    print(
        f"Token count — min {min(tokens)}, median {int(statistics.median(tokens))}, "
        f"mean {statistics.mean(tokens):.0f}, max {max(tokens):,}"
    )

    print("\nTop 10 files by chunk count:")
    for name, n in conn.execute(
        "SELECT f.filename, count(*) c FROM text_chunks tc JOIN files f ON f.id = tc.file_id "
        "GROUP BY tc.file_id ORDER BY c DESC LIMIT 10"
    ):
        print(f"  {n:>6,}  {name}")


def sample_chunks(conn: sqlite3.Connection) -> None:
    """Print the first 3 chunks of a random markdown file and a random python file."""
    for ext in ("md", "py"):
        candidates = conn.execute(
            "SELECT tc.file_id, f.filename FROM text_chunks tc JOIN files f ON f.id = tc.file_id "
            "WHERE f.extension = ? GROUP BY tc.file_id HAVING count(*) >= 1",
            (ext,),
        ).fetchall()
        if not candidates:
            continue
        fid, name = random.choice(candidates)
        print(f"\n=== sample {ext} file: {name} ===")
        for idx, text, tok in conn.execute(
            "SELECT chunk_index, chunk_text, token_count FROM text_chunks "
            "WHERE file_id = ? ORDER BY chunk_index LIMIT 3",
            (fid,),
        ):
            preview = text[:280].replace("\n", " ")
            print(f"[chunk {idx} · ~{tok} tok] {preview}")


def main() -> None:
    """CLI entry point for chunking."""
    parser = argparse.ArgumentParser(description="Phase 2 chunking into text_chunks.")
    parser.add_argument("--rechunk", action="store_true", help="Delete existing chunks and redo")
    parser.add_argument("--file-id", type=int, help="Chunk a single file (for testing)")
    parser.add_argument("--stats", action="store_true", help="Print stats without processing")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = sqlite3.connect(db_path)
    if args.stats:
        print_stats(conn)
        conn.close()
        return

    chunk_all(conn, args.rechunk, args.file_id)
    print_stats(conn)
    if args.file_id is None:
        sample_chunks(conn)
    conn.close()


if __name__ == "__main__":
    main()
