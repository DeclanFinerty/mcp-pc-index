"""MCP server for the computer-index: search and read the file index over stdio.

Four tools (FastMCP), all read-only over the same libsql database:
  search           - semantic vector search (qwen3-embedding:4b + cosine distance)
  search_keyword   - FTS5 keyword / phrase search over extracted text (BM25-ranked)
  get_file_content - read one file by file_id: whole text, or a window of chunks
  list_files       - browse files by extension / name (no content search)

    uv run mcp dev serve.py    # interactive MCP Inspector (browser UI)
    uv run serve.py            # run over stdio for an agent host

search needs the ollama server running (it embeds the query); the other tools do
not. search_keyword builds the FTS index on first use if it is missing.
"""

from __future__ import annotations

from pathlib import Path

import requests
from mcp.server.fastmcp import FastMCP

import embed
import fts

CONFIG_PATH = Path(__file__).with_name("config.toml")
DB_PATH = embed.resolve_db_path(CONFIG_PATH, None)
MAX_TEXT_CHARS = 20_000

mcp = FastMCP("computer-index")


def _conn():
    """Open a fresh libsql connection (one per tool call — keeps calls thread-safe)."""
    return embed.connect(DB_PATH)


@mcp.tool()
def search(query: str, limit: int = 5) -> str:
    """Semantic (meaning-based) search across all indexed files.

    Use for conceptual questions where the exact wording is unknown, e.g.
    "my notes on value functions" or "that paper about cousin marriage". For an
    exact term, function name, or literal phrase, use search_keyword instead.
    Returns ranked chunks with file path, file_id, and cosine distance (lower =
    closer). Requires the ollama server to be running.
    """
    conn = _conn()
    try:
        results = embed.search(conn, query, limit)
    except requests.RequestException as e:
        return f"Semantic search unavailable — could not reach ollama to embed the query ({e})."
    finally:
        conn.close()

    if not results:
        return f'No semantic matches for "{query}".'
    out = [f'Semantic results for "{query}":']
    for r in results:
        preview = " ".join(r["chunk_text"].split())[:300]
        out.append(
            f'\n[{r["distance"]:.4f}] {r["filename"]}  (file_id={r["file_id"]}, chunk={r["chunk_index"]})\n'
            f'  {r["full_path"]}\n  {preview}'
        )
    return "\n".join(out)


def _fts_query(conn, match: str, limit: int):
    """Run the FTS MATCH; on an FTS5 syntax error retry the input as a literal phrase."""
    sql = (
        "SELECT f.id, tc.chunk_index, f.filename, f.full_path, "
        "snippet(file_fts, 0, '[', ']', ' … ', 16) AS snip "
        "FROM file_fts "
        "JOIN text_chunks tc ON tc.id = file_fts.rowid "
        "JOIN files f ON f.id = tc.file_id "
        "WHERE file_fts MATCH ? ORDER BY bm25(file_fts) LIMIT ?"
    )
    try:
        return conn.execute(sql, (match, limit)).fetchall()
    except Exception:
        phrase = '"' + match.replace('"', '""') + '"'
        return conn.execute(sql, (phrase, limit)).fetchall()


@mcp.tool()
def search_keyword(keyword: str, limit: int = 10) -> str:
    """Exact keyword / phrase search over extracted file text (FTS5, BM25-ranked).

    Use when looking for a specific term, function name, or literal phrase rather
    than a conceptual match — semantic search is weak at exact matches. Supports
    FTS5 syntax: AND / OR / NOT, "quoted phrases", and prefix* wildcards. For
    meaning-based questions use search instead. Returns files with a matching
    snippet and file_id, best matches first.
    """
    conn = _conn()
    try:
        fts.ensure(conn)
        rows = _fts_query(conn, keyword, limit)
    finally:
        conn.close()

    if not rows:
        return f'No keyword matches for "{keyword}".'
    out = [f'Keyword results for "{keyword}":']
    for fid, cidx, name, path, snip in rows:
        snip = " ".join((snip or "").split())
        out.append(f"\n{name}  (file_id={fid}, chunk={cidx})\n  {path}\n  {snip}")
    return "\n".join(out)


@mcp.tool()
def get_file_content(file_id: int, around_chunk: int = -1, radius: int = 2) -> str:
    """Read an indexed file's text by file_id (from a search result).

    Two modes:
      - around_chunk < 0 (default): the whole extracted text. Large files are
        capped — prefer a window (below) to read a specific part of a big doc.
      - around_chunk >= 0: that chunk plus `radius` chunks on each side, in order.
        This is how you expand around a specific search hit: pass the file_id and
        the chunk index the search returned to get its surrounding context.
    """
    conn = _conn()
    try:
        meta = conn.execute(
            "SELECT f.full_path, fc.extracted_text, fc.extraction_method, fc.skipped_reason "
            "FROM files f LEFT JOIN file_contents fc ON fc.file_id = f.id WHERE f.id = ?",
            (file_id,),
        ).fetchone()
        if meta is None:
            return f"No indexed file for file_id {file_id}."
        full_path, text, method, skipped = meta
        nchunks = conn.execute(
            "SELECT count(*) FROM text_chunks WHERE file_id = ?", (file_id,)
        ).fetchone()[0]

        if around_chunk >= 0:
            lo, hi = around_chunk - radius, around_chunk + radius
            rows = conn.execute(
                "SELECT chunk_index, chunk_text FROM text_chunks "
                "WHERE file_id = ? AND chunk_index BETWEEN ? AND ? ORDER BY chunk_index",
                (file_id, lo, hi),
            ).fetchall()
            if not rows:
                return (f"{full_path}\n(no chunks in range {lo}..{hi}; "
                        f"file has {nchunks} chunks, 0..{nchunks - 1})")
            body = "\n\n— — —\n\n".join(f"[chunk {i}]\n{t}" for i, t in rows)
            return f"{full_path}\n(chunks {rows[0][0]}..{rows[-1][0]} of {nchunks})\n\n{body}"
    finally:
        conn.close()

    if not text:
        return f"{full_path}\n(no text — {skipped or 'not extracted'})"
    header = f"{full_path}\n(extraction: {method}, {len(text):,} chars, {nchunks} chunks)\n"
    if len(text) > MAX_TEXT_CHARS:
        return (header + text[:MAX_TEXT_CHARS]
                + f"\n\n… [truncated — {nchunks} chunks total; call with "
                  f"around_chunk=N (0..{nchunks - 1}) to read a specific part]")
    return header + text


@mcp.tool()
def list_files(extension: str = "", name_contains: str = "", limit: int = 50) -> str:
    """Browse indexed files by metadata (not a content search).

    Filter by extension (e.g. "pdf", no leading dot) and/or name_contains (a
    substring matched anywhere in the full path — a filename or a folder). Use
    for exploration like "my PDFs under Documents" or "notebooks named train".
    Returns file_id, size, and path, largest first.
    """
    where, params = [], []
    if extension:
        where.append("extension = ?")
        params.append(extension.lower().lstrip("."))
    if name_contains:
        where.append("full_path LIKE ?")
        params.append(f"%{name_contains}%")
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    params.append(limit)

    conn = _conn()
    try:
        rows = conn.execute(
            f"SELECT id, size_bytes, full_path FROM files {clause} "
            "ORDER BY size_bytes DESC LIMIT ?",
            params,
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return "No files match those filters."
    out = [f"{len(rows)} file(s):"]
    for fid, size, path in rows:
        out.append(f"  file_id={fid}  {size / 1024:,.0f} KB  {path}")
    return "\n".join(out)


if __name__ == "__main__":
    mcp.run()
