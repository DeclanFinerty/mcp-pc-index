"""Phase 2 Step 3: generate vector embeddings for text_chunks and search them."""

from __future__ import annotations

import argparse
import json
import logging
import tomllib
from pathlib import Path

import libsql
import requests
from tqdm import tqdm

CONFIG_PATH = Path(__file__).with_name("config.toml")
EMBED_MODEL = "qwen3-embedding:4b"
EMBED_DIM = 2560
OLLAMA_URL = "http://localhost:11434/api/embed"
BATCH_SIZE = 64
INDEX_NAME = "idx_chunks_vec"

log = logging.getLogger("embed")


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


def connect(db_path: Path):
    return libsql.connect(str(db_path))


def migrate(conn) -> None:
    """Ensure text_chunks has embedding F32_BLOB(EMBED_DIM) and embedding_model columns.

    Recreates the embedding column if its declared dimension differs from EMBED_DIM,
    so switching to a model with a different vector size is a clean re-embed.
    """
    types = {r[1]: (r[2] or "") for r in conn.execute("PRAGMA table_info(text_chunks)").fetchall()}
    want = f"F32_BLOB({EMBED_DIM})"
    if "embedding" in types and want not in types["embedding"].upper().replace(" ", ""):
        conn.execute("ALTER TABLE text_chunks DROP COLUMN embedding")
        log.info("dropped embedding column (dimension changed to %d)", EMBED_DIM)
        del types["embedding"]
    if "embedding" not in types:
        conn.execute(f"ALTER TABLE text_chunks ADD COLUMN embedding {want}")
        log.info("added text_chunks.embedding %s", want)
    if "embedding_model" not in types:
        conn.execute("ALTER TABLE text_chunks ADD COLUMN embedding_model TEXT")
        log.info("added text_chunks.embedding_model")
    conn.commit()


def embed_text(text: str) -> list[float]:
    """Return the embedding vector for one text via the ollama REST API."""
    return embed_batch([text])[0]


# qwen3-embedding is asymmetric: queries carry a short instruction, documents do
# not. Applied query-side only (in search), so it needs no document re-embed.
QUERY_INSTRUCTION = "Given a search query, retrieve relevant passages that answer or relate to the query"


def embed_query(query: str) -> list[float]:
    """Embed a search query with the qwen3 instruction prefix (query-side only)."""
    return embed_batch([f"Instruct: {QUERY_INSTRUCTION}\nQuery: {query}"])[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Return embeddings for a list of texts in one ollama request."""
    resp = requests.post(OLLAMA_URL, json={"model": EMBED_MODEL, "input": texts}, timeout=300)
    resp.raise_for_status()
    return resp.json()["embeddings"]


def vec_literal(embedding: list[float]) -> str:
    """Serialize an embedding as the JSON string libsql's vector() expects."""
    return json.dumps(embedding)


def run_embed(conn) -> None:
    """Embed every chunk whose embedding IS NULL in batches, committing per batch."""
    rows = conn.execute(
        "SELECT id, chunk_text, token_count FROM text_chunks WHERE embedding IS NULL"
    ).fetchall()
    total = len(rows)
    total_tokens = sum(r[2] or 0 for r in rows)
    log.info("embedding %d chunks (%d tokens) with %s (batch %d)",
             total, total_tokens, EMBED_MODEL, BATCH_SIZE)
    if not total:
        return

    done = 0
    failed = 0
    # Bar advances by tokens, not chunks, so the rate/ETA stay honest when chunk
    # sizes vary widely (a few large code files hold most of the tokens).
    with tqdm(total=total_tokens, unit="tok", unit_scale=True, desc="embed") as bar:
        for offset in range(0, total, BATCH_SIZE):
            batch = rows[offset : offset + BATCH_SIZE]
            texts = [r[1] for r in batch]
            try:
                embeddings = embed_batch(texts)
            except Exception as e:
                log.warning("batch at %d failed (%s); retrying per-chunk", offset, e)
                embeddings = []
                for text in texts:
                    try:
                        embeddings.append(embed_text(text))
                    except Exception:
                        embeddings.append(None)
            batch_tokens = 0
            for (chunk_id, _text, token_count), embedding in zip(batch, embeddings):
                batch_tokens += token_count or 0
                if embedding is None:
                    failed += 1
                    continue
                conn.execute(
                    "UPDATE text_chunks SET embedding = vector(?), embedding_model = ? WHERE id = ?",
                    (vec_literal(embedding), EMBED_MODEL, chunk_id),
                )
                done += 1
            conn.commit()
            bar.update(batch_tokens)
            bar.set_postfix(chunks=f"{done:,}/{total:,}", failed=failed)
    log.info("embedded %d chunks (%d failed)", done, failed)


def has_vector_index(conn) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?", (INDEX_NAME,)
    ).fetchone() is not None


def build_index(conn) -> None:
    """Build the DiskANN vector index on text_chunks.embedding for fast ANN search.

    Run after embedding completes; queries then use vector_top_k(). Rebuilds
    (drop + create) so re-running after adding new embeddings gives a full index.
    """
    conn.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
    conn.execute(f"CREATE INDEX {INDEX_NAME} ON text_chunks(libsql_vector_idx(embedding))")
    conn.commit()
    log.info("built vector index %s", INDEX_NAME)


def search(conn, query: str, limit: int = 10) -> list[dict]:
    """Return the nearest chunks to a query as a list of result dicts.

    Uses the DiskANN index (vector_top_k) when it exists, else a full scan.
    Each result has: file_id, chunk_index, filename, full_path, chunk_text, distance.
    """
    q = vec_literal(embed_query(query))
    if has_vector_index(conn):
        rows = conn.execute(
            "SELECT tc.file_id, tc.chunk_index, f.filename, f.full_path, tc.chunk_text, "
            "       vector_distance_cos(tc.embedding, vector(?)) AS distance "
            f"FROM vector_top_k('{INDEX_NAME}', vector(?), ?) v "
            "JOIN text_chunks tc ON tc.id = v.id "
            "JOIN files f ON f.id = tc.file_id "
            "ORDER BY distance ASC",
            (q, q, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT tc.file_id, tc.chunk_index, f.filename, f.full_path, tc.chunk_text, "
            "       vector_distance_cos(tc.embedding, vector(?)) AS distance "
            "FROM text_chunks tc JOIN files f ON tc.file_id = f.id "
            "WHERE tc.embedding IS NOT NULL ORDER BY distance ASC LIMIT ?",
            (q, limit),
        ).fetchall()
    return [
        {"file_id": file_id, "chunk_index": chunk_index, "filename": name,
         "full_path": path, "chunk_text": text, "distance": distance}
        for file_id, chunk_index, name, path, text, distance in rows
    ]


def print_search_results(query: str, results: list[dict]) -> None:
    """Print search results in the terminal format."""
    print(f'\n=== "{query}" ===')
    for r in results:
        preview = " ".join(r["chunk_text"].split())[:140]
        print(f"  {r['distance']:.4f}  {r['filename']}\n"
              f"           {r['full_path']}\n           {preview}")


def print_stats(conn) -> None:
    """Print embedding coverage overall and by extension."""
    total = conn.execute("SELECT count(*) FROM text_chunks").fetchone()[0]
    embedded = conn.execute(
        "SELECT count(*) FROM text_chunks WHERE embedding IS NOT NULL"
    ).fetchone()[0]
    print(f"\n=== embedding stats ===\nEmbedded: {embedded:,} / {total:,} chunks")
    print("\nCoverage by extension:")
    rows = conn.execute(
        "SELECT f.extension, "
        "       sum(CASE WHEN tc.embedding IS NOT NULL THEN 1 ELSE 0 END) done, count(*) tot "
        "FROM text_chunks tc JOIN files f ON f.id = tc.file_id "
        "GROUP BY f.extension ORDER BY tot DESC LIMIT 15"
    ).fetchall()
    for ext, done, tot in rows:
        print(f"  {ext!s:<10} {done or 0:>6,} / {tot:>6,}")


def main() -> None:
    """CLI entry point for embedding and semantic search."""
    parser = argparse.ArgumentParser(description="Phase 2 embedding generation and search.")
    parser.add_argument("--search", metavar="QUERY", help="Run a semantic search")
    parser.add_argument("--build-index", action="store_true",
                        help="Build the DiskANN vector index (run once after embedding)")
    parser.add_argument("--reembed", action="store_true",
                        help="Clear all embeddings and re-embed every chunk (e.g. after a model change)")
    parser.add_argument("--stats", action="store_true", help="Print coverage stats")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = connect(db_path)
    migrate(conn)

    if args.stats:
        print_stats(conn)
    elif args.search:
        print_search_results(args.search, search(conn, args.search))
    elif args.build_index:
        build_index(conn)
    else:
        if args.reembed:
            conn.execute("UPDATE text_chunks SET embedding = NULL, embedding_model = NULL")
            conn.commit()
            log.info("cleared all embeddings for a full re-embed")
        run_embed(conn)
        print_stats(conn)


if __name__ == "__main__":
    main()
