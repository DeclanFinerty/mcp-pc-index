-- schema.sql — DDL reference for computer_index.db
-- Phase 1 populates scour_runs and files. Phase 2 populates file_contents and text_chunks.
-- Phase 3 adds the file_fts keyword index (built by fts.py) for the MCP server.
-- Indexes are created by scour.py after the bulk insert, not here.

CREATE TABLE IF NOT EXISTS scour_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_path TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    file_count INTEGER DEFAULT 0,
    skipped_dirs INTEGER DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running'
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scour_run_id INTEGER NOT NULL REFERENCES scour_runs(id),
    full_path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    extension TEXT,
    size_bytes INTEGER NOT NULL,
    created_at TEXT,
    modified_at TEXT,
    parent_dir TEXT NOT NULL,
    depth INTEGER NOT NULL,
    FOREIGN KEY (scour_run_id) REFERENCES scour_runs(id)
);

CREATE TABLE IF NOT EXISTS file_contents (
    file_id INTEGER PRIMARY KEY REFERENCES files(id),
    extracted_text TEXT,               -- NULL if skipped
    content_hash TEXT,                 -- SHA-256 of extracted text
    extraction_method TEXT,            -- direct_read, unlimited_ocr, ocr_failed, python_docx, nbformat
    skipped_reason TEXT,               -- NULL if extracted; else reason for no text
    extracted_at TEXT
);

CREATE TABLE IF NOT EXISTS text_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL REFERENCES files(id),
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    token_count INTEGER,
    -- embed.py (Phase 2 Step 3, libsql) adds two columns:
    --   embedding       F32_BLOB(2560)  -- qwen3-embedding:4b vector
    --   embedding_model TEXT            -- model that produced the vector
    FOREIGN KEY (file_id) REFERENCES files(id)
);

-- Phase 3 — keyword index for the MCP server (fts.py).
-- External-content FTS5 mirror of text_chunks.chunk_text; its rowid is the chunk
-- id, so matches join chunk -> file. Indexing chunks (not whole files) keeps the
-- keyword index aligned with semantic search — dropped duplicate / data-file
-- chunks aren't indexed. Rebuilt from text_chunks on demand (no triggers) — run
-- fts.py after any stage that changes text_chunks.
CREATE VIRTUAL TABLE IF NOT EXISTS file_fts USING fts5(
    chunk_text,
    content='text_chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);
