-- schema.sql — DDL reference for computer_index.db
-- Phase 1 populates scour_runs and files. Phase 2 populates file_contents and text_chunks.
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
    extracted_text TEXT,
    content_hash TEXT,
    extraction_method TEXT,
    extracted_at TEXT
);

CREATE TABLE IF NOT EXISTS text_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL REFERENCES files(id),
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    token_count INTEGER,
    FOREIGN KEY (file_id) REFERENCES files(id)
);
