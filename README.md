# Computer Index

A personal file-indexing system for `/home/Declan/`. It builds a SQLite/libSQL
database that catalogs every file with filesystem metadata, extracts text
content, chunks it, and generates vector embeddings for semantic search.

The pipeline runs in phases. Every script is standalone, re-runnable, and reads
its settings from `config.toml`.

```
scour  →  extract  →  chunk  →  embed
(metadata) (text)   (splits)  (vectors + search)
```

## Requirements

- **Python 3.14**, managed by [uv](https://docs.astral.sh/uv/)
- **ollama** with the embedding model pulled (Phase 2, Step 3 only)
- **NVIDIA GPU** (RTX 4060, 8 GB VRAM) for embeddings and PDF OCR

## Setup

```bash
uv sync                              # create the venv and install dependencies
ollama pull qwen3-embedding:4b       # embedding model (~2.5 GB), for embed.py
```

## Configuration

All paths and exclusions live in `config.toml`:

- `root_path` — directory to index (default `/home/Declan`)
- `db_path` — database file (default `computer_index.db`)
- `exclude_dirs.names` / `exclude_dirs.paths` — directories the scour skips

`schema.sql` is the DDL reference for the four tables (`scour_runs`, `files`,
`file_contents`, `text_chunks`).

---

## Phase 1 — Scour (filesystem metadata)

`scour.py` walks `root_path` with `os.scandir`, skips excluded/inaccessible
directories, and records one metadata row per file into `files`. No file
contents are read here.

```bash
uv run scour.py                          # scan config root_path into computer_index.db
uv run scour.py --root /some/project     # scan a different directory (testing)
uv run scour.py --db /tmp/test.db        # write to a throwaway db (testing)
```

Prints a validation summary (counts by extension, depth, largest files).

### Report (optional)

`report.py` generates a self-contained `report.html` dashboard (Plotly) from the
latest scour run — treemap of disk usage, extension/depth/age breakdowns,
largest files.

```bash
uv run report.py                         # writes report.html
uv run report.py --db /tmp/test.db       # report on a different db
```

---

## Phase 2 — Text → Chunks → Embeddings

### Step 1 — Extract (`extract.py`)

Reads eligible files from the latest scour run and writes text into
`file_contents`. Three tiers:

- **Tier 1 — direct read:** code, document, and config/data files read as UTF-8.
  Data files (csv/tsv/json/xml) over 100 KB are recorded but not stored.
- **Tier 2 — PDFs:** Unlimited-OCR to structured markdown. *(not yet implemented — needs the separate GPU OCR stack)*
- **Tier 3 — structured docs:** `.docx` (python-docx), `.ipynb` (nbformat).

```bash
uv run extract.py                        # all implemented tiers
uv run extract.py --tier 1               # direct-read files only
uv run extract.py --tier 3               # structured docs only
uv run extract.py --dry-run              # show what would be extracted
uv run extract.py --reextract            # re-extract files that already have a row
```

Prints extraction coverage by extension and files skipped by reason.

### Step 2 — Chunk (`chunk.py`)

Splits `file_contents` text into `text_chunks`. Prose/markdown is split
structurally (headers → paragraphs → sentences, ~2000-char target with overlap);
code and config/data files are stored whole (truncated at 128K chars).

```bash
uv run chunk.py                          # chunk everything not yet chunked
uv run chunk.py --stats                  # print chunk stats, no processing
uv run chunk.py --rechunk                # delete all chunks and redo
uv run chunk.py --file-id 12345          # chunk one file (testing)
```

Prints total chunks, per-file averages, token distribution, and sample chunks.

### Step 3 — Embed (`embed.py`)

Generates a `qwen3-embedding:4b` vector (2560 dims) for each chunk via ollama,
using libsql for the vector column. Requires the ollama server running:

```bash
ollama serve                             # in a separate terminal
```

```bash
uv run embed.py                          # embed all chunks with a NULL embedding
uv run embed.py --stats                  # embedding coverage
uv run embed.py --search "reinforcement learning policy gradient"
```

`embed.py` migrates the database to libsql and adds the `embedding` /
`embedding_model` columns on first run. Switching models (dimension change)
recreates the `embedding` column, so re-run `embed.py` to re-embed.

> The 4B embedder (~2.5 GB) and the Phase-2 PDF OCR model (~6 GB) do not both fit
> in 8 GB VRAM — stop ollama before running OCR.

---

## Database schema

Four tables (`schema.sql`):

| table | populated by | holds |
|-------|--------------|-------|
| `scour_runs` | scour | one row per scan (root, timing, counts, status) |
| `files` | scour | filesystem metadata, one row per path |
| `file_contents` | extract | extracted text or skip reason, one row per file |
| `text_chunks` | chunk / embed | text chunks + embedding vectors |

## Status

- **Phase 1 (scour):** complete
- **Phase 2:** Tier 1 + Tier 3 extraction done · chunking done · embeddings
  (4B) in progress · Tier 2 PDF OCR pending
- **Phase 3 (MCP server / agent access):** not started
