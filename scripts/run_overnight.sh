#!/usr/bin/env bash
# Overnight Phase 2 pipeline: Tier 2 OCR -> chunk -> embed -> build index.
# Runs each step in order, stops on the first failure, and tees all output to a
# timestamped log. Keep `ollama serve` running before starting (idle ollama holds
# no VRAM; it loads the embed model only at the embed step, after OCR frees the GPU).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

LOG="$PROJECT_DIR/overnight_$(date +%Y%m%d_%H%M).log"
OLLAMA_URL="http://localhost:11434/api/tags"

say() { printf '\n=== %s | %s ===\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$LOG"; }

say "start — logging to $LOG"

say "step 1/4: Tier 2 PDF OCR (incremental — resumable; re-run to continue after a stop)"
uv run --extra ocr extract.py --tier 2 2>&1 | tee -a "$LOG"

say "step 2/4: chunk new OCR content"
uv run chunk.py 2>&1 | tee -a "$LOG"

say "step 3/4: check ollama is reachable before embedding"
if ! curl -sf --max-time 5 "$OLLAMA_URL" >/dev/null; then
    say "ERROR: ollama not reachable at $OLLAMA_URL — start 'ollama serve' and re-run embed"
    exit 1
fi
say "ollama is up"

say "step 3.5/4: embed new chunks"
uv run embed.py 2>&1 | tee -a "$LOG"

say "step 4/4: build DiskANN vector index"
uv run embed.py --build-index 2>&1 | tee -a "$LOG"

say "done — full log at $LOG"
