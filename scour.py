"""Phase 1: filesystem scour. Indexes file metadata under a root into SQLite."""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import time
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
CONFIG_PATH = Path(__file__).with_name("config.toml")
BATCH_SIZE = 1000

INSERT_SQL = """
INSERT OR IGNORE INTO files
    (scour_run_id, full_path, filename, extension,
     size_bytes, created_at, modified_at, parent_dir, depth)
VALUES
    (:scour_run_id, :full_path, :filename, :extension,
     :size_bytes, :created_at, :modified_at, :parent_dir, :depth)
"""

INDEX_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_files_extension ON files(extension)",
    "CREATE INDEX IF NOT EXISTS idx_files_parent_dir ON files(parent_dir)",
    "CREATE INDEX IF NOT EXISTS idx_files_scour_run ON files(scour_run_id)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_file ON text_chunks(file_id)",
]

log = logging.getLogger("scour")


@dataclass(frozen=True)
class ScourConfig:
    root_path: Path
    db_path: Path
    exclude_dir_names: set[str]
    exclude_paths: set[str]


def iso(ts: float) -> str:
    """Format a Unix timestamp as an ISO 8601 UTC string."""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def now_iso() -> str:
    """Current time as an ISO 8601 UTC string."""
    return datetime.now(timezone.utc).isoformat()


def load_config(
    config_path: Path = CONFIG_PATH,
    root_override: str | None = None,
    db_override: str | None = None,
) -> ScourConfig:
    """Read config.toml, resolve paths, and validate the scour root exists."""
    with open(config_path, "rb") as f:
        data = tomllib.load(f)
    scour = data["scour"]

    root_path = Path(root_override or scour["root_path"]).expanduser().resolve()
    if not root_path.is_dir():
        raise SystemExit(f"root_path is not a directory: {root_path}")

    # --db overrides config; a relative override resolves against the current directory,
    # a relative config value against the config file's directory.
    if db_override:
        db_path = Path(db_override).expanduser().resolve()
    else:
        db_path = Path(scour["db_path"])
        if not db_path.is_absolute():
            db_path = config_path.parent / db_path

    exclude = scour.get("exclude_dirs", {})
    return ScourConfig(
        root_path=root_path,
        db_path=db_path,
        exclude_dir_names=set(exclude.get("names", [])),
        exclude_paths=set(exclude.get("paths", [])),
    )


def ensure_schema(db_path: Path) -> sqlite3.Connection:
    """Open the database, enable WAL, and apply schema.sql. Indexes come after bulk load."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA_PATH.read_text())
    conn.commit()
    return conn


def walk_files(
    root: Path,
    exclude_names: set[str],
    exclude_paths: set[str],
    stats: dict[str, int],
):
    """Yield non-symlink files under root, skipping excluded dirs. Counts skips in stats."""
    yield from _walk(root, root, exclude_names, exclude_paths, stats)


def _walk(
    current: Path,
    root: Path,
    exclude_names: set[str],
    exclude_paths: set[str],
    stats: dict[str, int],
):
    # exclude_paths is matched relative to the original scour root, so root stays fixed
    # while current descends. Directories that raise on scandir are logged and skipped.
    try:
        entries = os.scandir(current)
    except (PermissionError, OSError) as e:
        log.warning("cannot scan %s: %s", current, e)
        stats["skipped_dirs"] += 1
        return
    with entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name in exclude_names:
                        stats["skipped_dirs"] += 1
                        continue
                    if os.path.relpath(entry.path, root) in exclude_paths:
                        stats["skipped_dirs"] += 1
                        continue
                    if entry.is_symlink():
                        continue
                    yield from _walk(Path(entry.path), root, exclude_names, exclude_paths, stats)
                elif entry.is_file(follow_symlinks=False):
                    if entry.is_symlink():
                        continue
                    yield entry
            except OSError as e:
                log.warning("cannot access %s: %s", entry.path, e)
                continue


def parse_entry(entry: os.DirEntry, root: Path) -> dict | None:
    """Extract filesystem metadata for one file. Returns None if it vanished before stat."""
    try:
        st = entry.stat(follow_symlinks=False)
    except OSError as e:
        log.warning("cannot stat %s: %s", entry.path, e)
        return None

    # Extension: lowercase, without the dot; None when the name has no suffix.
    suffix = Path(entry.name).suffix
    extension = suffix[1:].lower() if suffix else None
    # Depth relative to the scour root: a file directly in root is depth 0.
    depth = len(Path(entry.path).relative_to(root).parts) - 1

    return {
        "full_path": str(entry.path),
        "filename": entry.name,
        "extension": extension,
        "size_bytes": st.st_size,
        "created_at": iso(st.st_ctime),
        "modified_at": iso(st.st_mtime),
        "parent_dir": str(Path(entry.path).parent),
        "depth": depth,
    }


def insert_batch(conn: sqlite3.Connection, batch: list[dict], scour_run_id: int) -> None:
    """Insert one batch of parsed files, ignoring rows whose full_path already exists."""
    rows = [{**rec, "scour_run_id": scour_run_id} for rec in batch]
    conn.executemany(INSERT_SQL, rows)
    conn.commit()


def create_indexes(conn: sqlite3.Connection) -> None:
    """Create the files/text_chunks indexes after the bulk insert."""
    for stmt in INDEX_SQL:
        conn.execute(stmt)
    conn.commit()


def run_scour(config: ScourConfig) -> dict:
    """Run one scour: record the run, walk and batch-insert files, then index and summarize."""
    conn = ensure_schema(config.db_path)
    started = time.monotonic()
    cur = conn.execute(
        "INSERT INTO scour_runs (root_path, started_at, status) VALUES (?, ?, 'running')",
        (str(config.root_path), now_iso()),
    )
    scour_run_id = cur.lastrowid
    conn.commit()

    stats = {"skipped_dirs": 0}
    file_count = 0
    batch: list[dict] = []

    # Accumulate parsed files and flush every BATCH_SIZE rows; mark the run failed on error.
    try:
        for entry in tqdm(
            walk_files(config.root_path, config.exclude_dir_names, config.exclude_paths, stats),
            desc="scour", unit="file",
        ):
            record = parse_entry(entry, config.root_path)
            if record is None:
                continue
            batch.append(record)
            if len(batch) >= BATCH_SIZE:
                insert_batch(conn, batch, scour_run_id)
                file_count += len(batch)
                batch = []
        if batch:
            insert_batch(conn, batch, scour_run_id)
            file_count += len(batch)

        conn.execute(
            "UPDATE scour_runs SET completed_at=?, file_count=?, skipped_dirs=?, "
            "status='completed' WHERE id=?",
            (now_iso(), file_count, stats["skipped_dirs"], scour_run_id),
        )
        conn.commit()
        create_indexes(conn)
    except BaseException:
        conn.execute(
            "UPDATE scour_runs SET completed_at=?, status='failed' WHERE id=?",
            (now_iso(), scour_run_id),
        )
        conn.commit()
        raise
    finally:
        conn.close()

    elapsed = time.monotonic() - started
    rate = file_count / elapsed if elapsed else 0.0
    print(
        f"\nScour run {scour_run_id} complete: {file_count} files in {elapsed:.2f}s "
        f"({rate:,.0f} files/sec), {stats['skipped_dirs']} dirs skipped"
    )
    return {
        "scour_run_id": scour_run_id,
        "file_count": file_count,
        "skipped_dirs": stats["skipped_dirs"],
        "elapsed": elapsed,
    }


def print_validation(db_path: Path) -> None:
    """Print summary queries over the files table to sanity-check the scour."""
    conn = sqlite3.connect(db_path)
    q = conn.execute

    total = q("SELECT count(*) FROM files").fetchone()[0]
    size_bytes = q("SELECT coalesce(sum(size_bytes), 0) FROM files").fetchone()[0]
    print(f"\n=== validation ===\nTotal files: {total:,}")
    print(f"Total size: {size_bytes / 1e9:.2f} GB")

    print("\nTop 10 extensions:")
    for ext, n in q(
        "SELECT coalesce(extension, '(none)'), count(*) c FROM files "
        "GROUP BY extension ORDER BY c DESC LIMIT 10"
    ):
        print(f"  {ext:<15} {n:>8,}")

    print("\nTop 10 parent directories:")
    for parent, n in q(
        "SELECT parent_dir, count(*) c FROM files GROUP BY parent_dir ORDER BY c DESC LIMIT 10"
    ):
        print(f"  {n:>8,}  {parent}")

    print("\nFiles by depth:")
    for depth, n in q(
        "SELECT CASE WHEN depth >= 5 THEN '5+' ELSE cast(depth AS TEXT) END d, count(*) c "
        "FROM files GROUP BY d ORDER BY d"
    ):
        print(f"  depth {depth:<3} {n:>8,}")

    print("\nLargest 5 files:")
    for path, sz in q(
        "SELECT full_path, size_bytes FROM files ORDER BY size_bytes DESC LIMIT 5"
    ):
        print(f"  {sz / 1e6:>10.1f} MB  {path}")

    conn.close()


def main() -> None:
    """CLI entry point: load config (with optional --root override) and run the scour."""
    parser = argparse.ArgumentParser(description="Phase 1 filesystem scour.")
    parser.add_argument("--root", help="Override root_path from config.toml")
    parser.add_argument("--db", help="Override db_path from config.toml (for test databases)")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    config = load_config(args.config, args.root, args.db)
    log.info("Scour root: %s", config.root_path)
    log.info("Database: %s", config.db_path)

    run_scour(config)
    print_validation(config.db_path)


if __name__ == "__main__":
    main()
