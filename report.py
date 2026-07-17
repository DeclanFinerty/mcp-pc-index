"""Generate a self-contained HTML report from the scour database, using Plotly."""

from __future__ import annotations

import argparse
import html
import sqlite3
import statistics
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import plotly.graph_objects as go

import db_health

CONFIG_PATH = Path(__file__).with_name("config.toml")
DEFAULT_OUT = Path(__file__).with_name("report.html")

PAGE_BG = "#1a1a2e"
TEXT = "#e0e0e0"
ACCENT = "#4f9cf9"
MONO = "ui-monospace, 'SF Mono', 'Cascadia Code', Menlo, monospace"

# Extension category colors for the extension breakdown chart.
CATEGORY_COLORS = {
    "Code": "#4f9cf9",
    "Documents": "#37c98b",
    "Images": "#f4a259",
    "Data": "#9a86f0",
    "Other": "#8a8a99",
}
CATEGORY_OF = {}
for _cat, _exts in {
    "Code": "py rs go ts js tsx jsx c cpp h toml yaml yml sh sql tcl",
    "Documents": "md txt pdf docx tex rst csv",
    "Images": "jpg jpeg png gif svg webp ico",
    "Data": "json xml html css ipynb parquet arrow",
}.items():
    for _e in _exts.split():
        CATEGORY_OF[_e] = _cat


def human_size(n: int) -> str:
    """Format a byte count as a human-readable size."""
    step = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if step < 1024 or unit == "TB":
            return f"{step:.0f} {unit}" if unit == "B" else f"{step:.1f} {unit}"
        step /= 1024
    return f"{step:.1f} TB"


def truncate_path(path: str, keep: int = 3) -> str:
    """Return the last `keep` components of a path, prefixed with ... if trimmed."""
    parts = Path(path).parts
    if len(parts) <= keep:
        return path
    return ".../" + "/".join(parts[-keep:])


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
# queries (all scoped to a single scour run)
# --------------------------------------------------------------------------- #
def latest_run(conn: sqlite3.Connection) -> dict:
    """Return the most recent scour run, or raise SystemExit if there are none."""
    row = conn.execute(
        "SELECT id, root_path, started_at, completed_at, file_count, skipped_dirs, status "
        "FROM scour_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        raise SystemExit("no scour runs in the database (run scour.py first)")
    keys = ("id", "root_path", "started_at", "completed_at", "file_count", "skipped_dirs", "status")
    return dict(zip(keys, row))


def summary(conn: sqlite3.Connection, run: dict) -> dict:
    """Compute the summary-card metrics for one scour run."""
    rid, root = run["id"], run["root_path"]
    total, size, uniq_ext = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0), COUNT(DISTINCT extension) "
        "FROM files WHERE scour_run_id = ?",
        (rid,),
    ).fetchone()

    depths = [r[0] for r in conn.execute(
        "SELECT depth FROM files WHERE scour_run_id = ?", (rid,))]
    median_depth = statistics.median(depths) if depths else 0

    now = datetime.now(timezone.utc)
    ages = []
    for (m,) in conn.execute(
        "SELECT modified_at FROM files WHERE scour_run_id = ? AND modified_at IS NOT NULL", (rid,)):
        try:
            ages.append((now - datetime.fromisoformat(m)).days)
        except ValueError:
            continue
    median_age = statistics.median(ages) if ages else 0

    speed = None
    if run["started_at"] and run["completed_at"]:
        dur = (datetime.fromisoformat(run["completed_at"])
               - datetime.fromisoformat(run["started_at"])).total_seconds()
        if dur > 0:
            speed = run["file_count"] / dur

    return {
        "total": total,
        "size": size,
        "uniq_ext": uniq_ext,
        "median_depth": median_depth,
        "median_age": median_age,
        "speed": speed,
        "root": root,
    }


def disk_by_top_dir(conn: sqlite3.Connection, run: dict):
    root = run["root_path"]
    return conn.execute(
        """
        SELECT
            CASE WHEN depth = 0 THEN '(root files)'
                 ELSE SUBSTR(full_path, LENGTH(?) + 2,
                      INSTR(SUBSTR(full_path, LENGTH(?) + 2), '/') - 1)
            END AS top_dir,
            SUM(size_bytes) AS total_bytes,
            COUNT(*) AS file_count
        FROM files WHERE scour_run_id = ?
        GROUP BY top_dir ORDER BY total_bytes DESC LIMIT 20
        """,
        (root, root, run["id"]),
    ).fetchall()


def extension_counts(conn, rid):
    return conn.execute(
        "SELECT COALESCE(extension, '(none)') ext, COUNT(*) cnt "
        "FROM files WHERE scour_run_id = ? GROUP BY ext ORDER BY cnt DESC LIMIT 20",
        (rid,),
    ).fetchall()


def depth_distribution(conn, rid):
    return conn.execute(
        "SELECT CASE WHEN depth >= 10 THEN '10+' ELSE CAST(depth AS TEXT) END depth_bucket, "
        "COUNT(*) cnt FROM files WHERE scour_run_id = ? GROUP BY depth_bucket ORDER BY MIN(depth)",
        (rid,),
    ).fetchall()


def age_by_month(conn, rid):
    return conn.execute(
        "SELECT SUBSTR(modified_at, 1, 7) month, COUNT(*) cnt "
        "FROM files WHERE scour_run_id = ? AND modified_at IS NOT NULL "
        "GROUP BY month ORDER BY month",
        (rid,),
    ).fetchall()


def top_dirs(conn, rid):
    return conn.execute(
        "SELECT parent_dir, COUNT(*) cnt FROM files WHERE scour_run_id = ? "
        "GROUP BY parent_dir ORDER BY cnt DESC LIMIT 20",
        (rid,),
    ).fetchall()


def largest_files(conn, rid):
    return conn.execute(
        "SELECT filename, parent_dir, size_bytes, modified_at "
        "FROM files WHERE scour_run_id = ? ORDER BY size_bytes DESC LIMIT 25",
        (rid,),
    ).fetchall()


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def style(fig: go.Figure, height: int) -> go.Figure:
    """Apply the shared dark, monospace, transparent-background style."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, color=TEXT, size=12),
        margin=dict(l=8, r=8, t=8, b=8),
        height=height,
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False)
    return fig


def fig_treemap(rows) -> go.Figure:
    labels = [f"{d}<br>{human_size(b)}" for d, b, _ in rows]
    fig = go.Figure(go.Treemap(
        labels=labels,
        parents=[""] * len(rows),
        values=[b for _, b, _ in rows],
        marker=dict(colors=[b for _, b, _ in rows], colorscale="Blues", line=dict(width=1, color=PAGE_BG)),
        customdata=[[c, human_size(b)] for _, b, c in rows],
        hovertemplate="%{customdata[1]} · %{customdata[0]:,} files<extra></extra>",
        textfont=dict(family=MONO, size=13),
    ))
    return style(fig, 460)


def fig_extensions(rows) -> go.Figure:
    rows = list(reversed(rows))
    exts = [e for e, _ in rows]
    colors = [CATEGORY_COLORS[CATEGORY_OF.get(e, "Other")] for e in exts]
    fig = go.Figure(go.Bar(
        x=[c for _, c in rows], y=exts, orientation="h",
        marker_color=colors,
        text=[f"{c:,}" for _, c in rows], textposition="outside",
        hovertemplate="%{y}: %{x:,} files<extra></extra>",
    ))
    fig.update_layout(bargap=0.25)
    return style(fig, 560)


def fig_depth(rows) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=[d for d, _ in rows], y=[c for _, c in rows],
        marker_color=ACCENT, text=[f"{c:,}" for _, c in rows], textposition="outside",
        hovertemplate="depth %{x}: %{y:,} files<extra></extra>",
    ))
    fig.update_xaxes(title_text="depth", type="category")
    return style(fig, 340)


def fig_age(rows) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=[m for m, _ in rows], y=[c for _, c in rows],
        marker_color=ACCENT,
        hovertemplate="%{x}: %{y:,} files<extra></extra>",
    ))
    fig.update_xaxes(title_text="month modified")
    return style(fig, 340)


def fig_top_dirs(rows) -> go.Figure:
    rows = list(reversed(rows))
    fig = go.Figure(go.Bar(
        x=[c for _, c in rows], y=[truncate_path(p) for p, _ in rows], orientation="h",
        marker_color=ACCENT,
        customdata=[p for p, _ in rows],
        text=[f"{c:,}" for _, c in rows], textposition="outside",
        hovertemplate="%{customdata}<br>%{x:,} files<extra></extra>",
    ))
    fig.update_layout(bargap=0.25)
    fig.update_yaxes(tickfont=dict(size=11))
    return style(fig, 560)


# --------------------------------------------------------------------------- #
# HTML assembly
# --------------------------------------------------------------------------- #
def card(value: str, label: str) -> str:
    return f'<div class="card"><div class="card-val">{value}</div><div class="card-lbl">{label}</div></div>'


def files_table(rows) -> str:
    out = ['<table><thead><tr><th>File</th><th>Directory</th>'
           '<th class="r">Size</th><th>Modified</th></tr></thead><tbody>']
    for name, parent, size, modified in rows:
        out.append(
            f'<tr><td>{html.escape(name)}</td>'
            f'<td class="dim">{html.escape(truncate_path(parent))}</td>'
            f'<td class="r">{human_size(size)}</td>'
            f'<td class="dim">{html.escape((modified or "")[:10])}</td></tr>'
        )
    out.append("</tbody></table>")
    return "\n".join(out)


def section(title: str, body: str) -> str:
    return f'<section><h2>{title}</h2>{body}</section>'


# --------------------------------------------------------------------------- #
# Phase 2 health (extraction / chunk / embed / duplicates / split tables)
# --------------------------------------------------------------------------- #
def pipeline_cards(f: dict, dup_removable: int, split_files: int) -> str:
    """Return the Phase 2 summary cards."""
    return "".join([
        card(f"{f['extracted']:,}", "Files extracted"),
        card(f"{f['chunks']:,}", "Chunks"),
        card(f"{f['embedded_chunks']:,}", "Chunks embedded"),
        card(f"{f['skipped']:,}", "Skipped / failed"),
        card(f"{dup_removable:,}", "Duplicate files"),
        card(f"{split_files:,}", "Files w/ split tables"),
    ])


def per_type_table(rows: list[dict]) -> str:
    """Return a per-extension extraction/chunk table (only types with content)."""
    out = ['<table><thead><tr><th>ext</th><th class="r">files</th>'
           '<th class="r">extracted</th><th class="r">chunked</th>'
           '<th class="r">chunks</th><th class="r">avg tok</th></tr></thead><tbody>']
    for r in rows:
        if not r["extracted"] and not r["chunks"]:
            continue
        out.append(
            f'<tr><td>{html.escape(str(r["ext"]))}</td>'
            f'<td class="r">{r["files"]:,}</td><td class="r">{r["extracted"]:,}</td>'
            f'<td class="r">{r["chunked"]:,}</td><td class="r">{r["chunks"]:,}</td>'
            f'<td class="r">{r["avg_tokens"]:.0f}</td></tr>'
        )
    out.append("</tbody></table>")
    return "\n".join(out)


def outcomes_table(methods: list[tuple], skips: list[tuple]) -> str:
    """Return a table of extraction methods and skip reasons with counts."""
    out = ['<table><thead><tr><th>outcome</th><th class="r">files</th></tr></thead><tbody>']
    for method, n in methods:
        out.append(f'<tr><td>{html.escape(str(method))}</td><td class="r">{n:,}</td></tr>')
    for reason, n in skips:
        out.append(f'<tr><td class="dim">skipped: {html.escape(str(reason))}</td>'
                   f'<td class="r">{n:,}</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


def fig_tokens(buckets: list[tuple]) -> go.Figure:
    """Bar chart of chunk counts by token-size bucket."""
    fig = go.Figure(go.Bar(
        x=[b for b, _ in buckets], y=[n for _, n in buckets], marker_color=ACCENT,
        text=[f"{n:,}" for _, n in buckets], textposition="outside",
        hovertemplate="%{x} tokens: %{y:,} chunks<extra></extra>",
    ))
    fig.update_xaxes(title_text="tokens per chunk", type="category")
    return style(fig, 340)


def duplicates_table(groups: list[list[tuple]], limit: int = 40) -> str:
    """Return a table of duplicate content groups (copies + their paths)."""
    out = ['<table><thead><tr><th class="r">copies</th><th>files</th></tr></thead><tbody>']
    for g in groups[:limit]:
        paths = "<br>".join(html.escape(truncate_path(p, 5)) for _, _, p in g)
        out.append(f'<tr><td class="r">{len(g)}</td><td class="dim">{paths}</td></tr>')
    if len(groups) > limit:
        out.append(f'<tr><td class="r">…</td><td class="dim">and {len(groups) - limit} '
                   f'more groups</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


def split_tables_table(split: list[tuple]) -> str:
    """Return a table of files whose tables split across chunk boundaries."""
    by_file: dict = {}
    for fid, name, _idx, _o, _c in split:
        by_file.setdefault((fid, name), 0)
        by_file[(fid, name)] += 1
    out = ['<table><thead><tr><th>file</th><th class="r">chunks affected</th>'
           '</tr></thead><tbody>']
    for (_fid, name), n in sorted(by_file.items(), key=lambda x: -x[1]):
        out.append(f'<tr><td>{html.escape(name)}</td><td class="r">{n}</td></tr>')
    out.append("</tbody></table>")
    return "\n".join(out)


def build_phase2(conn, tokens_div: str) -> str:
    """Assemble the Phase 2 health sections from db_health queries."""
    f = db_health.pipeline_funnel(conn)
    groups = db_health.duplicate_groups(conn)
    split = db_health.split_tables(conn)
    dup_removable = sum(len(g) - 1 for g in groups)
    split_files = len({s[0] for s in split})
    parts = [
        '<section><h2 style="margin-top:34px">Phase 2 — extraction, chunks, embeddings</h2></section>',
        f'<div class="cards">{pipeline_cards(f, dup_removable, split_files)}</div>',
        section("Extraction &amp; chunk health by file type",
                f'<div class="tablewrap">{per_type_table(db_health.per_type(conn))}</div>'),
        section("Extraction outcomes",
                f'<div class="tablewrap">{outcomes_table(db_health.extraction_methods(conn), db_health.skipped_reasons(conn))}</div>'),
    ]
    if tokens_div:
        parts.append(section("Chunk size distribution (tokens per chunk)", tokens_div))
    parts.append(section(f"Duplicate content groups ({len(groups)} groups, {dup_removable} removable)",
                         f'<div class="tablewrap">{duplicates_table(groups)}</div>'))
    parts.append(section(f"Tables split across chunks ({split_files} files, {len(split)} chunks)",
                         f'<div class="tablewrap">{split_tables_table(split)}</div>'))
    return "".join(parts)


def build_html(run: dict, s: dict, figs: list[str], table_html: str, phase2_html: str) -> str:
    """Assemble the full report page from the summary, figures, and file table."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    speed = f"{s['speed']:,.0f} files/sec" if s["speed"] else "n/a"
    cards = "".join([
        card(f"{s['total']:,}", "Total files"),
        card(human_size(s["size"]), "Total size"),
        card(f"{s['uniq_ext']:,}", "Unique extensions"),
        card(f"{s['median_depth']:g}", "Median depth"),
        card(f"{s['median_age']:,} d", "Median file age"),
        card(speed, "Scour speed"),
    ])
    tmap, ext, depth, age, dirs = figs
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Computer Index Report</title>
<style>
  body {{ margin: 0; background: {PAGE_BG}; color: {TEXT};
    font-family: {MONO}; font-size: 14px; line-height: 1.5; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 28px 20px 64px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; letter-spacing: 0.02em; }}
  .sub {{ color: #8a8a99; font-size: 12.5px; }}
  .sub span {{ color: {ACCENT}; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px; margin: 22px 0 8px; }}
  .card {{ background: #23233d; border: 1px solid #33334d; border-radius: 8px; padding: 14px 16px; }}
  .card-val {{ font-size: 22px; color: #fff; }}
  .card-lbl {{ color: #8a8a99; font-size: 12px; margin-top: 3px; }}
  section {{ margin-top: 30px; }}
  h2 {{ font-size: 14px; font-weight: 600; margin: 0 0 8px; color: {TEXT};
    border-bottom: 1px solid #33334d; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th {{ text-align: left; color: #8a8a99; font-weight: 500; padding: 6px 8px;
    border-bottom: 1px solid #33334d; }}
  td {{ padding: 5px 8px; border-bottom: 1px solid #2a2a44; }}
  td.dim {{ color: #9a9ab0; }}
  .r {{ text-align: right; white-space: nowrap; }}
  .tablewrap {{ overflow-x: auto; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Computer Index Report</h1>
  <div class="sub">
    generated {generated} · run <span>#{run['id']}</span> ·
    <span>{s['total']:,}</span> files · <span>{speed}</span> ·
    {html.escape(s['root'])}
  </div>
  <div class="cards">{cards}</div>

  {section("Disk usage by top-level directory", tmap)}
  {section("Extensions by file count", ext)}
  {section("File depth distribution", depth)}
  {section("File age by month", age)}
  {section("Top directories by file count", dirs)}
  {section("Largest files", f'<div class="tablewrap">{table_html}</div>')}
  {phase2_html}
</div>
</body>
</html>
"""


def main() -> None:
    """CLI entry point: query the latest run and write the HTML report."""
    parser = argparse.ArgumentParser(description="Generate an HTML report for the scour db.")
    parser.add_argument("--db", help="Override db_path from config.toml")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output HTML path")
    args = parser.parse_args()

    db_path = resolve_db_path(args.config, args.db)
    if not db_path.exists():
        raise SystemExit(f"database not found: {db_path} (run scour.py first)")

    conn = sqlite3.connect(db_path)
    run = latest_run(conn)
    s = summary(conn, run)
    rid = run["id"]

    figures = [
        fig_treemap(disk_by_top_dir(conn, run)),
        fig_extensions(extension_counts(conn, rid)),
        fig_depth(depth_distribution(conn, rid)),
        fig_age(age_by_month(conn, rid)),
        fig_top_dirs(top_dirs(conn, rid)),
    ]
    token_stats = db_health.token_distribution(conn)
    if token_stats.get("count"):
        figures.append(fig_tokens(token_stats["buckets"]))
    table_html = files_table(largest_files(conn, rid))

    # First figure bundles plotly.js from CDN; the rest reuse it.
    divs = [
        f.to_html(full_html=False, include_plotlyjs=("cdn" if i == 0 else False))
        for i, f in enumerate(figures)
    ]
    tokens_div = divs[5] if len(divs) > 5 else ""
    phase2_html = build_phase2(conn, tokens_div)
    conn.close()

    args.out.write_text(build_html(run, s, divs[:5], table_html, phase2_html))
    print(f"Wrote {args.out} (run #{rid}, {s['total']:,} files)")


if __name__ == "__main__":
    main()
