"""Lightweight FastAPI + Plotly.js local dashboard reading directly from `runs/`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from zeroberry._lib import repo_root

_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _runs_dir() -> Path:
    return repo_root() / "runs"


def _validate_run_id(run_id: str) -> Path:
    if not _SAFE_RUN_ID.match(run_id) or run_id in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid run_id")
    run_dir = (_runs_dir() / run_id).resolve()
    base = _runs_dir().resolve()
    if run_dir.parent != base:
        raise HTTPException(status_code=400, detail="Invalid run_id path")
    return run_dir


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            # Tolerate a partially flushed last line during live training
            continue
    return rows


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(errors="replace"))
    except json.JSONDecodeError:
        return None


def load_runs_list() -> list[dict[str, Any]]:
    runs_root = _runs_dir()
    index_rows = _read_jsonl(runs_root / "index.jsonl")
    by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []

    for row in index_rows:
        rid = str(row.get("run_id", "")).strip()
        if not rid:
            continue
        if rid not in by_id:
            ordered_ids.append(rid)
        by_id[rid] = dict(row)

    # Also surface active in-progress run directories not yet appended to index.jsonl
    if runs_root.exists():
        for child in sorted(runs_root.iterdir()):
            if not child.is_dir():
                continue
            rid = child.name
            if not _SAFE_RUN_ID.match(rid):
                continue
            if rid not in by_id and (
                (child / "metrics.jsonl").exists()
                or (child / "config.yaml").exists()
                or (child / "eval.json").exists()
            ):
                ordered_ids.append(rid)
                by_id[rid] = {
                    "run_id": rid,
                    "rung": 1,
                    "gen": None,
                    "status": "running",
                    "takeaway": "(in progress)",
                }

    out: list[dict[str, Any]] = []
    for rid in ordered_ids:
        entry = by_id[rid]
        rdir = runs_root / rid
        entry["has_metrics"] = (rdir / "metrics.jsonl").exists()
        entry["has_config"] = (rdir / "config.yaml").exists()
        entry["has_eval"] = (rdir / "eval.json").exists()
        entry["has_notes"] = (rdir / "notes.md").exists()

        # Enrich with behavior stats and vs_prev from eval.json if available
        ev = _read_json(rdir / "eval.json")
        if isinstance(ev, dict):
            vs_h = ev.get("vs_hasty")
            if isinstance(vs_h, dict):
                beh = vs_h.get("behavior")
                if isinstance(beh, dict):
                    entry.setdefault("exchange_rate", beh.get("exchange_rate"))
                    entry.setdefault("bingo_rate", beh.get("bingo_rate"))
                    entry.setdefault("avg_tiles_played", beh.get("avg_tiles_played"))
            vs_prev = ev.get("vs_prev")
            if isinstance(vs_prev, dict):
                entry.setdefault("win_rate_vs_prev", vs_prev.get("win_rate"))
                entry.setdefault("ci95_vs_prev", vs_prev.get("ci95"))
        out.append(entry)
    return out


app = FastAPI(title="zeroberry dashboard", version="0.1.0")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "runs_count": len(load_runs_list())}


@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    return {"runs": load_runs_list()}


@app.get("/api/runs/{run_id}")
def api_run_detail(run_id: str) -> dict[str, Any]:
    rdir = _validate_run_id(run_id)
    runs = {r["run_id"]: r for r in load_runs_list()}
    if run_id not in runs and not rdir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return {
        "run_id": run_id,
        "index_entry": runs.get(run_id),
        "config_yaml": (rdir / "config.yaml").read_text(errors="replace")
        if (rdir / "config.yaml").exists()
        else None,
        "eval_json": _read_json(rdir / "eval.json"),
        "notes_md": (rdir / "notes.md").read_text(errors="replace")
        if (rdir / "notes.md").exists()
        else None,
    }


@app.get("/api/runs/{run_id}/metrics")
def api_run_metrics(run_id: str) -> dict[str, Any]:
    rdir = _validate_run_id(run_id)
    metrics_path = rdir / "metrics.jsonl"
    if not metrics_path.exists():
        return {"run_id": run_id, "metrics": []}
    return {"run_id": run_id, "metrics": _read_jsonl(metrics_path)}


@app.get("/api/probes")
def api_probes() -> dict[str, Any]:
    data = _read_json(_runs_dir() / "probes" / "emergence.json")
    if not isinstance(data, dict):
        return {"available": False, "checkpoints": []}
    return {"available": True, **data}


@app.get("/api/disagreements")
def api_disagreements() -> dict[str, Any]:
    data = _read_json(_runs_dir() / "disagreements" / "top_disagreements.json")
    if not isinstance(data, dict):
        return {"available": False, "summary": None, "disagreements": []}
    return {"available": True, **data}


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>zeroberry — Experiment Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1c222b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .brand { font-weight: 700; font-size: 16px; letter-spacing: 0.3px; }
  .brand span { color: var(--accent); }
  .header-controls { display: flex; align-items: center; gap: 12px; font-size: 13px; color: var(--muted); }
  .tabs {
    display: flex;
    gap: 6px;
    padding: 10px 20px 0;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .tab-btn {
    padding: 8px 16px;
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    color: var(--muted);
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
  }
  .tab-btn.active { color: var(--text); border-bottom-color: var(--accent); }
  main { padding: 18px 20px 40px; max-width: 1680px; margin: 0 auto; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 16px;
  }
  .card h2 { margin: 0 0 10px; font-size: 15px; font-weight: 600; color: var(--text); }
  .chart-grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(560px, 1fr));
    gap: 16px;
  }
  .plot-box { width: 100%; height: 340px; }
  .plot-box-tall { width: 100%; height: 380px; }
  button.btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 13px;
    cursor: pointer;
  }
  button.btn:hover { border-color: var(--accent); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td {
    text-align: left;
    padding: 7px 9px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th {
    color: var(--muted);
    font-weight: 600;
    cursor: pointer;
    user-select: none;
    position: sticky;
    top: 0;
    background: var(--panel);
  }
  th:hover { color: var(--text); }
  tr.run-row { cursor: pointer; }
  tr.run-row:hover { background: var(--panel-2); }
  tr.run-row.selected { background: rgba(88, 166, 255, 0.14); }
  td.takeaway { white-space: normal; max-width: 440px; color: var(--muted); }
  .badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
  }
  .badge.baseline { color: var(--accent); border-color: rgba(88,166,255,0.4); }
  .badge.promoted, .badge.best, .badge.done, .badge.complete { color: var(--green); border-color: rgba(63,185,80,0.4); }
  .badge.running { color: var(--amber); border-color: rgba(210,153,34,0.5); }
  .badge.smoke, .badge.ablation { color: var(--purple); border-color: rgba(188,140,255,0.4); }
  .badge.rejected, .badge.failed { color: var(--red); border-color: rgba(248,81,73,0.4); }
  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 16px;
    margin-bottom: 14px;
    font-size: 13px;
  }
  .run-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .run-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--panel-2);
    font-size: 12px;
    cursor: pointer;
  }
  .detail-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 14px;
  }
  pre {
    margin: 0;
    padding: 12px;
    background: #090d13;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: auto;
    max-height: 420px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: #c9d1d9;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .table-wrap { overflow-x: auto; }
  .muted { color: var(--muted); }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  /* Board & Disagreements layout */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
  }
  .kpi-box {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-val { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .board-layout {
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 1020px) { .board-layout { grid-template-columns: 1fr; } }
  .disagree-list {
    max-height: 700px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .disagree-item {
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--panel-2);
    cursor: pointer;
    font-size: 12px;
  }
  .disagree-item:hover { border-color: var(--accent); }
  .disagree-item.selected { border-color: var(--accent); background: rgba(88,166,255,0.14); }
  .badge.smart_win { color: var(--green); border-color: rgba(63,185,80,0.5); }
  .badge.blind_spot { color: var(--red); border-color: rgba(248,81,73,0.5); }
  .badge.tossup { color: var(--amber); border-color: rgba(210,153,34,0.5); }
  .board-stage {
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    align-items: flex-start;
  }
  .crossword-grid {
    display: grid;
    grid-template-columns: 22px repeat(15, 32px);
    grid-template-rows: 22px repeat(15, 32px);
    gap: 2px;
    background: #0b0f16;
    padding: 6px;
    border-radius: 8px;
    border: 1px solid var(--border);
    user-select: none;
  }
  .sq-hdr {
    display: flex; align-items: center; justify-content: center;
    font-size: 10px; color: var(--muted); font-weight: 600;
  }
  .sq {
    position: relative;
    display: flex; align-items: center; justify-content: center;
    border-radius: 3px;
    font-size: 11px;
    font-weight: 700;
    background: #1a212c;
    color: rgba(255,255,255,0.45);
    overflow: hidden;
  }
  .sq.b-tw { background: #5a1d24; color: #ff9fa8; }
  .sq.b-dw { background: #4c273b; color: #f5a9d0; }
  .sq.b-tl { background: #19385a; color: #8ec5ff; }
  .sq.b-dl { background: #183a42; color: #8be0f0; }
  .sq.tile {
    background: #ebd8b7;
    color: #1c1710;
    font-size: 15px;
    box-shadow: inset 0 -2px 0 rgba(0,0,0,0.22);
  }
  .sq.tile.blank { color: #b91c1c; font-style: italic; }
  .sq.mv-model { outline: 2px solid #3fb950; outline-offset: -2px; }
  .sq.mv-hasty { outline: 2px solid #f0883e; outline-offset: -2px; }
  .sq.mv-both  { outline: 2px solid #bc8cff; outline-offset: -2px; }
  .sq-ghost {
    position: absolute; inset: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; font-weight: 800;
    z-index: 2;
  }
  .sq-ghost.g-model { color: #3fb950; background: rgba(63,185,80,0.16); }
  .sq-ghost.g-hasty { color: #f0883e; background: rgba(240,136,62,0.16); }
  .sq-heat {
    position: absolute; inset: 0; z-index: 1; pointer-events: none;
  }
  .sq-pct {
    position: absolute; bottom: 1px; right: 2px;
    font-size: 8px; font-weight: 600; color: #fff;
    text-shadow: 0 1px 2px #000; z-index: 3;
  }
  .rack-tiles { display: inline-flex; gap: 4px; margin-left: 8px; vertical-align: middle; }
  .rack-tile {
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px; border-radius: 4px;
    background: #ebd8b7; color: #1c1710; font-weight: 800; font-size: 14px;
  }
</style>
</head>
<body>
<header>
  <div class="brand"><span>zeroberry</span> // Zero-Prior Self-Play Dashboard</div>
  <div class="header-controls">
    <span id="status-text">Loading...</span>
    <label><input type="checkbox" id="auto-refresh" checked /> Auto-refresh (15s)</label>
    <button class="btn" id="refresh-btn">Refresh</button>
  </div>
</header>

<div class="tabs">
  <button class="tab-btn active" data-tab="ladder">Runs &amp; Ladder</button>
  <button class="tab-btn" data-tab="curves">Training Curves</button>
  <button class="tab-btn" data-tab="emergence">Emergence</button>
  <button class="tab-btn" data-tab="board">Board &amp; Disagreements</button>
  <button class="tab-btn" data-tab="detail">Run Detail</button>
</div>

<main>
  <!-- TAB 1: RUNS & LADDER -->
  <section id="tab-ladder" class="tab-panel active">
    <div class="chart-grid-2">
      <div class="card">
        <h2>Paired Win Rate Progression (95% CI)</h2>
        <div id="chart-ladder-wr" class="plot-box-tall"></div>
      </div>
      <div class="card">
        <h2>Mean Spread vs. HastyBot &amp; Behavioral Stats</h2>
        <div id="chart-ladder-spread" class="plot-box-tall"></div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <h2 style="margin:0;">Runs Ledger (<span class="mono">runs/index.jsonl</span>) — click a row for details</h2>
        <label style="font-size:12px; color:var(--muted);">
          <input type="checkbox" id="hide-smoke" /> Hide smoke runs
        </label>
      </div>
      <div class="table-wrap">
        <table id="runs-table">
          <thead>
            <tr>
              <th data-key="run_id">Run ID</th>
              <th data-key="rung">Rung</th>
              <th data-key="gen">Gen</th>
              <th data-key="status">Status</th>
              <th data-key="eval_split">Split</th>
              <th data-key="win_rate_vs_greedy">vs Greedy</th>
              <th data-key="win_rate_vs_hasty">vs HastyBot</th>
              <th data-key="spread_vs_hasty">Spread</th>
              <th data-key="win_rate_vs_prev">vs Prev</th>
              <th data-key="exchange_rate">Exch%</th>
              <th data-key="bingo_rate">Bingo%</th>
              <th data-key="gpu_hours">GPU h</th>
              <th data-key="takeaway">Takeaway</th>
            </tr>
          </thead>
          <tbody id="runs-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: TRAINING CURVES -->
  <section id="tab-curves" class="tab-panel">
    <div class="card">
      <div class="controls-bar">
        <div>
          <strong>EMA Smoothing:</strong>
          <input type="range" id="ema-slider" min="0" max="0.96" step="0.02" value="0.60" />
          <span id="ema-val" class="mono">0.60</span>
        </div>
        <label><input type="checkbox" id="log-y" /> Log Y (losses &amp; grad norms)</label>
        <div>
          <strong>X-axis:</strong>
          <label><input type="radio" name="xaxis" value="step" checked /> Step</label>
          <label><input type="radio" name="xaxis" value="wall_time_min" /> Wall time (min)</label>
        </div>
      </div>
      <div>
        <strong style="font-size:13px;">Select runs to overlay:</strong>
        <div id="curve-run-pills" class="run-pills"></div>
      </div>
    </div>

    <div class="chart-grid-2">
      <div class="card"><h2>Total Loss</h2><div id="plot-loss" class="plot-box"></div></div>
      <div class="card"><h2>WDL Loss &amp; Spread Loss</h2><div id="plot-head-loss" class="plot-box"></div></div>
      <div class="card"><h2>Gradient Norms (Total / WDL / Spread)</h2><div id="plot-grads" class="plot-box"></div></div>
      <div class="card"><h2>Periodic Validation Win Rate (%)</h2><div id="plot-val-wr" class="plot-box"></div></div>
      <div class="card"><h2>Throughput (Steps/s &amp; Samples/s)</h2><div id="plot-tput" class="plot-box"></div></div>
      <div class="card"><h2>Learning Rate</h2><div id="plot-lr" class="plot-box"></div></div>
      <div class="card"><h2>Rung 2 Spatial Aux Losses (BCE)</h2><div id="plot-aux-loss" class="plot-box"></div></div>
      <div class="card"><h2>Rung 2 Spatial Aux Grad Pull Ratios</h2><div id="plot-aux-ratio" class="plot-box"></div></div>
    </div>
  </section>

  <!-- TAB 3: CONCEPT EMERGENCE -->
  <section id="tab-emergence" class="tab-panel">
    <div id="emergence-empty" class="card muted" style="display:none;">
      No probe data found yet (<span class="mono">runs/probes/emergence.json</span>).
    </div>
    <div id="emergence-content">
      <div class="chart-grid-2">
        <div class="card">
          <h2>Rack &amp; Leave Concept Emergence (KLV2 R², V/C Balance, S/Blank AUC)</h2>
          <div id="plot-emerge-leave" class="plot-box-tall"></div>
        </div>
        <div class="card">
          <h2>Defense, Spatial Openness &amp; Next-Turn Bingo Emergence</h2>
          <div id="plot-emerge-defense" class="plot-box-tall"></div>
        </div>
      </div>
      <div class="card">
        <h2>Frozen-Checkpoint Linear Probe Table (Held-Out VAL_SEED)</h2>
        <div class="table-wrap">
          <table id="probes-table">
            <thead>
              <tr>
                <th>Checkpoint</th>
                <th>Rung</th>
                <th>Gen</th>
                <th>KLV2 Leave R²</th>
                <th>Trunk Best KLV2 R²</th>
                <th>Leave V/C R²</th>
                <th>Leave S/Blank AUC</th>
                <th>Next-Turn Bingo AUC</th>
                <th>Curr Bingo AUC</th>
                <th>Opp Next Score R²</th>
                <th>Opp ≥40 Reply AUC</th>
                <th>Lane Openness R²</th>
              </tr>
            </thead>
            <tbody id="probes-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: BOARD & DISAGREEMENTS -->
  <section id="tab-board" class="tab-panel">
    <div id="board-empty" class="card muted" style="display:none;">
      No disagreement mining data found yet (<span class="mono">runs/disagreements/top_disagreements.json</span>).
    </div>
    <div id="board-content">
      <div id="disagree-kpis" class="kpi-strip"></div>
      <div class="card">
        <div class="controls-bar" style="margin-bottom:0;">
          <div>
            <strong>Filter:</strong>
            <button class="btn disagree-filter" data-filter="all">All</button>
            <button class="btn disagree-filter" data-filter="smart_win">Smart Wins</button>
            <button class="btn disagree-filter" data-filter="blind_spot">Blind Spots</button>
            <button class="btn disagree-filter" data-filter="tossup">Tossups</button>
          </div>
          <div>
            <strong>Move Overlay:</strong>
            <select id="move-overlay-sel" class="btn">
              <option value="both">Both (Green=Model, Orange=Hasty)</option>
              <option value="model">Model Move Only</option>
              <option value="hasty">HastyBot Move Only</option>
              <option value="none">None</option>
            </select>
          </div>
          <div>
            <strong>Spatial Heatmap:</strong>
            <select id="heatmap-sel" class="btn">
              <option value="opp_reply_opp_win">Head 3: Opp Reply | Opp Win (Danger)</option>
              <option value="opp_reply">Head 1: Opp Reply (All)</option>
              <option value="my_placed_win">Head 2: My Placed | Win (Offense)</option>
              <option value="my_placed">Head 0: My Placed (All)</option>
              <option value="none">Off</option>
            </select>
          </div>
        </div>
      </div>

      <div class="board-layout">
        <div class="card" style="padding:10px;">
          <h2 id="disagree-list-title">Positions</h2>
          <div id="disagree-list" class="disagree-list"></div>
        </div>
        <div class="card">
          <div id="board-meta" style="margin-bottom:12px; font-size:13px;"></div>
          <div class="board-stage">
            <div id="crossword-board" class="crossword-grid"></div>
            <div style="flex:1; min-width:300px;">
              <div id="move-compare-card"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 5: RUN DETAIL -->
  <section id="tab-detail" class="tab-panel">
    <div class="card">
      <div class="controls-bar" style="margin-bottom:0;">
        <strong>Run:</strong>
        <select id="detail-select" class="btn" style="min-width:340px;"></select>
        <span id="detail-meta" class="muted"></span>
      </div>
    </div>
    <div class="detail-grid">
      <div class="card"><h2>notes.md</h2><pre id="detail-notes">Select a run...</pre></div>
      <div class="card"><h2>eval.json</h2><pre id="detail-eval">Select a run...</pre></div>
      <div class="card"><h2>config.yaml</h2><pre id="detail-config">Select a run...</pre></div>
    </div>
  </section>
</main>

<script>
const STATE = {
  runs: [],
  sortKey: null,
  sortAsc: true,
  selectedRunId: null,
  selectedCurveRuns: new Set(),
  metricsCache: {},
  initializedCurves: false,
  probesData: null,
  disagreementsData: null,
  disagreeFilter: "all",
  selectedDisagreeId: null,
};

const PLOT_LAYOUT_BASE = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#e6edf3", size: 12 },
  margin: { l: 55, r: 24, t: 20, b: 60 },
  xaxis: { gridcolor: "#262c36", zerolinecolor: "#30363d" },
  yaxis: { gridcolor: "#262c36", zerolinecolor: "#30363d" },
  legend: { orientation: "h", y: -0.22 },
};

function fmtPct(v, ci) {
  if (v == null || Number.isNaN(v)) return "—";
  const base = (v * 100).toFixed(2) + "%";
  if (ci != null && !Number.isNaN(ci)) return `${base} ± ${(ci * 100).toFixed(2)}%`;
  return base;
}

function fmtNum(v, d = 2) {
  if (v == null || Number.isNaN(v)) return "—";
  return Number(v).toFixed(d);
}

function emaSmooth(ys, alpha) {
  if (!alpha || alpha <= 0) return ys;
  const out = [];
  let acc = null;
  for (const y of ys) {
    if (y == null || Number.isNaN(y)) { out.push(null); continue; }
    acc = acc === null ? y : alpha * acc + (1 - alpha) * y;
    out.push(acc);
  }
  return out;
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return await r.json();
}

function filteredRuns() {
  const hideSmoke = document.getElementById("hide-smoke").checked;
  let rows = STATE.runs.filter(r => !hideSmoke || r.status !== "smoke");
  if (STATE.sortKey) {
    const k = STATE.sortKey;
    const dir = STATE.sortAsc ? 1 : -1;
    rows = [...rows].sort((a, b) => {
      const av = a[k], bv = b[k];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir;
      return String(av).localeCompare(String(bv)) * dir;
    });
  }
  return rows;
}

function renderTable() {
  const tbody = document.getElementById("runs-tbody");
  const rows = filteredRuns();
  tbody.innerHTML = "";
  for (const r of rows) {
    const tr = document.createElement("tr");
    tr.className = "run-row" + (r.run_id === STATE.selectedRunId ? " selected" : "");
    const status = r.status || "unknown";
    tr.innerHTML = `
      <td class="mono">${r.run_id}</td>
      <td>${r.rung ?? "—"}</td>
      <td>${r.gen ?? "—"}</td>
      <td><span class="badge ${status}">${status}</span></td>
      <td>${r.eval_split ?? "—"}</td>
      <td class="mono">${fmtPct(r.win_rate_vs_greedy, r.ci95_vs_greedy)}</td>
      <td class="mono">${fmtPct(r.win_rate_vs_hasty, r.ci95_vs_hasty)}</td>
      <td class="mono">${r.spread_vs_hasty != null ? (r.spread_vs_hasty >= 0 ? "+" : "") + fmtNum(r.spread_vs_hasty, 2) : "—"}</td>
      <td class="mono">${fmtPct(r.win_rate_vs_prev, r.ci95_vs_prev)}</td>
      <td class="mono">${r.exchange_rate != null ? (r.exchange_rate * 100).toFixed(2) + "%" : "—"}</td>
      <td class="mono">${r.bingo_rate != null ? (r.bingo_rate * 100).toFixed(2) + "%" : "—"}</td>
      <td class="mono">${fmtNum(r.gpu_hours, 2)}</td>
      <td class="takeaway">${r.takeaway ?? ""}</td>
    `;
    tr.addEventListener("click", () => openRunDetail(r.run_id, true));
    tbody.appendChild(tr);
  }
}

function renderLadderCharts() {
  const rows = filteredRuns().filter(r => r.win_rate_vs_hasty != null || r.win_rate_vs_greedy != null);
  const labels = rows.map(r => r.run_id.replace(/^2026-\d\d-\d\d-/, ""));

  const traceHasty = {
    x: labels,
    y: rows.map(r => r.win_rate_vs_hasty != null ? r.win_rate_vs_hasty * 100 : null),
    error_y: {
      type: "data",
      array: rows.map(r => r.ci95_vs_hasty != null ? r.ci95_vs_hasty * 100 : 0),
      visible: true,
    },
    mode: "lines+markers",
    name: "vs HastyBot",
    line: { color: "#58a6ff", width: 2.5 },
    marker: { size: 8 },
  };
  const traceGreedy = {
    x: labels,
    y: rows.map(r => r.win_rate_vs_greedy != null ? r.win_rate_vs_greedy * 100 : null),
    error_y: {
      type: "data",
      array: rows.map(r => r.ci95_vs_greedy != null ? r.ci95_vs_greedy * 100 : 0),
      visible: true,
    },
    mode: "lines+markers",
    name: "vs Greedy",
    line: { color: "#3fb950", width: 2.5 },
    marker: { size: 8 },
  };
  Plotly.react("chart-ladder-wr", [traceHasty, traceGreedy], {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Win Rate (%)", range: [0, 100] },
    shapes: [
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: 50, y1: 50, line: { color: "#8b949e", dash: "dot", width: 1 } },
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: 33.2, y1: 33.2, line: { color: "#58a6ff", dash: "dash", width: 1 } },
    ],
  }, { responsive: true });

  const traceSpread = {
    x: labels,
    y: rows.map(r => r.spread_vs_hasty ?? null),
    type: "bar",
    name: "Spread vs HastyBot",
    marker: { color: rows.map(r => (r.spread_vs_hasty ?? 0) >= 0 ? "#3fb950" : "#58a6ff") },
    yaxis: "y",
  };
  const traceExch = {
    x: labels,
    y: rows.map(r => r.exchange_rate != null ? r.exchange_rate * 100 : null),
    mode: "lines+markers",
    name: "Exchange %",
    line: { color: "#d29922", width: 2 },
    yaxis: "y2",
  };
  const traceBingo = {
    x: labels,
    y: rows.map(r => r.bingo_rate != null ? r.bingo_rate * 100 : null),
    mode: "lines+markers",
    name: "Bingo %",
    line: { color: "#bc8cff", width: 2 },
    yaxis: "y2",
  };
  Plotly.react("chart-ladder-spread", [traceSpread, traceExch, traceBingo], {
    ...PLOT_LAYOUT_BASE,
    margin: { l: 55, r: 55, t: 20, b: 60 },
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Mean Spread (pts)" },
    yaxis2: { title: "Rate (%)", overlaying: "y", side: "right", showgrid: false, rangemode: "tozero" },
  }, { responsive: true });
}

function renderCurvePills() {
  const container = document.getElementById("curve-run-pills");
  const metricRuns = STATE.runs.filter(r => r.has_metrics);
  if (!STATE.initializedCurves && metricRuns.length > 0) {
    for (const r of metricRuns) {
      if (r.status !== "smoke") STATE.selectedCurveRuns.add(r.run_id);
    }
    if (STATE.selectedCurveRuns.size === 0) STATE.selectedCurveRuns.add(metricRuns[metricRuns.length - 1].run_id);
    STATE.initializedCurves = true;
  }
  container.innerHTML = "";
  if (metricRuns.length === 0) {
    container.innerHTML = `<span class="muted">No runs with metrics.jsonl yet.</span>`;
    return;
  }
  for (const r of metricRuns) {
    const lbl = document.createElement("label");
    lbl.className = "run-pill";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = STATE.selectedCurveRuns.has(r.run_id);
    cb.addEventListener("change", () => {
      if (cb.checked) STATE.selectedCurveRuns.add(r.run_id);
      else STATE.selectedCurveRuns.delete(r.run_id);
      renderTrainingCurves();
    });
    lbl.appendChild(cb);
    lbl.appendChild(document.createTextNode(r.run_id));
    container.appendChild(lbl);
  }
}

async function renderTrainingCurves() {
  const selected = [...STATE.selectedCurveRuns];
  const alpha = parseFloat(document.getElementById("ema-slider").value);
  const logY = document.getElementById("log-y").checked;
  const xKey = document.querySelector('input[name="xaxis"]:checked').value;

  await Promise.all(selected.map(async rid => {
    const res = await fetchJson(`/api/runs/${encodeURIComponent(rid)}/metrics`);
    STATE.metricsCache[rid] = res.metrics || [];
  }));

  const lossT = [], headT = [], gradT = [], valT = [], tputT = [], lrT = [], auxLossT = [], auxRatioT = [];

  for (const rid of selected) {
    const rows = STATE.metricsCache[rid] || [];
    if (!rows.length) continue;
    const shortName = rid.replace(/^2026-\d\d-\d\d-/, "");
    const t0 = rows[0].wall_time ?? 0;
    const xs = rows.map(m => xKey === "wall_time_min"
      ? (m.wall_time != null ? (m.wall_time - t0) / 60.0 : (m.elapsed_sec ?? 0) / 60.0)
      : (m.step ?? 0));

    const addSeries = (arr, field, label, dash = "solid", scale = 1.0) => {
      const fx = [], fy = [];
      for (let i = 0; i < rows.length; i++) {
        const v = rows[i][field];
        if (v != null && !Number.isNaN(v)) { fx.push(xs[i]); fy.push(v * scale); }
      }
      if (fy.length) {
        arr.push({
          x: fx,
          y: emaSmooth(fy, alpha),
          mode: fy.length < 25 ? "lines+markers" : "lines",
          name: `${shortName} ${label}`,
          line: { dash, width: 2 },
        });
      }
    };

    addSeries(lossT, "loss", "total");
    addSeries(headT, "wdl_loss", "wdl", "solid");
    addSeries(headT, "spread_loss", "spread", "dot");
    addSeries(gradT, "grad_norm_total", "total", "solid");
    addSeries(gradT, "grad_norm_wdl", "wdl", "dash");
    addSeries(gradT, "grad_norm_spread", "spread", "dot");
    addSeries(valT, "val_wr_vs_hasty", "vs Hasty", "solid", 100.0);
    addSeries(valT, "val_wr_vs_greedy", "vs Greedy", "dash", 100.0);
    addSeries(tputT, "steps_per_sec", "steps/s", "solid");
    addSeries(tputT, "games_per_sec", "games/s", "dot");
    addSeries(lrT, "lr", "lr", "solid");
    addSeries(auxLossT, "aux_loss_my", "my", "solid");
    addSeries(auxLossT, "aux_loss_opp", "opp", "dash");
    addSeries(auxLossT, "aux_loss_my_win", "my|win", "dot");
    addSeries(auxLossT, "aux_loss_opp_win", "opp|owin", "dashdot");
    addSeries(auxRatioT, "aux_ratio_my", "my", "solid");
    addSeries(auxRatioT, "aux_ratio_opp", "opp", "dash");
    addSeries(auxRatioT, "aux_ratio_my_win", "my|win", "dot");
    addSeries(auxRatioT, "aux_ratio_opp_win", "opp|owin", "dashdot");
  }

  const xTitle = xKey === "wall_time_min" ? "Wall Time (min)" : "Training Step";
  const yType = logY ? "log" : "linear";
  const mkLayout = (yTitle, useLog = false) => ({
    ...PLOT_LAYOUT_BASE,
    xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: xTitle },
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: yTitle, type: useLog ? yType : "linear" },
  });

  Plotly.react("plot-loss", lossT, mkLayout("Loss", true), { responsive: true });
  Plotly.react("plot-head-loss", headT, mkLayout("Head Loss", true), { responsive: true });
  Plotly.react("plot-grads", gradT, mkLayout("L2 Grad Norm", true), { responsive: true });
  Plotly.react("plot-val-wr", valT, mkLayout("Win Rate (%)", false), { responsive: true });
  Plotly.react("plot-tput", tputT, mkLayout("Rate (/s)", false), { responsive: true });
  Plotly.react("plot-lr", lrT, mkLayout("LR", false), { responsive: true });
  Plotly.react("plot-aux-loss", auxLossT, mkLayout("Spatial BCE", true), { responsive: true });
  Plotly.react("plot-aux-ratio", auxRatioT, mkLayout("Grad Ratio vs Primary", false), { responsive: true });
}

/* ---------- EMERGENCE TAB ---------- */
async function renderEmergence() {
  const data = await fetchJson("/api/probes");
  STATE.probesData = data;
  const emptyEl = document.getElementById("emergence-empty");
  const contEl = document.getElementById("emergence-content");
  if (!data.available || !data.checkpoints || !data.checkpoints.length) {
    emptyEl.style.display = "block";
    contEl.style.display = "none";
    return;
  }
  emptyEl.style.display = "none";
  contEl.style.display = "block";

  const ckpts = data.checkpoints;
  const xs = ckpts.map(c => c.label);
  const mk = (key, name, color, dash = "solid") => ({
    x: xs,
    y: ckpts.map(c => c.probes?.[key] ?? null),
    mode: "lines+markers",
    name,
    line: { color, dash, width: 2.5 },
    marker: { size: 7 },
  });

  Plotly.react("plot-emerge-leave", [
    mk("klv2_leave_r2", "Q-Head KLV2 Leave R²", "#58a6ff"),
    mk("trunk_best_klv2_r2", "Trunk Best KLV2 R²", "#79c0ff", "dash"),
    mk("leave_vc_balance_r2", "Leave V/C Balance R²", "#3fb950"),
    mk("leave_s_blank_auc", "Leave S/Blank AUC", "#d29922", "dot"),
  ], {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Probe R² / ROC-AUC", range: [0, 1.02] },
  }, { responsive: true });

  Plotly.react("plot-emerge-defense", [
    mk("opp_next_score_r2", "Opp Next Score R²", "#f85149"),
    mk("opp_high_reply_auc", "Opp ≥40 Reply AUC", "#ff7b72", "dash"),
    mk("lane_openness_r2", "Open TW/DW Lanes R²", "#bc8cff"),
    mk("next_turn_bingo_auc", "Next-Turn Bingo AUC (t+2)", "#3fb950"),
    mk("current_has_bingo_auc", "Current Has Bingo AUC", "#58a6ff", "dot"),
  ], {
    ...PLOT_LAYOUT_BASE,
    yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Probe R² / ROC-AUC" },
  }, { responsive: true });

  const tbody = document.getElementById("probes-tbody");
  tbody.innerHTML = "";
  for (const c of ckpts) {
    const p = c.probes || {};
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${c.label}</td>
      <td>${c.rung ?? "—"}</td>
      <td>${c.gen ?? "—"}</td>
      <td class="mono">${fmtNum(p.klv2_leave_r2, 3)}</td>
      <td class="mono">${fmtNum(p.trunk_best_klv2_r2, 3)}</td>
      <td class="mono">${fmtNum(p.leave_vc_balance_r2, 3)}</td>
      <td class="mono">${fmtNum(p.leave_s_blank_auc, 3)}</td>
      <td class="mono">${fmtNum(p.next_turn_bingo_auc, 3)}</td>
      <td class="mono">${fmtNum(p.current_has_bingo_auc, 3)}</td>
      <td class="mono">${fmtNum(p.opp_next_score_r2, 3)}</td>
      <td class="mono">${fmtNum(p.opp_high_reply_auc, 3)}</td>
      <td class="mono">${fmtNum(p.lane_openness_r2, 3)}</td>
    `;
    tbody.appendChild(tr);
  }
}

/* ---------- BOARD & DISAGREEMENTS TAB ---------- */
const BONUS_GRID = (() => {
  const g = Array.from({ length: 15 }, () => Array(15).fill(""));
  const set = (pts, cls) => { for (const [r, c] of pts) g[r][c] = cls; };
  set([[0,0],[0,7],[0,14],[7,0],[7,14],[14,0],[14,7],[14,14]], "tw");
  set([[1,1],[2,2],[3,3],[4,4],[7,7],[1,13],[2,12],[3,11],[4,10],[13,1],[12,2],[11,3],[10,4],[13,13],[12,12],[11,11],[10,10]], "dw");
  set([[1,5],[1,9],[5,1],[5,5],[5,9],[5,13],[9,1],[9,5],[9,9],[9,13],[13,5],[13,9]], "tl");
  set([[0,3],[0,11],[2,6],[2,8],[3,0],[3,7],[3,14],[6,2],[6,6],[6,8],[6,12],[7,3],[7,11],[8,2],[8,6],[8,8],[8,12],[11,0],[11,7],[11,14],[12,6],[12,8],[14,3],[14,11]], "dl");
  return g;
})();

function renderBoardAndDisagreements() {
  const data = STATE.disagreementsData;
  const emptyEl = document.getElementById("board-empty");
  const contEl = document.getElementById("board-content");
  if (!data || !data.available || !data.disagreements || !data.disagreements.length) {
    emptyEl.style.display = "block";
    contEl.style.display = "none";
    return;
  }
  emptyEl.style.display = "none";
  contEl.style.display = "block";

  const s = data.summary || {};
  document.getElementById("disagree-kpis").innerHTML = `
    <div class="kpi-box"><div class="kpi-label">Model</div><div class="kpi-val mono" style="font-size:13px;">${(s.run_id || "").replace(/^2026-\d\d-\d\d-/, "")}</div></div>
    <div class="kpi-box"><div class="kpi-label">Judged (4-Ply Sim)</div><div class="kpi-val mono">${s.total_judged ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Smart Wins</div><div class="kpi-val mono" style="color:var(--green);">${s.smart_wins_count ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Blind Spots</div><div class="kpi-val mono" style="color:var(--red);">${s.blind_spots_count ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Tossups</div><div class="kpi-val mono" style="color:var(--amber);">${s.tossups_count ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Mean 4-Ply Eq Δ</div><div class="kpi-val mono">${s.mean_sim_eq_delta >= 0 ? "+" : ""}${fmtNum(s.mean_sim_eq_delta, 2)}</div></div>
  `;

  const all = data.disagreements;
  const filtered = STATE.disagreeFilter === "all"
    ? all
    : all.filter(d => d.sim?.verdict === STATE.disagreeFilter);
  document.getElementById("disagree-list-title").textContent = `Positions (${filtered.length})`;

  if (!STATE.selectedDisagreeId || !filtered.some(d => d.id === STATE.selectedDisagreeId)) {
    STATE.selectedDisagreeId = filtered.length ? filtered[0].id : null;
  }

  const listEl = document.getElementById("disagree-list");
  listEl.innerHTML = "";
  for (const item of filtered) {
    const div = document.createElement("div");
    div.className = "disagree-item" + (item.id === STATE.selectedDisagreeId ? " selected" : "");
    const v = item.sim?.verdict || "tossup";
    const eqD = item.sim?.sim_eq_delta ?? 0;
    div.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span class="mono"><strong>${item.id}</strong> (bag ${item.bag_size})</span>
        <span class="badge ${v}">${v.replace("_", " ")} (${eqD >= 0 ? "+" : ""}${eqD.toFixed(1)})</span>
      </div>
      <div class="muted mono" style="margin-top:3px;">
        M: <span style="color:#3fb950;">${item.model_move}</span> (${item.model_score}) vs
        H: <span style="color:#f0883e;">${item.hasty_move}</span> (${item.hasty_score})
      </div>
    `;
    div.addEventListener("click", () => {
      STATE.selectedDisagreeId = item.id;
      renderBoardAndDisagreements();
    });
    listEl.appendChild(div);
  }

  const cur = filtered.find(d => d.id === STATE.selectedDisagreeId);
  if (cur) renderSingleBoard(cur);
}

function renderSingleBoard(item) {
  const overlayMode = document.getElementById("move-overlay-sel").value;
  const heatKey = document.getElementById("heatmap-sel").value;
  const rackHtml = [...(item.rack || "")].map(ch => `<span class="rack-tile">${ch}</span>`).join("");
  document.getElementById("board-meta").innerHTML = `
    <strong>${item.id}</strong> • Turn ${item.turn} • Bag: <strong>${item.bag_size}</strong> •
    Score: <strong class="mono">${item.my_score} – ${item.opp_score}</strong> •
    Rack: <span class="rack-tiles">${rackHtml}</span>
  `;

  const modelMap = new Map();
  const hastyMap = new Map();
  for (const t of (item.model_placed || [])) modelMap.set(`${t.r},${t.c}`, t);
  for (const t of (item.hasty_placed || [])) hastyMap.set(`${t.r},${t.c}`, t);

  const heat = (heatKey !== "none" && item.heatmaps && item.heatmaps[heatKey]) ? item.heatmaps[heatKey] : null;
  let maxH = 0.01;
  if (heat) {
    for (let r = 0; r < 15; r++) for (let c = 0; c < 15; c++) if (heat[r][c] > maxH) maxH = heat[r][c];
  }
  const isOppHeat = heatKey.startsWith("opp_");

  const grid = document.getElementById("crossword-board");
  grid.innerHTML = "";
  const corner = document.createElement("div");
  corner.className = "sq-hdr";
  grid.appendChild(corner);
  for (let c = 0; c < 15; c++) {
    const h = document.createElement("div");
    h.className = "sq-hdr";
    h.textContent = String.fromCharCode(65 + c);
    grid.appendChild(h);
  }

  for (let r = 0; r < 15; r++) {
    const rh = document.createElement("div");
    rh.className = "sq-hdr";
    rh.textContent = String(r + 1);
    grid.appendChild(rh);
    for (let c = 0; c < 15; c++) {
      const cell = document.createElement("div");
      const tVal = item.board_tiles[r][c];
      const isBl = item.board_is_blank[r][c];
      const bonus = BONUS_GRID[r][c];
      const key = `${r},${c}`;
      const mTile = (overlayMode === "both" || overlayMode === "model") ? modelMap.get(key) : null;
      const hTile = (overlayMode === "both" || overlayMode === "hasty") ? hastyMap.get(key) : null;

      let cls = "sq";
      if (tVal > 0) {
        cls += " tile" + (isBl ? " blank" : "");
        cell.textContent = String.fromCharCode(64 + tVal);
      } else {
        if (bonus) cls += ` b-${bonus}`;
        cell.textContent = (r === 7 && c === 7) ? "★" : bonus.toUpperCase();
      }
      if (mTile && hTile) cls += " mv-both";
      else if (mTile) cls += " mv-model";
      else if (hTile) cls += " mv-hasty";
      cell.className = cls;

      if (heat && tVal === 0) {
        const p = heat[r][c];
        if (p > 0.002) {
          const alpha = Math.min(0.82, Math.pow(p / maxH, 0.7) * 0.78);
          const ov = document.createElement("div");
          ov.className = "sq-heat";
          ov.style.background = isOppHeat
            ? `rgba(248, 81, 73, ${alpha.toFixed(3)})`
            : `rgba(56, 189, 248, ${alpha.toFixed(3)})`;
          cell.appendChild(ov);
          if (p >= maxH * 0.35 && !mTile && !hTile) {
            const lbl = document.createElement("span");
            lbl.className = "sq-pct";
            lbl.textContent = Math.round(p * 100);
            cell.appendChild(lbl);
          }
        }
        cell.title = `${String.fromCharCode(65 + c)}${r + 1}: P(${heatKey}) = ${(p * 100).toFixed(2)}%`;
      }

      if (mTile && !tVal) {
        const g = document.createElement("div");
        g.className = "sq-ghost g-model";
        g.textContent = mTile.is_blank ? mTile.letter.toLowerCase() : mTile.letter;
        cell.appendChild(g);
      } else if (hTile && !tVal) {
        const g = document.createElement("div");
        g.className = "sq-ghost g-hasty";
        g.textContent = hTile.is_blank ? hTile.letter.toLowerCase() : hTile.letter;
        cell.appendChild(g);
      }
      grid.appendChild(cell);
    }
  }

  const sim = item.sim || {};
  const v = sim.verdict || "tossup";
  document.getElementById("move-compare-card").innerHTML = `
    <div style="margin-bottom:10px;">
      Verdict (MAGPIE ${sim.plies ?? 4}-Ply Sim):
      <span class="badge ${v}" style="font-size:12px;">${v.replace("_", " ").toUpperCase()}</span>
      <span class="mono" style="margin-left:8px;">
        Sim Eq Δ: <strong>${sim.sim_eq_delta >= 0 ? "+" : ""}${fmtNum(sim.sim_eq_delta, 2)}</strong> |
        Sim WP Δ: <strong>${sim.sim_wp_delta >= 0 ? "+" : ""}${fmtNum(sim.sim_wp_delta, 2)}%</strong>
      </span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Metric</th>
          <th style="color:#3fb950;">Rung 2 Model</th>
          <th style="color:#f0883e;">HastyBot (KLV2)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Move</td><td class="mono"><strong>${item.model_move}</strong></td><td class="mono"><strong>${item.hasty_move}</strong></td></tr>
        <tr><td>Immediate Score</td><td class="mono">${item.model_score}</td><td class="mono">${item.hasty_score}</td></tr>
        <tr><td>Leave</td><td class="mono">${item.model_leave || "∅"}</td><td class="mono">${item.hasty_leave || "∅"}</td></tr>
        <tr><td>KLV2 Leave (ref)</td><td class="mono">${item.model_klv != null ? fmtNum(item.model_klv, 2) : "—"}</td><td class="mono">${item.hasty_klv != null ? fmtNum(item.hasty_klv, 2) : "—"}</td></tr>
        <tr><td>Model Pred WP</td><td class="mono">${fmtNum(item.model_wp, 2)}%</td><td class="mono">${fmtNum(item.hasty_wp, 2)}%</td></tr>
        <tr><td>Model Pred Spread</td><td class="mono">${item.model_spread >= 0 ? "+" : ""}${fmtNum(item.model_spread, 1)}</td><td class="mono">${item.hasty_spread >= 0 ? "+" : ""}${fmtNum(item.hasty_spread, 1)}</td></tr>
        <tr><td><strong>MAGPIE Sim WP</strong></td><td class="mono"><strong>${fmtNum(sim.model_wp_pct, 2)}%</strong></td><td class="mono"><strong>${fmtNum(sim.hasty_wp_pct, 2)}%</strong></td></tr>
        <tr><td><strong>MAGPIE Sim Eq</strong></td><td class="mono"><strong>${fmtNum(sim.model_sim_eq, 2)}</strong></td><td class="mono"><strong>${fmtNum(sim.hasty_sim_eq, 2)}</strong></td></tr>
      </tbody>
    </table>
    <div class="muted mono" style="margin-top:10px; font-size:11px; word-break:break-all;">CGP: ${item.cgp}</div>
  `;
}

async function loadDisagreements() {
  STATE.disagreementsData = await fetchJson("/api/disagreements");
  renderBoardAndDisagreements();
}

function populateDetailSelect() {
  const sel = document.getElementById("detail-select");
  const prev = STATE.selectedRunId;
  sel.innerHTML = "";
  for (const r of STATE.runs) {
    const opt = document.createElement("option");
    opt.value = r.run_id;
    opt.textContent = `${r.run_id} [${r.status ?? "?"}]`;
    sel.appendChild(opt);
  }
  if (prev && STATE.runs.some(r => r.run_id === prev)) {
    sel.value = prev;
  } else if (STATE.runs.length > 0) {
    STATE.selectedRunId = STATE.runs[STATE.runs.length - 1].run_id;
    sel.value = STATE.selectedRunId;
  }
}

async function openRunDetail(runId, switchTab = false) {
  STATE.selectedRunId = runId;
  document.getElementById("detail-select").value = runId;
  renderTable();
  if (switchTab) activateTab("detail");
  try {
    const d = await fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
    document.getElementById("detail-notes").textContent = d.notes_md ?? "(no notes.md)";
    document.getElementById("detail-eval").textContent = d.eval_json ? JSON.stringify(d.eval_json, null, 2) : "(no eval.json)";
    document.getElementById("detail-config").textContent = d.config_yaml ?? "(no config.yaml)";
    const idx = d.index_entry || {};
    document.getElementById("detail-meta").textContent =
      `rung=${idx.rung ?? "?"} gen=${idx.gen ?? "?"} status=${idx.status ?? "?"} sha=${idx.git_sha ?? "?"}`;
  } catch (e) {
    document.getElementById("detail-notes").textContent = String(e);
  }
}

function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "curves") renderTrainingCurves();
  if (tabName === "ladder") renderLadderCharts();
  if (tabName === "emergence") renderEmergence();
  if (tabName === "board") loadDisagreements();
  if (tabName === "detail" && STATE.selectedRunId) openRunDetail(STATE.selectedRunId, false);
}

async function refreshAll() {
  try {
    const data = await fetchJson("/api/runs");
    STATE.runs = data.runs || [];
    document.getElementById("status-text").textContent =
      `${STATE.runs.length} runs • updated ${new Date().toLocaleTimeString()}`;
    populateDetailSelect();
    renderTable();
    renderLadderCharts();
    renderCurvePills();
    if (document.getElementById("tab-curves").classList.contains("active")) {
      await renderTrainingCurves();
    }
    if (STATE.selectedRunId) {
      await openRunDetail(STATE.selectedRunId, false);
    }
  } catch (e) {
    document.getElementById("status-text").textContent = `Error: ${e.message}`;
  }
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});
document.querySelectorAll("#runs-table th[data-key]").forEach(th => {
  th.addEventListener("click", () => {
    const k = th.dataset.key;
    if (STATE.sortKey === k) STATE.sortAsc = !STATE.sortAsc;
    else { STATE.sortKey = k; STATE.sortAsc = false; }
    renderTable();
  });
});
document.getElementById("hide-smoke").addEventListener("change", () => { renderTable(); renderLadderCharts(); });
document.getElementById("refresh-btn").addEventListener("click", refreshAll);
document.getElementById("detail-select").addEventListener("change", e => openRunDetail(e.target.value, false));
document.getElementById("ema-slider").addEventListener("input", e => {
  document.getElementById("ema-val").textContent = Number(e.target.value).toFixed(2);
  renderTrainingCurves();
});
document.getElementById("log-y").addEventListener("change", renderTrainingCurves);
document.querySelectorAll('input[name="xaxis"]').forEach(el => el.addEventListener("change", renderTrainingCurves));
document.querySelectorAll(".disagree-filter").forEach(btn => {
  btn.addEventListener("click", () => {
    STATE.disagreeFilter = btn.dataset.filter;
    renderBoardAndDisagreements();
  });
});
document.getElementById("move-overlay-sel").addEventListener("change", renderBoardAndDisagreements);
document.getElementById("heatmap-sel").addEventListener("change", renderBoardAndDisagreements);

setInterval(() => {
  if (document.getElementById("auto-refresh").checked) refreshAll();
}, 15000);

refreshAll();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
