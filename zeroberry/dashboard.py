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


def _infer_rung_gen(run_id: str) -> tuple[int | None, int | None]:
    m_rung = re.search(r"(?:^|-)r(\d+)(?:-|[a-z]|$)", run_id)
    m_gen = re.search(r"(?:^|-)gen(\d+)(?:-|[a-z]|$)", run_id)
    rung = int(m_rung.group(1)) if m_rung else None
    gen = int(m_gen.group(1)) if m_gen else None
    return rung, gen


def _infer_train_family(run_id: str, rung: int | None) -> str:
    if re.search(r"(?:^|-)as(?:-|$)", run_id):
        return "afterstate"
    if rung is not None and rung >= 3:
        return "q_distill"
    return "selfplay"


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
                inferred_rung, inferred_gen = _infer_rung_gen(rid)
                ordered_ids.append(rid)
                by_id[rid] = {
                    "run_id": rid,
                    "rung": inferred_rung if inferred_rung is not None else 1,
                    "gen": inferred_gen,
                    "status": "running",
                    "takeaway": "(in progress)",
                }

    out: list[dict[str, Any]] = []
    for rid in ordered_ids:
        entry = by_id[rid]
        rdir = runs_root / rid
        metrics_path = rdir / "metrics.jsonl"
        entry["has_metrics"] = metrics_path.exists()
        entry["has_config"] = (rdir / "config.yaml").exists()
        entry["has_eval"] = (rdir / "eval.json").exists()
        entry["has_notes"] = (rdir / "notes.md").exists()
        rung_val = entry.get("rung")
        if rung_val is None:
            rung_val, _ = _infer_rung_gen(rid)
        entry["train_family"] = _infer_train_family(rid, int(rung_val) if rung_val is not None else None)
        if entry["has_metrics"]:
            try:
                entry["metrics_mtime"] = metrics_path.stat().st_mtime
            except OSError:
                entry["metrics_mtime"] = 0.0

        # Enrich with behavior stats and vs_prev from eval.json if available
        ev = _read_json(rdir / "eval.json")
        if isinstance(ev, dict):
            vs_h = ev.get("vs_hasty")
            if isinstance(vs_h, dict):
                entry.setdefault("spread_ci95_vs_hasty", vs_h.get("spread_ci95"))
                entry.setdefault("mean_p0_score_vs_hasty", vs_h.get("mean_p0_score"))
                entry.setdefault("mean_p1_score_vs_hasty", vs_h.get("mean_p1_score"))
                beh = vs_h.get("behavior")
                if isinstance(beh, dict):
                    entry.setdefault("exchange_rate", beh.get("exchange_rate"))
                    entry.setdefault("bingo_rate", beh.get("bingo_rate"))
                    entry.setdefault("avg_tiles_played", beh.get("avg_tiles_played"))
            vs_g = ev.get("vs_greedy")
            if isinstance(vs_g, dict):
                entry.setdefault("spread_vs_greedy", vs_g.get("mean_spread"))
                entry.setdefault("spread_ci95_vs_greedy", vs_g.get("spread_ci95"))
                entry.setdefault("mean_p0_score_vs_greedy", vs_g.get("mean_p0_score"))
                entry.setdefault("mean_p1_score_vs_greedy", vs_g.get("mean_p1_score"))
                gbeh = vs_g.get("behavior")
                if isinstance(gbeh, dict):
                    entry.setdefault("exchange_rate_vs_greedy", gbeh.get("exchange_rate"))
                    entry.setdefault("bingo_rate_vs_greedy", gbeh.get("bingo_rate"))
            vs_prev = ev.get("vs_prev")
            if isinstance(vs_prev, dict):
                entry.setdefault("win_rate_vs_prev", vs_prev.get("win_rate"))
                entry.setdefault("ci95_vs_prev", vs_prev.get("ci95"))
        out.append(entry)
    return out


_MACONDO_EVAL_CACHE: dict[Path, tuple[int, int, dict[str, Any] | None]] = {}

_OPPONENT_LABELS: dict[str, str] = {
    "hasty": "HastyBot (Classic KLV2)",
    "greedy": "Greedy (Raw Score)",
    "macondo-tf": "macondo-tf",
    "bestbot": "BestBot (Macondo)",
    "macondo-tf-selfplay": "macondo-tf-selfplay",
    "macondo-sim2": "macondo-sim2",
    "macondo-sim5": "macondo-sim5",
    "macondo-auto": "macondo-auto",
}

_OPPONENT_ORDER: tuple[str, ...] = (
    "hasty",
    "greedy",
    "macondo-tf",
    "bestbot",
    "macondo-tf-selfplay",
    "macondo-sim2",
    "macondo-sim5",
    "macondo-auto",
)


def _short_ckpt_name(path_str: Any) -> str | None:
    if not path_str:
        return None
    s = str(path_str)
    if s in ("hasty", "greedy"):
        return s
    p = Path(s)
    if p.name.endswith(".pt") and p.parent.name:
        return p.parent.name
    return p.stem


def _format_macondo_budget(bot: str, spec: Any) -> str:
    if not isinstance(spec, dict):
        return ""
    kind = str(spec.get("kind") or "")
    parts: list[str] = []
    movetime = int(spec.get("movetime_ms") or 0)
    if kind in ("sim", "auto"):
        parts.append(f"{movetime}ms" if movetime > 0 else "uncapped")
        cands = spec.get("sim_candidates")
        if cands is not None and int(cands) not in (50, 100):
            parts.append(f"c={int(cands)}")
        if kind == "auto" and int(spec.get("infer_budget") or 0) == 0 and movetime > 0:
            parts.append("no-infer")
    return ", ".join(parts)


def _clean_macondo_label(stem: str, bot: str, agent: Any) -> str:
    if str(agent) == "hasty" and stem.startswith("hasty_"):
        return "hasty (baseline)"
    bot_us = bot.replace("-", "_")
    label = stem
    for tok in (f"_vs_{bot_us}", f"_vs_{bot}", "_vs_tf"):
        if tok in label:
            label = label.replace(tok, "")
    return label or stem


def _read_macondo_eval_cached(path: Path) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        _MACONDO_EVAL_CACHE.pop(path, None)
        return None
    cached = _MACONDO_EVAL_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    data = _read_json(path)
    if not isinstance(data, dict) or not data.get("macondo_bot") or data.get("win_rate") is None:
        _MACONDO_EVAL_CACHE[path] = (st.st_mtime_ns, st.st_size, None)
        return None
    _MACONDO_EVAL_CACHE[path] = (st.st_mtime_ns, st.st_size, data)
    return data


def load_matchups() -> dict[str, Any]:
    """Build per-opponent progression series across built-in MAGPIE and external Macondo bots."""
    runs = load_runs_list()
    by_opp: dict[str, list[dict[str, Any]]] = {"hasty": [], "greedy": []}

    for r in runs:
        rid = str(r.get("run_id") or "")
        short = re.sub(r"^2026-\d\d-\d\d-", "", rid)
        status = str(r.get("status") or "unknown")
        is_smoke = status == "smoke"
        is_base = status == "baseline" or rid == "2026-12-09-r0-00-greedy-baseline"

        if r.get("win_rate_vs_hasty") is not None:
            by_opp["hasty"].append(
                {
                    "id": rid,
                    "run_id": rid,
                    "label": short,
                    "opponent": "hasty",
                    "split": r.get("eval_split"),
                    "pairs": r.get("eval_pairs"),
                    "win_rate": r.get("win_rate_vs_hasty"),
                    "ci95": r.get("ci95_vs_hasty"),
                    "spread": r.get("spread_vs_hasty"),
                    "spread_ci95": r.get("spread_ci95_vs_hasty"),
                    "exchange_rate": r.get("exchange_rate"),
                    "bingo_rate": r.get("bingo_rate"),
                    "agent_mean_score": r.get("mean_p0_score_vs_hasty"),
                    "opp_mean_score": r.get("mean_p1_score_vs_hasty"),
                    "win_rate_vs_greedy": r.get("win_rate_vs_greedy"),
                    "ci95_vs_greedy": r.get("ci95_vs_greedy"),
                    "status": status,
                    "is_smoke_or_latency": is_smoke,
                    "is_baseline": is_base,
                }
            )

        if r.get("win_rate_vs_greedy") is not None:
            by_opp["greedy"].append(
                {
                    "id": rid,
                    "run_id": rid,
                    "label": short,
                    "opponent": "greedy",
                    "split": r.get("eval_split"),
                    "pairs": r.get("eval_pairs"),
                    "win_rate": r.get("win_rate_vs_greedy"),
                    "ci95": r.get("ci95_vs_greedy"),
                    "spread": r.get("spread_vs_greedy"),
                    "spread_ci95": r.get("spread_ci95_vs_greedy"),
                    "exchange_rate": r.get("exchange_rate_vs_greedy"),
                    "bingo_rate": r.get("bingo_rate_vs_greedy"),
                    "agent_mean_score": r.get("mean_p0_score_vs_greedy"),
                    "opp_mean_score": r.get("mean_p1_score_vs_greedy"),
                    "status": status,
                    "is_smoke_or_latency": is_smoke,
                    "is_baseline": is_base,
                }
            )

    # Discover all Macondo H2H eval JSONs under runs/<run_dir>/*.json
    runs_root = _runs_dir()
    macondo_raw: dict[str, list[tuple[tuple[int, float, str, str], dict[str, Any]]]] = {}
    if runs_root.is_dir():
        for child in sorted(runs_root.iterdir()):
            if not child.is_dir() or child.name in ("disagreements", "probes"):
                continue
            if not _SAFE_RUN_ID.match(child.name):
                continue
            for jpath in sorted(child.glob("*.json")):
                if jpath.name == "eval.json" or jpath.name.startswith("."):
                    continue
                data = _read_macondo_eval_cached(jpath)
                if data is None:
                    continue
                bot = str(data["macondo_bot"]).strip()
                pairs = int(data.get("pairs") or 0)
                is_lat = jpath.stem.startswith("lat_") or (0 < pairs < 50)
                agent_raw = data.get("agent")
                is_base = str(agent_raw) in ("hasty", "greedy")
                agent_ms = data.get("agent_ms_per_move") if isinstance(data.get("agent_ms_per_move"), dict) else {}
                opp_ms = data.get("macondo_ms_per_move") if isinstance(data.get("macondo_ms_per_move"), dict) else {}
                try:
                    mtime = jpath.stat().st_mtime
                except OSError:
                    mtime = 0.0
                entry = {
                    "id": f"{child.name}/{jpath.stem}",
                    "run_id": child.name,
                    "label": _clean_macondo_label(jpath.stem, bot, agent_raw),
                    "opponent": bot,
                    "split": data.get("split"),
                    "pairs": pairs,
                    "win_rate": data.get("win_rate"),
                    "ci95": data.get("win_rate_ci95"),
                    "spread": data.get("spread"),
                    "spread_ci95": data.get("spread_ci95"),
                    "exchange_rate": data.get("agent_exchange_rate"),
                    "bingo_rate": data.get("agent_bingo_rate"),
                    "opp_exchange_rate": data.get("macondo_exchange_rate"),
                    "opp_bingo_rate": data.get("macondo_bingo_rate"),
                    "agent_mean_score": data.get("agent_mean_score"),
                    "opp_mean_score": data.get("macondo_mean_score"),
                    "agent_ms_p50": agent_ms.get("p50"),
                    "agent_ms_mean": agent_ms.get("mean"),
                    "opp_ms_p50": opp_ms.get("p50"),
                    "opp_ms_mean": opp_ms.get("mean"),
                    "agent_name": _short_ckpt_name(agent_raw),
                    "as_checkpoint": _short_ckpt_name(data.get("as_checkpoint")),
                    "endgame_solver": data.get("endgame_solver"),
                    "macondo_budget": _format_macondo_budget(bot, data.get("macondo_spec")),
                    "status": "baseline" if is_base else ("latency" if is_lat else "complete"),
                    "is_smoke_or_latency": is_lat,
                    "is_baseline": is_base,
                    "source_file": f"{child.name}/{jpath.name}",
                }
                sort_key = (0 if is_base else 1, mtime, child.name, jpath.stem)
                macondo_raw.setdefault(bot, []).append((sort_key, entry))

    for bot, items in macondo_raw.items():
        items.sort(key=lambda pair: pair[0])
        entries = [e for _, e in items]
        # Disambiguate any duplicate labels across run directories
        counts: dict[str, int] = {}
        for e in entries:
            counts[e["label"]] = counts.get(e["label"], 0) + 1
        for e in entries:
            if counts[e["label"]] > 1:
                short_dir = e["run_id"].replace("h100-", "")
                e["label"] = f"{short_dir}/{e['label']}"
        by_opp[bot] = entries

    ordered_ids: list[str] = []
    for oid in _OPPONENT_ORDER:
        if by_opp.get(oid):
            ordered_ids.append(oid)
    for oid in sorted(by_opp.keys()):
        if oid not in ordered_ids and by_opp[oid]:
            ordered_ids.append(oid)

    opponents: list[dict[str, Any]] = []
    for oid in ordered_ids:
        entries = by_opp[oid]
        non_smoke = [e for e in entries if not e.get("is_smoke_or_latency")]
        opponents.append(
            {
                "id": oid,
                "label": _OPPONENT_LABELS.get(oid, oid),
                "kind": "builtin" if oid in ("hasty", "greedy") else "macondo",
                "count": len(non_smoke),
                "total_count": len(entries),
            }
        )

    return {"opponents": opponents, "by_opponent": {oid: by_opp[oid] for oid in ordered_ids}}


app = FastAPI(title="zeroberry dashboard", version="0.1.0")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "runs_count": len(load_runs_list())}


@app.get("/api/runs")
def api_runs() -> dict[str, Any]:
    return {"runs": load_runs_list()}


@app.get("/api/matchups")
def api_matchups() -> dict[str, Any]:
    return load_matchups()


@app.get("/api/runs/{run_id}")
def api_run_detail(run_id: str) -> dict[str, Any]:
    rdir = _validate_run_id(run_id)
    runs = {r["run_id"]: r for r in load_runs_list()}
    if run_id not in runs and not rdir.exists():
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    eval_data = _read_json(rdir / "eval.json")
    if eval_data is None and rdir.is_dir():
        extra = {
            p.name: _read_json(p)
            for p in sorted(rdir.glob("*.json"))
            if not p.name.startswith(".")
        }
        extra = {k: v for k, v in extra.items() if v is not None}
        if extra:
            eval_data = extra
    return {
        "run_id": run_id,
        "index_entry": runs.get(run_id),
        "config_yaml": (rdir / "config.yaml").read_text(errors="replace")
        if (rdir / "config.yaml").exists()
        else None,
        "eval_json": eval_data,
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


_DISAGREEMENT_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def _read_disagreement_file(path: Path) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        _DISAGREEMENT_CACHE.pop(path, None)
        return None
    cached = _DISAGREEMENT_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("disagreements"), list):
        return None
    _DISAGREEMENT_CACHE[path] = (st.st_mtime_ns, st.st_size, data)
    return data


def _discover_disagreement_datasets() -> list[tuple[dict[str, Any], Path, dict[str, Any]]]:
    """Discover all disagreement JSON files under `runs/disagreements/*.json` and `runs/<run_id>/disagreements.json`."""
    runs_root = _runs_dir()
    candidates: list[tuple[str, Path]] = []

    disagree_dir = runs_root / "disagreements"
    if disagree_dir.is_dir():
        for child in sorted(disagree_dir.iterdir()):
            if not child.is_file() or child.suffix != ".json" or child.name.startswith("."):
                continue
            stem = child.stem
            if not _SAFE_RUN_ID.match(stem):
                continue
            candidates.append((stem, child))

    if runs_root.is_dir():
        for child in sorted(runs_root.iterdir()):
            if not child.is_dir() or child.name in ("disagreements", "probes"):
                continue
            if not _SAFE_RUN_ID.match(child.name):
                continue
            per_run = child / "disagreements.json"
            if per_run.is_file():
                candidates.append((f"run:{child.name}", per_run))

    discovered: list[tuple[dict[str, Any], Path, dict[str, Any]]] = []
    seen_paths: set[Path] = set()
    for ds_id, path in candidates:
        resolved = path.resolve()
        if resolved in seen_paths:
            continue
        data = _read_disagreement_file(resolved)
        if data is None:
            continue
        seen_paths.add(resolved)
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        run_id = str(summary.get("run_id") or ds_id)
        total_judged = summary.get("total_judged")
        if total_judged is None:
            total_judged = len(data.get("disagreements", []))
        meta = {
            "id": ds_id,
            "run_id": run_id,
            "label": run_id,
            "total_judged": total_judged,
            "smart_wins_count": summary.get("smart_wins_count"),
            "blind_spots_count": summary.get("blind_spots_count"),
            "tossups_count": summary.get("tossups_count"),
            "mean_sim_eq_delta": summary.get("mean_sim_eq_delta"),
            "rank_mode": summary.get("rank_mode"),
            "sim_plies": summary.get("sim_plies"),
        }
        discovered.append((meta, resolved, data))

    # Sort newest / highest-rung models first, deterministic by id
    discovered.sort(key=lambda item: (item[0]["run_id"], item[0]["id"]), reverse=True)
    return discovered


@app.get("/api/disagreements")
def api_disagreements(dataset: str | None = None) -> dict[str, Any]:
    discovered = _discover_disagreement_datasets()
    datasets_meta = [meta for meta, _, _ in discovered]
    if not discovered:
        return {
            "available": False,
            "dataset_id": None,
            "datasets": [],
            "summary": None,
            "disagreements": [],
        }

    chosen_meta, _, chosen_data = discovered[0]
    if dataset is not None:
        match = next((item for item in discovered if item[0]["id"] == dataset), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Disagreement dataset {dataset!r} not found")
        chosen_meta, _, chosen_data = match

    return {
        "available": True,
        "dataset_id": chosen_meta["id"],
        "datasets": datasets_meta,
        **chosen_data,
    }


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
  button.btn, select.btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 13px;
    cursor: pointer;
  }
  button.btn:hover, select.btn:hover { border-color: var(--accent); }
  button.btn.active {
    border-color: var(--accent);
    background: rgba(88, 166, 255, 0.16);
    color: var(--text);
  }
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
  .run-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; max-height: 165px; overflow-y: auto; }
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
    user-select: none;
  }
  .run-pill.checked {
    border-color: var(--accent);
    background: rgba(88, 166, 255, 0.12);
  }
  .run-swatch {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 999px;
    flex-shrink: 0;
  }
  .curve-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
    font-size: 13px;
  }
  .curve-chip-group { display: inline-flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  .btn-sm { padding: 3px 9px; font-size: 12px; }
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
    <div class="card">
      <div class="controls-bar" style="margin-bottom:0; justify-content:space-between;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px;">
          <strong>Opponent:</strong>
          <div id="opponent-pills" style="display:flex; flex-wrap:wrap; gap:6px;"></div>
        </div>
        <div style="display:flex; align-items:center; gap:14px;">
          <span id="opponent-summary" class="muted mono" style="font-size:12px;"></span>
          <label style="font-size:12px; color:var(--muted);">
            <input type="checkbox" id="hide-smoke" checked /> Hide smoke / latency (&lt;50p)
          </label>
        </div>
      </div>
    </div>

    <div class="chart-grid-2">
      <div class="card">
        <h2 id="ladder-wr-title">Paired Win Rate Progression (95% CI)</h2>
        <div id="chart-ladder-wr" class="plot-box-tall"></div>
      </div>
      <div class="card">
        <h2 id="ladder-spread-title">Mean Spread vs. HastyBot &amp; Behavioral Stats</h2>
        <div id="chart-ladder-spread" class="plot-box-tall"></div>
      </div>
    </div>

    <div id="macondo-table-card" class="card" style="display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <h2 id="macondo-table-title" style="margin:0;">Matchups</h2>
        <span class="muted" style="font-size:12px;">Click a row to inspect run details &amp; JSON</span>
      </div>
      <div class="table-wrap">
        <table id="macondo-table">
          <thead>
            <tr>
              <th>Eval</th>
              <th>Run Dir</th>
              <th>Pairs</th>
              <th>Win Rate (95% CI)</th>
              <th>Spread (95% CI)</th>
              <th>Exch%</th>
              <th>Bingo%</th>
              <th>Agent ms (p50)</th>
              <th>Opp ms (p50)</th>
              <th>Config / Budget</th>
            </tr>
          </thead>
          <tbody id="macondo-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <h2 style="margin:0;">Runs Ledger (<span class="mono">runs/index.jsonl</span>) — click a row for details</h2>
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
      <div class="curve-row" style="justify-content:space-between;">
        <div class="curve-chip-group">
          <strong>Presets:</strong>
          <div id="curve-presets" class="curve-chip-group"></div>
        </div>
        <div class="curve-chip-group">
          <strong>Rung:</strong>
          <div id="curve-rung-filters" class="curve-chip-group"></div>
          <strong style="margin-left:8px;">Family:</strong>
          <div id="curve-family-filters" class="curve-chip-group"></div>
        </div>
      </div>

      <div class="controls-bar" style="margin-bottom:10px;">
        <div>
          <strong>EMA Smoothing:</strong>
          <input type="range" id="ema-slider" min="0" max="0.96" step="0.02" value="0.60" />
          <span id="ema-val" class="mono">0.60</span>
        </div>
        <label><input type="checkbox" id="log-y" /> Log Y (losses &amp; grad norms)</label>
        <div>
          <strong>X-axis:</strong>
          <label><input type="radio" name="xaxis" value="step" checked /> Step</label>
          <label><input type="radio" name="xaxis" value="progress" /> Progress (%)</label>
          <label><input type="radio" name="xaxis" value="wall_time_min" /> Wall time (min)</label>
        </div>
        <span id="curve-sel-summary" class="muted mono" style="font-size:12px;"></span>
      </div>

      <div>
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <strong style="font-size:13px;">Runs (<span id="curve-shown-count">0</span> matching filter — newest first):</strong>
          <span id="curve-density-hint" class="muted" style="font-size:12px;"></span>
        </div>
        <div id="curve-run-pills" class="run-pills"></div>
      </div>
    </div>

    <div id="curves-empty" class="card muted" style="display:none;">
      Select 1 or more runs above (or click a preset) to plot training curves.
    </div>

    <div id="curves-grid" class="chart-grid-2">
      <div id="card-plot-loss" class="card"><h2>Total Loss</h2><div id="plot-loss" class="plot-box"></div></div>
      <div id="card-plot-top1" class="card"><h2>Teacher Top-1 Agreement (%)</h2><div id="plot-top1" class="plot-box"></div></div>
      <div id="card-plot-head-loss" class="card"><h2>Primary WDL &amp; Spread Loss</h2><div id="plot-head-loss" class="plot-box"></div></div>
      <div id="card-plot-pair-loss" class="card"><h2>Pairwise Ranking Loss (WP &amp; Spread)</h2><div id="plot-pair-loss" class="plot-box"></div></div>
      <div id="card-plot-val-wr" class="card"><h2>Periodic Validation Win Rate (%)</h2><div id="plot-val-wr" class="plot-box"></div></div>
      <div id="card-plot-val-sp" class="card"><h2>Periodic Validation Spread vs. HastyBot (pts)</h2><div id="plot-val-sp" class="plot-box"></div></div>
      <div id="card-plot-rep-loss" class="card"><h2>Outcome-Cal / Replay Co-Training Loss</h2><div id="plot-rep-loss" class="plot-box"></div></div>
      <div id="card-plot-sp-mae" class="card"><h2>Spread MAE (pts)</h2><div id="plot-sp-mae" class="plot-box"></div></div>
      <div id="card-plot-grads" class="card"><h2>Gradient Norms</h2><div id="plot-grads" class="plot-box"></div></div>
      <div id="card-plot-lr" class="card"><h2>Learning Rate</h2><div id="plot-lr" class="plot-box"></div></div>
      <div id="card-plot-tput" class="card"><h2>Throughput (Steps/s &amp; Games/s)</h2><div id="plot-tput" class="plot-box"></div></div>
      <div id="card-plot-aux-loss" class="card"><h2>Rung 2 Spatial Aux Losses (BCE)</h2><div id="plot-aux-loss" class="plot-box"></div></div>
      <div id="card-plot-aux-ratio" class="card"><h2>Rung 2 Spatial Aux Grad Pull Ratios</h2><div id="plot-aux-ratio" class="plot-box"></div></div>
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
      No disagreement mining data found yet (<span class="mono">runs/disagreements/*.json</span> or <span class="mono">runs/&lt;run_id&gt;/disagreements.json</span>).
    </div>
    <div id="board-content">
      <div id="disagree-kpis" class="kpi-strip"></div>
      <div class="card">
        <div class="controls-bar" style="margin-bottom:0;">
          <div>
            <strong>Model:</strong>
            <select id="disagree-dataset-sel" class="btn" style="min-width:240px;"></select>
          </div>
          <div>
            <strong>Filter:</strong>
            <button class="btn disagree-filter active" data-filter="all">All</button>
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
  matchups: { opponents: [], by_opponent: {} },
  selectedOpponent: "hasty",
  sortKey: null,
  sortAsc: true,
  selectedRunId: null,
  selectedCurveRuns: new Set(),
  curveRungFilter: "all",
  curveFamilyFilter: "all",
  metricsCache: {},
  initializedCurves: false,
  probesData: null,
  disagreementsData: null,
  selectedDisagreeDataset: null,
  disagreeFilter: "all",
  selectedDisagreeId: null,
};

function escHtml(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function shortRunId(rid) {
  return String(rid || "").replace(/^2026-\d\d-\d\d-/, "");
}

function makePlotLayout(overrides = {}) {
  const base = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#e6edf3", size: 12 },
    margin: { l: 55, r: 24, t: 20, b: 60 },
    xaxis: { gridcolor: "#262c36", zerolinecolor: "#30363d" },
    yaxis: { gridcolor: "#262c36", zerolinecolor: "#30363d" },
    legend: { orientation: "h", y: -0.22 },
  };
  return {
    ...base,
    ...overrides,
    font: { ...base.font, ...(overrides.font || {}) },
    margin: { ...base.margin, ...(overrides.margin || {}) },
    xaxis: { ...base.xaxis, ...(overrides.xaxis || {}) },
    yaxis: { ...base.yaxis, ...(overrides.yaxis || {}) },
    legend: { ...base.legend, ...(overrides.legend || {}) },
  };
}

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

function renderOpponentPills() {
  const container = document.getElementById("opponent-pills");
  const opps = STATE.matchups?.opponents || [];
  if (!opps.length) {
    container.innerHTML = `<span class="muted">Loading opponents...</span>`;
    return;
  }
  if (!opps.some(o => o.id === STATE.selectedOpponent)) {
    STATE.selectedOpponent = opps[0].id;
  }
  const hideSmoke = document.getElementById("hide-smoke").checked;
  container.innerHTML = "";
  for (const opp of opps) {
    const cnt = hideSmoke ? opp.count : opp.total_count;
    const btn = document.createElement("button");
    btn.className = "btn" + (opp.id === STATE.selectedOpponent ? " active" : "");
    btn.textContent = `${opp.label} (${cnt})`;
    btn.addEventListener("click", () => {
      STATE.selectedOpponent = opp.id;
      renderOpponentPills();
      renderLadderCharts();
    });
    container.appendChild(btn);
  }
}

function getOpponentMeta(oppId) {
  return (STATE.matchups?.opponents || []).find(o => o.id === oppId) || { id: oppId, label: oppId, kind: "macondo" };
}

function buildHoverText(r, oppLabel) {
  const lines = [`<b>${escHtml(r.label)}</b>`];
  if (r.run_id && r.run_id !== r.label) lines.push(`Run: ${escHtml(r.run_id)}`);
  if (r.pairs) lines.push(`Pairs: ${Number(r.pairs).toLocaleString()} (${escHtml(r.split || "val")})`);
  if (r.win_rate != null) lines.push(`WR vs ${escHtml(oppLabel)}: ${fmtPct(r.win_rate, r.ci95)}`);
  if (r.spread != null) {
    const sgn = r.spread >= 0 ? "+" : "";
    const sci = r.spread_ci95 != null ? ` ± ${fmtNum(r.spread_ci95, 2)}` : "";
    lines.push(`Spread: ${sgn}${fmtNum(r.spread, 2)}${sci} pts`);
  }
  if (r.agent_mean_score != null && r.opp_mean_score != null) {
    lines.push(`Score: ${fmtNum(r.agent_mean_score, 1)} vs ${fmtNum(r.opp_mean_score, 1)}`);
  }
  if (r.exchange_rate != null || r.bingo_rate != null) {
    const ex = r.exchange_rate != null ? `${(r.exchange_rate * 100).toFixed(2)}%` : "—";
    const bg = r.bingo_rate != null ? `${(r.bingo_rate * 100).toFixed(2)}%` : "—";
    lines.push(`Exch: ${ex} | Bingo: ${bg}`);
  }
  if (r.opp_exchange_rate != null || r.opp_bingo_rate != null) {
    const oex = r.opp_exchange_rate != null ? `${(r.opp_exchange_rate * 100).toFixed(2)}%` : "—";
    const obg = r.opp_bingo_rate != null ? `${(r.opp_bingo_rate * 100).toFixed(2)}%` : "—";
    lines.push(`Opp Exch: ${oex} | Opp Bingo: ${obg}`);
  }
  if (r.agent_ms_p50 != null || r.opp_ms_p50 != null) {
    lines.push(`p50 ms/mv: ${fmtNum(r.agent_ms_p50, 1)} vs ${fmtNum(r.opp_ms_p50, 1)}`);
  }
  if (r.macondo_budget) lines.push(`Opp Budget: ${escHtml(r.macondo_budget)}`);
  return lines.join("<br>");
}

function renderMacondoTable(oppMeta, rows) {
  const card = document.getElementById("macondo-table-card");
  if (oppMeta.kind === "builtin") {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  document.getElementById("macondo-table-title").textContent = `Matchups vs. ${oppMeta.label} (${rows.length})`;
  const tbody = document.getElementById("macondo-tbody");
  tbody.innerHTML = "";
  for (const r of rows) {
    const tr = document.createElement("tr");
    tr.className = "run-row" + (r.run_id === STATE.selectedRunId ? " selected" : "");
    const cfgParts = [];
    if (r.agent_name) cfgParts.push(`Q:${shortRunId(r.agent_name)}`);
    if (r.as_checkpoint) cfgParts.push(`AS:${shortRunId(r.as_checkpoint)}`);
    if (r.endgame_solver) cfgParts.push("EG");
    if (r.macondo_budget) cfgParts.push(`opp:${r.macondo_budget}`);
    const spreadStr = r.spread != null
      ? `${r.spread >= 0 ? "+" : ""}${fmtNum(r.spread, 2)}${r.spread_ci95 != null ? ` ± ${fmtNum(r.spread_ci95, 2)}` : ""}`
      : "—";
    tr.innerHTML = `
      <td class="mono">${escHtml(r.label)}${r.is_smoke_or_latency ? ' <span class="badge smoke">lat</span>' : ""}${r.is_baseline ? ' <span class="badge baseline">base</span>' : ""}</td>
      <td class="mono muted">${escHtml(r.run_id)}</td>
      <td class="mono">${r.pairs != null ? Number(r.pairs).toLocaleString() : "—"}</td>
      <td class="mono">${fmtPct(r.win_rate, r.ci95)}</td>
      <td class="mono">${spreadStr}</td>
      <td class="mono">${r.exchange_rate != null ? (r.exchange_rate * 100).toFixed(2) + "%" : "—"}</td>
      <td class="mono">${r.bingo_rate != null ? (r.bingo_rate * 100).toFixed(2) + "%" : "—"}</td>
      <td class="mono">${r.agent_ms_p50 != null ? fmtNum(r.agent_ms_p50, 1) : "—"}</td>
      <td class="mono">${r.opp_ms_p50 != null ? fmtNum(r.opp_ms_p50, 1) : "—"}</td>
      <td class="takeaway mono" style="font-size:11px;">${escHtml(cfgParts.join(" • "))}</td>
    `;
    tr.addEventListener("click", () => openRunDetail(r.run_id, true));
    tbody.appendChild(tr);
  }
}

function renderLadderCharts() {
  const oppId = STATE.selectedOpponent || "hasty";
  const oppMeta = getOpponentMeta(oppId);
  const hideSmoke = document.getElementById("hide-smoke").checked;
  const allRows = (STATE.matchups?.by_opponent?.[oppId] || []);
  const rows = hideSmoke ? allRows.filter(r => !r.is_smoke_or_latency) : allRows;
  const hiddenCount = allRows.length - rows.length;

  document.getElementById("ladder-wr-title").textContent = `Paired Win Rate Progression vs. ${oppMeta.label} (95% CI)`;
  document.getElementById("ladder-spread-title").textContent = `Mean Spread vs. ${oppMeta.label} & Behavioral Stats`;

  const nonBase = rows.filter(r => !r.is_baseline && r.win_rate != null);
  const bestRow = nonBase.reduce((best, r) => (!best || r.win_rate > best.win_rate ? r : best), null);
  const summaryBits = [`${rows.length} eval${rows.length === 1 ? "" : "s"}`];
  if (hiddenCount > 0) summaryBits.push(`${hiddenCount} hidden`);
  if (bestRow) {
    const sp = bestRow.spread != null ? ` (${bestRow.spread >= 0 ? "+" : ""}${fmtNum(bestRow.spread, 2)} pts)` : "";
    summaryBits.push(`Best: ${(bestRow.win_rate * 100).toFixed(2)}%${sp}`);
  }
  document.getElementById("opponent-summary").textContent = summaryBits.join(" • ");

  renderMacondoTable(oppMeta, rows);

  const labels = rows.map(r => r.label);
  const hoverTexts = rows.map(r => buildHoverText(r, oppMeta.label));

  const wrTraces = [];
  const mainTrace = {
    x: labels,
    y: rows.map(r => r.win_rate != null ? r.win_rate * 100 : null),
    error_y: {
      type: "data",
      array: rows.map(r => r.ci95 != null ? r.ci95 * 100 : 0),
      visible: true,
    },
    hovertext: hoverTexts,
    hovertemplate: "%{hovertext}<extra></extra>",
    mode: "lines+markers",
    name: `vs ${oppMeta.label}`,
    line: { color: oppId === "greedy" ? "#3fb950" : "#58a6ff", width: 2.5 },
    marker: { size: 8 },
  };
  wrTraces.push(mainTrace);

  // Preserve the vs Greedy companion curve on the default HastyBot view
  if (oppId === "hasty") {
    wrTraces.push({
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
    });
  }

  const wrShapes = [
    { type: "line", xref: "paper", x0: 0, x1: 1, y0: 50, y1: 50, line: { color: "#8b949e", dash: "dot", width: 1 } },
  ];
  if (oppId === "hasty") {
    wrShapes.push({
      type: "line", xref: "paper", x0: 0, x1: 1, y0: 33.2, y1: 33.2,
      line: { color: "#58a6ff", dash: "dash", width: 1 },
    });
  } else {
    const baseRow = rows.find(r => r.is_baseline && r.win_rate != null);
    if (baseRow) {
      wrShapes.push({
        type: "line", xref: "paper", x0: 0, x1: 1,
        y0: baseRow.win_rate * 100, y1: baseRow.win_rate * 100,
        line: { color: "#d29922", dash: "dash", width: 1 },
      });
    }
  }

  let yRange = [0, 100];
  if (oppId !== "hasty" && rows.length > 0) {
    const vals = [];
    for (const r of rows) {
      if (r.win_rate != null) {
        const ci = (r.ci95 ?? 0) * 100;
        vals.push(r.win_rate * 100 - ci, r.win_rate * 100 + ci);
      }
    }
    vals.push(50);
    const lo = Math.max(0, Math.floor(Math.min(...vals) - 5));
    const hi = Math.min(100, Math.ceil(Math.max(...vals) + 5));
    if (hi > lo) yRange = [lo, hi];
  }

  Plotly.react("chart-ladder-wr", wrTraces, makePlotLayout({
    margin: { l: 55, r: 24, t: 36, b: 95 },
    legend: { orientation: "h", y: 1.12, x: 0 },
    xaxis: { type: "category" },
    yaxis: { title: "Win Rate (%)", range: yRange },
    shapes: wrShapes,
  }), { responsive: true });

  const traceSpread = {
    x: labels,
    y: rows.map(r => r.spread ?? null),
    type: "bar",
    name: `Spread vs ${oppMeta.label}`,
    hovertext: hoverTexts,
    hovertemplate: "%{hovertext}<extra></extra>",
    marker: { color: rows.map(r => (r.spread ?? 0) >= 0 ? "#3fb950" : "#58a6ff") },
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
  Plotly.react("chart-ladder-spread", [traceSpread, traceExch, traceBingo], makePlotLayout({
    margin: { l: 55, r: 55, t: 36, b: 95 },
    legend: { orientation: "h", y: 1.12, x: 0 },
    xaxis: { type: "category" },
    yaxis: { title: "Mean Spread (pts)" },
    yaxis2: { title: "Rate (%)", overlaying: "y", side: "right", showgrid: false, rangemode: "tozero" },
  }), { responsive: true });
}

const CURVE_COLORS = [
  "#58a6ff", "#3fb950", "#f0883e", "#bc8cff", "#f85149",
  "#39c5cf", "#d29922", "#ff7b72", "#79c0ff", "#a5d6ff",
];

const FAMILY_LABELS = {
  all: "All",
  afterstate: "After-State (AS)",
  q_distill: "Q-Distill",
  selfplay: "Self-Play (R1–R2)",
};

function getMetricRunsNewestFirst() {
  return STATE.runs
    .filter(r => r.has_metrics)
    .slice()
    .sort((a, b) => {
      const ma = a.metrics_mtime ?? 0;
      const mb = b.metrics_mtime ?? 0;
      if (mb !== ma) return mb - ma;
      return String(b.run_id).localeCompare(String(a.run_id));
    });
}

function getSelectedColorMap() {
  const map = new Map();
  let idx = 0;
  for (const rid of STATE.selectedCurveRuns) {
    map.set(rid, CURVE_COLORS[idx % CURVE_COLORS.length]);
    idx += 1;
  }
  return map;
}

function applyCurvePreset(kind) {
  const runs = getMetricRunsNewestFirst();
  const maxRung = runs.reduce((m, r) => Math.max(m, r.rung ?? 0), 0);
  STATE.selectedCurveRuns.clear();
  if (kind === "clear") {
    renderCurveControls();
    renderTrainingCurves();
    return;
  }
  if (kind === "latest3") {
    const newest = runs[0];
    const targetFamily = newest?.train_family;
    const targetRung = newest?.rung;
    let pick = runs.filter(r => r.rung === targetRung && r.train_family === targetFamily).slice(0, 3);
    if (pick.length < 2) pick = runs.slice(0, 3);
    for (const r of pick) STATE.selectedCurveRuns.add(r.run_id);
    if (targetRung != null) STATE.curveRungFilter = String(targetRung);
    STATE.curveFamilyFilter = "all";
  } else if (kind === "latest_as") {
    const pick = runs.filter(r => r.rung === maxRung && r.train_family === "afterstate").slice(0, 5);
    for (const r of pick) STATE.selectedCurveRuns.add(r.run_id);
    STATE.curveRungFilter = String(maxRung);
    STATE.curveFamilyFilter = "afterstate";
  } else if (kind === "latest_q") {
    const pick = runs.filter(r => r.rung === maxRung && r.train_family === "q_distill").slice(0, 5);
    for (const r of pick) STATE.selectedCurveRuns.add(r.run_id);
    STATE.curveRungFilter = String(maxRung);
    STATE.curveFamilyFilter = "q_distill";
  } else if (kind === "prev_as") {
    const prevRung = maxRung - 1;
    const pick = runs.filter(r => r.rung === prevRung && r.train_family === "afterstate").slice(0, 5);
    for (const r of pick) STATE.selectedCurveRuns.add(r.run_id);
    STATE.curveRungFilter = String(prevRung);
    STATE.curveFamilyFilter = "afterstate";
  } else if (kind === "prev_q") {
    const prevRung = maxRung - 1;
    const pick = runs.filter(r => r.rung === prevRung && r.train_family === "q_distill").slice(0, 5);
    for (const r of pick) STATE.selectedCurveRuns.add(r.run_id);
    STATE.curveRungFilter = String(prevRung);
    STATE.curveFamilyFilter = "q_distill";
  }
  renderCurveControls();
  renderTrainingCurves();
}

function renderCurveControls() {
  const metricRuns = getMetricRunsNewestFirst();
  const maxRung = metricRuns.reduce((m, r) => Math.max(m, r.rung ?? 0), 0);

  if (!STATE.initializedCurves && metricRuns.length > 0) {
    STATE.initializedCurves = true;
    const newest = metricRuns[0];
    let pick = metricRuns.filter(
      r => r.rung === newest.rung && r.train_family === newest.train_family && r.status !== "smoke"
    ).slice(0, 3);
    if (!pick.length) pick = metricRuns.slice(0, 3);
    for (const r of pick) STATE.selectedCurveRuns.add(r.run_id);
    if (newest.rung != null) STATE.curveRungFilter = String(newest.rung);
  }

  // Presets
  const presetsEl = document.getElementById("curve-presets");
  presetsEl.innerHTML = "";
  const presetDefs = [
    ["latest3", "Latest 3"],
  ];
  if (metricRuns.some(r => r.rung === maxRung && r.train_family === "afterstate")) {
    presetDefs.push(["latest_as", `R${maxRung} AS`]);
  }
  if (metricRuns.some(r => r.rung === maxRung && r.train_family === "q_distill")) {
    presetDefs.push(["latest_q", `R${maxRung} Q`]);
  }
  if (maxRung > 1 && metricRuns.some(r => r.rung === maxRung - 1 && r.train_family === "afterstate")) {
    presetDefs.push(["prev_as", `R${maxRung - 1} AS`]);
  }
  if (maxRung > 1 && metricRuns.some(r => r.rung === maxRung - 1 && r.train_family === "q_distill")) {
    presetDefs.push(["prev_q", `R${maxRung - 1} Q`]);
  }
  presetDefs.push(["clear", "Clear"]);
  for (const [key, label] of presetDefs) {
    const b = document.createElement("button");
    b.className = "btn btn-sm";
    b.textContent = label;
    b.addEventListener("click", () => applyCurvePreset(key));
    presetsEl.appendChild(b);
  }

  // Rung filter chips
  const rungs = [...new Set(metricRuns.map(r => r.rung).filter(v => v != null))].sort((a, b) => b - a);
  const rungEl = document.getElementById("curve-rung-filters");
  rungEl.innerHTML = "";
  for (const rv of ["all", ...rungs.map(String)]) {
    const b = document.createElement("button");
    b.className = "btn btn-sm" + (STATE.curveRungFilter === rv ? " active" : "");
    b.textContent = rv === "all" ? "All" : `R${rv}`;
    b.addEventListener("click", () => {
      STATE.curveRungFilter = rv;
      renderCurveControls();
    });
    rungEl.appendChild(b);
  }

  // Family filter chips
  const famEl = document.getElementById("curve-family-filters");
  famEl.innerHTML = "";
  for (const fv of ["all", "afterstate", "q_distill", "selfplay"]) {
    const b = document.createElement("button");
    b.className = "btn btn-sm" + (STATE.curveFamilyFilter === fv ? " active" : "");
    b.textContent = FAMILY_LABELS[fv];
    b.addEventListener("click", () => {
      STATE.curveFamilyFilter = fv;
      renderCurveControls();
    });
    famEl.appendChild(b);
  }

  // Filter visible run pills
  const visible = metricRuns.filter(r => {
    if (STATE.curveRungFilter !== "all" && String(r.rung) !== STATE.curveRungFilter) return false;
    if (STATE.curveFamilyFilter !== "all" && r.train_family !== STATE.curveFamilyFilter) return false;
    return true;
  });
  document.getElementById("curve-shown-count").textContent = `${visible.length}/${metricRuns.length}`;

  const selCount = STATE.selectedCurveRuns.size;
  document.getElementById("curve-sel-summary").textContent = `${selCount} selected`;
  const selRuns = metricRuns.filter(r => STATE.selectedCurveRuns.has(r.run_id));
  const fams = new Set(selRuns.map(r => r.train_family));
  const hintEl = document.getElementById("curve-density-hint");
  if (fams.size > 1) {
    hintEl.textContent = "Note: mixing training families (different loss scales)";
    hintEl.style.color = "var(--amber)";
  } else if (selCount > 6) {
    hintEl.textContent = "Tip: 2–5 runs is usually easiest to read";
    hintEl.style.color = "var(--amber)";
  } else {
    hintEl.textContent = "Colors stay pinned per run across all charts";
    hintEl.style.color = "var(--muted)";
  }

  const colorMap = getSelectedColorMap();
  const container = document.getElementById("curve-run-pills");
  container.innerHTML = "";
  if (visible.length === 0) {
    container.innerHTML = `<span class="muted">No runs match this rung/family filter.</span>`;
    return;
  }
  for (const r of visible) {
    const isSel = STATE.selectedCurveRuns.has(r.run_id);
    const lbl = document.createElement("label");
    lbl.className = "run-pill" + (isSel ? " checked" : "");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = isSel;
    cb.addEventListener("change", () => {
      if (cb.checked) STATE.selectedCurveRuns.add(r.run_id);
      else STATE.selectedCurveRuns.delete(r.run_id);
      renderCurveControls();
      renderTrainingCurves();
    });
    lbl.appendChild(cb);
    if (isSel) {
      const sw = document.createElement("span");
      sw.className = "run-swatch";
      sw.style.background = colorMap.get(r.run_id) || "#58a6ff";
      lbl.appendChild(sw);
    }
    const famTag = r.train_family === "afterstate" ? "AS" : (r.train_family === "q_distill" ? "Q" : "SP");
    const nameSpan = document.createElement("span");
    nameSpan.className = "mono";
    nameSpan.textContent = shortRunId(r.run_id);
    lbl.appendChild(nameSpan);
    const metaSpan = document.createElement("span");
    metaSpan.className = "muted";
    metaSpan.style.fontSize = "11px";
    metaSpan.textContent = `R${r.rung ?? "?"}·${famTag}${r.status === "running" ? " ●" : ""}`;
    lbl.appendChild(metaSpan);
    container.appendChild(lbl);
  }
}

async function renderTrainingCurves(forceRefresh = false) {
  const selected = [...STATE.selectedCurveRuns];
  const emptyEl = document.getElementById("curves-empty");
  const gridEl = document.getElementById("curves-grid");
  if (!selected.length) {
    emptyEl.style.display = "block";
    gridEl.style.display = "none";
    return;
  }
  emptyEl.style.display = "none";
  gridEl.style.display = "grid";

  const alpha = parseFloat(document.getElementById("ema-slider").value);
  const logY = document.getElementById("log-y").checked;
  const xKey = document.querySelector('input[name="xaxis"]:checked').value;
  const runById = new Map(STATE.runs.map(r => [r.run_id, r]));

  // Only fetch uncached runs, live running runs, or when manually refreshed
  const toFetch = selected.filter(rid => {
    if (forceRefresh || !(rid in STATE.metricsCache)) return true;
    const r = runById.get(rid);
    return r && r.status === "running";
  });
  await Promise.all(toFetch.map(async rid => {
    const res = await fetchJson(`/api/runs/${encodeURIComponent(rid)}/metrics`);
    STATE.metricsCache[rid] = res.metrics || [];
  }));

  const colorMap = getSelectedColorMap();
  const lossT = [], top1T = [], headT = [], pairT = [], valWrT = [], valSpT = [];
  const repT = [], maeT = [], gradT = [], lrT = [], tputT = [], auxLossT = [], auxRatioT = [];

  for (const rid of selected) {
    const rows = STATE.metricsCache[rid] || [];
    if (!rows.length) continue;
    const runMeta = runById.get(rid) || {};
    const fam = runMeta.train_family || "selfplay";
    const shortName = shortRunId(rid);
    const color = colorMap.get(rid) || "#58a6ff";
    const t0 = rows[0].wall_time ?? 0;
    const lastStep = rows[rows.length - 1].step ?? 0;

    const xs = rows.map((m, idx) => {
      if (xKey === "progress") {
        if (lastStep > 0 && m.step != null) return (m.step / lastStep) * 100.0;
        return rows.length > 1 ? (idx / (rows.length - 1)) * 100.0 : 100.0;
      }
      if (xKey === "wall_time_min") {
        if (m.wall_sec != null) return m.wall_sec / 60.0;
        if (m.elapsed_sec != null) return m.elapsed_sec / 60.0;
        if (m.wall_time != null) return (m.wall_time - t0) / 60.0;
        return 0;
      }
      return m.step ?? idx;
    });

    const addSeries = (arr, fields, label, dash = "solid", scale = 1.0) => {
      const fieldList = Array.isArray(fields) ? fields : [fields];
      const fx = [], fy = [];
      for (let i = 0; i < rows.length; i++) {
        let v = null;
        for (const f of fieldList) {
          if (rows[i][f] != null && !Number.isNaN(rows[i][f])) { v = rows[i][f]; break; }
        }
        if (v != null) { fx.push(xs[i]); fy.push(v * scale); }
      }
      if (fy.length) {
        arr.push({
          x: fx,
          y: emaSmooth(fy, alpha),
          mode: fy.length < 25 ? "lines+markers" : "lines",
          name: label ? `${shortName} (${label})` : shortName,
          line: { color, dash, width: 2 },
          marker: { color, size: 6 },
        });
      }
    };

    addSeries(lossT, "loss", "");
    addSeries(top1T, "distill_top1_acc", "", "solid", 100.0);

    if (fam === "q_distill") {
      addSeries(headT, ["distill_wdl", "wdl_loss"], "wdl", "solid");
      addSeries(headT, ["distill_spread", "spread_loss"], "spread", "dot");
      addSeries(pairT, "distill_pair_wp", "pair wp", "solid");
      addSeries(pairT, "distill_pair_sp", "pair sp", "dot");
      addSeries(repT, "wdl_loss", "replay wdl", "solid");
      addSeries(repT, "spread_loss", "replay sp", "dot");
    } else if (fam === "afterstate") {
      addSeries(headT, "loss_wdl", "wdl", "solid");
      addSeries(headT, "loss_spread", "spread", "dot");
      addSeries(pairT, "loss_pair_wp", "pair wp", "solid");
      addSeries(pairT, "loss_pair_spread", "pair sp", "dot");
      addSeries(repT, "loss_rep_wdl", "cal wdl", "solid");
      addSeries(repT, "loss_rep_spread", "cal sp", "dot");
      addSeries(repT, "loss_opp_reply", "opp reply", "dash");
    } else {
      addSeries(headT, "wdl_loss", "wdl", "solid");
      addSeries(headT, "spread_loss", "spread", "dot");
    }

    addSeries(maeT, ["distill_sp_mae_pts", "spread_mae_pts"], "", "solid");
    addSeries(gradT, ["grad_norm_total", "grad_norm"], "total", "solid");
    addSeries(gradT, "grad_norm_wdl", "wdl", "dash");
    addSeries(gradT, "grad_norm_spread", "spread", "dot");
    addSeries(valWrT, "val_wr_vs_hasty", "vs Hasty", "solid", 100.0);
    addSeries(valWrT, "val_wr_vs_greedy", "vs Greedy", "dash", 100.0);
    addSeries(valSpT, "val_spread_vs_hasty", "", "solid");
    addSeries(lrT, "lr", "", "solid");
    addSeries(tputT, "steps_per_sec", "steps/s", "solid");
    addSeries(tputT, "games_per_sec", "games/s", "dot");
    addSeries(auxLossT, "aux_loss_my", "my", "solid");
    addSeries(auxLossT, "aux_loss_opp", "opp", "dash");
    addSeries(auxLossT, "aux_loss_my_win", "my|win", "dot");
    addSeries(auxLossT, "aux_loss_opp_win", "opp|owin", "dashdot");
    addSeries(auxRatioT, "aux_ratio_my", "my", "solid");
    addSeries(auxRatioT, "aux_ratio_opp", "opp", "dash");
    addSeries(auxRatioT, "aux_ratio_my_win", "my|win", "dot");
    addSeries(auxRatioT, "aux_ratio_opp_win", "opp|owin", "dashdot");
  }

  const xTitle = xKey === "progress"
    ? "Run Progress (%)"
    : (xKey === "wall_time_min" ? "Wall Time (min)" : "Training Step");
  const yType = logY ? "log" : "linear";
  const renderCardPlot = (plotId, traces, yTitle, useLog = false) => {
    const card = document.getElementById(`card-${plotId}`);
    if (!traces.length) {
      if (card) card.style.display = "none";
      return;
    }
    if (card) card.style.display = "block";
    Plotly.react(plotId, traces, makePlotLayout({
      margin: { l: 55, r: 24, t: 40, b: 48 },
      legend: { orientation: "h", y: 1.15, x: 0 },
      xaxis: { title: xTitle, type: "linear" },
      yaxis: { title: yTitle, type: useLog ? yType : "linear" },
    }), { responsive: true });
  };

  renderCardPlot("plot-loss", lossT, "Loss", true);
  renderCardPlot("plot-top1", top1T, "Top-1 Agreement (%)", false);
  renderCardPlot("plot-head-loss", headT, "Pointwise Loss", true);
  renderCardPlot("plot-pair-loss", pairT, "Pairwise Loss", true);
  renderCardPlot("plot-val-wr", valWrT, "Win Rate (%)", false);
  renderCardPlot("plot-val-sp", valSpT, "Mean Spread (pts)", false);
  renderCardPlot("plot-rep-loss", repT, "Outcome / Replay Loss", true);
  renderCardPlot("plot-sp-mae", maeT, "Spread MAE (pts)", false);
  renderCardPlot("plot-grads", gradT, "L2 Grad Norm", true);
  renderCardPlot("plot-lr", lrT, "LR", false);
  renderCardPlot("plot-tput", tputT, "Rate (/s)", false);
  renderCardPlot("plot-aux-loss", auxLossT, "Spatial BCE", true);
  renderCardPlot("plot-aux-ratio", auxRatioT, "Grad Ratio vs Primary", false);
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
  ], makePlotLayout({
    xaxis: { type: "category" },
    yaxis: { title: "Probe R² / ROC-AUC", range: [0, 1.02] },
  }), { responsive: true });

  Plotly.react("plot-emerge-defense", [
    mk("opp_next_score_r2", "Opp Next Score R²", "#f85149"),
    mk("opp_high_reply_auc", "Opp ≥40 Reply AUC", "#ff7b72", "dash"),
    mk("lane_openness_r2", "Open TW/DW Lanes R²", "#bc8cff"),
    mk("next_turn_bingo_auc", "Next-Turn Bingo AUC (t+2)", "#3fb950"),
    mk("current_has_bingo_auc", "Current Has Bingo AUC", "#58a6ff", "dot"),
  ], makePlotLayout({
    xaxis: { type: "category" },
    yaxis: { title: "Probe R² / ROC-AUC" },
  }), { responsive: true });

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

function populateDisagreeDatasetSelect(data) {
  const sel = document.getElementById("disagree-dataset-sel");
  const datasets = data?.datasets || [];
  sel.innerHTML = "";
  for (const ds of datasets) {
    const opt = document.createElement("option");
    opt.value = ds.id;
    const eqStr = ds.mean_sim_eq_delta != null
      ? `, Δ ${ds.mean_sim_eq_delta >= 0 ? "+" : ""}${Number(ds.mean_sim_eq_delta).toFixed(2)}`
      : "";
    opt.textContent = `${shortRunId(ds.run_id)} (${ds.total_judged ?? "?"} pos${eqStr})`;
    sel.appendChild(opt);
  }
  if (data?.dataset_id) {
    sel.value = data.dataset_id;
    STATE.selectedDisagreeDataset = data.dataset_id;
  }
}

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

  populateDisagreeDatasetSelect(data);
  document.querySelectorAll(".disagree-filter").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.filter === STATE.disagreeFilter);
  });

  const s = data.summary || {};
  const modelLabel = shortRunId(s.run_id) || "ZeroBerry Model";
  document.getElementById("disagree-kpis").innerHTML = `
    <div class="kpi-box"><div class="kpi-label">Model</div><div class="kpi-val mono" style="font-size:13px;">${escHtml(modelLabel)}</div></div>
    <div class="kpi-box"><div class="kpi-label">Judged (${escHtml(s.sim_plies ?? 4)}-Ply Sim)</div><div class="kpi-val mono">${s.total_judged ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Smart Wins</div><div class="kpi-val mono" style="color:var(--green);">${s.smart_wins_count ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Blind Spots</div><div class="kpi-val mono" style="color:var(--red);">${s.blind_spots_count ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Tossups</div><div class="kpi-val mono" style="color:var(--amber);">${s.tossups_count ?? 0}</div></div>
    <div class="kpi-box"><div class="kpi-label">Mean ${escHtml(s.sim_plies ?? 4)}-Ply Eq Δ</div><div class="kpi-val mono">${s.mean_sim_eq_delta >= 0 ? "+" : ""}${fmtNum(s.mean_sim_eq_delta, 2)}</div></div>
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
  const modelColLabel = shortRunId(STATE.disagreementsData?.summary?.run_id) || "ZeroBerry Model";
  const hasHeatmaps = Boolean(item.heatmaps && Object.keys(item.heatmaps).length > 0);
  const heatNote = (!hasHeatmaps && heatKey !== "none")
    ? `<div class="muted" style="margin-top:6px; font-size:11px;">No spatial aux heatmaps saved for this model.</div>`
    : "";
  document.getElementById("move-compare-card").innerHTML = `
    <div style="margin-bottom:10px;">
      Verdict (MAGPIE ${escHtml(sim.plies ?? 4)}-Ply Sim):
      <span class="badge ${escHtml(v)}" style="font-size:12px;">${escHtml(v.replace("_", " ").toUpperCase())}</span>
      <span class="mono" style="margin-left:8px;">
        Sim Eq Δ: <strong>${sim.sim_eq_delta >= 0 ? "+" : ""}${fmtNum(sim.sim_eq_delta, 2)}</strong> |
        Sim WP Δ: <strong>${sim.sim_wp_delta >= 0 ? "+" : ""}${fmtNum(sim.sim_wp_delta, 2)}%</strong>
      </span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Metric</th>
          <th style="color:#3fb950;">${escHtml(modelColLabel)}</th>
          <th style="color:#f0883e;">HastyBot (KLV2)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Move</td><td class="mono"><strong>${escHtml(item.model_move)}</strong></td><td class="mono"><strong>${escHtml(item.hasty_move)}</strong></td></tr>
        <tr><td>Immediate Score</td><td class="mono">${escHtml(item.model_score)}</td><td class="mono">${escHtml(item.hasty_score)}</td></tr>
        <tr><td>Leave</td><td class="mono">${escHtml(item.model_leave || "∅")}</td><td class="mono">${escHtml(item.hasty_leave || "∅")}</td></tr>
        <tr><td>KLV2 Leave (ref)</td><td class="mono">${item.model_klv != null ? fmtNum(item.model_klv, 2) : "—"}</td><td class="mono">${item.hasty_klv != null ? fmtNum(item.hasty_klv, 2) : "—"}</td></tr>
        <tr><td>Model Pred WP</td><td class="mono">${fmtNum(item.model_wp, 2)}%</td><td class="mono">${fmtNum(item.hasty_wp, 2)}%</td></tr>
        <tr><td>Model Pred Spread</td><td class="mono">${item.model_spread >= 0 ? "+" : ""}${fmtNum(item.model_spread, 1)}</td><td class="mono">${item.hasty_spread >= 0 ? "+" : ""}${fmtNum(item.hasty_spread, 1)}</td></tr>
        <tr><td><strong>MAGPIE Sim WP</strong></td><td class="mono"><strong>${fmtNum(sim.model_wp_pct, 2)}%</strong></td><td class="mono"><strong>${fmtNum(sim.hasty_wp_pct, 2)}%</strong></td></tr>
        <tr><td><strong>MAGPIE Sim Eq</strong></td><td class="mono"><strong>${fmtNum(sim.model_sim_eq, 2)}</strong></td><td class="mono"><strong>${fmtNum(sim.hasty_sim_eq, 2)}</strong></td></tr>
      </tbody>
    </table>
    ${heatNote}
    <div class="muted mono" style="margin-top:10px; font-size:11px; word-break:break-all;">CGP: ${escHtml(item.cgp)}</div>
  `;
}

async function loadDisagreements(datasetId = STATE.selectedDisagreeDataset) {
  const prevDataset = STATE.selectedDisagreeDataset;
  const qs = datasetId ? `?dataset=${encodeURIComponent(datasetId)}` : "";
  try {
    STATE.disagreementsData = await fetchJson(`/api/disagreements${qs}`);
  } catch (e) {
    if (datasetId) {
      STATE.selectedDisagreeDataset = null;
      STATE.disagreementsData = await fetchJson("/api/disagreements");
    } else {
      throw e;
    }
  }
  if (STATE.disagreementsData?.dataset_id !== prevDataset) {
    STATE.selectedDisagreeId = null;
  }
  renderBoardAndDisagreements();
}

function populateDetailSelect() {
  const sel = document.getElementById("detail-select");
  const prev = STATE.selectedRunId;
  sel.innerHTML = "";
  const seen = new Set();
  for (const r of STATE.runs) {
    seen.add(r.run_id);
    const opt = document.createElement("option");
    opt.value = r.run_id;
    opt.textContent = `${r.run_id} [${r.status ?? "?"}]`;
    sel.appendChild(opt);
  }
  const byOpp = STATE.matchups?.by_opponent || {};
  for (const entries of Object.values(byOpp)) {
    for (const e of entries) {
      if (e.run_id && !seen.has(e.run_id)) {
        seen.add(e.run_id);
        const opt = document.createElement("option");
        opt.value = e.run_id;
        opt.textContent = `${e.run_id} [eval]`;
        sel.appendChild(opt);
      }
    }
  }
  if (prev && seen.has(prev)) {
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

async function refreshAll(forceRefresh = false) {
  try {
    const [data, matchups] = await Promise.all([
      fetchJson("/api/runs"),
      fetchJson("/api/matchups"),
    ]);
    STATE.runs = data.runs || [];
    STATE.matchups = matchups || { opponents: [], by_opponent: {} };
    const oppCount = (STATE.matchups.opponents || []).length;
    document.getElementById("status-text").textContent =
      `${STATE.runs.length} runs • ${oppCount} opponents • updated ${new Date().toLocaleTimeString()}`;
    populateDetailSelect();
    renderOpponentPills();
    renderTable();
    renderLadderCharts();
    renderCurveControls();
    if (document.getElementById("tab-curves").classList.contains("active")) {
      await renderTrainingCurves(forceRefresh);
    }
    if (document.getElementById("tab-board").classList.contains("active")) {
      await loadDisagreements(STATE.selectedDisagreeDataset);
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
document.getElementById("hide-smoke").addEventListener("change", () => {
  renderOpponentPills();
  renderTable();
  renderLadderCharts();
});
document.getElementById("refresh-btn").addEventListener("click", () => refreshAll(true));
document.getElementById("detail-select").addEventListener("change", e => openRunDetail(e.target.value, false));
document.getElementById("ema-slider").addEventListener("input", e => {
  document.getElementById("ema-val").textContent = Number(e.target.value).toFixed(2);
  renderTrainingCurves(false);
});
document.getElementById("log-y").addEventListener("change", () => renderTrainingCurves(false));
document.querySelectorAll('input[name="xaxis"]').forEach(el => el.addEventListener("change", () => renderTrainingCurves(false)));
document.getElementById("disagree-dataset-sel").addEventListener("change", e => {
  STATE.selectedDisagreeDataset = e.target.value;
  STATE.selectedDisagreeId = null;
  loadDisagreements(STATE.selectedDisagreeDataset);
});
document.querySelectorAll(".disagree-filter").forEach(btn => {
  btn.addEventListener("click", () => {
    STATE.disagreeFilter = btn.dataset.filter;
    renderBoardAndDisagreements();
  });
});
document.getElementById("move-overlay-sel").addEventListener("change", renderBoardAndDisagreements);
document.getElementById("heatmap-sel").addEventListener("change", renderBoardAndDisagreements);

setInterval(() => {
  if (document.getElementById("auto-refresh").checked) refreshAll(false);
}, 15000);

refreshAll(false);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)
