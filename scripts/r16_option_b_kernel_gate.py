#!/usr/bin/env python3
"""Rung 16 — Kill-First Action-Likelihood Kernel Gate (Option B Lomax vs Softmax Mixtures vs Nonparametric Ceiling).

Follows Fable + Astra 6.3's pre-registered kill-first design (NEVER touches `human_sealed_test`!):
On exact true-rack legal move sets across `bestbot_infer` (128g) and `human_dev` (75g), runs
5-fold game-grouped CV comparing true-rack action NLL (bits) across:
  1. `unif8_lgt`       : Shipped v1.3 stateless 8-tier mixture (1/8) sum_{b in 0.5..64} softmax(b * -gap_lgt)
  2. `free8_lgt`       : Same 8 dyadic softmax tiers with fitted simplex weights w_1..w_8 (0 per-game state!)
  3. `lomax_lgt`       : Option B (1-param heavy tail) f(g) = (1 + beta * g / nu)^(-nu), fitted (beta, nu)
  4. `spline_ceil_lgt` : Monotone decreasing piecewise-linear kernel in gap_lgt (ceiling for ANY 1D f(gap_lgt)!)
  5. `free8_wp`        : Free-weight 8-tier softmax on raw WP gap (wp_max - wp) to test Fable's lopsided-logit flag!
  6. `lomax_wp`        : Option B Lomax on raw WP gap (wp_max - wp)

Reports paired game-cluster bootstrap 95% CIs vs BOTH `unif8_lgt` and `free8_lgt`, stratified by:
  `ALL`, `bag_ge15`, `bag_le14`, `close (|lgt_max| <= 1.5)`, `lopsided (|lgt_max| > 1.5)`.

Pre-registered kill bar:
  Option B (`lomax_lgt`) ONLY advances to the full leave-bits + `lagged_v5` + matched-CVaR5 gate
  if it beats `free8_lgt` with a 95% CI excluding zero on `bestbot_infer` or `human_dev`.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402

from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import DEFAULT_LOGIT_Q_BETA_GRID  # noqa: E402

INV_LN2 = 1.0 / math.log(2.0)
BETA_LGT = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)  # 0.5 .. 64
BETA_WP = np.array([2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0], dtype=np.float64)
SPLINE_KNOTS = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 8.0], dtype=np.float64)


def _lse_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + math.log(float(np.sum(np.exp(np.clip(x - m, -700.0, 0.0)))))


def _collect_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    weights_dir = str(cfg["weights_dir"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)

    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
            def _score_turn(obs, csr, ml_played: int) -> dict[str, Any] | None:
                bag = int(obs.bag_size[0])
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                n_m = hi - lo
                if bag < 1 or n_m < 2 or ml_played < 0 or ml_played >= n_m:
                    return None
                with torch.inference_mode():
                    _, qwp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                        obs, csr, np.array([0], dtype=np.int32)
                    )
                wp = np.clip(qwp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
                lgt = np.log(wp / (1.0 - wp))
                lgt_max = float(np.max(lgt))
                wp_max = float(np.max(wp))
                gap_lgt = (lgt_max - lgt).astype(np.float32)
                gap_wp = (wp_max - wp).astype(np.float32)

                # Precompute exact 8-tier softmax log-probs for played action (fast!)
                lp_lgt = np.empty((BETA_LGT.size,), dtype=np.float64)
                for bi, b in enumerate(BETA_LGT):
                    z = _lse_1d(-b * gap_lgt.astype(np.float64))
                    lp_lgt[bi] = -b * float(gap_lgt[ml_played]) - z
                lp_wp = np.empty((BETA_WP.size,), dtype=np.float64)
                for bi, b in enumerate(BETA_WP):
                    z = _lse_1d(-b * gap_wp.astype(np.float64))
                    lp_wp[bi] = -b * float(gap_wp[ml_played]) - z

                return {
                    "bag": bag,
                    "abs_lgt_max": abs(lgt_max),
                    "y": int(ml_played),
                    "gap_lgt": gap_lgt,
                    "gap_wp": gap_wp,
                    "lp_lgt": lp_lgt.astype(np.float32),
                    "lp_wp": lp_wp.astype(np.float32),
                }

            if pop == "bestbot_infer":
                for it in items:
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    turns = []
                    for t in g["turns"]:
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), obs.board_tiles[0], obs.board_is_blank[0], csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            rec = _score_turn(obs, csr, ml)
                            if rec is not None:
                                turns.append(rec)
                        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    if turns:
                        games_out.append({"gid": str(it["gid"]), "turns": turns})

            elif pop == "human_dev":
                for it in items:
                    gcg_path = Path(str(it))
                    gcg_text = gcg_path.read_text(encoding="utf-8", errors="replace")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)
                    turns = []
                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        nxt_opp_rack = (
                            str(states[idx_s + 1]["my_rack"])
                            if (idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 1 - seat)
                            else ""
                        )
                        if not nxt_opp_rack:
                            break
                        cgp = elb._cgp_from_board_racks(
                            bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp_rack,
                            int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]),
                        )
                        try:
                            vec.load_cgp(cgp, slot=0, turn_number=idx_s)
                        except Exception:
                            break
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ml = int(st_tr["played_ml"])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if ml < 0 or ml >= (hi - lo):
                            break
                        rec = _score_turn(obs, csr, ml)
                        if rec is not None:
                            turns.append(rec)
                        obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        bt_cur = obs_a.board_tiles[0].copy()
                        bb_cur = obs_a.board_is_blank[0].copy()
                    if turns:
                        games_out.append({"gid": gcg_path.name, "turns": turns})
    finally:
        ctx.close()
    return games_out


def _mix_nll_turn(lp_tiers: np.ndarray, log_w: np.ndarray) -> float:
    return -_lse_1d(log_w + lp_tiers.astype(np.float64)) * INV_LN2


def _fit_simplex_weights(turns: list[dict[str, Any]], key: str) -> np.ndarray:
    mat = np.stack([t[key].astype(np.float64) for t in turns], axis=0)  # [N, K]
    K = mat.shape[1]
    def _obj(theta):
        lw = theta - _lse_1d(theta)
        a = mat + lw[None, :]
        m = np.max(a, axis=1, keepdims=True)
        lse = np.squeeze(m + np.log(np.sum(np.exp(np.clip(a - m, -700.0, 0.0)), axis=1, keepdims=True)), axis=1)
        return -float(np.mean(lse))
    res = minimize(_obj, x0=np.zeros((K,), dtype=np.float64), method="BFGS")
    lw = res.x - _lse_1d(res.x)
    return lw


def _lomax_nll_turn(gap: np.ndarray, y: int, beta: float, kappa: float) -> float:
    """Exact Option B Lomax kernel: log f(g) = -(1/kappa) * log(1 + kappa * beta * g); kappa -> 0 = softmax."""
    g = gap.astype(np.float64)
    if kappa <= 1e-6:
        s = -beta * g
    else:
        s = -(1.0 / kappa) * np.log1p(kappa * beta * g)
    return (_lse_1d(s) - float(s[y])) * INV_LN2


def _fit_lomax(turns: list[dict[str, Any]], gap_key: str, init_beta: float = 8.0) -> tuple[float, float]:
    def _obj(x):
        beta = math.exp(float(np.clip(x[0], -4.0, 6.0)))
        kappa = math.exp(float(np.clip(x[1], -12.0, 3.0)))
        return float(np.mean([_lomax_nll_turn(t[gap_key], t["y"], beta, kappa) for t in turns]))
    best_val = 1e9
    best_par = (init_beta, 0.2)
    for b0 in (init_beta * 0.5, init_beta, init_beta * 2.5):
        for k0 in (0.05, 0.3, 1.0):
            res = minimize(_obj, x0=[math.log(b0), math.log(k0)], method="Nelder-Mead", options={"maxiter": 250})
            if float(res.fun) < best_val:
                best_val = float(res.fun)
                best_par = (math.exp(float(np.clip(res.x[0], -4.0, 6.0))), math.exp(float(np.clip(res.x[1], -12.0, 3.0))))
    return best_par


def _spline_nll_turn(gap: np.ndarray, y: int, slopes: np.ndarray) -> float:
    """Monotone non-increasing piecewise-linear log-weight in gap (nonparametric ceiling!)."""
    g = gap.astype(np.float64)
    # Build knot values y_k starting at 0 with negative slopes -exp(s_i)
    y_knots = np.zeros((SPLINE_KNOTS.size,), dtype=np.float64)
    dx = np.diff(SPLINE_KNOTS)
    y_knots[1:] = -np.cumsum(dx * slopes[:-1])
    s = np.interp(g, SPLINE_KNOTS, y_knots)
    # Linear tail beyond max knot
    over = g > SPLINE_KNOTS[-1]
    if np.any(over):
        s[over] = y_knots[-1] - slopes[-1] * (g[over] - SPLINE_KNOTS[-1])
    return (_lse_1d(s) - float(s[y])) * INV_LN2


def _fit_monotone_spline(turns: list[dict[str, Any]]) -> np.ndarray:
    n_seg = SPLINE_KNOTS.size  # 11 interior segments + 1 tail slope
    def _obj(raw):
        slopes = np.exp(np.clip(raw, -8.0, 5.0))
        return float(np.mean([_spline_nll_turn(t["gap_lgt"], t["y"], slopes) for t in turns]))
    res = minimize(_obj, x0=np.full((n_seg,), math.log(4.0)), method="L-BFGS-B", options={"maxiter": 120})
    return np.exp(np.clip(res.x, -8.0, 5.0))


def _boot_delta(base_g: list[list[float]], cand_g: list[list[float]]) -> dict[str, float]:
    """Positive gain = NLL reduction (cand has LOWER NLL than base!)."""
    pairs = [(np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64))
             for b, c in zip(base_g, cand_g) if len(b) > 0]
    if not pairs:
        return {"n_turns": 0}
    ab = np.concatenate([p[0] for p in pairs])
    ac = np.concatenate([p[1] for p in pairs])
    ng = len(pairs)
    sd = np.array([(b - c).sum() for b, c in pairs])
    cnt = np.array([b.size for b, _ in pairs], dtype=np.float64)
    rng = np.random.default_rng(42)
    bs = np.empty((2000,), dtype=np.float64)
    for i in range(2000):
        idx = rng.integers(0, ng, size=ng)
        bs[i] = sd[idx].sum() / max(cnt[idx].sum(), 1.0)
    return {
        "n_turns": int(ac.size),
        "nll_bits": round(float(ac.mean()), 4),
        "gain_bits": round(float(ab.mean() - ac.mean()), 4),
        "ci95_lo": round(float(np.percentile(bs, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(bs, 97.5)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-macondo", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-option-b-kernel-gate/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    assert len(hum_dev_paths) > 0, "human_dev glob returned 0 files!"

    mac_games = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                mac_games.append({"gid": f"mac_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(mac_games) >= args.n_macondo:
                break
    mac_games = mac_games[: args.n_macondo]

    pop_items = {"bestbot_infer": mac_games, "human_dev": hum_dev_paths}
    jobs = []
    for pop, items in pop_items.items():
        for ci, gpu_id in enumerate(gpus):
            sub = items[ci :: len(gpus)]
            if sub:
                jobs.append({"gpu_id": gpu_id, "pop": pop, "items": sub, "weights_dir": args.weights_dir})

    print(f"[R16 Option B Kill-First Gate] Collecting Q gaps on GPUs {gpus} (human_dev={len(hum_dev_paths)}, SEALED=69 untouched)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        chunks = pool.map(_collect_worker, jobs)

    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    for j, ch in zip(jobs, chunks):
        pop_games[j["pop"]].extend(ch)

    slices = [
        ("ALL", lambda t: True),
        ("bag_ge15", lambda t: t["bag"] >= 15),
        ("bag_le14", lambda t: t["bag"] <= 14),
        ("close", lambda t: t["abs_lgt_max"] <= 1.5),
        ("lopsided", lambda t: t["abs_lgt_max"] > 1.5),
    ]
    arms = ("unif8_lgt", "free8_lgt", "lomax_lgt", "spline_ceil_lgt", "free8_wp", "lomax_wp")
    lw_unif = np.full((BETA_LGT.size,), -math.log(float(BETA_LGT.size)), dtype=np.float64)

    report: dict[str, Any] = {}
    fitted_all: dict[str, Any] = {}
    print("\n=== KILL-FIRST KERNEL GATE: 5-FOLD GAME-GROUPED CV ACTION NLL (bits) ===", flush=True)
    for pop in ("bestbot_infer", "human_dev"):
        games = pop_games[pop]
        fids = [i % 5 for i in range(len(games))]
        oof: dict[str, dict[str, list[list[float]]]] = {sn: {a: [] for a in arms} for sn, _ in slices}
        fold_params = []
        for fi in range(5):
            tr = [t for gi, g in enumerate(games) if fids[gi] != fi for t in g["turns"]]
            te = [g for gi, g in enumerate(games) if fids[gi] == fi]

            lw_lgt = _fit_simplex_weights(tr, "lp_lgt")
            lw_wp = _fit_simplex_weights(tr, "lp_wp")
            b_lgt, k_lgt = _fit_lomax(tr, "gap_lgt", init_beta=12.0)
            b_wp, k_wp = _fit_lomax(tr, "gap_wp", init_beta=48.0)
            sl_sp = _fit_monotone_spline(tr)
            fold_params.append({
                "fold": fi,
                "free8_lgt_w": [round(float(math.exp(x)), 3) for x in lw_lgt],
                "lomax_lgt": {"beta": round(b_lgt, 3), "kappa": round(k_lgt, 4), "nu": round(1.0 / max(k_lgt, 1e-6), 3)},
                "lomax_wp": {"beta": round(b_wp, 3), "kappa": round(k_wp, 4), "nu": round(1.0 / max(k_wp, 1e-6), 3)},
            })
            for g in te:
                for sn, sfn in slices:
                    ts = [t for t in g["turns"] if sfn(t)]
                    if not ts:
                        continue
                    oof[sn]["unif8_lgt"].append([_mix_nll_turn(t["lp_lgt"], lw_unif) for t in ts])
                    oof[sn]["free8_lgt"].append([_mix_nll_turn(t["lp_lgt"], lw_lgt) for t in ts])
                    oof[sn]["lomax_lgt"].append([_lomax_nll_turn(t["gap_lgt"], t["y"], b_lgt, k_lgt) for t in ts])
                    oof[sn]["spline_ceil_lgt"].append([_spline_nll_turn(t["gap_lgt"], t["y"], sl_sp) for t in ts])
                    oof[sn]["free8_wp"].append([_mix_nll_turn(t["lp_wp"], lw_wp) for t in ts])
                    oof[sn]["lomax_wp"].append([_lomax_nll_turn(t["gap_wp"], t["y"], b_wp, k_wp) for t in ts])

        fitted_all[pop] = fold_params
        report[pop] = {}
        print(f"\n--- Population: {pop} ({len(games)} games) ---", flush=True)
        print("  Fold 0 free8_lgt weights (0.5..64):", fold_params[0]["free8_lgt_w"], flush=True)
        print("  Fold 0 lomax_lgt:", fold_params[0]["lomax_lgt"], "| lomax_wp:", fold_params[0]["lomax_wp"], flush=True)
        for sn, _ in slices:
            report[pop][sn] = {}
            base_u = oof[sn]["unif8_lgt"]
            base_f = oof[sn]["free8_lgt"]
            if not base_u:
                continue
            row_u = {a: _boot_delta(base_u, oof[sn][a]) for a in arms}
            row_f = {a: _boot_delta(base_f, oof[sn][a]) for a in arms}
            report[pop][sn] = {"vs_unif8": row_u, "vs_free8": row_f}
            n_t = row_u["unif8_lgt"]["n_turns"]
            u0 = row_u["unif8_lgt"]["nll_bits"]
            f8 = row_u["free8_lgt"]
            lm_vs_f = row_f["lomax_lgt"]
            sp_vs_f = row_f["spline_ceil_lgt"]
            wp_vs_f = row_f["free8_wp"]
            lwp_vs_f = row_f["lomax_wp"]
            print(
                f"  {sn:9s} (n={n_t:4d}) | unif8={u0:.3f}b | free8 vs unif8={f8['gain_bits']:+.3f} [{f8['ci95_lo']:+.3f},{f8['ci95_hi']:+.3f}] | "
                f"vs free8: lomax_lgt={lm_vs_f['gain_bits']:+.3f} [{lm_vs_f['ci95_lo']:+.3f},{lm_vs_f['ci95_hi']:+.3f}] | "
                f"spline={sp_vs_f['gain_bits']:+.3f} | free8_wp={wp_vs_f['gain_bits']:+.3f} | lomax_wp={lwp_vs_f['gain_bits']:+.3f}",
                flush=True,
            )

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "fitted_params": fitted_all,
        "results": report,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
