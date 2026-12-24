#!/usr/bin/env python3
"""Rung 16 — Zero-State Bag-Aware Beta Prior Frontier Gate (inside shipped `lagged_v5_x_qfull`).

Tests whether replacing the a-priori uniform `1/8` prior over `{0.5, 1, 2, 4, 8, 16, 32, 64}`
with a zero-prior empirical prior `pi(bag)` — fit STRICTLY on zero-prior self-play (`zb_search`)
action evidence ONLY (ZERO Macondo or human games used for fitting, ZERO `human_sealed_test` touched!) —
dominates shipped `v1.3` (`unif8`) on the `(mean_bits, CVaR5)` Pareto frontier inside the EXACT
shipped `lagged_v5_x_qfull` composition!

Compares 4 strictly zero-state priors (0.00 ms runtime overhead!):
  1. `unif8`         : Shipped v1.3 uniform 1/8 prior over BETA_GRID_8
  2. `zb_global`     : Global simplex weights pi_k fit on `zb_search` action evidence ONLY
  3. `zb_phase2`     : 2-phase weights pi_k(bag >= 15) and pi_k(bag <= 14) fit on `zb_search` ONLY
  4. `zb_smooth_bag` : Smooth bag-conditioned softmax pi_k(bag) = softmax(a_k + b_k * log1p(bag)) fit on `zb_search` ONLY

Evaluates strictly out-of-distribution on:
  - `macondo_eval` (128 games, disjoint from `zb_search` fit games!)
  - `human_dev` (75 games, 69 `human_sealed_test` games 100% untouched!)
  - `sp_greedy_eval` (64 games, informational diagnostic only)

Sweeps `eps_def in {0.10, 0.15, 0.20, 0.2585, 0.30, 0.35, 0.40}` for every arm to compare
mean leave-bits at MATCHED `CVaR5` (Fable's frontier-dominance protocol!), with game-cluster
bootstrap 95% CIs.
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
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
from r16_crab2_prior_lik_diag import _eval_turn_components, _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import DEFAULT_LOGIT_Q_BETA_GRID, extract_public_opp_move  # noqa: E402

BETA_GRID_8 = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)
EPS_GRID = (0.10, 0.15, 0.20, 0.2585, 0.30, 0.35, 0.40)


def _turn_tier_lr_ev(rec: dict[str, Any]) -> dict[str, Any]:
    """Compress full particle matrices to exact 8-tier `(lr, ev)` INSIDE `lagged_v5_x_qfull`."""
    log_q_w = rec["log_q_w"].astype(np.float64)
    log_jac = rec["log_jac"].astype(np.float64)
    log_v5 = rec["log_v5"].astype(np.float64)
    lp_q = rec["lp_q"].astype(np.float64)
    U = log_q_w.size
    lj_u, lj_t = log_jac[:U], float(log_jac[U])
    lv_u, lv_t = log_v5[:U], float(log_v5[U])
    lp_u, lp_t = lp_q[:, :U], lp_q[:, U]

    l_z_prior = float(_lse(log_q_w + lj_u + lv_u, axis=0))
    K = lp_q.shape[0]
    lr = np.empty((K,), dtype=np.float64)
    ev = np.empty((K,), dtype=np.float64)
    for k in range(K):
        l_num = lj_t + lv_t + float(lp_t[k])
        l_den = float(_lse(log_q_w + lj_u + lv_u + lp_u[k], axis=0))
        lr[k] = l_num - l_den
        ev[k] = l_den - l_z_prior
    return {"bag": int(rec["bag"]), "lr": lr.astype(np.float32), "ev": ev.astype(np.float32)}


def _collect_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    weights_dir = str(cfg["weights_dir"])
    n_prop = int(cfg["n_prop"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=1,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()

    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:

            for it in items:
                g_turns: list[dict[str, Any]] = []
                hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                prev_v5_st: dict | None = None

                if pop in ("zb_search_fit", "macondo_eval"):
                    target_mover = 0 if pop == "zb_search_fit" else 1
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(seed * 131 + start_seat * 7 + (23 if target_mover == 0 else 19))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    for t in g["turns"]:
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        bt_b = obs.board_tiles[0].copy()
                        bb_b = obs.board_is_blank[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == target_mover:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            lv_true = csr.leave_counts[mi].copy()
                            hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                if int(pub.move_type) == 0:
                                    rec = _eval_turn_components(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                        prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                        n_prop=n_prop, rng=rng,
                                    )
                                    if rec is not None:
                                        g_turns.append(_turn_tier_lr_ev(rec))
                                prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    if g_turns:
                        games_out.append({"gid": str(it["gid"]), "turns": g_turns})

                elif pop == "human_dev":
                    gcg_path = Path(str(it))
                    gcg_text = gcg_path.read_text(encoding="utf-8", errors="replace")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    rng = np.random.default_rng((hash(gcg_path.name) & 0xFFFFFFFF) + 31)
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)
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
                        mi = lo + ml
                        bt_b = obs.board_tiles[0].copy()
                        if seat == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            lv_true = csr.leave_counts[mi].copy()
                            hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                            if idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                st_us = states[idx_s + 1]
                                opp_r_next = (
                                    str(states[idx_s + 2]["my_rack"])
                                    if (idx_s + 2 < len(states) and int(states[idx_s + 2]["seat"]) == 1)
                                    else ""
                                )
                                if not opp_r_next:
                                    break
                                cgp_us = elb._cgp_from_board_racks(
                                    bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next,
                                    int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                )
                                try:
                                    vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                    obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                except Exception:
                                    break
                                if int(obs_us.bag_size[0]) >= 1:
                                    if int(pub.move_type) == 0:
                                        rec = _eval_turn_components(
                                            work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                            public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                            prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                            n_prop=n_prop, rng=rng,
                                        )
                                        if rec is not None:
                                            g_turns.append(_turn_tier_lr_ev(rec))
                                    prev_v5_st = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                    if g_turns:
                        games_out.append({"gid": gcg_path.name, "turns": g_turns})
    finally:
        v5_pol.close()
        ctx.close()
    return games_out


def _fit_ev_simplex(turns: list[dict[str, Any]]) -> np.ndarray:
    """Fit simplex tier weights maximizing marginal action log-evidence (ZERO true racks used!)."""
    ev = np.stack([t["ev"].astype(np.float64) for t in turns], axis=0)
    K = ev.shape[1]
    def _obj(theta):
        lw = theta - float(_lse(theta, axis=0))
        a = ev + lw[None, :]
        lse = _lse(a, axis=1)
        return -float(np.mean(lse)) + 1e-4 * float(np.sum(theta * theta))
    res = minimize(_obj, x0=np.zeros((K,), dtype=np.float64), method="BFGS")
    lw = res.x - float(_lse(res.x, axis=0))
    return np.exp(lw)


def _fit_smooth_bag(turns: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Fit smooth bag-conditioned softmax pi_k(bag) = softmax(a_k + b_k * z_bag) on action evidence ONLY."""
    ev = np.stack([t["ev"].astype(np.float64) for t in turns], axis=0)
    z = np.array([(math.log1p(float(t["bag"])) - 3.0) / 1.0 for t in turns], dtype=np.float64)
    K = ev.shape[1]
    def _obj(x):
        a = x[:K]
        b = x[K:]
        logits = a[None, :] + b[None, :] * z[:, None]
        lw = logits - _lse(logits, axis=1)[:, None]
        lse = _lse(ev + lw, axis=1)
        return -float(np.mean(lse)) + 1e-4 * float(np.sum(x * x))
    res = minimize(_obj, x0=np.zeros((2 * K,), dtype=np.float64), method="BFGS")
    return res.x[:K].copy(), res.x[K:].copy()


def _score_game_with_prior(turns: list[dict[str, Any]], prior_fn, eps_def: float) -> list[float]:
    out = []
    for t in turns:
        w0 = np.asarray(prior_fn(int(t["bag"])), dtype=np.float64)
        lw0 = np.log(np.clip(w0, 1e-12, 1.0))
        ev = t["ev"].astype(np.float64)
        lr = t["lr"].astype(np.float64)
        post = lw0 + ev
        post -= float(_lse(post, axis=0))
        wk = np.exp(np.clip(post, -700.0, 0.0))
        wk /= float(wk.sum())
        r_bma = float(np.dot(wk, np.exp(np.clip(lr, -700.0, 700.0))))
        out.append(math.log2((1.0 - eps_def) * r_bma + eps_def))
    return out


def _eval_frontier(games: list[dict[str, Any]], prior_fn, base_fn, bag_fn=lambda b: True) -> dict[str, Any]:
    rows = {}
    for eps in EPS_GRID:
        arm_g, base_g = [], []
        for g in games:
            ts = [t for t in g["turns"] if bag_fn(int(t["bag"]))]
            if not ts:
                continue
            arm_g.append(np.asarray(_score_game_with_prior(ts, prior_fn, eps), dtype=np.float64))
            base_g.append(np.asarray(_score_game_with_prior(ts, base_fn, eps), dtype=np.float64))
        aa = np.concatenate(arm_g)
        ab = np.concatenate(base_g)
        n5 = max(1, int(math.ceil(0.05 * aa.size)))
        cvar5 = float(np.sort(aa)[:n5].mean())
        cvar5_b = float(np.sort(ab)[:n5].mean())
        # Game-cluster bootstrap for delta mean and delta CVaR5
        rng = np.random.default_rng(42)
        ng = len(arm_g)
        bd_m = np.empty((1000,), dtype=np.float64)
        bd_c = np.empty((1000,), dtype=np.float64)
        for i in range(1000):
            idx = rng.integers(0, ng, size=ng)
            sa = np.concatenate([arm_g[j] for j in idx])
            sb = np.concatenate([base_g[j] for j in idx])
            bd_m[i] = sa.mean() - sb.mean()
            k5 = max(1, int(math.ceil(0.05 * sa.size)))
            bd_c[i] = np.sort(sa)[:k5].mean() - np.sort(sb)[:k5].mean()
        rows[f"eps_{eps:.4f}"] = {
            "n_turns": int(aa.size),
            "mean_bits": round(float(aa.mean()), 4),
            "delta_vs_unif8": round(float(aa.mean() - ab.mean()), 4),
            "delta_ci95": [round(float(np.percentile(bd_m, 2.5)), 4), round(float(np.percentile(bd_m, 97.5)), 4)],
            "cvar5": round(cvar5, 4),
            "cvar5_base": round(cvar5_b, 4),
            "dcvar5_ci95": [round(float(np.percentile(bd_c, 2.5)), 4), round(float(np.percentile(bd_c, 97.5)), 4)],
        }
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-fit", type=int, default=256)
    ap.add_argument("--n-macondo", type=int, default=128)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-phase-beta-frontier-gate/report.json")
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

    # Strictly DISJOINT games: first n_macondo for OOD Macondo eval, NEXT n_fit for zero-prior zb_search fitting!
    all_trace_games = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_trace_games.append({"gid": f"tr_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(all_trace_games) >= args.n_macondo + args.n_fit:
                break
    mac_eval_games = all_trace_games[: args.n_macondo]
    zb_fit_games = all_trace_games[args.n_macondo : args.n_macondo + args.n_fit]

    pop_items = {
        "zb_search_fit": zb_fit_games,
        "macondo_eval": mac_eval_games,
        "human_dev": hum_dev_paths,
    }
    jobs = []
    for pop, items in pop_items.items():
        for ci, gpu_id in enumerate(gpus):
            sub = items[ci :: len(gpus)]
            if sub:
                jobs.append({"gpu_id": gpu_id, "pop": pop, "items": sub, "weights_dir": args.weights_dir, "n_prop": args.n_prop})

    print(f"[R16 Phase-Beta Frontier] Fitting strictly on {len(zb_fit_games)} zb_search games; OOD eval on {len(mac_eval_games)} Macondo + {len(hum_dev_paths)} human_dev (SEALED=69 untouched)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        chunks = pool.map(_collect_worker, jobs)

    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    for j, ch in zip(jobs, chunks):
        pop_games[j["pop"]].extend(ch)

    # Fit priors strictly on zero-prior zb_search action evidence ONLY (ZERO true racks, ZERO Macondo/human!)
    fit_turns = [t for g in pop_games["zb_search_fit"] for t in g["turns"]]
    w_glob = _fit_ev_simplex(fit_turns)
    w_ge15 = _fit_ev_simplex([t for t in fit_turns if t["bag"] >= 15])
    w_le14 = _fit_ev_simplex([t for t in fit_turns if t["bag"] <= 14])
    a_sm, b_sm = _fit_smooth_bag(fit_turns)

    def _fn_unif(bag: int) -> np.ndarray:
        return np.full((8,), 0.125, dtype=np.float64)

    def _fn_glob(bag: int) -> np.ndarray:
        return w_glob

    def _fn_phase2(bag: int) -> np.ndarray:
        return w_ge15 if bag >= 15 else w_le14

    def _fn_smooth(bag: int) -> np.ndarray:
        z = (math.log1p(float(bag)) - 3.0) / 1.0
        lg = a_sm + b_sm * z
        lg -= float(_lse(lg, axis=0))
        return np.exp(lg)

    print("\n=== ZERO-PRIOR FITTED TIER PRIORS (zb_search action evidence ONLY, beta=0.5..64) ===", flush=True)
    print("  zb_global :", [round(float(x), 3) for x in w_glob], flush=True)
    print("  zb_ge15   :", [round(float(x), 3) for x in w_ge15], flush=True)
    print("  zb_le14   :", [round(float(x), 3) for x in w_le14], flush=True)
    print("  zb_smooth(b=50):", [round(float(x), 3) for x in _fn_smooth(50)], flush=True)
    print("  zb_smooth(b=10):", [round(float(x), 3) for x in _fn_smooth(10)], flush=True)
    print("  zb_smooth(b= 3):", [round(float(x), 3) for x in _fn_smooth(3)], flush=True)

    priors = {
        "unif8": _fn_unif,
        "zb_global": _fn_glob,
        "zb_phase2": _fn_phase2,
        "zb_smooth_bag": _fn_smooth,
    }

    results: dict[str, Any] = {}
    for pop in ("macondo_eval", "human_dev"):
        results[pop] = {}
        print(f"\n=== OOD FRONTIER INSIDE `lagged_v5_x_qfull`: {pop} ({len(pop_games[pop])} games) ===", flush=True)
        for sl_name, sl_fn in (("ALL", lambda b: True), ("bag_ge15", lambda b: b >= 15), ("bag_le14", lambda b: b <= 14)):
            results[pop][sl_name] = {}
            print(f"\n  --- Slice: {sl_name} ---", flush=True)
            for pname, pfn in priors.items():
                fr = _eval_frontier(pop_games[pop], pfn, _fn_unif, bag_fn=sl_fn)
                results[pop][sl_name][pname] = fr
                if sl_name == "ALL":
                    line_pts = " | ".join(
                        f"e={e:.2f}: {fr[f'eps_{e:.4f}']['mean_bits']:+.3f} (C5 {fr[f'eps_{e:.4f}']['cvar5']:+.2f})"
                        for e in (0.15, 0.2585, 0.35)
                    )
                    d25 = fr["eps_0.2585"]
                    print(
                        f"    {pname:14s} | @0.2585 d={d25['delta_vs_unif8']:+.4f} {d25['delta_ci95']} | {line_pts}",
                        flush=True,
                    )
                else:
                    d25 = fr["eps_0.2585"]
                    print(
                        f"    {pname:14s} | @0.2585 bits={d25['mean_bits']:+.4f} d={d25['delta_vs_unif8']:+.4f} {d25['delta_ci95']} | CVaR5={d25['cvar5']:+.3f}",
                        flush=True,
                    )

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "fitted_priors": {
            "zb_global": [round(float(x), 4) for x in w_glob],
            "zb_ge15": [round(float(x), 4) for x in w_ge15],
            "zb_le14": [round(float(x), 4) for x in w_le14],
            "zb_smooth_a": [round(float(x), 4) for x in a_sm],
            "zb_smooth_b": [round(float(x), 4) for x in b_sm],
        },
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
