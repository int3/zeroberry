#!/usr/bin/env python3
"""Rung 16 Wave 2 — Crab #3a Offline Bag=3 Exact Unique-Rack Reference Audit.

Replays `bag == 3` Zeroberry turns from the fresh VAL trace bank (`artifacts/r13/phase1a_traces.jsonl`)
under frozen Zeroberry v1.3 (`lagged_v5_x_qfull`).

For every bag-emptying (`tiles_played >= 3`) candidate in the live searched candidate set,
enumerates 100% of unique unordered 3-tile bag draws (`<= C(10,3) = 120`, typically 20..80),
weights each draw by its exact multiplicity x Bayesian `lagged_v5_x_qfull` posterior `P(d)`,
and solves the resulting exact `bag == 0` endgame (`first_win=True`, `movegen_budget=64k`,
ZERO strategy fusion since `bag == 0` is perfect-information!).

Preserves `max_c sum_d P(d) V(c, d)` and reports:
  1. Frequency of bag-emptying moves at `bag == 3` and mean distinct 3-tile draws `U_3`.
  2. Exact `bag == 0` solver completion rate (`exact_pct`, budget-censored fraction).
  3. Exact Monte Carlo sampling regret (bps) of live v1.3 CRN search relative to exact
     weighted unique-rack enumeration over the same bag-emptying candidate set.
  4. Wall-clock cost comparison (`ms_exact_bag3` vs `ms_live`).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    RackPosterior,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    enumerate_multiset_leaves,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

_TILE_CHARS = "?" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _counts_to_rack_str(cnt: np.ndarray) -> str:
    parts = []
    for tid in range(ALPHABET_SIZE):
        c = int(cnt[tid])
        if c > 0:
            parts.append(_TILE_CHARS[tid] * c)
    return "".join(parts)


def compute_bag3_unordered_probs(
    unseen: np.ndarray,
    opp_posterior: RackPosterior | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(draws [U3, 27] uint8, probs [U3] float64)` for exact unordered 3-tile bag draws.

    Uses exact integer `math.comb` (zero FP cancellation) and exact Bayesian marginalization:
      P(d | L_i) = prod_c C(unseen[c] - L_i[c], d[c]) / C(|unseen| - |L_i|, 3)
    """
    u = np.asarray(unseen, dtype=np.int64).reshape(ALPHABET_SIZE)
    u_tot = int(u.sum())
    if u_tot < 3:
        return np.zeros((0, ALPHABET_SIZE), dtype=np.uint8), np.zeros((0,), dtype=np.float64)
    draws = enumerate_multiset_leaves(u, 3)  # [U3, 27] uint8
    U3 = int(draws.shape[0])
    if U3 == 0:
        return draws, np.zeros((0,), dtype=np.float64)

    # Pure hypergeometric baseline
    den0 = float(math.comb(u_tot, 3))
    p_unif = np.zeros((U3,), dtype=np.float64)
    for di in range(U3):
        d = draws[di]
        nz = np.flatnonzero(d > 0)
        num = 1
        for c in nz:
            num *= math.comb(int(u[c]), int(d[c]))
        p_unif[di] = float(num) / den0

    if (
        opp_posterior is None
        or opp_posterior.opp_exchanged is not None
        or opp_posterior.weights.size == 0
        or not np.all(np.isfinite(opp_posterior.weights))
    ):
        return draws, p_unif

    rem = u[None, :] - opp_posterior.opp_leaves.astype(np.int64)  # [V, 27]
    rem_sum = rem.sum(axis=1)
    valid = np.all(rem >= 0, axis=1) & (rem_sum >= 3)
    if not np.any(valid):
        return draws, p_unif
    w_v = opp_posterior.weights[valid].astype(np.float64)
    w_sum = float(w_v.sum())
    if w_sum <= 0.0:
        return draws, p_unif
    w_v = w_v / w_sum
    rem_v = rem[valid]
    rs_v = rem_sum[valid]

    p_post = np.zeros((U3,), dtype=np.float64)
    nz_list = [np.flatnonzero(draws[di] > 0) for di in range(U3)]
    for vi in range(rem_v.shape[0]):
        rv = rem_v[vi]
        den_v = float(math.comb(int(rs_v[vi]), 3))
        wv = float(w_v[vi])
        for di in range(U3):
            d = draws[di]
            nz = nz_list[di]
            ok = True
            num = 1
            for c in nz:
                dc = int(d[c])
                rc = int(rv[c])
                if dc > rc:
                    ok = False
                    break
                num *= math.comb(rc, dc)
            if ok:
                p_post[di] += wv * (float(num) / den_v)

    ps = float(p_post.sum())
    if np.isfinite(ps) and ps > 0.0:
        return draws, p_post / ps
    return draws, p_unif


def _validate_bag3_math() -> None:
    u = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    u[1] = 2  # AA
    u[5] = 3  # EEE
    u[18] = 2  # RR
    u[19] = 2  # SS
    u[20] = 1  # T -> 10 unseen tiles
    draws, p0 = compute_bag3_unordered_probs(u, None)
    assert abs(float(p0.sum()) - 1.0) < 1e-12, f"Uniform sum != 1: {p0.sum()}"
    # Uniform leaves posterior must match uniform exactly
    lvs = enumerate_multiset_leaves(u, 2)
    w_lvs = np.zeros((lvs.shape[0],), dtype=np.float64)
    den = float(math.comb(10, 2))
    for i in range(lvs.shape[0]):
        num = 1
        for c in np.flatnonzero(lvs[i] > 0):
            num *= math.comb(int(u[c]), int(lvs[i, c]))
        w_lvs[i] = float(num) / den
    post_u = RackPosterior(opp_leaves=lvs, opp_exchanged=None, weights=w_lvs, prior_weights=w_lvs, regrets=np.zeros_like(w_lvs), ess=float(lvs.shape[0]))
    _, p1 = compute_bag3_unordered_probs(u, post_u)
    assert float(np.max(np.abs(p0 - p1))) < 1e-12, f"Uniform Bayesian mismatch: {np.max(np.abs(p0 - p1))}"


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    items = list(cfg["items"])
    weights_dir = str(cfg["weights_dir"])
    eg_budget = int(cfg["eg_budget"])
    max_turns = int(cfg["max_turns"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel.get("as_extra_checkpoints") or None,
        top_k=int(rel.get("as_top_k", 24)), device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
    )
    rollout_as = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=12, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
    )
    cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
        vleaf_ckpt=rel["cached_vleaf_checkpoint"], ctx=ctx,
        base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"], device=device, use_bf16=True, num_threads=2,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    bma_inf = ZeroPriorLogitBMAInferrer(
        ctx=ctx, q_policy=q_pol, num_particles=int(rel.get("belief_bma_particles", 128)),
        defensive_eps=float(rel.get("belief_bma_eps", 0.2585)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    belief_pol = ZeroPriorLaggedBMAPolicy(v5_pol, bma_inf)
    cfg_live = _build_v13_search_cfg(rel, stratified=False)
    sp_live = OnlineASSearchPolicy(ctx, as_pol, cfg_live, rollout_as_policy=rollout_as, cached_vleaf=cached_vleaf)

    rows: list[dict[str, Any]] = []
    B_eg = 128
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as step_vec, \
             VecGameEnv(ctx, batch_size=B_eg, num_threads=4) as eg_vec:

            for it in items:
                if len(rows) >= max_turns:
                    break
                seed = int(it["seed"])
                g = it["game"]
                start_seat = int(g["start_seat"])
                rng_b = np.random.default_rng(seed * 131 + start_seat * 7 + 19)
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                belief_pol.reset()
                hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                opp_post = None

                for ply, t in enumerate(g["turns"]):
                    if bool(obs.game_over[0]) or len(rows) >= max_turns:
                        break
                    bag_now = int(obs.bag_size[0])
                    lo = int(csr.move_offsets[0])
                    bt_b = obs.board_tiles[0].copy()
                    bb_b = obs.board_is_blank[0].copy()
                    mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                    if mi < lo:
                        break
                    ml = mi - lo

                    if int(t["mover"]) == 0 and bag_now == 3:
                        det_live: dict[str, Any] = {}
                        t0_l = time.perf_counter()
                        mv_live = sp_live.choose_move(vec, obs, csr, det_seed=42, opp_posterior=opp_post, out_details=det_live)
                        ms_live = (time.perf_counter() - t0_l) * 1000.0
                        if det_live.get("mode") == "late_peg":
                            s_locs = det_live.get("searched_locs")
                            if s_locs is not None and len(s_locs) > 0:
                                # Select bag-emptying candidates (tiles_played >= 3, move_type == 0)
                                empty_cands = [
                                    int(c) for c in s_locs
                                    if int(csr.move_type[lo + int(c)]) == 0 and int(csr.tiles_played[lo + int(c)]) >= 3
                                ]
                                live_is_empty = int(mv_live) in empty_cands
                                if live_is_empty and len(empty_cands) >= 2:
                                    # Keep top-12 searched bag-emptying candidates (always including mv_live)
                                    eval_cands = empty_cands[:12]
                                    if int(mv_live) not in eval_cands:
                                        eval_cands[-1] = int(mv_live)

                                    unseen = obs.unseen_counts[0].copy()
                                    draws, d_probs = compute_bag3_unordered_probs(unseen, opp_post)
                                    U3 = int(draws.shape[0])
                                    if U3 > 0:
                                        t0_ex = time.perf_counter()
                                        my_sc_pre = int(obs.my_score[0])
                                        opp_sc_pre = int(obs.opp_score[0])
                                        cand_exact_wp = np.zeros((len(eval_cands),), dtype=np.float64)
                                        n_solves = 0
                                        n_exact = 0

                                        for ci_c, c_loc in enumerate(eval_cands):
                                            step_vec.copy_slot_from(vec, 0, 0)
                                            step_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                            lv_c = csr.leave_counts[lo + c_loc].copy()
                                            sc_c = int(csr.score[lo + c_loc])
                                            obs_c, _ = step_vec.step_obs_gen_csr(
                                                np.array([c_loc], dtype=np.int32), Policy.NONE,
                                                sort_moves=False, sort_by_equity=False,
                                            )
                                            bt_after = obs_c.board_tiles[0].copy()
                                            bb_after = obs_c.board_is_blank[0].copy()
                                            my_sc_after = my_sc_pre + sc_c

                                            # Evaluate all U3 draws in batches of B_eg
                                            wp_d = np.zeros((U3,), dtype=np.float64)
                                            for st_u in range(0, U3, B_eg):
                                                en_u = min(st_u + B_eg, U3)
                                                nu = en_u - st_u
                                                mask = np.zeros((B_eg,), dtype=bool)
                                                for k_i in range(nu):
                                                    d_vec = draws[st_u + k_i]
                                                    my_new = lv_c.astype(np.int32) + d_vec.astype(np.int32)
                                                    opp_new = unseen.astype(np.int32) - d_vec.astype(np.int32)
                                                    # Opponent is on turn!
                                                    cgp_d = elb._cgp_from_board_racks(
                                                        bt_after, bb_after,
                                                        _counts_to_rack_str(opp_new),
                                                        _counts_to_rack_str(my_new),
                                                        opp_sc_pre, my_sc_after, 0,
                                                    )
                                                    eg_vec.load_cgp(cgp_d, slot=k_i, turn_number=ply + 1)
                                                    mask[k_i] = True
                                                eg_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                                _, sp_delta, _, st_eg = eg_vec.solve_endgame(
                                                    mask, plies=15, first_win=True,
                                                    movegen_budget=eg_budget, return_stats=True,
                                                )
                                                # sp_delta is opponent's (mover's) delta from current spread (opp - my)
                                                # Final opponent spread = (opp_sc_pre - my_sc_after) + sp_delta
                                                for k_i in range(nu):
                                                    opp_final_sp = (opp_sc_pre - my_sc_after) + float(sp_delta[k_i])
                                                    if opp_final_sp < 0.0:
                                                        wp_d[st_u + k_i] = 1.0
                                                    elif opp_final_sp == 0.0:
                                                        wp_d[st_u + k_i] = 0.5
                                                    else:
                                                        wp_d[st_u + k_i] = 0.0
                                                    n_solves += 1
                                                    if bool(st_eg["is_exact"][k_i]):
                                                        n_exact += 1
                                            cand_exact_wp[ci_c] = float(np.dot(d_probs, wp_d))

                                        ms_exact = (time.perf_counter() - t0_ex) * 1000.0
                                        best_i = int(np.argmax(cand_exact_wp))
                                        live_i = eval_cands.index(int(mv_live))
                                        reg_bps = float((cand_exact_wp[best_i] - cand_exact_wp[live_i]) * 10000.0)
                                        rows.append({
                                            "gid": str(it["gid"]),
                                            "ply": int(ply),
                                            "n_cands": len(eval_cands),
                                            "u3": U3,
                                            "exact_pct": round(100.0 * n_exact / max(1, n_solves), 2),
                                            "flipped": bool(best_i != live_i),
                                            "regret_bps": round(reg_bps, 2),
                                            "wp_best": round(float(cand_exact_wp[best_i]), 5),
                                            "wp_live": round(float(cand_exact_wp[live_i]), 5),
                                            "ms_live": round(ms_live, 1),
                                            "ms_exact": round(ms_exact, 1),
                                        })

                    if int(t["mover"]) == 1:
                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_now, csr, mi)
                        last_sc = int(csr.score[mi])
                        hist.push(pub, last_sc, sc_b, int(csr.leave_counts[mi].sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            opp_post = belief_pol.infer(obs, prev_vec, bt_b, pub, last_sc, hist.copy_array(), rng_b)
                        else:
                            opp_post = None
                    else:
                        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
    finally:
        sp_live.close()
        belief_pol.close()
        as_pol.close()
        rollout_as.close()
        ctx.close()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-games", type=int, default=512)
    ap.add_argument("--eg-budget", type=int, default=64000)
    ap.add_argument("--max-turns-per-gpu", type=int, default=30)
    ap.add_argument("--out", default="runs/r16-crab3a-bag3-exact-ref/report.json")
    args = ap.parse_args()

    _validate_bag3_math()
    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    games = []
    with open(args.traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                games.append({"gid": f"val_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(games) >= args.n_games:
                break
    games = games[: args.n_games]

    jobs = []
    for ci, gpu_id in enumerate(gpus):
        sub = games[ci :: len(gpus)]
        if sub:
            jobs.append({
                "gpu_id": gpu_id,
                "items": sub,
                "weights_dir": args.weights_dir,
                "eg_budget": args.eg_budget,
                "max_turns": args.max_turns_per_gpu,
            })

    print(f"[R16 Crab #3a] Bag=3 exact unique-rack reference across {len(games)} VAL games on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(jobs)) as pool:
        chunks = pool.map(_worker, jobs)
    rows = [r for ch in chunks for r in ch]

    if rows:
        regs = np.array([r["regret_bps"] for r in rows], dtype=np.float64)
        rng = np.random.default_rng(42)
        bs = np.array([regs[rng.integers(0, len(regs), size=len(regs))].mean() for _ in range(2000)])
        summary = {
            "n_turns": len(rows),
            "mean_u3": round(float(np.mean([r["u3"] for r in rows])), 1),
            "mean_cands": round(float(np.mean([r["n_cands"] for r in rows])), 1),
            "mean_exact_pct": round(float(np.mean([r["exact_pct"] for r in rows])), 2),
            "flip_rate_pct": round(100.0 * float(np.mean([r["flipped"] for r in rows])), 2),
            "mean_regret_bps": round(float(regs.mean()), 2),
            "regret_ci95_bps": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
            "max_regret_bps": round(float(regs.max()), 2),
            "mean_ms_live": round(float(np.mean([r["ms_live"] for r in rows])), 1),
            "mean_ms_exact": round(float(np.mean([r["ms_exact"] for r in rows])), 1),
        }
    else:
        summary = {"n_turns": 0}

    print("\n=== CRAB #3a: BAG=3 EXACT UNIQUE-RACK REFERENCE AUDIT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "top_regret_turns": sorted(rows, key=lambda r: -r["regret_bps"])[:15],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
