#!/usr/bin/env python3
"""Rung 16 Wave 2 — Crab #1 Stratified Resampling Variance & Stability Gate.

Replays frozen Zeroberry v1.3 (`lagged_v5_x_qfull`) on fresh VAL games (seeds 980_000..980_063)
and evaluates every non-uniform-belief turn in `bag 3..21` across paired resampling seeds,
comparing:
  - Arm A: `stratified_belief_resample = False` (shipped i.i.d. multinomial resampling)
  - Arm B: `stratified_belief_resample = True`  (unbiased stratified resampling + shuffle)

Measures TWO complementary quantities on the EXACT same frozen `(state, opp_posterior)` roots:
  1. Fixed-budget Stage-2.1 variance (top-2 candidates x R1 worlds, S=16 seeds):
       - Paired across-seed variance ratio `Var_strat(d_01) / Var_mult(d_01)`
       - Naive i.i.d. variance estimator ratio `E[se_iid^2] / Var_true(d_01)` (checks whether
         shrinkage / EOC SE estimates remain safely conservative under stratified resampling!)
  2. End-to-end production v1.3 search stability (full r1/r2/r3 + EOC, S=8 seeds):
       - Pairwise top-1 move disagreement rate across seeds `P(move_i != move_j)`
       - Wall-clock latency ratio (`strat / mult`)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.rack_infer import (
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy, SearchConfig, _stratified_resample_indices


def _build_v13_search_cfg(rel: dict[str, Any], stratified: bool) -> SearchConfig:
    tau = tuple(float(x) for x in rel["search_calibrated_tau"]) if rel.get("search_calibrated_tau") else None
    return SearchConfig(
        search_m=int(rel.get("search_m", 18)),
        worlds_r1=int(rel.get("search_r1", 256)),
        halve_m2=int(rel.get("search_halve_m2", 6)),
        worlds_r2=int(rel.get("search_r2", 384)),
        halve_m3=int(rel.get("search_halve_m3", 3)),
        worlds_r3=int(rel.get("search_r3", 384)),
        stage1_leaf_mode=str(rel.get("search_stage1_leaf_mode", "cached_vleaf")),
        leaf_mode=str(rel.get("search_leaf_mode", "as_ply2_k1")),
        stage3_leaf_mode=str(rel.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        opp_as_k=int(rel.get("search_opp_as_k", 2)),
        calibrated_tau=tau,
        prior_tau_wp=float(rel.get("search_tau_wp", 0.045)),
        late_bag_thresh=int(rel.get("search_late_bag", 14)),
        late_search_m=int(rel.get("search_late_search_m", 18)),
        late_halve_m2=int(rel.get("search_late_halve_m2", 6)),
        late_worlds_cap=int(rel.get("search_late_worlds_cap", 160)),
        late_worlds_r2=int(rel.get("search_late_worlds_r2", 256)),
        late_stage1_tau_wp=float(rel.get("search_late_stage1_tau_wp", 0.08)),
        late_prior_tau_wp=float(rel.get("search_late_tau_wp", -1.0)),
        late_rollout_as_k=int(rel.get("search_late_rollout_as_k", 4)),
        late_include_stick=bool(rel.get("search_late_include_stick", False)),
        late_peg_v2=bool(rel.get("search_late_peg_v2", True)),
        late_peg_all_legal=bool(rel.get("search_late_peg_all_legal", True)),
        late_peg_prop_k=int(rel.get("search_late_peg_prop_k", 0)),
        late_eg_solve=bool(rel.get("search_late_eg_solve", True)),
        late_eg_movegen_budget=int(rel.get("search_late_eg_movegen_budget", 8000)),
        late_eg_retry=bool(rel.get("search_late_eg_retry", True)),
        late_eg_no_trunc_fw=bool(rel.get("search_late_eg_no_trunc_fw", True)),
        bag12_eg_no_trunc_fw=bool(rel.get("search_bag12_eg_no_trunc_fw", False)),
        use_exact_bag1=bool(rel.get("search_exact_bag1", True)),
        bag1_m=int(rel.get("search_bag1_m", 48)),
        bag1_eg_movegen_budget=int(rel.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=bool(rel.get("search_exact_bag2", True)),
        bag2_m=int(rel.get("search_bag2_m", 28)),
        bag2_eg_movegen_budget=int(rel.get("search_bag2_eg_movegen_budget", 32000)),
        eg_margin=int(rel.get("eg_margin", 0)),
        bag12_branch_and_bound=bool(rel.get("search_bag12_bnb", True)),
        early_exit_wp_gap=float(rel.get("search_early_gap", 0.08)),
        prune_wp_gap=float(rel.get("search_prune_gap", 0.07)),
        adaptive_halve_z=float(rel.get("search_adaptive_halve_z", 2.0)),
        leaf_fast_single=bool(rel.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=int(rel.get("search_rollout_as_min_bag", 3)),
        hybrid_bag_thresh=int(rel.get("search_hybrid_bag", 0)),
        late_eg_max_bag=int(rel.get("search_late_eg_max_bag", 14)),
        eoc_stop_eps=float(rel.get("search_eoc_stop_eps", 0.0002)),
        eoc_chunk_worlds=int(rel.get("search_eoc_chunk_worlds", 96)),
        stratified_belief_resample=bool(stratified),
    )


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    seeds = list(cfg["seeds"])
    weights_dir = str(cfg["weights_dir"])
    n_seeds_var = int(cfg["n_seeds_var"])
    n_seeds_e2e = int(cfg["n_seeds_e2e"])
    max_roots = int(cfg["max_roots"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=rel["agent"],
        proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel.get("as_extra_checkpoints") or None,
        top_k=int(rel.get("as_top_k", 24)),
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=False,
        num_threads=2,
    )
    rollout_as = None
    if rel.get("rollout_as_checkpoint"):
        rollout_as = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            proposal_policy=q_pol,
            as_ckpt=rel["rollout_as_checkpoint"],
            top_k=12,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
        )
    cached_vleaf = None
    if rel.get("cached_vleaf_checkpoint") and rel.get("cached_vleaf_base_as_checkpoint"):
        from zeroberry.models.vleaf import CachedVLeafEvaluator
        cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt=rel["cached_vleaf_checkpoint"],
            ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
            device=device,
            use_bf16=True,
            num_threads=2,
        )

    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"],
        ctx=ctx,
        device=device,
        observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False,
        use_bf16=True,
        logit_scale=float(rel.get("belief_scale", 1.0)),
        defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)),
        min_bag=1,
        num_threads=2,
    )
    bma_inf = ZeroPriorLogitBMAInferrer(
        ctx=ctx,
        q_policy=q_pol,
        num_particles=int(rel.get("belief_bma_particles", 128)),
        defensive_eps=float(rel.get("belief_bma_eps", 0.2585)),
        max_bag=int(rel.get("belief_max_bag", 86)),
        min_bag=1,
        num_threads=2,
    )
    belief_pol = ZeroPriorLaggedBMAPolicy(v5_pol, bma_inf)

    cfg_mult = _build_v13_search_cfg(rel, stratified=False)
    cfg_strat = _build_v13_search_cfg(rel, stratified=True)
    sp_mult = OnlineASSearchPolicy(ctx, as_pol, cfg_mult, rollout_as_policy=rollout_as, cached_vleaf=cached_vleaf)
    sp_strat = OnlineASSearchPolicy(ctx, as_pol, cfg_strat, rollout_as_policy=rollout_as, cached_vleaf=cached_vleaf)

    roots_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as prev_vec:
            for g_seed in seeds:
                if len(roots_out) >= max_roots:
                    break
                vec.reset_paired(np.array([int(g_seed)], dtype=np.uint64), np.array([int(g_seed) & 1], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                belief_pol.reset()
                rng_b = np.random.default_rng(int(g_seed) * 13 + 7)
                hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                ply = 0

                while not bool(obs.game_over[0]) and ply < 64:
                    if len(roots_out) >= max_roots:
                        break
                    seat = int(obs.player_on_turn[0])
                    bag_before = int(obs.bag_size[0])
                    lo = int(csr.move_offsets[0])
                    hi = int(csr.move_offsets[1])
                    if hi <= lo:
                        break

                    _, cl, _, _, _ = as_pol.score_top_k(obs, csr, np.array([True]), top_k=12)
                    a_loc = int(cl[0, 0])

                    if seat == 1:
                        prev_vec.copy_slot_from(vec, 0, 0)
                        prev_board = obs.board_tiles[0].copy()
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pm = extract_public_opp_move(prev_board, bag_before, csr, lo + a_loc)
                        last_sc = int(csr.score[lo + a_loc])
                        kk = int(csr.leave_counts[lo + a_loc].sum())
                        hist.push(pm, last_sc, sc_b, kk)

                        obs, csr = vec.step_obs_gen_csr(
                            np.array([a_loc], dtype=np.int32),
                            Policy.NONE,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        ply += 1
                        if bool(obs.game_over[0]):
                            break

                        opp_post = None
                        if int(obs.bag_size[0]) >= 1:
                            opp_post = belief_pol.infer(
                                obs, prev_vec, prev_board, pm, last_sc, hist.copy_array(), rng_b
                            )

                        bag_now = int(obs.bag_size[0])
                        if (
                            3 <= bag_now <= 21
                            and opp_post is not None
                            and opp_post.weights.size > 1
                            and float(np.max(opp_post.weights) - np.min(opp_post.weights)) > 1e-6
                        ):
                            det_probe: dict[str, Any] = {}
                            _ = sp_mult.choose_move(
                                vec, obs, csr,
                                det_seed=100000 + int(g_seed) * 100 + ply,
                                opp_posterior=opp_post,
                                out_details=det_probe,
                            )
                            if det_probe.get("mode") not in ("midgame_crn", "late_peg"):
                                continue
                            s_locs = det_probe.get("searched_locs")
                            if s_locs is None or len(s_locs) < 2:
                                continue

                            # 1. Fixed-budget Stage-2.1 paired variance on top-2 searched moves
                            top2_locs = np.asarray(s_locs[:2], dtype=np.int32)
                            use_spread = (bag_now > int(cfg_mult.hybrid_bag_thresh))
                            is_late = (not use_spread) and (bag_now <= int(cfg_mult.late_bag_thresh))
                            R1 = min(int(cfg_mult.worlds_r1), 64) if is_late else int(cfg_mult.worlds_r1)
                            s1_mode = cfg_mult.stage1_leaf_mode if cfg_mult.stage1_leaf_mode else cfg_mult.leaf_mode
                            w_p = opp_post.weights
                            ess_post = float(1.0 / max(float(np.sum(w_p * w_p)), 1e-12))

                            d_means: dict[str, list[float]] = {"mult": [], "strat": []}
                            se_iid2: dict[str, list[float]] = {"mult": [], "strat": []}
                            for si in range(n_seeds_var):
                                base_sd = 500000 + int(g_seed) * 1000 + ply * 31 + si
                                rng_w = np.random.default_rng(base_sd)
                                w_seeds = rng_w.integers(1, (1 << 63) - 1, size=R1, dtype=np.uint64)
                                for arm_name, use_strat in (("mult", False), ("strat", True)):
                                    opp_rng = np.random.default_rng((base_sd ^ 0x4F505049) & 0x7FFFFFFF)
                                    if use_strat:
                                        p_idx = _stratified_resample_indices(w_p, R1, opp_rng)
                                    else:
                                        p_idx = opp_rng.choice(w_p.size, size=R1, replace=True, p=w_p)
                                    lv_w = opp_post.opp_leaves[p_idx]
                                    ex_w = opp_post.opp_exchanged[p_idx] if opp_post.opp_exchanged is not None else None
                                    wp_mat = sp_mult._eval_worlds_for_cands(
                                        vec, int(obs.player_on_turn[0]), bag_now, top2_locs, w_seeds,
                                        leaf_mode_override=s1_mode, use_spread=use_spread,
                                        world_opp_leaves=lv_w, world_opp_exch=ex_w,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    diffs = wp_mat[0] - wp_mat[1]
                                    d_means[arm_name].append(float(diffs.mean()))
                                    se_iid2[arm_name].append(float(diffs.var(ddof=1)) / float(R1))

                            # 2. End-to-end production search stability + latency
                            e2e_moves: dict[str, list[int]] = {"mult": [], "strat": []}
                            e2e_ms: dict[str, list[float]] = {"mult": [], "strat": []}
                            for si in range(n_seeds_e2e):
                                sd = 900000 + int(g_seed) * 1000 + ply * 31 + si
                                order = (("mult", sp_mult), ("strat", sp_strat)) if (si % 2 == 0) else (("strat", sp_strat), ("mult", sp_mult))
                                for arm_name, sp_obj in order:
                                    t_s = time.perf_counter()
                                    mv = sp_obj.choose_move(vec, obs, csr, det_seed=sd, opp_posterior=opp_post)
                                    e2e_ms[arm_name].append((time.perf_counter() - t_s) * 1000.0)
                                    e2e_moves[arm_name].append(int(mv))

                            def _disagree_rate(mvs: list[int]) -> float:
                                k = len(mvs)
                                if k < 2:
                                    return 0.0
                                dis = sum(1 for i in range(k) for j in range(i + 1, k) if mvs[i] != mvs[j])
                                return float(dis) / float(k * (k - 1) // 2)

                            roots_out.append({
                                "game_seed": int(g_seed),
                                "ply": int(ply),
                                "bag": int(bag_now),
                                "ess_post": round(ess_post, 3),
                                "r1": int(R1),
                                "var_mult": float(np.var(d_means["mult"], ddof=1)),
                                "var_strat": float(np.var(d_means["strat"], ddof=1)),
                                "mean_se_iid2_mult": float(np.mean(se_iid2["mult"])),
                                "mean_se_iid2_strat": float(np.mean(se_iid2["strat"])),
                                "disagree_mult": _disagree_rate(e2e_moves["mult"]),
                                "disagree_strat": _disagree_rate(e2e_moves["strat"]),
                                "ms_mult": float(np.mean(e2e_ms["mult"])),
                                "ms_strat": float(np.mean(e2e_ms["strat"])),
                            })
                    else:
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([a_loc], dtype=np.int32),
                            Policy.NONE,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        ply += 1
    finally:
        sp_mult.close()
        sp_strat.close()
        belief_pol.close()
        as_pol.close()
        if rollout_as is not None:
            rollout_as.close()
        ctx.close()
    return roots_out


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n_roots": 0}
    vm = np.array([r["var_mult"] for r in rows], dtype=np.float64)
    vs = np.array([r["var_strat"] for r in rows], dtype=np.float64)
    sm = np.array([r["mean_se_iid2_mult"] for r in rows], dtype=np.float64)
    ss = np.array([r["mean_se_iid2_strat"] for r in rows], dtype=np.float64)
    dm = np.array([r["disagree_mult"] for r in rows], dtype=np.float64)
    ds = np.array([r["disagree_strat"] for r in rows], dtype=np.float64)
    tm = np.array([r["ms_mult"] for r in rows], dtype=np.float64)
    ts = np.array([r["ms_strat"] for r in rows], dtype=np.float64)

    rng = np.random.default_rng(42)
    n = len(rows)
    br = np.empty((2000,), dtype=np.float64)
    bd = np.empty((2000,), dtype=np.float64)
    for i in range(2000):
        idx = rng.integers(0, n, size=n)
        br[i] = vs[idx].sum() / max(vm[idx].sum(), 1e-12)
        bd[i] = (ds[idx] - dm[idx]).mean()

    return {
        "n_roots": n,
        "mean_ess_post": round(float(np.mean([r["ess_post"] for r in rows])), 2),
        "var_ratio_strat_over_mult": round(float(vs.sum() / max(vm.sum(), 1e-12)), 4),
        "var_ratio_ci95": [round(float(np.percentile(br, 2.5)), 4), round(float(np.percentile(br, 97.5)), 4)],
        "iid_se2_over_true_var_mult": round(float(sm.sum() / max(vm.sum(), 1e-12)), 4),
        "iid_se2_over_true_var_strat": round(float(ss.sum() / max(vs.sum(), 1e-12)), 4),
        "e2e_disagree_mult_pct": round(100.0 * float(dm.mean()), 2),
        "e2e_disagree_strat_pct": round(100.0 * float(ds.mean()), 2),
        "e2e_disagree_delta_pct": round(100.0 * float((ds - dm).mean()), 2),
        "e2e_disagree_delta_ci95_pct": [round(100.0 * float(np.percentile(bd, 2.5)), 2), round(100.0 * float(np.percentile(bd, 97.5)), 2)],
        "mean_ms_mult": round(float(tm.mean()), 1),
        "mean_ms_strat": round(float(ts.mean()), 1),
        "latency_ratio": round(float(ts.mean() / max(tm.mean(), 1e-9)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--n-games", type=int, default=64)
    ap.add_argument("--max-roots-per-gpu", type=int, default=32)
    ap.add_argument("--n-seeds-var", type=int, default=16)
    ap.add_argument("--n-seeds-e2e", type=int, default=8)
    ap.add_argument("--out", default="runs/r16-crab1-stratified-gate/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_seeds = [980_000 + i for i in range(args.n_games)]
    jobs = []
    for gi, gpu_id in enumerate(gpus):
        sub = all_seeds[gi :: len(gpus)]
        if sub:
            jobs.append({
                "gpu_id": gpu_id,
                "seeds": sub,
                "weights_dir": args.weights_dir,
                "n_seeds_var": args.n_seeds_var,
                "n_seeds_e2e": args.n_seeds_e2e,
                "max_roots": args.max_roots_per_gpu,
            })

    print(f"[R16 Crab #1] Stratified vs Multinomial gate across {args.n_games} games on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(jobs)) as pool:
        chunks = pool.map(_worker, jobs)
    rows = [r for ch in chunks for r in ch]

    buckets = {
        "ALL": rows,
        "bag_3_7": [r for r in rows if 3 <= r["bag"] <= 7],
        "bag_8_14": [r for r in rows if 8 <= r["bag"] <= 14],
        "bag_15_21": [r for r in rows if 15 <= r["bag"] <= 21],
    }
    summary = {k: _summarize(v) for k, v in buckets.items()}
    print("\n=== CRAB #1: STRATIFIED RESAMPLING VARIANCE & STABILITY GATE ===", flush=True)
    for k, s in summary.items():
        if s["n_roots"] == 0:
            continue
        print(
            f"  {k:9s} (n={s['n_roots']:3d}, ESS={s['mean_ess_post']:5.1f}) | "
            f"Var(strat/mult)={s['var_ratio_strat_over_mult']:.3f} [{s['var_ratio_ci95'][0]:.3f},{s['var_ratio_ci95'][1]:.3f}] | "
            f"SE2/Var mult={s['iid_se2_over_true_var_mult']:.2f} strat={s['iid_se2_over_true_var_strat']:.2f} | "
            f"E2E disagree={s['e2e_disagree_mult_pct']:.2f}%->{s['e2e_disagree_strat_pct']:.2f}% "
            f"(d={s['e2e_disagree_delta_pct']:+.2f}%) | lat={s['latency_ratio']:.3f}x",
            flush=True,
        )

    out_d = {"elapsed_sec": round(time.perf_counter() - t0, 1), "summary": summary, "n_roots": len(rows)}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
