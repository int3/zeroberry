#!/usr/bin/env python3
"""Rung 23A (Gate G0) — Production v1.5 Workload Census & Live Solver Leaf Replay.

1. Plays N full self-play games of canonical Zeroberry v1.5 (NML2 belief + R17 speed,
   compiled CUDA, search_threads=8) on disjoint VAL seeds (VAL_SEED + 360_000..).
2. Closes the exact per-player-game wall-clock ledger by phase x component:
   - Total move time, belief time, _solve_eg time (separating overlapped vs serial),
     C sim/fork time, late GPU policy time, and residual (mid/root GPU + Python).
3. Harvests real production _solve_eg calls across all buckets:
   - late_s1_b2k, late_s23_b8k, bag1_b32k, bag2_b32k, bag0_b256k
4. Replays harvested leaves apples-to-apples (1T & 8T, single batched C call) across:
   - MAGPIE default (`mrl_vec_solve_endgame_ex`)
   - MAGPIE v2_fast (`mrl_vec_solve_endgame_v2`)
   - MIT Blood Phase 1 (`classify_wdl_batch`, lc=0 & lc=1) across budgets
   verifying 0 WDL contradictions where both exact and printing exact disagreement quadrants.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    ZeroPriorLaggedBMAPolicy,
    build_bma_inferrer_from_cfg,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402


def _phase_bucket(bag: int) -> str:
    if bag >= 15:
        return "mid_ge15"
    if bag >= 8:
        return "late_8_14"
    if bag >= 3:
        return "late_3_7"
    if bag == 2:
        return "bag_2"
    if bag == 1:
        return "bag_1"
    return "bag_0"


def build_v15_search(
    ctx: GameContext,
    weights_dir: str,
    device: str,
    search_threads: int,
    compile_models: bool = True,
    seed: int = 20261227,
) -> tuple[OnlineASSearchPolicy, Any, VecGameEnv, dict[str, Any]]:
    cfg = load_release_defaults(weights_dir, preset="search")
    cfg["search_threads"] = int(search_threads)
    cfg["compile"] = bool(compile_models)
    pool_threads = max(2, int(search_threads))
    use_bf16 = device.startswith("cuda")

    q_pol = NeuralQPolicy.from_checkpoint(
        str(cfg["agent"]),
        device=device,
        use_bf16=use_bf16,
        compile_model=bool(cfg["compile"]),
        coarse_head_ckpt=cfg.get("coarse_q_checkpoint"),
        coarse_filter_k=int(cfg.get("coarse_q_k", 64)),
    )
    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=str(cfg["agent"]),
        proposal_policy=q_pol,
        as_ckpt=str(cfg["as_checkpoint"]),
        extra_as_ckpts=list(cfg.get("as_extra_checkpoints") or []) or None,
        top_k=int(cfg["as_top_k"]),
        device=device,
        use_bf16=use_bf16,
        rank_mode=str(cfg["rank_mode"]),
        hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
        tta_transpose=bool(cfg["tta_transpose"]),
        compile_models=bool(cfg["compile"]),
        num_threads=pool_threads,
    )
    rollout_as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=str(cfg["agent"]),
        proposal_policy=as_pol.proposal_policy,
        as_ckpt=str(cfg["rollout_as_checkpoint"]),
        top_k=int(cfg["as_top_k"]),
        device=device,
        use_bf16=use_bf16,
        rank_mode=str(cfg["rank_mode"]),
        hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
        tta_transpose=False,
        compile_models=bool(cfg["compile"]),
        num_threads=pool_threads,
    )
    cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
        str(cfg["cached_vleaf_checkpoint"]),
        ctx=ctx,
        base_as_ckpt=cfg.get("cached_vleaf_base_as_checkpoint"),
        device=device,
        use_bf16=use_bf16,
        num_threads=pool_threads,
    )
    s_cfg = SearchConfig(
        prop_k=int(cfg["as_top_k"]),
        search_m=int(cfg["search_m"]),
        worlds_r1=int(cfg["search_r1"]),
        halve_m2=int(cfg["search_halve_m2"]),
        worlds_r2=int(cfg["search_r2"]),
        halve_m3=int(cfg["search_halve_m3"]),
        worlds_r3=int(cfg["search_r3"]),
        leaf_mode=str(cfg["search_leaf_mode"]),
        stage1_leaf_mode=str(cfg["search_stage1_leaf_mode"]),
        stage3_leaf_mode=str(cfg["search_stage3_leaf_mode"]),
        leaf_fast_single=bool(cfg.get("search_leaf_fast_single", False)),
        rollout_as_min_bag=int(cfg.get("search_rollout_as_min_bag", 0)),
        opp_as_k=int(cfg["search_opp_as_k"]),
        late_bag_thresh=int(cfg["search_late_bag"]),
        hybrid_bag_thresh=int(cfg.get("search_hybrid_bag", 0)),
        late_worlds_cap=int(cfg["search_late_worlds_cap"]),
        late_include_stick=bool(cfg["search_late_include_stick"]),
        late_peg_v2=bool(cfg["search_late_peg_v2"]),
        late_peg_all_legal=bool(cfg.get("search_late_peg_all_legal", False)),
        late_peg_prop_k=int(cfg["search_late_peg_prop_k"]),
        late_halve_m2=int(cfg["search_late_halve_m2"]),
        late_worlds_r2=int(cfg["search_late_worlds_r2"]),
        late_stage1_tau_wp=float(cfg["search_late_stage1_tau_wp"]),
        late_search_m=int(cfg["search_late_search_m"]),
        late_prior_tau_wp=float(cfg["search_late_tau_wp"]),
        late_rollout_as_k=int(cfg["search_late_rollout_as_k"]),
        prior_tau_wp=float(cfg["search_tau_wp"]),
        calibrated_tau=tuple(cfg["search_calibrated_tau"]),
        early_exit_wp_gap=float(cfg["search_early_gap"]),
        prune_wp_gap=float(cfg["search_prune_gap"]),
        adaptive_halve_z=float(cfg["search_adaptive_halve_z"]),
        eoc_stop_eps=float(cfg.get("search_eoc_stop_eps", 0.0)),
        eoc_chunk_worlds=int(cfg.get("search_eoc_chunk_worlds", 96)),
        eoc_prune_cands=bool(cfg.get("search_eoc_prune_cands", False)),
        late_eoc=bool(cfg.get("search_late_eoc", False)),
        late_eoc_chunk_worlds=int(cfg.get("search_late_eoc_chunk_worlds", 64)),
        use_endgame_solver=bool(cfg["endgame_solver"]),
        eg_plies=int(cfg["eg_plies"]),
        eg_soft_sec=float(cfg["eg_soft_ms"]) / 1000.0,
        eg_hard_sec=float(cfg["eg_hard_ms"]) / 1000.0,
        eg_movegen_budget=int(cfg.get("eg_movegen_budget", 256_000)),
        eg_close_fw_margin=int(cfg["eg_close_fw_margin"]),
        eg_close_fw_exact_only=bool(cfg.get("eg_close_fw_exact_only", False)),
        eg_margin=int(cfg["eg_margin"]),
        late_eg_solve=bool(cfg["search_late_eg_solve"]),
        late_eg_max_bag=int(cfg.get("search_late_eg_max_bag", 14)),
        late_eg_soft_sec=float(cfg["search_late_eg_soft_ms"]) / 1000.0,
        late_eg_hard_sec=float(cfg["search_late_eg_hard_ms"]) / 1000.0,
        late_eg_movegen_budget=int(cfg.get("search_late_eg_movegen_budget", 8_000)),
        late_s1_eg_movegen_budget=int(cfg.get("search_late_s1_eg_movegen_budget", 2000)),
        late_eg_retry=bool(cfg.get("search_late_eg_retry", True)),
        late_s1_eg_retry=(
            None if cfg.get("search_late_s1_eg_retry") is None else bool(cfg.get("search_late_s1_eg_retry"))
        ),
        late_eg_no_trunc_fw=bool(cfg.get("search_late_eg_no_trunc_fw", True)),
        bag12_eg_no_trunc_fw=(
            None if cfg.get("search_bag12_eg_no_trunc_fw") is None else bool(cfg.get("search_bag12_eg_no_trunc_fw"))
        ),
        use_exact_bag1=bool(cfg["search_exact_bag1"]),
        bag1_m=int(cfg["search_bag1_m"]),
        bag1_eg_soft_sec=float(cfg["search_bag1_eg_soft_ms"]) / 1000.0,
        bag1_eg_hard_sec=float(cfg["search_bag1_eg_hard_ms"]) / 1000.0,
        bag1_eg_movegen_budget=int(cfg.get("search_bag1_eg_movegen_budget", 32_000)),
        use_exact_bag2=bool(cfg["search_exact_bag2"]),
        bag2_m=int(cfg["search_bag2_m"]),
        bag2_eg_soft_sec=float(cfg["search_bag2_eg_soft_ms"]) / 1000.0,
        bag2_eg_hard_sec=float(cfg["search_bag2_eg_hard_ms"]) / 1000.0,
        bag2_eg_movegen_budget=int(cfg.get("search_bag2_eg_movegen_budget", 32_000)),
        bag12_branch_and_bound=bool(cfg.get("search_bag12_bnb", True)),
        infer_max_bag=int(cfg["belief_max_bag"]),
        num_threads=int(search_threads),
        seed=seed,
    )
    search_pol = OnlineASSearchPolicy(
        ctx=ctx,
        as_policy=as_pol,
        cfg=s_cfg,
        cached_vleaf=cached_vleaf,
        rollout_as_policy=rollout_as_pol,
    )
    neural_b = NeuralRackBeliefPolicy.from_checkpoint(
        str(cfg["belief_checkpoint"]),
        ctx=ctx,
        device=device,
        observer_q_ckpt=cfg.get("belief_observer_q"),
        compile_observer=bool(cfg["compile"]),
        use_bf16=use_bf16,
        num_samples=int(cfg.get("belief_samples", 1024)),
        defensive_eps=float(cfg.get("belief_eps", 0.0)),
        logit_scale=float(cfg.get("belief_scale", 1.0)),
        min_bag=int(cfg.get("belief_min_bag", 1)),
        max_bag=int(cfg.get("belief_max_bag", 86)),
        num_threads=pool_threads,
        q_policy=as_pol.proposal_policy,
    )
    bma_inf = build_bma_inferrer_from_cfg(
        ctx,
        as_pol.proposal_policy,
        cfg,
        default_particles=128,
        num_threads=int(search_threads),
    )
    belief_pols = [
        ZeroPriorLaggedBMAPolicy(neural_b, bma_inf),
        ZeroPriorLaggedBMAPolicy(neural_b, bma_inf),
    ]
    prev_vecs = [
        VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False),
        VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False),
    ]
    return search_pol, belief_pols, prev_vecs, cfg


def _set_positions_in_vec(
    vec: VecGameEnv,
    bt: np.ndarray,
    bb: np.ndarray,
    mr: np.ndarray,
    orr: np.ndarray,
    consec: np.ndarray,
    lead: np.ndarray,
) -> None:
    """Load exact bag==0 positions into VecGameEnv via CGP strings."""
    # Fast CGP builder (exact match with board_tiles/board_is_blank/racks/consec/lead)
    n = int(bt.shape[0])
    cgps: list[str] = []
    for i in range(n):
        rows: list[str] = []
        bti = bt[i].reshape(15, 15)
        bbi = bb[i].reshape(15, 15)
        for r in range(15):
            empty = 0
            parts: list[str] = []
            for c in range(15):
                t = int(bti[r, c])
                if t == 0:
                    empty += 1
                else:
                    if empty > 0:
                        parts.append(str(empty))
                        empty = 0
                    ch = chr(ord("a") + t - 1) if int(bbi[r, c]) != 0 else chr(ord("A") + t - 1)
                    parts.append(ch)
            if empty > 0:
                parts.append(str(empty))
            rows.append("".join(parts))
        board_s = "/".join(rows)
        mr_s = "".join(("?" if t == 0 else chr(ord("A") + t - 1)) * int(mr[i, t]) for t in range(27))
        or_s = "".join(("?" if t == 0 else chr(ord("A") + t - 1)) * int(orr[i, t]) for t in range(27))
        ld = int(lead[i])
        s_my = max(0, ld)
        s_op = max(0, -ld)
        cgps.append(f"{board_s} {mr_s}/{or_s} {s_my}/{s_op} {int(consec[i])}")
    for i, cgp in enumerate(cgps):
        vec.load_cgp(cgp, slot=i)
    vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)


def run_replay_benchmarks(
    ctx: GameContext,
    buckets: dict[str, dict[str, np.ndarray]],
    blood: BloodEndgameSolver,
    threads_list: tuple[int, ...] = (1, 8),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    blood_budgets_fw = [50, 100, 250, 500, 1000, 2000, 4000, 8000]

    for bname, data in buckets.items():
        n = int(data["board_tiles"].shape[0])
        if n == 0:
            continue
        prod_bud = int(data["prod_budget"])
        is_fw = bool(data["first_win"])
        bt = data["board_tiles"]
        bb = data["board_is_blank"]
        mr = data["my_rack"]
        orr = data["opp_rack"]
        consec = data["consec"]
        lead = data["lead"]

        print(f"\n=== Replay Bucket `{bname}` (N={n}, prod_bud={prod_bud}, first_win={is_fw}) ===", flush=True)
        bres: dict[str, Any] = {"n": n, "prod_budget": prod_bud, "first_win": is_fw, "runs": {}}

        # Reference MAGPIE results at prod_bud (exact flags & WDL)
        ref_mag_exact: np.ndarray | None = None
        ref_mag_wdl: np.ndarray | None = None

        for nt in threads_list:
            with VecGameEnv(ctx, batch_size=n, num_threads=nt, include_diagnostics=False) as vec:
                _set_positions_in_vec(vec, bt, bb, mr, orr, consec, lead)
                mask = np.ones((n,), dtype=np.uint8)
                reps = 3 if (n <= 512 and prod_bud <= 8000) else 1

                # 1. MAGPIE default
                wall_d = []
                ex_d = None
                wdl_d = None
                mg_d = 0.0
                for _ in range(reps):
                    t0 = time.perf_counter()
                    bi, sp, _, st = vec.solve_endgame(
                        env_mask=mask, plies=0, movegen_budget=prod_bud,
                        first_win=is_fw, return_stats=True,
                    )
                    wall_d.append((time.perf_counter() - t0) * 1000.0)
                    ex_d = (bi >= 0) & np.asarray(st["is_exact"], dtype=bool)
                    fin = lead.astype(np.int64) + sp.astype(np.int64)
                    wdl_d = np.where(fin > 0, 2, np.where(fin == 0, 1, 0)).astype(np.uint8)
                    mg_d = float(np.asarray(st["movegens_spent"]).mean())
                med_d = float(np.median(wall_d))
                if ref_mag_exact is None:
                    ref_mag_exact = ex_d
                    ref_mag_wdl = wdl_d
                key_d = f"magpie_default_{nt}t_b{prod_bud}"
                bres["runs"][key_d] = {
                    "wall_ms": round(med_d, 2), "exact_pct": round(100.0 * float(ex_d.mean()), 2),
                    "exact_n": int(ex_d.sum()), "mean_mg": round(mg_d, 1),
                }
                print(
                    f"  {key_d:28s}: exact={100*ex_d.mean():5.1f}% ({ex_d.sum():4d}/{n}) wall={med_d:8.1f}ms mg={mg_d:7.1f}",
                    flush=True,
                )

                # 2. MAGPIE v2_fast (only for first_win=True where skip_word_pruning+small_tt+fwfb=-1 applies)
                if is_fw:
                    wall_v2 = []
                    ex_v2 = None
                    wdl_v2 = None
                    mg_v2 = 0.0
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        bi, sp, _, st = vec.solve_endgame(
                            env_mask=mask, plies=0, movegen_budget=prod_bud,
                            first_win=True, first_win_fallback_moves=-1,
                            skip_word_pruning=True, small_tt=True, return_stats=True,
                        )
                        wall_v2.append((time.perf_counter() - t0) * 1000.0)
                        ex_v2 = (bi >= 0) & np.asarray(st["is_exact"], dtype=bool)
                        fin = lead.astype(np.int64) + sp.astype(np.int64)
                        wdl_v2 = np.where(fin > 0, 2, np.where(fin == 0, 1, 0)).astype(np.uint8)
                        mg_v2 = float(np.asarray(st["movegens_spent"]).mean())
                    med_v2 = float(np.median(wall_v2))
                    both_v2 = ex_v2 & ref_mag_exact
                    bad_v2 = int(np.sum(both_v2 & (wdl_v2 != ref_mag_wdl)))
                    assert bad_v2 == 0, f"MAGPIE v2_fast WDL mismatch in {bname}: {bad_v2}"
                    key_v2 = f"magpie_v2fast_{nt}t_b{prod_bud}"
                    bres["runs"][key_v2] = {
                        "wall_ms": round(med_v2, 2), "exact_pct": round(100.0 * float(ex_v2.mean()), 2),
                        "exact_n": int(ex_v2.sum()), "mean_mg": round(mg_v2, 1),
                        "speedup_vs_def": round(med_d / max(1e-6, med_v2), 2),
                    }
                    print(
                        f"  {key_v2:28s}: exact={100*ex_v2.mean():5.1f}% ({ex_v2.sum():4d}/{n}) wall={med_v2:8.1f}ms "
                        f"({med_d/max(1e-6,med_v2):.2f}x vs def) mg={mg_v2:7.1f}",
                        flush=True,
                    )

            # 3. Blood Phase 1 sweep
            if is_fw:
                bud_list = [b for b in blood_budgets_fw if b <= max(2000, prod_bud // 2)]
                for lc in (0, 1):
                    for bud in bud_list:
                        # Skip lc=1 at very small budgets where we know setup costs +7%
                        if lc == 1 and bud < 500:
                            continue
                        reps_b = 3 if (n <= 512 and bud <= 1000) else 1
                        wall_b = []
                        res_b = None
                        for _ in range(reps_b):
                            t0 = time.perf_counter()
                            res_b = blood.classify_wdl_batch(
                                bt, bb, mr, orr, consec, lead,
                                movegen_budget=bud, use_line_cache=bool(lc), num_threads=nt,
                            )
                            wall_b.append((time.perf_counter() - t0) * 1000.0)
                        med_b = float(np.median(wall_b))
                        ex_b = np.asarray(res_b["is_exact_wdl"], dtype=bool)
                        wdl_b = np.asarray(res_b["wdl_lo"], dtype=np.uint8)
                        mg_b = float(np.asarray(res_b["movegens"]).mean())
                        both = ex_b & ref_mag_exact
                        contradictions = int(np.sum(both & (wdl_b != ref_mag_wdl)))
                        assert contradictions == 0, f"BLOOD WDL CONTRADICTION in {bname} b={bud}: {contradictions}"
                        only_b = int(np.sum(ex_b & (~ref_mag_exact)))
                        only_m = int(np.sum((~ex_b) & ref_mag_exact))
                        neither = int(np.sum((~ex_b) & (~ref_mag_exact)))
                        tag = f"blood_{'lc' if lc else 'nolc'}_{nt}t_b{bud}"
                        bres["runs"][tag] = {
                            "wall_ms": round(med_b, 2),
                            "exact_pct": round(100.0 * float(ex_b.mean()), 2),
                            "exact_n": int(ex_b.sum()),
                            "mean_mg": round(mg_b, 1),
                            "speedup_vs_def": round(med_d / max(1e-6, med_b), 2),
                            "quadrants": {
                                "both": int(both.sum()),
                                "only_blood": only_b,
                                "only_magpie": only_m,
                                "neither": neither,
                            },
                            "contradictions": contradictions,
                        }
                        print(
                            f"  {tag:28s}: exact={100*ex_b.mean():5.1f}% ({ex_b.sum():4d}/{n}) wall={med_b:8.1f}ms "
                            f"({med_d/max(1e-6,med_b):5.2f}x vs def) mg={mg_b:6.1f} "
                            f"[both={int(both.sum())} +B={only_b} +M={only_m}]",
                            flush=True,
                        )
            else:
                # Bag 0 root exact spread via MTD(f)
                for bud in (4000, 16000, 64000):
                    t0 = time.perf_counter()
                    res_b = blood.solve_spread_mtdf_batch(
                        bt, bb, mr, orr, consec,
                        movegen_budget=bud, use_line_cache=True, num_threads=nt,
                    )
                    med_b = (time.perf_counter() - t0) * 1000.0
                    ex_b = np.asarray(res_b["is_exact_spread"], dtype=bool)
                    sp_b = np.asarray(res_b["delta_lo"], dtype=np.int64)
                    fin_b = lead.astype(np.int64) + sp_b
                    wdl_b = np.where(fin_b > 0, 2, np.where(fin_b == 0, 1, 0)).astype(np.uint8)
                    both = ex_b & ref_mag_exact
                    contradictions = int(np.sum(both & (wdl_b != ref_mag_wdl)))
                    assert contradictions == 0, f"BLOOD MTD(f) WDL CONTRADICTION in {bname}: {contradictions}"
                    tag = f"blood_mtdf_lc_{nt}t_b{bud}"
                    bres["runs"][tag] = {
                        "wall_ms": round(med_b, 2),
                        "exact_pct": round(100.0 * float(ex_b.mean()), 2),
                        "exact_n": int(ex_b.sum()),
                        "mean_mg": round(float(np.asarray(res_b["movegens"]).mean()), 1),
                        "speedup_vs_def": round(med_d / max(1e-6, med_b), 2),
                        "contradictions": contradictions,
                    }
                    print(
                        f"  {tag:28s}: exact={100*ex_b.mean():5.1f}% ({ex_b.sum():4d}/{n}) wall={med_b:8.1f}ms "
                        f"({med_d/max(1e-6,med_b):5.2f}x vs def)",
                        flush=True,
                    )
        out[bname] = bres
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=16, help="Full self-play games (2*games player-games)")
    ap.add_argument("--seed-offset", type=int, default=360_000)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-per-bucket", type=int, default=512)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--replay-only", action="store_true", help="Load artifacts/tmp/r23a_prod_leaves.npz and run replay only")
    args = ap.parse_args()

    out_dir = Path("runs/r23-blood-integration")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("artifacts/tmp").mkdir(parents=True, exist_ok=True)

    kwg_path = Path("third_party/MAGPIE/data/lexica/NWL23.kwg")
    blood = BloodEndgameSolver(kwg_path)

    if args.replay_only:
        npz = np.load("artifacts/tmp/r23a_prod_leaves.npz")
        bnames = sorted({k.split("__")[0] for k in npz.files})
        packed_buckets: dict[str, dict[str, Any]] = {}
        for bname in bnames:
            # Infer prod_budget and first_win from bucket name
            parts = bname.split("_")
            bud = 8000
            for pt in parts:
                if pt.startswith("b") and pt[1:].isdigit():
                    bud = int(pt[1:])
            fw = not bname.endswith("_sp")
            packed_buckets[bname] = {
                "board_tiles": npz[f"{bname}__bt"],
                "board_is_blank": npz[f"{bname}__bb"],
                "my_rack": npz[f"{bname}__mr"],
                "opp_rack": npz[f"{bname}__or"],
                "consec": npz[f"{bname}__consec"],
                "lead": npz[f"{bname}__lead"],
                "prod_budget": bud,
                "first_win": fw,
            }
        with GameContext() as ctx:
            replay_res = run_replay_benchmarks(ctx, packed_buckets, blood, threads_list=(1, 8))
        out_path = out_dir / "r23a_replay_only.json"
        out_path.write_text(json.dumps({"replay": replay_res}, indent=2))
        print(f"\nSaved R23A replay-only report to {out_path}", flush=True)
        return 0

    torch.cuda.set_device(args.device)

    print(
        f"R23A Production Census: {args.games} full v1.5 self-play games ({2*args.games} player-games), "
        f"VAL_SEED+{args.seed_offset}, nt={args.search_threads}, compile={not args.no_compile}",
        flush=True,
    )

    # Instrumentation state (per current turn)
    cur_phase = ["mid_ge15"]
    phase_stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    eg_call_stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    # Reservoir sampler per solver bucket
    rng = random.Random(20261227)
    max_pb = int(args.max_per_bucket)
    reservoirs: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]]] = defaultdict(list)
    reservoir_seen: dict[str, int] = defaultdict(int)
    bucket_meta: dict[str, tuple[int, bool]] = {}

    def _bucket_name(phase: str, budget: int, first_win: bool) -> str:
        if phase == "bag_0":
            return f"bag0_root_b{budget}_{'fw' if first_win else 'sp'}"
        if phase == "bag_1":
            return f"bag1_root_b{budget}"
        if phase == "bag_2":
            return f"bag2_root_b{budget}"
        if budget <= 2000:
            return f"late_s1_b{budget}"
        return f"late_s23_b{budget}"

    with GameContext() as ctx:
        search_pol, belief_pols, prev_vecs, _cfg = build_v15_search(
            ctx, args.weights_dir, args.device, args.search_threads, compile_models=not args.no_compile
        )

        # Wrap _solve_eg to time and harvest real production bag==0 leaves
        orig_solve_eg = search_pol._solve_eg

        def wrapped_solve_eg(
            vec: VecGameEnv,
            *,
            env_mask: np.ndarray | None = None,
            plies: int = 0,
            soft_sec: float = 0.05,
            hard_sec: float = 0.15,
            movegen_budget: int = 0,
            first_win: bool = False,
        ):
            t0 = time.perf_counter()
            res = orig_solve_eg(
                vec, env_mask=env_mask, plies=plies,
                soft_sec=soft_sec, hard_sec=hard_sec,
                movegen_budget=movegen_budget, first_win=first_win,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ph = cur_phase[0]
            bi, sp, dep, st = res
            if env_mask is None:
                idxs = np.arange(vec.batch_size, dtype=np.int32)
            else:
                idxs = np.flatnonzero(np.asarray(env_mask) != 0).astype(np.int32)
            n_act = int(idxs.size)
            n_ex = int(np.sum((bi[idxs] >= 0) & np.asarray(st["is_exact"][idxs], dtype=bool))) if n_act > 0 else 0

            phase_stats[ph]["eg_calls"] += 1
            phase_stats[ph]["eg_slots"] += n_act
            phase_stats[ph]["eg_exact_slots"] += n_ex
            phase_stats[ph]["eg_thread_ms"] += dt_ms

            bname = _bucket_name(ph, int(movegen_budget), bool(first_win))
            bucket_meta[bname] = (int(movegen_budget), bool(first_win))
            eg_call_stats[bname]["calls"] += 1
            eg_call_stats[bname]["slots"] += n_act
            eg_call_stats[bname]["exact_slots"] += n_ex
            eg_call_stats[bname]["thread_ms"] += dt_ms

            # Harvest active bag==0 positions via reservoir sampling
            if n_act > 0:
                obs_v = vec._obs_pool.view(squeeze=False)
                opp_r = vec.get_opp_racks()
                for ei_np in idxs:
                    ei = int(ei_np)
                    if int(obs_v.bag_size[ei]) != 0 or int(obs_v.game_over[ei]) != 0:
                        continue
                    reservoir_seen[bname] += 1
                    seen = reservoir_seen[bname]
                    item = (
                        obs_v.board_tiles[ei].copy(),
                        obs_v.board_is_blank[ei].copy(),
                        obs_v.my_rack[ei].copy(),
                        opp_r[ei].copy(),
                        int(obs_v.consecutive_scoreless[ei]),
                        int(obs_v.my_score[ei]) - int(obs_v.opp_score[ei]),
                    )
                    buf = reservoirs[bname]
                    if len(buf) < max_pb:
                        buf.append(item)
                    else:
                        j = rng.randrange(seen)
                        if j < max_pb:
                            buf[j] = item
            return res

        search_pol._solve_eg = wrapped_solve_eg  # type: ignore[method-assign]

        # Wrap C sim methods on search_pol._sim_vec
        sv = search_pol._sim_vec
        for mname in ("fork_crn_csr", "fork_bag1_exact_csr", "fork_bag2_exact_csr", "step_obs_gen_csr"):
            orig_fn = getattr(sv, mname)

            def _make_wrap(fn, name):
                def _wrapped(*a, **kw):
                    t0 = time.perf_counter()
                    r = fn(*a, **kw)
                    phase_stats[cur_phase[0]][f"c_{name}_ms"] += (time.perf_counter() - t0) * 1000.0
                    return r
                return _wrapped

            setattr(sv, mname, _make_wrap(orig_fn, mname))

        # Wrap _eval_late_policy_into
        orig_eval_late = search_pol._eval_late_policy_into

        def wrapped_eval_late(*a, **kw):
            t0 = time.perf_counter()
            r = orig_eval_late(*a, **kw)
            phase_stats[cur_phase[0]]["late_gpu_thread_ms"] += (time.perf_counter() - t0) * 1000.0
            return r

        search_pol._eval_late_policy_into = wrapped_eval_late  # type: ignore[method-assign]

        # Warmup 1 move (so torch.compile overhead isn't counted in game ledger)
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as wv:
            wv.reset_paired(VAL_SEED + args.seed_offset + 99999, 0)
            obs_w, csr_w = wv.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            search_pol.choose_move(wv, obs_w, csr_w, opp_posterior=None)
            # Clear warmup stats
            phase_stats.clear()
            eg_call_stats.clear()
            reservoirs.clear()
            reservoir_seen.clear()
            bucket_meta.clear()
            print("Warmup done; starting timed census games...", flush=True)

        t_games_start = time.perf_counter()
        total_turns = 0
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as gvec:
            for gi in range(args.games):
                gseed = VAL_SEED + args.seed_offset + gi
                gvec.reset_paired(gseed, gi % 2)
                obs, csr = gvec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                has_prev = [False, False]
                last_pub = [None, None]
                last_board = [None, None]
                last_score = [0, 0]
                last_spread = [0, 0]
                hist_trackers = [
                    PublicHistoryTracker(hist_len=int(belief_pols[0].model.config.hist_len)),
                    PublicHistoryTracker(hist_len=int(belief_pols[1].model.config.hist_len)),
                ]
                belief_pols[0].reset()
                belief_pols[1].reset()
                game_turns = 0
                t_g0 = time.perf_counter()

                while int(obs.game_over[0]) == 0:
                    mover = int(obs.player_on_turn[0])
                    opp = 1 - mover
                    bag = int(obs.bag_size[0])
                    ph = _phase_bucket(bag)
                    cur_phase[0] = ph
                    phase_stats[ph]["turns"] += 1
                    total_turns += 1
                    game_turns += 1

                    lo = int(csr.move_offsets[0])
                    board_before = obs.board_tiles[0].copy()
                    spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])

                    opp_post = None
                    if (
                        has_prev[mover]
                        and last_pub[mover] is not None
                        and last_board[mover] is not None
                        and int(belief_pols[mover].min_bag) <= bag <= int(belief_pols[mover].max_bag)
                    ):
                        t_b0 = time.perf_counter()
                        opp_post = belief_pols[mover].infer(
                            obs,
                            prev_vecs[mover],
                            last_board[mover],
                            last_pub[mover],
                            last_score[mover],
                            hist_trackers[mover].copy_array(),
                            np.random.default_rng(gseed * 1009 + game_turns),
                        )
                        phase_stats[ph]["belief_ms"] += (time.perf_counter() - t_b0) * 1000.0

                    t_m0 = time.perf_counter()
                    move_local = search_pol.choose_move(
                        gvec, obs, csr, det_seed=gseed * 2017 + game_turns, opp_posterior=opp_post
                    )
                    dt_mv = (time.perf_counter() - t_m0) * 1000.0
                    phase_stats[ph]["search_ms"] += dt_mv
                    has_prev[mover] = False
                    last_pub[mover] = None

                    move_idx = lo + int(move_local)
                    prev_vecs[opp].copy_slot_from(gvec, 0, 0)
                    last_board[opp] = board_before
                    last_pub[opp] = extract_public_opp_move(board_before, bag, csr, move_idx)
                    last_score[opp] = int(csr.score[move_idx])
                    last_spread[opp] = spread_before
                    has_prev[opp] = True

                    obs, csr = gvec.step_obs_gen_csr(
                        np.array([move_local], dtype=np.int32),
                        Policy.NONE,
                        sort_by_equity=False,
                        sort_moves=False,
                    )
                    mt_o = int(last_pub[opp].move_type)
                    opp_rs_o = int(obs.opp_rack_size[0])
                    if mt_o == 0:
                        dr_o = min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played))
                        kk_o = max(0, opp_rs_o - dr_o)
                    elif mt_o == 1:
                        kk_o = max(0, 7 - int(last_pub[opp].tiles_played))
                    else:
                        kk_o = opp_rs_o
                    hist_trackers[opp].push(last_pub[opp], last_score[opp], last_spread[opp], kk_o)

                print(
                    f"  Game {gi+1:2d}/{args.games} (seed={gseed}): {game_turns:2d} turns, "
                    f"wall={time.perf_counter()-t_g0:5.2f}s, harvested={dict(reservoir_seen)}",
                    flush=True,
                )

        n_pg = 2 * args.games
        total_wall_s = time.perf_counter() - t_games_start

        # Print exact per-player-game time ledger
        print(f"\n=== R23A EXACT PER-PLAYER-GAME TIME LEDGER ({n_pg} player-games, {total_turns} turns, {total_wall_s:.1f}s) ===")
        print(
            f"{'Phase':10s} | {'Turns/pg':8s} | {'Search/pg':9s} | {'Belief/pg':9s} | "
            f"{'EG_thr/pg':9s} | {'C_sim/pg':9s} | {'LateGPU/pg':10s} | {'EG_exact':12s}"
        )
        ledger: dict[str, Any] = {}
        tot_search_pg = 0.0
        tot_belief_pg = 0.0
        tot_eg_pg = 0.0
        tot_csim_pg = 0.0
        tot_lgpu_pg = 0.0
        for ph in ("mid_ge15", "late_8_14", "late_3_7", "bag_2", "bag_1", "bag_0"):
            st = phase_stats[ph]
            t_pg = st["turns"] / n_pg
            s_pg = st["search_ms"] / n_pg
            b_pg = st["belief_ms"] / n_pg
            e_pg = st["eg_thread_ms"] / n_pg
            c_pg = (
                st["c_fork_crn_csr_ms"]
                + st["c_fork_bag1_exact_csr_ms"]
                + st["c_fork_bag2_exact_csr_ms"]
                + st["c_step_obs_gen_csr_ms"]
            ) / n_pg
            lg_pg = st["late_gpu_thread_ms"] / n_pg
            ex_rate = (100.0 * st["eg_exact_slots"] / st["eg_slots"]) if st["eg_slots"] > 0 else 0.0
            tot_search_pg += s_pg
            tot_belief_pg += b_pg
            tot_eg_pg += e_pg
            tot_csim_pg += c_pg
            tot_lgpu_pg += lg_pg
            ledger[ph] = {
                "turns_per_pg": round(t_pg, 3),
                "mean_search_ms": round(st["search_ms"] / max(1.0, st["turns"]), 1),
                "search_ms_per_pg": round(s_pg, 1),
                "belief_ms_per_pg": round(b_pg, 1),
                "eg_thread_ms_per_pg": round(e_pg, 1),
                "c_sim_ms_per_pg": round(c_pg, 1),
                "late_gpu_thread_ms_per_pg": round(lg_pg, 1),
                "eg_calls": int(st["eg_calls"]),
                "eg_slots": int(st["eg_slots"]),
                "eg_exact_pct": round(ex_rate, 2),
            }
            print(
                f"{ph:10s} | {t_pg:8.2f} | {s_pg:7.1f}ms | {b_pg:7.1f}ms | "
                f"{e_pg:7.1f}ms | {c_pg:7.1f}ms | {lg_pg:8.1f}ms | {ex_rate:5.1f}% ({int(st['eg_slots'])})"
            )
        print(
            f"{'TOTAL':10s} | {total_turns/n_pg:8.2f} | {tot_search_pg:7.1f}ms | {tot_belief_pg:7.1f}ms | "
            f"{tot_eg_pg:7.1f}ms | {tot_csim_pg:7.1f}ms | {tot_lgpu_pg:8.1f}ms | "
        )
        print(
            f"Total move time per player-game (search+belief): {(tot_search_pg+tot_belief_pg)/1000:.2f}s "
            f"(EG thread sum = {tot_eg_pg/1000:.2f}s = {100*tot_eg_pg/max(1.0, tot_search_pg+tot_belief_pg):.1f}% of total)",
            flush=True,
        )

        # Pack harvested buckets into numpy arrays & save
        packed_buckets: dict[str, dict[str, Any]] = {}
        npz_dict: dict[str, np.ndarray] = {}
        for bname, items in sorted(reservoirs.items()):
            if not items:
                continue
            bud, fw = bucket_meta[bname]
            bt = np.stack([x[0] for x in items], axis=0).astype(np.uint8)
            bb = np.stack([x[1] for x in items], axis=0).astype(np.uint8)
            mr = np.stack([x[2] for x in items], axis=0).astype(np.uint8)
            orr = np.stack([x[3] for x in items], axis=0).astype(np.uint8)
            consec = np.array([x[4] for x in items], dtype=np.uint8)
            lead = np.array([x[5] for x in items], dtype=np.int32)
            packed_buckets[bname] = {
                "board_tiles": bt, "board_is_blank": bb,
                "my_rack": mr, "opp_rack": orr,
                "consec": consec, "lead": lead,
                "prod_budget": bud, "first_win": fw,
            }
            npz_dict[f"{bname}__bt"] = bt
            npz_dict[f"{bname}__bb"] = bb
            npz_dict[f"{bname}__mr"] = mr
            npz_dict[f"{bname}__or"] = orr
            npz_dict[f"{bname}__consec"] = consec
            npz_dict[f"{bname}__lead"] = lead
        np.savez_compressed("artifacts/tmp/r23a_prod_leaves.npz", **npz_dict)

        # Close GPU models before CPU solver replay to ensure clean CPU timing
        for pv in prev_vecs:
            pv.close()
        search_pol.close()

        # Run apples-to-apples solver replay on harvested production leaves
        replay_res = run_replay_benchmarks(ctx, packed_buckets, blood, threads_list=(1, 8))

    report = {
        "config": {
            "games": args.games,
            "player_games": 2 * args.games,
            "seed_offset": args.seed_offset,
            "search_threads": args.search_threads,
            "weights_dir": args.weights_dir,
            "compile": not args.no_compile,
        },
        "ledger": ledger,
        "eg_call_stats": {k: dict(v) for k, v in eg_call_stats.items()},
        "reservoir_seen": dict(reservoir_seen),
        "replay": replay_res,
    }
    out_path = out_dir / "r23a_census_and_replay.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved R23A report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
