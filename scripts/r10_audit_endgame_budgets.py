#!/usr/bin/env python3
"""Rung 10 Pillar 1: Shadow-legacy + reference + deterministic MovegenBudget audit
across all 4 Zeroberry v1.1 endgame solver call sites (`late_eg_solve`, `bag2_exact`,
`bag1_exact`, `root_bag0` / `root_bag0_fw`).

Uses strictly disjoint TRAIN seeds (`>= 1_200_000`), never touching VAL or TEST.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from zeroberry._lib import Policy
from zeroberry.env import GameContext, ObsView, VecGameEnv
from zeroberry.macondo_bridge import board_to_cgp_rows, rack_counts_to_str
from zeroberry.manifest import load_release_defaults


def _bag0_cgp(obs: ObsView, b: int) -> str:
    board_str = board_to_cgp_rows(obs.board_tiles[b], obs.board_is_blank[b])
    my_r = rack_counts_to_str(obs.my_rack[b])
    opp_r = rack_counts_to_str(obs.unseen_counts[b])
    my_sc = int(obs.my_score[b])
    opp_sc = int(obs.opp_score[b])
    sl = int(obs.consecutive_scoreless[b])
    return f"{board_str} {my_r}/{opp_r} {my_sc}/{opp_sc} {sl} lex NWL23;"


def _harvest_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from zeroberry.models.afterstate import AfterStateRerankerPolicy
    from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
    from zeroberry.models.vleaf import CachedVLeafEvaluator
    from zeroberry.rack_infer import extract_public_opp_move
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    wid = int(cfg["worker_id"])
    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    rel = load_release_defaults(cfg["weights_dir"], preset="search")
    rng = np.random.default_rng(1_200_000 + wid * 7919)

    roles = ("late_eg_solve", "bag2_exact", "bag1_exact", "root_bag0", "root_bag0_fw")
    shadow_stats: dict[str, dict[str, list[Any]]] = {
        r: {"is_exact": [], "depth": [], "eff_plies": [], "mg_spent": [], "nodes": [], "ms": [], "d_lt_1": []}
        for r in roles
    }
    samples: dict[str, list[dict[str, Any]]] = {r: [] for r in roles}
    seen_cnt: dict[str, int] = {r: 0 for r in roles}
    max_per_worker: dict[str, int] = dict(cfg["max_samples_per_worker"])
    cur_role = ["unknown"]
    cur_game_id = [0]
    cur_root_bag = [0]

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode=str(rel["rank_mode"]),
            hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
            tta_transpose=bool(rel["tta_transpose"]),
            compile_models=False,
            num_threads=2,
        )
        rollout_as = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode=str(rel["rank_mode"]),
            hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
        )
        cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
            rel["cached_vleaf_checkpoint"],
            ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
            device=device,
            use_bf16=True,
            num_threads=2,
        )
        s_cfg = SearchConfig(
            prop_k=int(rel["as_top_k"]),
            search_m=int(rel["search_m"]),
            worlds_r1=int(rel["search_r1"]),
            halve_m2=int(rel["search_halve_m2"]),
            worlds_r2=int(rel["search_r2"]),
            halve_m3=int(rel["search_halve_m3"]),
            worlds_r3=int(rel["search_r3"]),
            leaf_mode=str(rel["search_leaf_mode"]),
            stage1_leaf_mode=str(rel["search_stage1_leaf_mode"]),
            stage3_leaf_mode=str(rel["search_stage3_leaf_mode"]),
            leaf_fast_single=bool(rel["search_leaf_fast_single"]),
            rollout_as_min_bag=int(rel["search_rollout_as_min_bag"]),
            opp_as_k=int(rel["search_opp_as_k"]),
            late_bag_thresh=int(rel["search_late_bag"]),
            hybrid_bag_thresh=int(rel["search_hybrid_bag"]),
            late_worlds_cap=int(rel["search_late_worlds_cap"]),
            late_include_stick=bool(rel["search_late_include_stick"]),
            late_peg_v2=bool(rel["search_late_peg_v2"]),
            late_peg_all_legal=bool(rel["search_late_peg_all_legal"]),
            late_peg_prop_k=int(rel["search_late_peg_prop_k"]),
            late_halve_m2=int(rel["search_late_halve_m2"]),
            late_worlds_r2=int(rel["search_late_worlds_r2"]),
            late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
            late_search_m=int(rel["search_late_search_m"]),
            late_prior_tau_wp=float(rel["search_late_tau_wp"]),
            late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
            prior_tau_wp=float(rel["search_tau_wp"]),
            calibrated_tau=tuple(rel["search_calibrated_tau"]),
            early_exit_wp_gap=float(rel["search_early_gap"]),
            prune_wp_gap=float(rel["search_prune_gap"]),
            adaptive_halve_z=float(rel["search_adaptive_halve_z"]),
            use_endgame_solver=True,
            eg_plies=int(rel["eg_plies"]),
            eg_soft_sec=float(rel["eg_soft_ms"]) / 1000.0,
            eg_hard_sec=float(rel["eg_hard_ms"]) / 1000.0,
            eg_close_fw_margin=int(rel["eg_close_fw_margin"]),
            eg_margin=int(rel["eg_margin"]),
            late_eg_solve=True,
            late_eg_max_bag=int(rel["search_late_eg_max_bag"]),
            late_eg_soft_sec=float(rel["search_late_eg_soft_ms"]) / 1000.0,
            late_eg_hard_sec=float(rel["search_late_eg_hard_ms"]) / 1000.0,
            use_exact_bag1=True,
            bag1_m=int(rel["search_bag1_m"]),
            bag1_eg_soft_sec=float(rel["search_bag1_eg_soft_ms"]) / 1000.0,
            bag1_eg_hard_sec=float(rel["search_bag1_eg_hard_ms"]) / 1000.0,
            use_exact_bag2=True,
            bag2_m=int(rel["search_bag2_m"]),
            bag2_eg_soft_sec=float(rel["search_bag2_eg_soft_ms"]) / 1000.0,
            bag2_eg_hard_sec=float(rel["search_bag2_eg_hard_ms"]) / 1000.0,
            infer_importance_weight=False,
            infer_max_bag=int(rel["belief_max_bag"]),
            num_threads=2,
            seed=1_200_000 + wid * 997,
        )
        search_pol = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=s_cfg,
            cached_vleaf=cached_vleaf,
            rollout_as_policy=rollout_as,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"],
            ctx=ctx,
            device=device,
            observer_q_ckpt=rel["belief_observer_q"],
            compile_observer=False,
            use_bf16=True,
            num_samples=int(rel["belief_samples"]),
            defensive_eps=float(rel["belief_eps"]),
            logit_scale=float(rel["belief_scale"]),
            max_bag=int(rel["belief_max_bag"]),
            min_bag=int(rel["belief_min_bag"]),
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )

        # Instrument solve_endgame on BOTH _sim_vec and parent vec via shadow accounting (limit=0)
        def _wrap_solve(target_vec: VecGameEnv, is_parent: bool) -> None:
            orig_solve = target_vec.solve_endgame

            def _wrapped(
                env_mask=None,
                *,
                plies=0,
                soft_time_limit=None,
                hard_time_limit=None,
                first_win=False,
                movegen_budget=0,
                return_stats=False,
            ):
                obs_now = target_vec._obs_pool.view()
                if is_parent:
                    role = "root_bag0_fw" if first_win else "root_bag0"
                else:
                    rb = cur_root_bag[0]
                    if rb == 1:
                        role = "bag1_exact"
                    elif rb == 2:
                        role = "bag2_exact"
                    else:
                        role = "late_eg_solve"
                t0 = time.perf_counter()
                bi, sp, dp, st = orig_solve(
                    env_mask,
                    plies=plies,
                    soft_time_limit=soft_time_limit,
                    hard_time_limit=hard_time_limit,
                    first_win=first_win,
                    movegen_budget=movegen_budget,
                    return_stats=True,
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if env_mask is None:
                    active = (obs_now.game_over == 0) & (obs_now.bag_size == 0)
                else:
                    active = (np.asarray(env_mask) != 0) & (obs_now.game_over == 0) & (obs_now.bag_size == 0)
                idxs = np.flatnonzero(active)
                n_act = int(idxs.size)
                per_call_ms = dt_ms / max(1, n_act)
                rec = shadow_stats[role]
                cap = max_per_worker[role]
                for b in idxs:
                    bi_b = int(bi[b])
                    dp_b = int(dp[b])
                    ex_b = bool(st["is_exact"][b])
                    mg_b = int(st["movegens_spent"][b])
                    nd_b = int(st["nodes_searched"][b])
                    ep_b = int(st["eff_plies"][b])
                    rec["is_exact"].append(1 if ex_b else 0)
                    rec["depth"].append(dp_b)
                    rec["eff_plies"].append(ep_b)
                    rec["mg_spent"].append(mg_b)
                    rec["nodes"].append(nd_b)
                    rec["ms"].append(per_call_ms)
                    rec["d_lt_1"].append(1 if dp_b < 1 else 0)

                    # Reservoir sample CGP for exact offline reference + budget sweep
                    seen_cnt[role] += 1
                    k_seen = seen_cnt[role]
                    if len(samples[role]) < cap:
                        samples[role].append({
                            "cgp": _bag0_cgp(obs_now, int(b)),
                            "game_id": cur_game_id[0],
                            "root_bag": cur_root_bag[0],
                            "lead": int(obs_now.my_score[b]) - int(obs_now.opp_score[b]),
                            "my_tiles": int(obs_now.my_rack[b].sum()),
                            "opp_tiles": int(obs_now.opp_rack_size[b]),
                            "plies": int(plies),
                            "first_win": bool(first_win),
                            "shadow_exact": ex_b,
                            "shadow_mg": mg_b,
                            "shadow_depth": dp_b,
                        })
                    elif rng.integers(0, k_seen) < cap:
                        j_rep = int(rng.integers(0, cap))
                        samples[role][j_rep] = {
                            "cgp": _bag0_cgp(obs_now, int(b)),
                            "game_id": cur_game_id[0],
                            "root_bag": cur_root_bag[0],
                            "lead": int(obs_now.my_score[b]) - int(obs_now.opp_score[b]),
                            "my_tiles": int(obs_now.my_rack[b].sum()),
                            "opp_tiles": int(obs_now.opp_rack_size[b]),
                            "plies": int(plies),
                            "first_win": bool(first_win),
                            "shadow_exact": ex_b,
                            "shadow_mg": mg_b,
                            "shadow_depth": dp_b,
                        }
                if return_stats:
                    return bi, sp, dp, st
                return bi, sp, dp

            target_vec.solve_endgame = _wrapped  # type: ignore[method-assign]

        live1 = np.array([True], dtype=np.bool_)
        prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                _wrap_solve(vec, is_parent=True)
                _wrap_solve(search_pol._sim_vec, is_parent=False)

                for g_seed in cfg["seeds"]:
                    cur_game_id[0] = int(g_seed)
                    vec.reset_paired(np.array([g_seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist_by_seat = [
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                    ]
                    has_prev = False
                    prev_board = None
                    prev_pub_mv = None
                    prev_opp_sc = 0
                    ply = 0
                    while not bool(obs.game_over[0]):
                        bag_sz = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        cur_root_bag[0] = bag_sz
                        board_before = obs.board_tiles[0].copy()
                        lo = int(csr.move_offsets[0])
                        if bag_sz <= 14:
                            opp_post = None
                            if has_prev and prev_board is not None and prev_pub_mv is not None and 1 <= bag_sz <= 86:
                                opp_post = belief_pol.infer(
                                    obs,
                                    prev_vec,
                                    prev_board,
                                    prev_pub_mv,
                                    prev_opp_sc,
                                    hist_by_seat[1 - mover].copy_array(),
                                    np.random.default_rng(int(g_seed) * 1009 + ply * 31 + 7),
                                )
                            mv_local = search_pol.choose_move(
                                vec, obs, csr, det_seed=int(g_seed) * 997 + ply * 17 + 3, opp_posterior=opp_post
                            )
                        else:
                            mv_local = int(as_pol(obs, csr, live1)[0])

                        mv_idx = lo + mv_local
                        prev_vec.copy_slot_from(vec, 0, 0)
                        prev_board = board_before
                        prev_pub_mv = extract_public_opp_move(board_before, bag_sz, csr, mv_idx)
                        prev_opp_sc = int(csr.score[mv_idx])
                        k_keep = int(obs.my_rack[0].sum()) - int(prev_pub_mv.tiles_played)
                        hist_by_seat[mover].push(
                            prev_pub_mv,
                            prev_opp_sc,
                            int(obs.my_score[0]) - int(obs.opp_score[0]),
                            max(0, k_keep),
                        )
                        has_prev = True
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([mv_local], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_moves=False,
                            sort_by_equity=False,
                        )
                        ply += 1
        finally:
            prev_vec.close()
            belief_pol.close()
            search_pol.close()
            cached_vleaf.close()
            rollout_as.close()
            as_pol.close()

    return {"shadow": shadow_stats, "samples": samples, "seen": seen_cnt}


def _replay_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    items: list[dict[str, Any]] = cfg["items"]
    legacy_soft = float(cfg["legacy_soft"])
    legacy_hard = float(cfg["legacy_hard"])
    budgets: list[int] = list(cfg["budgets"])
    ref_budget = int(cfg["ref_budget"])

    out_rows: list[dict[str, Any]] = []
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx, VecGameEnv(
        ctx, batch_size=1, num_threads=1, include_diagnostics=False
    ) as vec:
        for it in items:
            cgp = it["cgp"]
            plies = int(it["plies"])
            fw = bool(it["first_win"])
            lead = int(it["lead"])

            def _run(soft: float, hard: float, b_lim: int) -> dict[str, Any]:
                vec.load_cgp(cgp, slot=0, turn_number=30)
                vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                t0 = time.perf_counter()
                bi, sp, dp, st = vec.solve_endgame(
                    plies=plies,
                    soft_time_limit=soft if b_lim == 0 else None,
                    hard_time_limit=hard if b_lim == 0 else None,
                    first_win=fw,
                    movegen_budget=b_lim,
                    return_stats=True,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                final_sp = lead + int(sp[0]) if int(dp[0]) >= 1 else 0
                wdl = 1 if final_sp > 0 else (-1 if final_sp < 0 else 0)
                return {
                    "bi": int(bi[0]),
                    "sp": int(sp[0]),
                    "d": int(dp[0]),
                    "eff": int(st["eff_plies"][0]),
                    "exact": bool(st["is_exact"][0]),
                    "mg": int(st["movegens_spent"][0]),
                    "nd": int(st["nodes_searched"][0]),
                    "ms": ms,
                    "wdl": wdl,
                }

            leg = _run(legacy_soft, legacy_hard, 0)
            ref = _run(0.0, 0.0, ref_budget)
            sweep = {}
            for b_lim in budgets:
                sweep[str(b_lim)] = _run(0.0, 0.0, b_lim)
            out_rows.append({
                "game_id": it["game_id"],
                "root_bag": it["root_bag"],
                "lead": lead,
                "my_tiles": it["my_tiles"],
                "opp_tiles": it["opp_tiles"],
                "shadow_exact": it["shadow_exact"],
                "shadow_mg": it["shadow_mg"],
                "legacy_idle": leg,
                "ref": ref,
                "sweep": sweep,
            })
    return out_rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", default="artifacts/weights/v1.1/nwl23")
    p.add_argument("--games", type=int, default=96)
    p.add_argument("--harvest-workers", type=int, default=16)
    p.add_argument("--replay-workers", type=int, default=64)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", default="runs/r10-endgame-budget-audit/audit.json")
    args = p.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    n_hw = int(args.harvest_workers)
    all_seeds = list(range(1_200_000, 1_200_000 + int(args.games)))
    shards = [all_seeds[w::n_hw] for w in range(n_hw)]

    max_pw = {
        "late_eg_solve": max(16, 768 // n_hw),
        "bag2_exact": max(16, 768 // n_hw),
        "bag1_exact": max(16, 768 // n_hw),
        "root_bag0": 1000,
        "root_bag0_fw": 1000,
    }
    h_cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "weights_dir": args.weights_dir,
            "seeds": shards[w],
            "max_samples_per_worker": max_pw,
        }
        for w in range(n_hw)
    ]

    t0 = time.perf_counter()
    print(f"[R10.1] Phase 1: Harvesting real v1.1 bag==0 solver calls across {args.games} TRAIN games ({n_hw} GPU workers)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_hw) as pool:
        h_res = pool.map(_harvest_worker, h_cfgs)
    t_harv = time.perf_counter() - t0
    print(f"[R10.1] Phase 1 done in {t_harv:.1f}s.", flush=True)

    roles = ("late_eg_solve", "bag2_exact", "bag1_exact", "root_bag0", "root_bag0_fw")
    shadow_summary: dict[str, Any] = {}
    harvested_samples: dict[str, list[dict[str, Any]]] = {r: [] for r in roles}
    for r in roles:
        ex = np.concatenate([np.asarray(x["shadow"][r]["is_exact"], dtype=np.float64) for x in h_res])
        dlt1 = np.concatenate([np.asarray(x["shadow"][r]["d_lt_1"], dtype=np.float64) for x in h_res])
        mg = np.concatenate([np.asarray(x["shadow"][r]["mg_spent"], dtype=np.float64) for x in h_res])
        dp = np.concatenate([np.asarray(x["shadow"][r]["depth"], dtype=np.float64) for x in h_res])
        ms = np.concatenate([np.asarray(x["shadow"][r]["ms"], dtype=np.float64) for x in h_res])
        tot_seen = sum(int(x["seen"][r]) for x in h_res)
        for x in h_res:
            harvested_samples[r].extend(x["samples"][r])
        if ex.size > 0:
            shadow_summary[r] = {
                "n_calls": int(ex.size),
                "n_seen": tot_seen,
                "n_sampled": len(harvested_samples[r]),
                "p_exact": float(ex.mean()),
                "p_cap_hit": float(1.0 - ex.mean()),
                "p_depth_lt_1": float(dlt1.mean()),
                "depth_mean": float(dp.mean()),
                "depth_p10": float(np.percentile(dp, 10)),
                "mg_mean": float(mg.mean()),
                "mg_p50": float(np.percentile(mg, 50)),
                "mg_p90": float(np.percentile(mg, 90)),
                "mg_p95": float(np.percentile(mg, 95)),
                "mg_p99": float(np.percentile(mg, 99)),
                "mg_max": float(mg.max()),
                "ms_mean": float(ms.mean()),
            }
            print(
                f"  [Shadow {r:13s}] calls={ex.size:6d} | exact={ex.mean()*100:5.1f}% (cap_hit={(1-ex.mean())*100:5.1f}%) "
                f"d<1={dlt1.mean()*100:4.2f}% | mg mean={mg.mean():7.0f} p50={np.percentile(mg,50):6.0f} "
                f"p90={np.percentile(mg,90):7.0f} p95={np.percentile(mg,95):7.0f} max={mg.max():8.0f}",
                flush=True,
            )
        else:
            shadow_summary[r] = {"n_calls": 0}

    # Phase 2: Exact reference + deterministic MovegenBudget sweep on sampled CGPs
    role_specs = {
        "late_eg_solve": (0.010, 0.030, [500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000], 1_000_000),
        "bag1_exact": (0.030, 0.100, [1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000, 512000], 1_000_000),
        "bag2_exact": (0.050, 0.150, [1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 256000, 512000], 1_000_000),
        "root_bag0": (1.000, 3.000, [8000, 16000, 32000, 64000, 128000, 256000, 512000, 1000000, 2000000], 4_000_000),
        "root_bag0_fw": (1.000, 3.000, [8000, 16000, 32000, 64000, 128000, 256000, 512000, 1000000, 2000000], 4_000_000),
    }

    replay_summary: dict[str, Any] = {}
    t1 = time.perf_counter()
    print(f"\n[R10.1] Phase 2: Reference & MovegenBudget sweep across {args.replay_workers} CPU workers...", flush=True)
    for r in roles:
        items = harvested_samples[r]
        if not items:
            continue
        l_soft, l_hard, b_list, ref_b = role_specs[r]
        n_rw = min(int(args.replay_workers), len(items))
        r_shards = [items[i::n_rw] for i in range(n_rw)]
        r_cfgs = [
            {"items": sh, "legacy_soft": l_soft, "legacy_hard": l_hard, "budgets": b_list, "ref_budget": ref_b}
            for sh in r_shards
        ]
        with ctx_mp.Pool(processes=n_rw) as pool:
            chunks = pool.map(_replay_worker, r_cfgs)
        rows = [row for ch in chunks for row in ch]
        n = len(rows)

        ref_ex = np.array([row["ref"]["exact"] for row in rows], dtype=np.bool_)
        ref_mg = np.array([row["ref"]["mg"] for row in rows], dtype=np.float64)
        ref_wdl = np.array([row["ref"]["wdl"] for row in rows], dtype=np.int32)
        ref_sp = np.array([row["ref"]["sp"] for row in rows], dtype=np.int32)
        ref_bi = np.array([row["ref"]["bi"] for row in rows], dtype=np.int32)

        def _summarize(recs: list[dict[str, Any]], label: str, b_val: int | None = None) -> dict[str, Any]:
            ex = np.array([x["exact"] for x in recs], dtype=np.bool_)
            dlt1 = np.array([x["d"] < 1 for x in recs], dtype=np.bool_)
            mg = np.array([x["mg"] for x in recs], dtype=np.float64)
            ms = np.array([x["ms"] for x in recs], dtype=np.float64)
            wdl = np.array([x["wdl"] for x in recs], dtype=np.int32)
            sp = np.array([x["sp"] for x in recs], dtype=np.int32)
            bi = np.array([x["bi"] for x in recs], dtype=np.int32)
            # Only evaluate regret on positions where ref proved exact (so ground truth is certain)
            ex_mask = ref_ex
            wdl_err = float((wdl[ex_mask] != ref_wdl[ex_mask]).mean()) if ex_mask.any() else 0.0
            sp_mae = float(np.abs(sp[ex_mask] - ref_sp[ex_mask]).mean()) if ex_mask.any() else 0.0
            mv_dis = float((bi[ex_mask] != ref_bi[ex_mask]).mean()) if ex_mask.any() else 0.0
            prefix_match = None
            if b_val is not None:
                pred_ex = ref_ex & (ref_mg <= b_val)
                prefix_match = float((ex == pred_ex).mean())
            return {
                "label": label,
                "n": n,
                "p_exact": float(ex.mean()),
                "p_depth_lt_1": float(dlt1.mean()),
                "mg_mean": float(mg.mean()),
                "mg_p50": float(np.percentile(mg, 50)),
                "mg_p95": float(np.percentile(mg, 95)),
                "ms_mean": float(ms.mean()),
                "ms_p95": float(np.percentile(ms, 95)),
                "wdl_err_vs_ref_exact": wdl_err,
                "sp_mae_vs_ref_exact": sp_mae,
                "move_disagree_vs_ref_exact": mv_dis,
                "prefix_exact_match": prefix_match,
            }

        leg_s = _summarize([row["legacy_idle"] for row in rows], "legacy_idle")
        ref_s = _summarize([row["ref"] for row in rows], f"ref_{ref_b}")
        sw_s = {}
        print(f"\n=== Role: {r} (n={n}, ref B={ref_b:,} exact={ref_ex.mean()*100:.1f}%, ref_mg p50={np.percentile(ref_mg,50):.0f} p90={np.percentile(ref_mg,90):.0f} p95={np.percentile(ref_mg,95):.0f}) ===", flush=True)
        sh_ex = float(np.mean([row["shadow_exact"] for row in rows]))
        print(
            f"  shadow_loaded: exact={sh_ex*100:5.1f}% | legacy_idle({l_soft*1000:.0f}/{l_hard*1000:.0f}ms): "
            f"exact={leg_s['p_exact']*100:5.1f}% d<1={leg_s['p_depth_lt_1']*100:4.2f}% mg_mean={leg_s['mg_mean']:7.0f} "
            f"ms_mean={leg_s['ms_mean']:6.2f} wdl_err={leg_s['wdl_err_vs_ref_exact']*100:4.2f}% sp_mae={leg_s['sp_mae_vs_ref_exact']:5.2f}",
            flush=True,
        )
        for b_lim in b_list:
            s_b = _summarize([row["sweep"][str(b_lim)] for row in rows], f"B={b_lim}", b_val=b_lim)
            sw_s[str(b_lim)] = s_b
            print(
                f"  B={b_lim:9,d}: exact={s_b['p_exact']*100:5.1f}% (pfx={s_b['prefix_exact_match']*100:5.1f}%) "
                f"d<1={s_b['p_depth_lt_1']*100:4.2f}% mg_mean={s_b['mg_mean']:7.0f} ms_mean={s_b['ms_mean']:6.2f} "
                f"wdl_err={s_b['wdl_err_vs_ref_exact']*100:4.2f}% sp_mae={s_b['sp_mae_vs_ref_exact']:5.2f} mv_dis={s_b['move_disagree_vs_ref_exact']*100:5.1f}%",
                flush=True,
            )

        # Compute exact uncensored ECDF F^{-1}(p_legacy) from ref
        exact_mgs = np.sort(ref_mg[ref_ex])
        p_target = shadow_summary[r]["p_exact"]
        # F(B) = (# of rows with ref_ex and ref_mg <= B) / n
        inv_b = None
        if exact_mgs.size > 0:
            k_idx = min(exact_mgs.size - 1, max(0, int(np.ceil(p_target * n)) - 1))
            inv_b = float(exact_mgs[k_idx])
        replay_summary[r] = {
            "n_replayed": n,
            "ref_budget": ref_b,
            "shadow_exact_on_sample": sh_ex,
            "legacy_idle": leg_s,
            "ref": ref_s,
            "sweep": sw_s,
            "f_inv_shadow_p_exact": inv_b,
            "ref_mg_percentiles_all": {
                str(q): float(np.percentile(ref_mg, q)) for q in (10, 25, 50, 75, 90, 95, 99)
            },
        }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "harvest_sec": round(t_harv, 1),
        "replay_sec": round(time.perf_counter() - t1, 1),
        "games": int(args.games),
        "shadow_summary": shadow_summary,
        "replay_summary": replay_summary,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[R10.1] Wrote {out_p} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
