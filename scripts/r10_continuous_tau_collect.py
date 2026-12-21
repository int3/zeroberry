#!/usr/bin/env python3
"""Rung 10 Pillar 2: Production-matched, game-clustered split-half tau(b) calibration
corpus collector on top of Zeroberry v1.1 + deterministic MovegenBudget.

Strictly uses disjoint TRAIN seeds (`>= 1_500_000`), pure WP (`search_hybrid_bag=0`),
independent Belief v2 particle draws for halves A and B (zero shared-particle bias),
paired Belief ON vs OFF measurements on identical positions, and both Stage-2
(`as_ply2_k1`) and Stage-3 (`as_sym_de_ply2`) observations on `bag >= 15`.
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
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.manifest import load_release_defaults


def _stratum_idx(bag: int) -> int:
    if 3 <= bag <= 7:
        return 0
    if 8 <= bag <= 14:
        return 1
    if 15 <= bag <= 34:
        return 2
    if 35 <= bag <= 86:
        return 3
    return -1


def _collect_worker(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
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
    r_half = int(cfg["r_half"])
    m2_k = int(cfg["m2_k"])
    m3_k = int(cfg["m3_k"])
    late_eg_budget = int(cfg["late_eg_movegen_budget"])
    bag1_budget = int(cfg["bag1_eg_movegen_budget"])
    bag2_budget = int(cfg["bag2_eg_movegen_budget"])
    root_eg_budget = int(cfg["eg_movegen_budget"])

    cols: dict[str, list[Any]] = {
        "game_id": [],
        "bag": [],
        "root_wp": [],
        "stage": [],       # 2 = Stage2 (as_ply2_k1 / late terminal+EG), 3 = Stage3 (as_sym_de_ply2)
        "belief_on": [],   # 1 = Belief v2 ON (indep draws A/B), 0 = Belief OFF (uniform)
        "cand_rank": [],   # 1..M-1 relative to AS #1 (index 0)
        "mu0": [],
        "d_bar_a": [],
        "d_bar_b": [],
        "var_a": [],
        "var_b": [],
        "r_half": [],
        "ess_a": [],
        "ess_b": [],
    }

    def _append_rows(
        game_id: int,
        bag: int,
        root_wp: float,
        stage: int,
        belief_on: int,
        priors: np.ndarray,
        wp_a: np.ndarray,
        wp_b: np.ndarray,
        ess_a: float,
        ess_b: float,
    ) -> None:
        mu0 = priors[1:] - priors[0]
        da = wp_a[1:] - wp_a[0:1]  # [M-1, R]
        db = wp_b[1:] - wp_b[0:1]
        d_bar_a = da.mean(axis=1)
        d_bar_b = db.mean(axis=1)
        var_a = da.var(axis=1, ddof=1)
        var_b = db.var(axis=1, ddof=1)
        for k in range(int(mu0.size)):
            cols["game_id"].append(game_id)
            cols["bag"].append(bag)
            cols["root_wp"].append(root_wp)
            cols["stage"].append(stage)
            cols["belief_on"].append(belief_on)
            cols["cand_rank"].append(k + 1)
            cols["mu0"].append(float(mu0[k]))
            cols["d_bar_a"].append(float(d_bar_a[k]))
            cols["d_bar_b"].append(float(d_bar_b[k]))
            cols["var_a"].append(float(var_a[k]))
            cols["var_b"].append(float(var_b[k]))
            cols["r_half"].append(int(wp_a.shape[1]))
            cols["ess_a"].append(float(ess_a))
            cols["ess_b"].append(float(ess_b))

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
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
            rank_mode="wp",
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
            halve_m2=m2_k,
            worlds_r2=r_half,
            halve_m3=m3_k,
            worlds_r3=r_half,
            leaf_mode=str(rel["search_leaf_mode"]),
            stage1_leaf_mode=str(rel["search_stage1_leaf_mode"]),
            stage3_leaf_mode=str(rel["search_stage3_leaf_mode"]),
            leaf_fast_single=bool(rel["search_leaf_fast_single"]),
            rollout_as_min_bag=int(rel["search_rollout_as_min_bag"]),
            opp_as_k=int(rel["search_opp_as_k"]),
            late_bag_thresh=int(rel["search_late_bag"]),
            hybrid_bag_thresh=0,
            late_worlds_cap=r_half,
            late_peg_v2=True,
            late_peg_all_legal=True,
            late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
            calibrated_tau=tuple(rel["search_calibrated_tau"]),
            use_endgame_solver=True,
            eg_plies=int(rel["eg_plies"]),
            eg_movegen_budget=root_eg_budget,
            eg_close_fw_margin=int(rel["eg_close_fw_margin"]),
            eg_margin=0,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_movegen_budget=late_eg_budget,
            use_exact_bag1=True,
            bag1_m=int(rel["search_bag1_m"]),
            bag1_eg_movegen_budget=bag1_budget,
            use_exact_bag2=True,
            bag2_m=int(rel["search_bag2_m"]),
            bag2_eg_movegen_budget=bag2_budget,
            bag12_branch_and_bound=True,
            infer_importance_weight=False,
            infer_max_bag=86,
            num_threads=2,
            seed=1_500_000 + wid * 997,
        )
        srch = OnlineASSearchPolicy(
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

        live1 = np.array([True], dtype=np.bool_)
        prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for g_seed in cfg["seeds"]:
                    rng_g = np.random.default_rng(int(g_seed) * 1_000_003 + 17)
                    # Collect all eligible turns first by playing a clean AS-ens3+TTA trajectory,
                    # then pick at most 1 turn uniformly per structural stratum (exact game clustering!).
                    # Because we need exact VecGameEnv state + prev_vec + history at the chosen turn,
                    # we use online reservoir-like per-stratum triggering calibrated to average turns/stratum
                    # (or 2-pass replay of the exact same seed — 2-pass is 100% uniform per game AND exact!).
                    vec.reset_paired(np.array([g_seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ply_moves: list[int] = []
                    strat_plies: list[list[int]] = [[], [], [], []]
                    ply = 0
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        si = _stratum_idx(bag)
                        if si >= 0 and ply >= 1:
                            strat_plies[si].append(ply)
                        mv = int(as_pol(obs, csr, live1)[0])
                        ply_moves.append(mv)
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([mv], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_moves=False,
                            sort_by_equity=False,
                        )
                        ply += 1

                    # Pick uniformly 1 turn per stratum (strictly 1 observation per game per stratum!)
                    target_plies: set[int] = set()
                    for si in range(4):
                        if strat_plies[si]:
                            chosen = int(strat_plies[si][int(rng_g.integers(0, len(strat_plies[si])))])
                            target_plies.add(chosen)
                    if not target_plies:
                        continue

                    # Pass 2: replay exact game moves and calibrate at target_plies with exact Belief history
                    vec.reset_paired(np.array([g_seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist_by_seat = [
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                    ]
                    prev_board = None
                    prev_pub_mv = None
                    prev_opp_sc = 0
                    has_prev = False
                    max_t = max(target_plies)
                    for ply_i in range(max_t + 1):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        board_before = obs.board_tiles[0].copy()
                        lo = int(csr.move_offsets[0])
                        if ply_i in target_plies:
                            # Production-matched Stage-1 candidate proposal & survivor selection
                            hi = int(csr.move_offsets[1])
                            n_moves = hi - lo
                            eff_top_k = n_moves if bag <= 7 else int(rel["as_top_k"])
                            _, c_loc, c_wp, _, c_nc = as_pol.score_top_k(
                                obs, csr, live1, top_k=eff_top_k
                            )
                            nc = int(c_nc[0])
                            root_wp = float(c_wp[0, 0]) if nc > 0 else 0.5
                            if nc >= 2 and 0.01 < root_wp < 0.99:
                                c_w = c_wp[0, :nc].astype(np.float64)
                                prune_gap = 0.40 if bag <= 7 else float(rel["search_prune_gap"])
                                keep = np.flatnonzero((c_w[0] - c_w) <= prune_gap)[: int(rel["search_m"])]
                                if keep.size >= 2:
                                    # Independent Belief v2 particle draws for halves A and B (zero shared-particle bias!)
                                    post_s1 = None
                                    post_a = None
                                    post_b = None
                                    if has_prev and prev_board is not None and prev_pub_mv is not None:
                                        post_s1 = belief_pol.infer(
                                            obs, prev_vec, prev_board, prev_pub_mv, prev_opp_sc,
                                            hist_by_seat[1 - mover].copy_array(),
                                            np.random.default_rng(int(rng_g.integers(1, (1 << 31) - 1))),
                                        )
                                        post_a = belief_pol.infer(
                                            obs, prev_vec, prev_board, prev_pub_mv, prev_opp_sc,
                                            hist_by_seat[1 - mover].copy_array(),
                                            np.random.default_rng(int(rng_g.integers(1, (1 << 31) - 1))),
                                        )
                                        post_b = belief_pol.infer(
                                            obs, prev_vec, prev_board, prev_pub_mv, prev_opp_sc,
                                            hist_by_seat[1 - mover].copy_array(),
                                            np.random.default_rng(int(rng_g.integers(1, (1 << 31) - 1))),
                                        )

                                    def _sample_post_leaves(
                                        post_obj, n_w: int, rng_s: np.random.Generator
                                    ) -> tuple[np.ndarray | None, np.ndarray | None]:
                                        if post_obj is None or post_obj.weights.size == 0:
                                            return None, None
                                        n_p = int(post_obj.weights.size)
                                        if n_p >= n_w:
                                            idx = rng_s.permutation(n_p)[:n_w]
                                        else:
                                            idx = rng_s.choice(n_p, size=n_w, replace=True)
                                        lv = post_obj.opp_leaves[idx]
                                        ex = (
                                            post_obj.opp_exchanged[idx]
                                            if post_obj.opp_exchanged is not None
                                            else None
                                        )
                                        return lv, ex

                                    locs_all = c_loc[0, keep].astype(np.int32)
                                    priors_all = c_w[keep]

                                    # On bag >= 15, run production Stage 1 CachedVLeaf (R1=256) to select exact Stage-2 finalists!
                                    if bag >= 15 and locs_all.size > m2_k:
                                        s1_r = int(rel["search_r1"])
                                        s1_seeds = rng_g.integers(1, (1 << 63) - 1, size=s1_r, dtype=np.uint64)
                                        lv_s1, ex_s1 = _sample_post_leaves(post_s1, s1_r, rng_g)
                                        s1_wp = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_all, s1_seeds,
                                            leaf_mode_override="cached_vleaf", use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv_s1, world_opp_exch=ex_s1,
                                            allow_late_as=True,
                                        )
                                        s1_post = srch._shrinkage_posterior_deltas(
                                            priors_all, s1_wp, tau_override=srch._tau_for_bag(bag)
                                        )
                                        # Always retain AS #1 (index 0) + top (m2_k - 1) others by Stage-1 posterior
                                        rest_ord = 1 + np.argsort(-s1_post[1:])[: (m2_k - 1)]
                                        fin_idx = np.concatenate([np.array([0], dtype=np.int64), rest_ord])
                                        locs_m2 = locs_all[fin_idx]
                                        priors_m2 = priors_all[fin_idx]
                                    else:
                                        locs_m2 = locs_all[:m2_k]
                                        priors_m2 = priors_all[:m2_k]

                                    seeds_a = rng_g.integers(1, (1 << 63) - 1, size=r_half, dtype=np.uint64)
                                    seeds_b = rng_g.integers(1, (1 << 63) - 1, size=r_half, dtype=np.uint64)

                                    # Stage 2 (as_ply2_k1 on bag>=15; terminal+EG on bag<=14): Belief OFF & Belief ON
                                    wp_a_off = srch._eval_worlds_for_cands(
                                        vec, mover, bag, locs_m2, seeds_a,
                                        leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                        parent_obs=obs, parent_csr=csr,
                                        world_opp_leaves=None, world_opp_exch=None,
                                        allow_late_as=True,
                                    )
                                    wp_b_off = srch._eval_worlds_for_cands(
                                        vec, mover, bag, locs_m2, seeds_b,
                                        leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                        parent_obs=obs, parent_csr=csr,
                                        world_opp_leaves=None, world_opp_exch=None,
                                        allow_late_as=True,
                                    )
                                    _append_rows(int(g_seed), bag, root_wp, 2, 0, priors_m2, wp_a_off, wp_b_off, float(r_half), float(r_half))

                                    if post_a is not None and post_b is not None:
                                        lv_a, ex_a = _sample_post_leaves(post_a, r_half, rng_g)
                                        lv_b, ex_b = _sample_post_leaves(post_b, r_half, rng_g)
                                        wp_a_on = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_m2, seeds_a,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv_a, world_opp_exch=ex_a,
                                            allow_late_as=True,
                                        )
                                        wp_b_on = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_m2, seeds_b,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv_b, world_opp_exch=ex_b,
                                            allow_late_as=True,
                                        )
                                        ess_a = float(getattr(post_a, "ess", float(r_half)))
                                        ess_b = float(getattr(post_b, "ess", float(r_half)))
                                        _append_rows(int(g_seed), bag, root_wp, 2, 1, priors_m2, wp_a_on, wp_b_on, ess_a, ess_b)

                                    # Stage 3 (as_sym_de_ply2) on bag >= 15 for top m3_k finalists
                                    if bag >= 15 and locs_m2.size >= 2:
                                        locs_m3 = locs_m2[:m3_k]
                                        priors_m3 = priors_m2[:m3_k]
                                        if post_a is not None and post_b is not None:
                                            s3_a = srch._eval_worlds_for_cands(
                                                vec, mover, bag, locs_m3, seeds_a,
                                                leaf_mode_override=s_cfg.stage3_leaf_mode, use_spread=False,
                                                parent_obs=obs, parent_csr=csr,
                                                world_opp_leaves=lv_a, world_opp_exch=ex_a,
                                                allow_late_as=True,
                                            )
                                            s3_b = srch._eval_worlds_for_cands(
                                                vec, mover, bag, locs_m3, seeds_b,
                                                leaf_mode_override=s_cfg.stage3_leaf_mode, use_spread=False,
                                                parent_obs=obs, parent_csr=csr,
                                                world_opp_leaves=lv_b, world_opp_exch=ex_b,
                                                allow_late_as=True,
                                            )
                                            _append_rows(int(g_seed), bag, root_wp, 3, 1, priors_m3, s3_a, s3_b, ess_a, ess_b)

                        if ply_i == max_t:
                            break
                        mv_local = ply_moves[ply_i]
                        mv_idx = lo + mv_local
                        prev_vec.copy_slot_from(vec, 0, 0)
                        prev_board = board_before
                        prev_pub_mv = extract_public_opp_move(board_before, bag, csr, mv_idx)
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
        finally:
            prev_vec.close()
            belief_pol.close()
            srch.close()
            cached_vleaf.close()
            rollout_as.close()
            as_pol.close()

    return {
        "game_id": np.asarray(cols["game_id"], dtype=np.int64),
        "bag": np.asarray(cols["bag"], dtype=np.int32),
        "root_wp": np.asarray(cols["root_wp"], dtype=np.float64),
        "stage": np.asarray(cols["stage"], dtype=np.int32),
        "belief_on": np.asarray(cols["belief_on"], dtype=np.int32),
        "cand_rank": np.asarray(cols["cand_rank"], dtype=np.int32),
        "mu0": np.asarray(cols["mu0"], dtype=np.float64),
        "d_bar_a": np.asarray(cols["d_bar_a"], dtype=np.float64),
        "d_bar_b": np.asarray(cols["d_bar_b"], dtype=np.float64),
        "var_a": np.asarray(cols["var_a"], dtype=np.float64),
        "var_b": np.asarray(cols["var_b"], dtype=np.float64),
        "r_half": np.asarray(cols["r_half"], dtype=np.int32),
        "ess_a": np.asarray(cols["ess_a"], dtype=np.float64),
        "ess_b": np.asarray(cols["ess_b"], dtype=np.float64),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", default="artifacts/weights/v1.1/nwl23")
    p.add_argument("--games", type=int, default=640)
    p.add_argument("--seed-start", type=int, default=1_500_000)
    p.add_argument("--r-half", type=int, default=128)
    p.add_argument("--m2-k", type=int, default=6)
    p.add_argument("--m3-k", type=int, default=3)
    p.add_argument("--eg-movegen-budget", type=int, default=256_000)
    p.add_argument("--late-eg-movegen-budget", type=int, default=8_000)
    p.add_argument("--bag1-eg-movegen-budget", type=int, default=32_000)
    p.add_argument("--bag2-eg-movegen-budget", type=int, default=32_000)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", default="runs/r10-continuous-tau/calibration_corpus.npz")
    args = p.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    n_w = int(args.workers)
    seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.games)))
    shards = [seeds[w::n_w] for w in range(n_w)]
    cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "weights_dir": args.weights_dir,
            "seeds": shards[w],
            "r_half": int(args.r_half),
            "m2_k": int(args.m2_k),
            "m3_k": int(args.m3_k),
            "eg_movegen_budget": int(args.eg_movegen_budget),
            "late_eg_movegen_budget": int(args.late_eg_movegen_budget),
            "bag1_eg_movegen_budget": int(args.bag1_eg_movegen_budget),
            "bag2_eg_movegen_budget": int(args.bag2_eg_movegen_budget),
        }
        for w in range(n_w)
    ]

    t0 = time.perf_counter()
    print(f"[R10.2] Collecting split-half tau(b) corpus across {args.games} TRAIN games ({n_w} GPU workers, R_half={args.r_half}, late_eg_budget={args.late_eg_movegen_budget})...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_w) as pool:
        parts = pool.map(_collect_worker, cfgs)
    elapsed = time.perf_counter() - t0

    merged = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0].keys()}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **merged)
    meta = {
        "elapsed_sec": round(elapsed, 1),
        "args": vars(args),
        "n_rows": int(merged["bag"].size),
        "n_unique_games": int(np.unique(merged["game_id"]).size),
        "n_stage2_bel_on": int(((merged["stage"] == 2) & (merged["belief_on"] == 1)).sum()),
        "n_stage2_bel_off": int(((merged["stage"] == 2) & (merged["belief_on"] == 0)).sum()),
        "n_stage3_bel_on": int(((merged["stage"] == 3) & (merged["belief_on"] == 1)).sum()),
    }
    out_p.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[R10.2] Wrote {out_p} in {elapsed:.1f}s: {meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
