#!/usr/bin/env python3
"""Rung 11 Wave 1/2: C1 Shadow Racing Collector & Offline Replay (Stage 2 + Stage 3).

Captures complete production v1.1 + R10 MovegenBudget Stage-2 (M2=6 x R2=384 mid / 256 late)
and Stage-3 (M3=3 x R3=384 mid) world matrices on disjoint TRAIN games (`seed >= 1_620_000`),
then replays principled racing rules offline at zero GPU cost (splitting games 50/50 tune/confirm):

  1. Exact EB Expected-Opportunity-Cost (EOC) stopping rule (Fable):
     Using the exact Empirical-Bayes posterior distribution of candidate deltas (posterior mean
     & posterior variance of each candidate k vs anchor 0), compute the expected WP regret of
     stopping now (via Monte Carlo / analytic normal-pair bound) and stop when EOC <= eps!
  2. Finite-Population Sampling-Without-Replacement (SWOR) Paired Empirical-Bernstein
     Confidence Sequence (Astra, Waudby-Smith & Ramdas / Audibert):
     Stage 2 = top-3 identification (eliminate candidate i only when >= 3 distinct candidates
     are certified above i); Stage 3 = top-1 identification (eliminate i when >= 1 candidate
     is certified above i); whole-stage early exit once survivor set <= target size!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.manifest import load_release_defaults


def _sample_post_leaves(
    post_obj, n_w: int, rng_s: np.random.Generator
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if post_obj is None or post_obj.weights.size == 0:
        return None, None
    n_p = int(post_obj.weights.size)
    idx = rng_s.permutation(n_p)[:n_w] if n_p >= n_w else rng_s.choice(n_p, size=n_w, replace=True)
    lv = post_obj.opp_leaves[idx]
    ex = post_obj.opp_exchanged[idx] if post_obj.opp_exchanged is not None else None
    return lv, ex


def _eb_posterior_params(
    prior_wp: np.ndarray, world_wp: np.ndarray, tau: float, se_floor: float = 0.005
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Empirical-Bayes posterior mean and posterior std of delta_k vs cand 0 (`[M]`)."""
    M, R = world_wp.shape
    tau2 = float(tau) ** 2
    sf2 = float(se_floor) ** 2
    post_mean = np.zeros((M,), dtype=np.float64)
    post_var = np.zeros((M,), dtype=np.float64)
    for k in range(1, M):
        diffs = world_wp[k] - world_wp[0]
        d_bar = float(diffs.mean())
        s2 = max(float(diffs.var(ddof=1)) / R, 0.01 / R, sf2) if R > 1 else max(0.04, sf2)
        if tau2 <= 0.0:
            post_mean[k] = d_bar
            post_var[k] = s2
        else:
            w_emp = tau2 / (tau2 + s2)
            mu0 = float(prior_wp[k] - prior_wp[0])
            post_mean[k] = w_emp * d_bar + (1.0 - w_emp) * mu0
            post_var[k] = w_emp * s2  # exact Gaussian EB posterior variance = (tau2 * s2)/(tau2 + s2)
    return post_mean, np.sqrt(np.maximum(post_var, 0.0))


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import torch
    from zeroberry.models.afterstate import AfterStateRerankerPolicy
    from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
    from zeroberry.models.vleaf import CachedVLeafEvaluator
    from zeroberry.rack_infer import extract_public_opp_move
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig

    torch.set_num_threads(2)
    wid = int(cfg["worker_id"])
    device = f"cuda:{int(cfg['gpu_id'])}"
    torch.cuda.set_device(int(cfg["gpu_id"]))
    rel = load_release_defaults(cfg["weights_dir"], preset="search")

    records: list[dict[str, Any]] = []
    with GameContext(lexicon="NWL23") as ctx:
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
            late_search_m=int(rel["search_late_search_m"]),
            late_halve_m2=int(rel["search_late_halve_m2"]),
            late_worlds_cap=int(rel["search_late_worlds_cap"]),
            late_worlds_r2=int(rel["search_late_worlds_r2"]),
            late_peg_v2=True,
            late_peg_all_legal=True,
            late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
            calibrated_tau=tuple(rel["search_calibrated_tau"]),
            early_exit_wp_gap=float(rel["search_early_gap"]),
            prune_wp_gap=float(rel["search_prune_gap"]),
            adaptive_halve_z=float(rel["search_adaptive_halve_z"]),
            use_endgame_solver=True,
            eg_plies=int(rel["eg_plies"]),
            eg_movegen_budget=256_000,
            eg_close_fw_margin=int(rel["eg_close_fw_margin"]),
            eg_margin=0,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_movegen_budget=8_000,
            use_exact_bag1=True,
            bag1_m=int(rel["search_bag1_m"]),
            bag1_eg_movegen_budget=32_000,
            use_exact_bag2=True,
            bag2_m=int(rel["search_bag2_m"]),
            bag2_eg_movegen_budget=32_000,
            bag12_branch_and_bound=True,
            infer_importance_weight=False,
            infer_max_bag=86,
            num_threads=2,
            seed=1_620_000 + wid * 997,
        )
        srch = OnlineASSearchPolicy(
            ctx=ctx, as_policy=as_pol, cfg=s_cfg, cached_vleaf=cached_vleaf, rollout_as_policy=rollout_as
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
                    rng_g = np.random.default_rng(int(g_seed) * 1_000_003 + 73)
                    vec.reset_paired(np.array([g_seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist_by_seat = [
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                    ]
                    prev_board = None
                    prev_pub = None
                    prev_sc = 0
                    has_prev = False
                    ply = 0
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        board_before = obs.board_tiles[0].copy()
                        lo = int(csr.move_offsets[0])
                        hi = int(csr.move_offsets[1])
                        n_moves = hi - lo

                        chosen = None
                        # Capture Stage 2 + Stage 3 complete world matrices on bag >= 3 (every other turn to stay fast)
                        if bag >= 3 and n_moves >= 2 and (ply % 2 == 0):
                            eff_top_k = n_moves if bag <= 7 else int(rel["as_top_k"])
                            _, c_loc, c_wp, _, c_nc = as_pol.score_top_k(obs, csr, live1, top_k=eff_top_k)
                            nc = int(c_nc[0])
                            root_wp = float(c_wp[0, 0]) if nc > 0 else 0.5
                            chosen = int(c_loc[0, 0]) if nc > 0 else 0
                            skip_ee = bag <= 7
                            ee_gap = float(rel["search_early_gap"])
                            decided = root_wp >= 0.99 or root_wp <= 0.01
                            early_ex = (not skip_ee) and (nc >= 2) and ((root_wp - float(c_wp[0, 1])) >= ee_gap)
                            if nc >= 2 and (not decided) and (not early_ex):
                                c_w = c_wp[0, :nc].astype(np.float64)
                                prune_gap = 0.40 if bag <= 7 else float(rel["search_prune_gap"])
                                eff_m = 32 if bag <= 7 else int(rel["search_m"])
                                keep = np.flatnonzero((c_w[0] - c_w) <= prune_gap)[:eff_m]
                                if keep.size >= 2:
                                    locs_all = c_loc[0, keep].astype(np.int32)
                                    priors_all = c_w[keep]
                                    tau_b = srch._tau_for_bag(bag)
                                    post = None
                                    if has_prev and prev_board is not None and prev_pub is not None:
                                        post = belief_pol.infer(
                                            obs, prev_vec, prev_board, prev_pub, prev_sc,
                                            hist_by_seat[1 - mover].copy_array(),
                                            np.random.default_rng(int(rng_g.integers(1, (1 << 31) - 1))),
                                        )
                                    if bag >= 15:
                                        r1 = int(rel["search_r1"])
                                        m2 = int(rel["search_halve_m2"])
                                        r2 = int(rel["search_r2"])
                                        m3 = int(rel["search_halve_m3"])
                                        r3 = int(rel["search_r3"])
                                        s1_seeds = rng_g.integers(1, (1 << 63) - 1, size=r1, dtype=np.uint64)
                                        lv1, ex1 = _sample_post_leaves(post, r1, rng_g)
                                        wp_s1 = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_all, s1_seeds,
                                            leaf_mode_override="cached_vleaf", use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv1, world_opp_exch=ex1, allow_late_as=True,
                                        )
                                        p1 = srch._shrinkage_posterior_deltas(priors_all, wp_s1, tau_override=tau_b)
                                        if locs_all.size > m2:
                                            rest = 1 + np.argsort(-p1[1:])[: (m2 - 1)]
                                            idx2 = np.concatenate([np.array([0], dtype=np.int64), rest])
                                        else:
                                            idx2 = np.arange(locs_all.size, dtype=np.int64)
                                        locs2, priors2 = locs_all[idx2], priors_all[idx2]
                                        s2_seeds = rng_g.integers(1, (1 << 63) - 1, size=r2, dtype=np.uint64)
                                        lv2, ex2 = _sample_post_leaves(post, r2, rng_g)
                                        wp_s2 = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs2, s2_seeds,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv2, world_opp_exch=ex2, allow_late_as=True,
                                        )
                                        p2 = srch._shrinkage_posterior_deltas(priors2, wp_s2, tau_override=tau_b)
                                        # Check production Stage-2 adaptive_halve_z gate for Stage 3
                                        ord2 = np.argsort(-p2)
                                        skip_s3 = False
                                        if locs2.size >= 2 and float(s_cfg.adaptive_halve_z) > 0.0:
                                            b0, b1 = int(ord2[0]), int(ord2[1])
                                            d01 = wp_s2[b0] - wp_s2[b1]
                                            se01 = float(d01.std(ddof=1) / math.sqrt(r2))
                                            if float(p2[b0] - p2[b1]) >= float(s_cfg.adaptive_halve_z) * se01:
                                                skip_s3 = True
                                        wp_s3 = None
                                        priors3 = None
                                        if (not skip_s3) and locs2.size > 1:
                                            idx3 = ord2[: min(m3, locs2.size)]
                                            # Ensure anchor 0 is included? Wait: production uses top-m3 by p2!
                                            locs3, priors3 = locs2[idx3], priors2[idx3]
                                            s3_seeds = rng_g.integers(1, (1 << 63) - 1, size=r3, dtype=np.uint64)
                                            lv3, ex3 = _sample_post_leaves(post, r3, rng_g)
                                            wp_s3 = srch._eval_worlds_for_cands(
                                                vec, mover, bag, locs3, s3_seeds,
                                                leaf_mode_override=s_cfg.stage3_leaf_mode, use_spread=False,
                                                parent_obs=obs, parent_csr=csr,
                                                world_opp_leaves=lv3, world_opp_exch=ex3, allow_late_as=True,
                                            )
                                        records.append({
                                            "game_id": int(g_seed),
                                            "bag": int(bag),
                                            "tau": float(tau_b),
                                            "is_mid": True,
                                            "priors2": priors2.astype(np.float32),
                                            "wp_s2": wp_s2.astype(np.float32),
                                            "skip_s3": bool(skip_s3),
                                            "priors3": priors3.astype(np.float32) if priors3 is not None else None,
                                            "wp_s3": wp_s3.astype(np.float32) if wp_s3 is not None else None,
                                        })
                                    else:
                                        r1 = min(64, int(rel["search_late_worlds_cap"]))
                                        r2 = int(rel["search_late_worlds_r2"]) if bag <= 7 else int(rel["search_late_worlds_cap"])
                                        m2 = int(rel["search_late_halve_m2"])
                                        s1_seeds = rng_g.integers(1, (1 << 63) - 1, size=r1, dtype=np.uint64)
                                        lv1, ex1 = _sample_post_leaves(post, r1, rng_g)
                                        wp_s1 = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_all, s1_seeds,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv1, world_opp_exch=ex1,
                                            allow_late_as=(locs_all.size <= 8),
                                        )
                                        p1 = srch._shrinkage_posterior_deltas(priors_all, wp_s1, tau_override=tau_b)
                                        if locs_all.size > m2:
                                            rest = 1 + np.argsort(-p1[1:])[: (m2 - 1)]
                                            idx2 = np.concatenate([np.array([0], dtype=np.int64), rest])
                                        else:
                                            idx2 = np.arange(locs_all.size, dtype=np.int64)
                                        locs2, priors2 = locs_all[idx2], priors_all[idx2]
                                        s2_seeds = rng_g.integers(1, (1 << 63) - 1, size=r2, dtype=np.uint64)
                                        lv2, ex2 = _sample_post_leaves(post, r2, rng_g)
                                        wp_s2 = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs2, s2_seeds,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv2, world_opp_exch=ex2, allow_late_as=True,
                                        )
                                        records.append({
                                            "game_id": int(g_seed),
                                            "bag": int(bag),
                                            "tau": float(tau_b),
                                            "is_mid": False,
                                            "priors2": priors2.astype(np.float32),
                                            "wp_s2": wp_s2.astype(np.float32),
                                            "skip_s3": True,
                                            "priors3": None,
                                            "wp_s3": None,
                                        })

                        if chosen is None:
                            chosen = int(as_pol(obs, csr, live1)[0])
                        mv_idx = lo + chosen
                        prev_vec.copy_slot_from(vec, 0, 0)
                        prev_board = board_before
                        prev_pub = extract_public_opp_move(board_before, bag, csr, mv_idx)
                        prev_sc = int(csr.score[mv_idx])
                        k_keep = int(obs.my_rack[0].sum()) - int(prev_pub.tiles_played)
                        hist_by_seat[mover].push(
                            prev_pub, prev_sc, int(obs.my_score[0]) - int(obs.opp_score[0]), max(0, k_keep)
                        )
                        has_prev = True
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([chosen], dtype=np.int32),
                            auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False,
                        )
                        ply += 1
        finally:
            prev_vec.close(); belief_pol.close(); srch.close()
            cached_vleaf.close(); rollout_as.close(); as_pol.close()

    return records


def _replay_racing(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Offline shadow replay of principled Stage-2 (top-3 / top-1) & Stage-3 (top-1) racing rules!"""
    # Split games 50/50 into tune vs confirm
    games = sorted(set(r["game_id"] for r in records))
    mid_g = set(games[: len(games) // 2])
    tune_recs = [r for r in records if r["game_id"] in mid_g]
    conf_recs = [r for r in records if r["game_id"] not in mid_g]

    def _eval_swor_eb_stage2_mid(recs: list[dict[str, Any]], looks: list[int], alpha_per_pair: float) -> dict[str, Any]:
        """Finite-population SWOR Empirical-Bernstein confidence sequence for Stage-2 top-3 ID + Stage-3 gate!"""
        tot_w_full = 0
        tot_w_race = 0
        n_turns = 0
        top1_flip = 0
        top3_set_miss = 0
        wp_regret_sum = 0.0
        for rec in recs:
            if not rec["is_mid"]:
                continue
            wp = rec["wp_s2"].astype(np.float64)
            pri = rec["priors2"].astype(np.float64)
            tau = float(rec["tau"])
            M, R = wp.shape
            if M < 2 or R < max(looks):
                continue
            n_turns += 1
            tot_w_full += M * R
            # Exact full-budget Stage-2 ranking
            p_full, _ = _eb_posterior_params(pri, wp, tau)
            ord_full = np.argsort(-p_full)
            top1_full = int(ord_full[0])
            top3_full = set(int(x) for x in ord_full[: min(3, M)])

            # Run chunked racing over looks (preserving cand 0 anchor always if needed for shrinkage)
            active = list(range(M))
            worlds_spent = 0
            prev_r = 0
            for r_now in looks:
                dr = r_now - prev_r
                worlds_spent += len(active) * dr
                prev_r = r_now
                if r_now >= R or len(active) <= 1:
                    break
                # Finite-population factor: remaining fraction f_rem = (R - r_now) / R
                # For each pair (i, j) in active, bound how much the full-R mean difference
                # D_bar_R(i, j) can differ from D_bar_r(i, j) using finite-pop Empirical-Bernstein:
                # |D_bar_R - D_bar_r| <= sqrt(2 * f_rem * var_r * log(2/a) / r_now) + (7/3) * f_rem * 2.0 * log(2/a) / max(1, r_now-1)
                # Note: D_r in [-1, 1] (range width = 2)!
                f_rem = float(R - r_now) / float(R)
                log_term = math.log(2.0 / max(alpha_per_pair, 1e-12))
                p_cur, _ = _eb_posterior_params(pri, wp[:, :r_now], tau)
                # Count how many active candidates j are certified strictly above i
                elim: set[int] = set()
                # Also check if top-1 is certified strictly above ALL others (whole-stage early exit!)
                best_now = max(active, key=lambda idx: p_cur[idx])
                all_below_best = True
                for i in active:
                    if i == best_now:
                        continue
                    # Certified gap between best_now and i on the shrunk score:
                    # Since shrinkage w_emp in [0, 1] contracts raw diffs toward prior, check BOTH raw and shrunk margin!
                    d_bi = wp[best_now, :r_now] - wp[i, :r_now]
                    var_bi = float(d_bi.var(ddof=1))
                    rad_bi = math.sqrt(2.0 * f_rem * var_bi * log_term / r_now) + (7.0 / 3.0) * f_rem * 2.0 * log_term / max(1.0, r_now - 1.0)
                    if float(p_cur[best_now] - p_cur[i]) <= rad_bi:
                        all_below_best = False
                        break
                if all_below_best:
                    # Whole-stage early exit: best_now is certified #1 AND Stage 3 can be skipped!
                    active = [best_now]
                    break

                # Otherwise, Stage 2 is top-3 identification: eliminate i only if >= 3 candidates certified above i!
                # Keep anchor 0 always active so shrinkage baseline stays exact across remaining worlds!
                if len(active) > 3:
                    for i in active:
                        if i == 0:
                            continue
                        n_above = 0
                        for j in active:
                            if j == i:
                                continue
                            d_ji = wp[j, :r_now] - wp[i, :r_now]
                            var_ji = float(d_ji.var(ddof=1))
                            rad_ji = math.sqrt(2.0 * f_rem * var_ji * log_term / r_now) + (7.0 / 3.0) * f_rem * 2.0 * log_term / max(1.0, r_now - 1.0)
                            if float(p_cur[j] - p_cur[i]) > rad_ji:
                                n_above += 1
                        if n_above >= 3:
                            elim.add(i)
                    if elim:
                        active = [x for x in active if x not in elim]

            tot_w_race += worlds_spent
            p_end, _ = _eb_posterior_params(pri, wp[:, :prev_r], tau)
            act_ord = sorted(active, key=lambda x: -p_end[x])
            chosen_top1 = int(act_ord[0])
            chosen_top3 = set(act_ord[: min(3, len(act_ord))])
            if chosen_top1 != top1_full:
                top1_flip += 1
                wp_regret_sum += max(0.0, float(p_full[top1_full] - p_full[chosen_top1]))
            if len(active) >= 3 and not top3_full.issubset(chosen_top3) and top1_full not in chosen_top3:
                top3_set_miss += 1

        return {
            "n_turns": n_turns,
            "worlds_saved_pct": round(100.0 * (1.0 - tot_w_race / max(1, tot_w_full)), 2),
            "top1_flip_pct": round(100.0 * top1_flip / max(1, n_turns), 3),
            "top3_miss_top1_pct": round(100.0 * top3_set_miss / max(1, n_turns), 3),
            "mean_eb_regret_bps": round(1e4 * wp_regret_sum / max(1, n_turns), 3),
        }

    def _eval_eoc_stage(recs: list[dict[str, Any]], stage: str, looks: list[int], eps_bps: float) -> dict[str, Any]:
        """Fable's single-threshold EB Expected-Opportunity-Cost (EOC) whole-stage early exit!"""
        tot_w_full = 0
        tot_w_race = 0
        n_turns = 0
        flips = 0
        regret_sum = 0.0
        rng = np.random.default_rng(1107)
        z_mc = rng.standard_normal((512, 8))  # fixed CRN normal draws for fast analytic/MC EOC
        eps = eps_bps * 1e-4
        for rec in recs:
            if stage == "s2_mid":
                if not rec["is_mid"]:
                    continue
                wp, pri = rec["wp_s2"].astype(np.float64), rec["priors2"].astype(np.float64)
            elif stage == "s3_mid":
                if (not rec["is_mid"]) or rec["wp_s3"] is None:
                    continue
                wp, pri = rec["wp_s3"].astype(np.float64), rec["priors3"].astype(np.float64)
            else:
                if rec["is_mid"]:
                    continue
                wp, pri = rec["wp_s2"].astype(np.float64), rec["priors2"].astype(np.float64)
            tau = float(rec["tau"])
            M, R = wp.shape
            if M < 2:
                continue
            valid_looks = [r for r in looks if r < R] + [R]
            n_turns += 1
            tot_w_full += M * R
            p_full, _ = _eb_posterior_params(pri, wp, tau)
            best_full = int(np.argmax(p_full))

            stopped_r = R
            chosen = best_full
            for r_now in valid_looks:
                p_cur, sd_cur = _eb_posterior_params(pri, wp[:, :r_now], tau)
                chosen = int(np.argmax(p_cur))
                if r_now >= R:
                    stopped_r = R
                    break
                # Compute exact pairwise-correlated EB posterior EOC of stopping at r_now vs continuing to R!
                # Remaining finite-pop shrinkage variance scales by f_rem = (R - r_now) / R:
                f_rem = float(R - r_now) / float(R)
                # Posterior uncertainty of (delta_k - delta_chosen) using exact paired diffs on wp[:r_now]:
                diffs_vs_c = wp[:, :r_now] - wp[chosen : chosen + 1, :r_now]  # [M, r_now]
                se_vs_c = np.sqrt(np.maximum(diffs_vs_c.var(axis=1, ddof=1) / r_now, 0.0)) * math.sqrt(f_rem)
                se_vs_c[chosen] = 0.0
                # Exact analytic upper bound on E[max_k (delta_k - delta_chosen)^+] via sum_{k != c} E[(N(mu_k-mu_c, se_k^2))^+]
                eoc = 0.0
                for k in range(M):
                    if k == chosen:
                        continue
                    gap = float(p_cur[chosen] - p_cur[k])
                    sig = float(se_vs_c[k])
                    if sig <= 1e-12:
                        eoc += max(0.0, -gap)
                    else:
                        u = -gap / sig
                        # E[max(0, mu + sig*Z)] = sig * (phi(u) + u * Phi(u))
                        phi = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
                        Phi = 0.5 * (1.0 + math.erf(u / math.sqrt(2.0)))
                        eoc += sig * (phi + u * Phi)
                if eoc <= eps:
                    stopped_r = r_now
                    break

            tot_w_race += M * stopped_r
            if chosen != best_full:
                flips += 1
                regret_sum += max(0.0, float(p_full[best_full] - p_full[chosen]))

        return {
            "n_turns": n_turns,
            "worlds_saved_pct": round(100.0 * (1.0 - tot_w_race / max(1, tot_w_full)), 2),
            "flip_pct": round(100.0 * flips / max(1, n_turns), 3),
            "mean_eb_regret_bps": round(1e4 * regret_sum / max(1, n_turns), 3),
        }

    out: dict[str, Any] = {"n_total_records": len(records), "n_tune": len(tune_recs), "n_confirm": len(conf_recs)}
    print(f"\n=== C1 Shadow Racing Replay (tune={len(tune_recs)} turns / confirm={len(conf_recs)} turns) ===", flush=True)
    out["swor_eb_s2_mid"] = {}
    print("  [1. Finite-Population SWOR Empirical-Bernstein (Stage 2 mid, top-3 + top-1 exit)]", flush=True)
    for alpha in (1e-3, 1e-2, 5e-2):
        rt = _eval_swor_eb_stage2_mid(tune_recs, [128, 256, 384], alpha)
        rc = _eval_swor_eb_stage2_mid(conf_recs, [128, 256, 384], alpha)
        out["swor_eb_s2_mid"][f"alpha={alpha}"] = {"tune": rt, "confirm": rc}
        print(f"    alpha={alpha:<6g} | TUNE: saved={rt['worlds_saved_pct']:5.1f}%, flip={rt['top1_flip_pct']:.2f}%, reg={rt['mean_eb_regret_bps']:.2f} bps | "
              f"CONF: saved={rc['worlds_saved_pct']:5.1f}%, flip={rc['top1_flip_pct']:.2f}%, reg={rc['mean_eb_regret_bps']:.2f} bps", flush=True)

    out["eoc_whole_stage"] = {}
    for stage, looks in [("s2_mid", [96, 192, 288, 384]), ("s3_mid", [96, 192, 288, 384]), ("s2_late", [64, 128, 192, 256])]:
        out["eoc_whole_stage"][stage] = {}
        print(f"  [2. EB Expected-Opportunity-Cost (EOC) Whole-Stage Exit: {stage}, looks={looks}]", flush=True)
        for eps_bps in (0.5, 1.0, 2.0, 5.0, 10.0):
            rt = _eval_eoc_stage(tune_recs, stage, looks, eps_bps)
            rc = _eval_eoc_stage(conf_recs, stage, looks, eps_bps)
            out["eoc_whole_stage"][stage][f"eps={eps_bps}bps"] = {"tune": rt, "confirm": rc}
            print(f"    eps={eps_bps:4.1f}bps | TUNE: saved={rt['worlds_saved_pct']:5.1f}%, flip={rt['flip_pct']:4.2f}%, reg={rt['mean_eb_regret_bps']:4.2f}bps | "
                  f"CONF: saved={rc['worlds_saved_pct']:5.1f}%, flip={rc['flip_pct']:4.2f}%, reg={rc['mean_eb_regret_bps']:4.2f}bps", flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", default="artifacts/weights/v1.1/nwl23")
    p.add_argument("--games", type=int, default=160)
    p.add_argument("--seed-start", type=int, default=1_620_000)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", default="runs/r11-wave1-shadow-racing/shadow_racing.json")
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.games)))
    n_w = min(int(args.workers), len(all_seeds))
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    cfgs = [{"worker_id": i, "gpu_id": gpus[i % len(gpus)], "seeds": chunks[i], "weights_dir": args.weights_dir} for i in range(n_w)]

    t0 = time.perf_counter()
    print(f"[R11-C1] Collecting complete Stage-2/3 world matrices across {args.games} TRAIN games ({n_w} workers)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_w) as pool:
        parts = pool.map(_worker, cfgs)
    records = [r for part in parts for r in part]
    elapsed = time.perf_counter() - t0
    print(f"[R11-C1] Collected {len(records)} complete searched turns in {elapsed:.1f}s", flush=True)

    report = _replay_racing(records)
    report["elapsed_sec"] = round(elapsed, 1)
    report["args"] = vars(args)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[R11-C1] Wrote shadow racing report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
