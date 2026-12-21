#!/usr/bin/env python3
"""Rung 10 Pillar 2B: Independent VAL disagreement-only decision-regret bank for tau(b) models.

Plays fresh independent VAL games (`seed = 500_000..`, strictly disjoint from TRAIN >= 1_200_000,
VAL confirm 100_000..119_999, and TEST 42), freezes exact production v1.1 + MovegenBudget CRN
world matrices at every searched turn (`3 <= bag <= 86`), evaluates the move choice of every
candidate tau(b) model from `cv_report.json`, and adjudicates ONLY turns where models disagree
using an independent high-precision CRN referee (256 fresh worlds, 4-ply AS rollout on bag>=15,
terminal+EG 16k on bag<=14).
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


def _eval_model_tau(model_spec: dict[str, Any], bag: int, root_wp: float) -> float:
    kind = model_spec["kind"]
    tbl = model_spec["tau_list"]
    b_clamped = max(3, min(86, int(bag)))
    base = float(tbl[b_clamped])
    if kind == "table":
        return base
    g_bern = float(4.0 * root_wp * (1.0 - root_wp))
    if kind == "p0x":
        return base * g_bern
    if kind == "sqrtp0x":
        return base * float(np.sqrt(max(g_bern, 1e-8)))
    raise ValueError(f"Unknown model spec kind: {kind!r}")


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
    ex = post_obj.opp_exchanged[idx] if post_obj.opp_exchanged is not None else None
    return lv, ex


def _referee_eval_moves(
    srch,
    vec: VecGameEnv,
    obs,
    csr,
    mover: int,
    bag: int,
    cand_locals: np.ndarray,
    ref_seeds: np.ndarray,
    lv_ref: np.ndarray | None,
    ex_ref: np.ndarray | None,
) -> np.ndarray:
    """High-precision independent CRN referee (`[K, R_ref]` WP).

    - On `bag <= 14`: terminal rollout + exact `late_eg_solve` (`16_000` movegen budget).
    - On `bag >= 15`: 4-ply Q+AS rollout (`as_ply4`), strictly deeper and independent of
      Stage-2 (`as_ply2_k1`) and Stage-3 (`as_sym_de_ply2`)!
    """
    orig_late_b = srch.cfg.late_eg_movegen_budget
    try:
        if bag <= 14:
            srch.cfg.late_eg_movegen_budget = max(16_000, int(orig_late_b))
            mode = "late_terminal"
        else:
            mode = "as_ply4"
        return srch._eval_worlds_for_cands(
            vec,
            mover,
            bag,
            cand_locals,
            ref_seeds,
            leaf_mode_override=mode,
            use_spread=False,
            parent_obs=obs,
            parent_csr=csr,
            world_opp_leaves=lv_ref,
            world_opp_exch=ex_ref,
            allow_late_as=True,
        )
    finally:
        srch.cfg.late_eg_movegen_budget = orig_late_b


def _worker(cfg: dict[str, Any]) -> dict[str, Any]:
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
    rel = load_release_defaults(cfg["weights_dir"])
    models: dict[str, dict[str, Any]] = cfg["models"]
    model_names = list(models.keys())
    r_ref = int(cfg["r_ref"])

    disagreements: list[dict[str, Any]] = []
    n_turns_total = 0
    n_turns_by_stratum = [0, 0, 0, 0]

    def _sidx(b: int) -> int:
        if 3 <= b <= 7:
            return 0
        if 8 <= b <= 14:
            return 1
        if 15 <= b <= 34:
            return 2
        if 35 <= b <= 86:
            return 3
        return -1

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
            hybrid_bag_thresh=0,
            late_worlds_cap=int(rel["search_late_worlds_cap"]),
            late_peg_v2=True,
            late_peg_all_legal=True,
            late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
            calibrated_tau=tuple(rel["search_calibrated_tau"]),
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
            seed=500_000 + wid * 997,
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
                    rng_g = np.random.default_rng(int(g_seed) * 1_000_003 + 29)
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
                    ply_i = 0
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        board_before = obs.board_tiles[0].copy()
                        lo = int(csr.move_offsets[0])
                        hi = int(csr.move_offsets[1])
                        n_moves = hi - lo

                        chosen_to_play = None
                        si = _sidx(bag)
                        if si >= 0 and n_moves >= 2:
                            eff_top_k = n_moves if bag <= 7 else int(rel["as_top_k"])
                            _, c_loc, c_wp, _, c_nc = as_pol.score_top_k(obs, csr, live1, top_k=eff_top_k)
                            nc = int(c_nc[0])
                            root_wp = float(c_wp[0, 0]) if nc > 0 else 0.5
                            chosen_to_play = int(c_loc[0, 0]) if nc > 0 else 0
                            # Exact production early-exit gate (skip only on bag > 7)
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
                                    n_turns_total += 1
                                    n_turns_by_stratum[si] += 1
                                    locs_all = c_loc[0, keep].astype(np.int32)
                                    priors_all = c_w[keep]

                                    post = None
                                    if has_prev and prev_board is not None and prev_pub_mv is not None:
                                        post = belief_pol.infer(
                                            obs, prev_vec, prev_board, prev_pub_mv, prev_opp_sc,
                                            hist_by_seat[1 - mover].copy_array(),
                                            np.random.default_rng(int(rng_g.integers(1, (1 << 31) - 1))),
                                        )

                                    # Freeze production Stage 1 + Stage 2 (+ Stage 3 on bag>=15) worlds ONCE!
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
                                            world_opp_leaves=lv1, world_opp_exch=ex1,
                                            allow_late_as=True,
                                        )
                                        # Union of Stage-2 finalists across all tau models so Stage 2 is strictly exact
                                        s2_union_idx: set[int] = {0}
                                        s2_idx_by_model: dict[str, np.ndarray] = {}
                                        for mname in model_names:
                                            tau_m = _eval_model_tau(models[mname], bag, root_wp)
                                            p1 = srch._shrinkage_posterior_deltas(priors_all, wp_s1, tau_override=tau_m)
                                            if locs_all.size > m2:
                                                rest = 1 + np.argsort(-p1[1:])[: (m2 - 1)]
                                                idx_m = np.concatenate([np.array([0], dtype=np.int64), rest])
                                            else:
                                                idx_m = np.arange(locs_all.size, dtype=np.int64)
                                            s2_idx_by_model[mname] = idx_m
                                            s2_union_idx.update(int(x) for x in idx_m)
                                        u_s2 = np.asarray(sorted(s2_union_idx), dtype=np.int64)
                                        u_s2_pos = {int(orig): pos for pos, orig in enumerate(u_s2)}
                                        s2_seeds = rng_g.integers(1, (1 << 63) - 1, size=r2, dtype=np.uint64)
                                        lv2, ex2 = _sample_post_leaves(post, r2, rng_g)
                                        wp_s2_u = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_all[u_s2], s2_seeds,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv2, world_opp_exch=ex2,
                                            allow_late_as=True,
                                        )
                                        s3_union_idx: set[int] = {0}
                                        s3_idx_by_model: dict[str, np.ndarray] = {}
                                        for mname in model_names:
                                            tau_m = _eval_model_tau(models[mname], bag, root_wp)
                                            idx_m = s2_idx_by_model[mname]
                                            sub_pos = np.asarray([u_s2_pos[int(x)] for x in idx_m], dtype=np.int64)
                                            p2 = srch._shrinkage_posterior_deltas(
                                                priors_all[idx_m], wp_s2_u[sub_pos], tau_override=tau_m
                                            )
                                            if idx_m.size > m3:
                                                rest3 = 1 + np.argsort(-p2[1:])[: (m3 - 1)]
                                                idx3 = np.concatenate([np.array([idx_m[0]], dtype=np.int64), idx_m[rest3]])
                                            else:
                                                idx3 = idx_m
                                            s3_idx_by_model[mname] = idx3
                                            s3_union_idx.update(int(x) for x in idx3)
                                        u_s3 = np.asarray(sorted(s3_union_idx), dtype=np.int64)
                                        u_s3_pos = {int(orig): pos for pos, orig in enumerate(u_s3)}
                                        s3_seeds = rng_g.integers(1, (1 << 63) - 1, size=r3, dtype=np.uint64)
                                        lv3, ex3 = _sample_post_leaves(post, r3, rng_g)
                                        wp_s3_u = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_all[u_s3], s3_seeds,
                                            leaf_mode_override=s_cfg.stage3_leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv3, world_opp_exch=ex3,
                                            allow_late_as=True,
                                        )
                                        choices: dict[str, int] = {}
                                        for mname in model_names:
                                            tau_m = _eval_model_tau(models[mname], bag, root_wp)
                                            idx3 = s3_idx_by_model[mname]
                                            sub3 = np.asarray([u_s3_pos[int(x)] for x in idx3], dtype=np.int64)
                                            p3 = srch._shrinkage_posterior_deltas(
                                                priors_all[idx3], wp_s3_u[sub3], tau_override=tau_m
                                            )
                                            best_local_in_idx3 = int(np.argmax(p3))
                                            choices[mname] = int(locs_all[idx3[best_local_in_idx3]])
                                    else:
                                        # Late game (bag 3..14): Stage 1 (R1=64) -> Stage 2 (R2=256 on top m2=6)
                                        r1 = min(64, int(rel["search_late_worlds_cap"]))
                                        r2 = int(rel["search_late_worlds_r2"])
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
                                        s2_union_idx = {0}
                                        s2_idx_by_model = {}
                                        for mname in model_names:
                                            tau_m = _eval_model_tau(models[mname], bag, root_wp)
                                            p1 = srch._shrinkage_posterior_deltas(priors_all, wp_s1, tau_override=tau_m)
                                            if locs_all.size > m2:
                                                rest = 1 + np.argsort(-p1[1:])[: (m2 - 1)]
                                                idx_m = np.concatenate([np.array([0], dtype=np.int64), rest])
                                            else:
                                                idx_m = np.arange(locs_all.size, dtype=np.int64)
                                            s2_idx_by_model[mname] = idx_m
                                            s2_union_idx.update(int(x) for x in idx_m)
                                        u_s2 = np.asarray(sorted(s2_union_idx), dtype=np.int64)
                                        u_s2_pos = {int(orig): pos for pos, orig in enumerate(u_s2)}
                                        s2_seeds = rng_g.integers(1, (1 << 63) - 1, size=r2, dtype=np.uint64)
                                        lv2, ex2 = _sample_post_leaves(post, r2, rng_g)
                                        wp_s2_u = srch._eval_worlds_for_cands(
                                            vec, mover, bag, locs_all[u_s2], s2_seeds,
                                            leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                            parent_obs=obs, parent_csr=csr,
                                            world_opp_leaves=lv2, world_opp_exch=ex2,
                                            allow_late_as=True,
                                        )
                                        choices = {}
                                        for mname in model_names:
                                            tau_m = _eval_model_tau(models[mname], bag, root_wp)
                                            idx_m = s2_idx_by_model[mname]
                                            sub_pos = np.asarray([u_s2_pos[int(x)] for x in idx_m], dtype=np.int64)
                                            p2 = srch._shrinkage_posterior_deltas(
                                                priors_all[idx_m], wp_s2_u[sub_pos], tau_override=tau_m
                                            )
                                            best_local = int(np.argmax(p2))
                                            choices[mname] = int(locs_all[idx_m[best_local]])

                                    uniq_moves = sorted(set(choices.values()))
                                    if len(uniq_moves) >= 2:
                                        # Adjudicate ONLY disagreed moves with fresh independent high-precision CRN referee!
                                        post_ref = None
                                        if has_prev and prev_board is not None and prev_pub_mv is not None:
                                            post_ref = belief_pol.infer(
                                                obs, prev_vec, prev_board, prev_pub_mv, prev_opp_sc,
                                                hist_by_seat[1 - mover].copy_array(),
                                                np.random.default_rng(int(rng_g.integers(1, (1 << 31) - 1))),
                                            )
                                        ref_seeds = rng_g.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                        lv_r, ex_r = _sample_post_leaves(post_ref, r_ref, rng_g)
                                        ref_mat = _referee_eval_moves(
                                            srch, vec, obs, csr, mover, bag,
                                            np.asarray(uniq_moves, dtype=np.int32),
                                            ref_seeds, lv_r, ex_r,
                                        )
                                        ref_means = {str(mv): float(ref_mat[i].mean()) for i, mv in enumerate(uniq_moves)}
                                        # Store paired differences relative to first move for exact CRN SE diagnostics
                                        disagreements.append({
                                            "game_id": int(g_seed),
                                            "ply": int(ply_i),
                                            "bag": int(bag),
                                            "stratum": int(si),
                                            "root_wp": float(root_wp),
                                            "choices": {k: int(v) for k, v in choices.items()},
                                            "ref_wp": ref_means,
                                        })

                        if chosen_to_play is None:
                            chosen_to_play = int(as_pol(obs, csr, live1)[0])
                        mv_idx = lo + chosen_to_play
                        prev_vec.copy_slot_from(vec, 0, 0)
                        prev_board = board_before
                        prev_pub_mv = extract_public_opp_move(board_before, bag, csr, mv_idx)
                        prev_opp_sc = int(csr.score[mv_idx])
                        k_keep = int(obs.my_rack[0].sum()) - int(prev_pub_mv.tiles_played)
                        hist_by_seat[mover].push(
                            prev_pub_mv, prev_opp_sc,
                            int(obs.my_score[0]) - int(obs.opp_score[0]),
                            max(0, k_keep),
                        )
                        has_prev = True
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([chosen_to_play], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_moves=False,
                            sort_by_equity=False,
                        )
                        ply_i += 1
        finally:
            prev_vec.close()
            belief_pol.close()
            srch.close()
            cached_vleaf.close()
            rollout_as.close()
            as_pol.close()

    return {
        "n_turns_total": n_turns_total,
        "n_turns_by_stratum": n_turns_by_stratum,
        "disagreements": disagreements,
    }


def _cluster_boot_mean_ci(
    game_sums: np.ndarray, denom: float, n_boot: int = 2000, seed: int = 77
) -> tuple[float, float, float]:
    n_g = int(game_sums.size)
    if n_g == 0 or denom <= 0:
        return 0.0, 0.0, 0.0
    est = float(game_sums.sum() / denom)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boots = game_sums[idx].sum(axis=1) / denom
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return est, float(lo), float(hi)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cv-report", required=True, help="JSON output of r10_continuous_tau_analyze.py")
    p.add_argument("--weights-dir", default="artifacts/weights/v1.1/nwl23")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--seed-start", type=int, default=500_000)
    p.add_argument("--r-ref", type=int, default=256)
    p.add_argument("--models", default="M2_frozen,M2_4buckets,M1_3regimes,M3_regime_pl,M4_regime_spline,M5_regime_iso,M6_per_bag_eb,M7_p0x_M2_4buckets")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", default="runs/r10-continuous-tau/decision_bank.json")
    args = p.parse_args()

    cv = json.loads(Path(args.cv_report).read_text())
    fitted: dict[str, dict[str, Any]] = {}
    for k, v in cv.get("full_fit_tables_tau", {}).items():
        fitted[k] = {"kind": "table", "tau_list": v}
    for k, v in cv.get("full_fit_m7_tables_tau", {}).items():
        fitted[k] = {"kind": str(v["link"]), "tau_list": v["tau"]}
    want = [m.strip() for m in args.models.split(",") if m.strip()]
    models = {m: fitted[m] for m in want if m in fitted}
    if "M2_frozen" not in models or "M2_4buckets" not in models:
        raise SystemExit(f"Required baselines missing; available={list(fitted.keys())}")

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.games)))
    n_w = min(int(args.workers), len(all_seeds))
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    cfgs = [
        {
            "worker_id": i,
            "gpu_id": gpus[i % len(gpus)],
            "seeds": chunks[i],
            "weights_dir": args.weights_dir,
            "models": models,
            "r_ref": int(args.r_ref),
        }
        for i in range(n_w)
    ]

    t0 = time.perf_counter()
    print(f"[R10.2B] Independent VAL decision bank: {args.games} games ({n_w} workers, R_ref={args.r_ref}), models={list(models.keys())}", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_w) as pool:
        parts = pool.map(_worker, cfgs)
    elapsed = time.perf_counter() - t0

    n_turns = sum(int(x["n_turns_total"]) for x in parts)
    n_by_s = [sum(int(x["n_turns_by_stratum"][s]) for x in parts) for s in range(4)]
    disagreements = [d for x in parts for d in x["disagreements"]]

    # Aggregate game-clustered paired WP delta vs M2_frozen AND vs M2_4buckets
    game_ids = sorted(set(all_seeds))
    g_to_i = {g: i for i, g in enumerate(game_ids)}
    n_g = len(game_ids)

    summary: dict[str, Any] = {}
    for ref_base in ("M2_frozen", "M2_4buckets"):
        summary[f"vs_{ref_base}"] = {}
        print(f"\n--- Independent VAL Decision Regret vs {ref_base} (n_turns={n_turns}, n_games={n_g}) ---")
        for mname in models:
            if mname == ref_base:
                continue
            g_sum = np.zeros((n_g,), dtype=np.float64)
            n_dis = 0
            s_dis = [0, 0, 0, 0]
            s_sum = [0.0, 0.0, 0.0, 0.0]
            for d in disagreements:
                cm = d["choices"][mname]
                cb = d["choices"][ref_base]
                if cm != cb:
                    n_dis += 1
                    si = int(d["stratum"])
                    s_dis[si] += 1
                    delta = float(d["ref_wp"][str(cm)] - d["ref_wp"][str(cb)])
                    g_sum[g_to_i[int(d["game_id"])]] += delta
                    s_sum[si] += delta
            est_all, lo_all, hi_all = _cluster_boot_mean_ci(g_sum, float(max(1, n_turns)), seed=77)
            est_dis, lo_dis, hi_dis = _cluster_boot_mean_ci(g_sum, float(max(1, n_dis)), seed=78)
            dis_rate = 100.0 * n_dis / max(1, n_turns)
            row = {
                "n_disagree": n_dis,
                "disagree_pct": round(dis_rate, 2),
                "mean_dwp_per_turn_bps": round(est_all * 1e4, 3),
                "ci95_per_turn_bps": [round(lo_all * 1e4, 3), round(hi_all * 1e4, 3)],
                "mean_dwp_on_disagree_pct": round(est_dis * 100.0, 3),
                "ci95_on_disagree_pct": [round(lo_dis * 100.0, 3), round(hi_dis * 100.0, 3)],
                "by_stratum_disagree": s_dis,
                "by_stratum_dwp_sum": [round(x, 4) for x in s_sum],
            }
            summary[f"vs_{ref_base}"][mname] = row
            sig = "*" if (lo_all > 0.0 or hi_all < 0.0) else " "
            print(
                f"  {mname:22s} | dis={n_dis:4d} ({dis_rate:4.2f}%) | "
                f"dWP/turn={est_all*1e4:+6.2f} [{lo_all*1e4:+6.2f}, {hi_all*1e4:+6.2f}] bps{sig} | "
                f"on_dis={est_dis*100:+5.2f}%",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "elapsed_sec": round(elapsed, 1),
        "args": vars(args),
        "n_turns_total": n_turns,
        "n_turns_by_stratum": n_by_s,
        "n_any_disagree": len(disagreements),
        "summary": summary,
        "disagreements": disagreements,
    }
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"\n[R10.2B] Wrote decision bank to {out_p} in {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
