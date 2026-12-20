#!/usr/bin/env python3
"""Rung 9 Step 9.0 Reusable Frozen Position Bank, Search-Error Decomposition,
Belief-ON Split-Half tau(b) Calibration, 9A Offline Kill-Gate, and Public-History Probe.

Subcommands:
  collect  -- Run fresh disjoint Z4a self-play on 8x H100, sample stratified positions
              (at most 2 per game for true game-clustered SEs), and persist rich
              multi-arm traces + high-budget independent 4-ply/EG true-rack & belief
              continuation references to a single `.pt` bank.
  analyze  -- Fast CPU-only analysis of a collected bank:
              1. Search-error decomposition (Q11 top-24 recall, Stage-1 pruning regret,
                 Stage-2/3 noise vs 2ply->4ply bias vs AS10->AS12 leaf sensitivity vs
                 Belief ON/OFF/0.92 vs True-Rack Oracle ceiling) with game-clustered CIs.
              2. Exact Belief-ON split-half tau(b) calibration on real Z4a Stage-2 and
                 Stage-3 survivors around BOTH blind mu0 AND belief-anchored mu_b,
                 including game-clustered bootstrap SEs, per-bag binned means,
                 0.01/R variance-floor audit, and offline cross-mode kappa bias check.
              3. Rung 9A offline kill-gate: mu_b anchor (WP vs bounded log-odds, fresh vs
                 Stage-1-reused, fitted shift slope CI) AND cross-fitted per-world V_leaf
                 control variate correlation on exact Stage-2 worlds.
              4. Non-circular public-history probe (H0/H1/H2/H3) predicting true-rack
                 continuation residual (ref_true - mu_AS12) via game-grouped 5-fold CV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy, compute_rank_score_from_wp
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

BUCKETS = [
    ("bag>=35", 35, 99),
    ("bag_15_34", 15, 34),
    ("bag_8_14", 8, 14),
    ("bag_3_7", 3, 7),
]


def _bucket_name(bag: int) -> str | None:
    for name, lo, hi in BUCKETS:
        if lo <= bag <= hi:
            return name
    return None


def _derived_seed(tag: str, game_seed: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{game_seed}:{ply}".encode(), digest_size=4).digest()
    return max(1, int.from_bytes(h, "little") & 0x7FFFFFFF)


def _sample_post_slice(
    post: RackPosterior | None, rng: np.random.Generator, n_w: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if post is None or post.weights.size == 0:
        return None, None
    n_p = int(post.weights.size)
    if n_w <= n_p:
        idx = rng.choice(n_p, size=n_w, replace=False)
    else:
        idx = rng.choice(n_p, size=n_w, replace=True)
    lv = post.opp_leaves[idx].copy()
    ex = post.opp_exchanged[idx].copy() if post.opp_exchanged is not None else None
    return lv, ex


def _make_opp_hist_vector(hist_events: list[tuple[int, int, int, int, int, int]]) -> np.ndarray:
    """Strictly public history summary vector (last 4 opp moves + aggregates, dim=28)."""
    vec = np.zeros((28,), dtype=np.float32)
    n_ev = len(hist_events)
    if n_ev == 0:
        return vec
    # Last 4 opponent moves (6 features each = 24)
    recent = hist_events[-4:]
    for j, (mt, tp, sc, bg_fl, bag_at, lead_at) in enumerate(reversed(recent)):
        base = j * 6
        vec[base + 0] = 1.0 if mt == 0 else (2.0 if mt == 1 else -1.0)
        vec[base + 1] = float(tp) / 7.0
        vec[base + 2] = float(sc) / 50.0
        vec[base + 3] = float(bg_fl)
        vec[base + 4] = float(bag_at) / 86.0
        vec[base + 5] = float(lead_at) / 100.0
    # 4 cumulative public counts
    vec[24] = float(n_ev) / 15.0
    vec[25] = float(sum(1 for e in hist_events if e[0] == 1)) / 3.0  # opp exchanges
    vec[26] = float(sum(1 for e in hist_events if e[3] > 0)) / 3.0   # opp bingos
    vec[27] = float(np.mean([e[2] for e in hist_events])) / 50.0     # mean opp score
    return vec


def _posterior_rack_marginal(
    post: RackPosterior | None, unseen: np.ndarray, opp_rack_size: int
) -> np.ndarray:
    """Expected 27-letter opponent rack count vector under posterior (strictly public)."""
    u = unseen.astype(np.float64)
    u_tot = float(u.sum())
    if u_tot <= 0.0 or opp_rack_size <= 0:
        return np.zeros((ALPHABET_SIZE,), dtype=np.float32)
    unif = u * (float(opp_rack_size) / u_tot)
    if post is None or post.weights.size == 0:
        return unif.astype(np.float32)
    w = post.weights.astype(np.float64)
    w = w / max(float(w.sum()), 1e-12)
    lv = post.opp_leaves.astype(np.float64)  # [N, 27]
    lv_sz = lv.sum(axis=1, keepdims=True)
    rem_draw = np.maximum(0.0, float(opp_rack_size) - lv_sz)
    rem_u = np.maximum(0.0, u[None, :] - lv)
    if post.opp_exchanged is not None:
        rem_u = np.maximum(0.0, rem_u - post.opp_exchanged.astype(np.float64))
    rem_tot = np.maximum(rem_u.sum(axis=1, keepdims=True), 1e-12)
    exp_rack = lv + rem_draw * (rem_u / rem_tot)
    marg = (w[:, None] * exp_rack).sum(axis=0)
    return marg.astype(np.float32)


def _worker_collect(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)
        torch._dynamo.config.cache_size_limit = 64

    wid = int(cfg["worker_id"])
    target_per_bucket = int(cfg["per_bucket"])
    seed_offset = int(cfg["seed_offset"])
    r_ref_half = int(cfg["r_ref_half"])
    compile_models = bool(cfg["compile"])

    rng = np.random.default_rng(VAL_SEED + seed_offset + wid * 10_007)
    counts = {name: 0 for name, _, _ in BUCKETS}
    records: list[dict[str, Any]] = []

    q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt"
    as_a = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
    as_b = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt"
    as_c = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-c.pt"
    as10_ckpt = "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt"
    ro4_ckpt = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
    vleaf_ckpt = "artifacts/checkpoints/r8-cached-vleaf-10L/ckpt_best.pt"
    belief_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-3.8m.pt"
    obs_q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=q_ckpt,
            as_ckpt=as_a,
            extra_as_ckpts=[as_b, as_c],
            top_k=24,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=True,
            compile_models=compile_models,
            num_threads=2,
        )
        as10_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=q_ckpt,
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=as10_ckpt,
            top_k=24,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=False,
            compile_models=compile_models,
            num_threads=2,
        )
        ro4_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=q_ckpt,
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=ro4_ckpt,
            top_k=24,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=False,
            compile_models=compile_models,
            num_threads=2,
        )
        cv_eval = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt, ctx=ctx, device=device, use_bf16=True, num_threads=2
        )
        belief_100 = NeuralRackBeliefPolicy.from_checkpoint(
            belief_ckpt,
            ctx=ctx,
            device=device,
            observer_q_ckpt=obs_q_ckpt,
            compile_observer=compile_models,
            use_bf16=True,
            num_samples=1024,
            defensive_eps=0.15,
            logit_scale=1.0,
            max_bag=86,
            min_bag=1,
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )
        # Share the exact same belief weights & observer_q for scale=0.92 (zero extra VRAM!)
        belief_092 = NeuralRackBeliefPolicy(
            model=belief_100.model,
            ctx=ctx,
            q_policy=belief_100.q_policy,
            device=device,
            use_bf16=True,
            num_samples=1024,
            defensive_eps=0.15,
            logit_scale=0.92,
            max_bag=86,
            min_bag=1,
            num_threads=2,
        )

        # Production R8-Champ-Z4a search policy
        z4a_cfg = SearchConfig(
            prop_k=24,
            search_m=18,
            worlds_r1=256,
            halve_m2=6,
            worlds_r2=384,
            halve_m3=3,
            worlds_r3=384,
            stage1_leaf_mode="cached_vleaf",
            leaf_mode="as_ply2_k1",
            stage3_leaf_mode="as_sym_de_ply2",
            leaf_fast_single=True,
            rollout_as_min_bag=3,
            opp_as_k=4,
            late_bag_thresh=14,
            hybrid_bag_thresh=0,
            late_worlds_cap=160,
            late_peg_v2=True,
            late_peg_all_legal=True,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            late_halve_m2=6,
            late_worlds_r2=256,
            late_stage1_tau_wp=0.08,
            late_search_m=18,
            late_rollout_as_k=8,
            early_exit_wp_gap=0.08,
            prune_wp_gap=0.07,
            adaptive_halve_z=2.0,
            use_endgame_solver=True,
            eg_plies=15,
            eg_soft_sec=1.0,
            eg_hard_sec=3.0,
            eg_close_fw_margin=20,
            eg_margin=0,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_soft_sec=0.010,
            late_eg_hard_sec=0.030,
            use_exact_bag1=True,
            bag1_m=48,
            bag1_eg_soft_sec=0.030,
            bag1_eg_hard_sec=0.100,
            use_exact_bag2=True,
            bag2_m=28,
            bag2_eg_soft_sec=0.050,
            bag2_eg_hard_sec=0.150,
            num_threads=2,
            seed=20261220 + wid * 97,
        )
        srch_z4a = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=z4a_cfg,
            cached_vleaf=cv_eval,
            rollout_as_policy=ro4_pol,
        )
        # Fast Z4a trajectory stepper (same AS12 root, CachedVLeaf S1, Belief v2, 4L160, exact bag 0/1/2,
        # lighter R2=96 / M3=0) so games step ~10x faster while every sampled turn measures EXACT full Z4a!
        step_cfg = SearchConfig(
            prop_k=24,
            search_m=12,
            worlds_r1=128,
            halve_m2=4,
            worlds_r2=96,
            halve_m3=0,
            worlds_r3=0,
            stage1_leaf_mode="cached_vleaf",
            leaf_mode="as_ply2_k1",
            leaf_fast_single=True,
            rollout_as_min_bag=3,
            opp_as_k=4,
            late_bag_thresh=14,
            hybrid_bag_thresh=0,
            late_worlds_cap=64,
            late_peg_v2=True,
            late_peg_all_legal=True,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            late_halve_m2=4,
            late_worlds_r2=96,
            late_stage1_tau_wp=0.08,
            late_search_m=12,
            late_rollout_as_k=8,
            early_exit_wp_gap=0.08,
            prune_wp_gap=0.07,
            adaptive_halve_z=2.0,
            use_endgame_solver=True,
            eg_plies=15,
            eg_soft_sec=0.3,
            eg_hard_sec=1.0,
            eg_close_fw_margin=20,
            eg_margin=0,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_soft_sec=0.008,
            late_eg_hard_sec=0.025,
            use_exact_bag1=True,
            bag1_m=32,
            bag1_eg_soft_sec=0.020,
            bag1_eg_hard_sec=0.060,
            use_exact_bag2=True,
            bag2_m=20,
            bag2_eg_soft_sec=0.030,
            bag2_eg_hard_sec=0.080,
            num_threads=2,
            seed=20261229 + wid * 97,
        )
        srch_step = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=step_cfg,
            cached_vleaf=cv_eval,
            rollout_as_policy=ro4_pol,
        )
        # Swap evaluator: identical to Z4a except Stage-2 leaf uses AS10-10L (2 gens back!)
        srch_as10_leaf = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=z4a_cfg,
            leaf_as_policy=as10_pol,
            cached_vleaf=cv_eval,
            rollout_as_policy=ro4_pol,
        )
        # Reference evaluator: higher-fidelity 4-ply (as_de_ply4 with AS12 k=4) midgame,
        # full AS12 k=8 + exact bag==0 minimax EG late game (no 4L160 shortcut!).
        ref_cfg = SearchConfig(
            prop_k=24,
            search_m=18,
            worlds_r1=r_ref_half,
            leaf_mode="as_de_ply4",
            stage1_leaf_mode="as_de_ply4",
            leaf_fast_single=True,
            opp_as_k=4,
            late_bag_thresh=14,
            hybrid_bag_thresh=0,
            late_rollout_as_k=8,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_soft_sec=0.015,
            late_eg_hard_sec=0.040,
            num_threads=2,
            seed=20261221 + wid * 131,
        )
        srch_ref = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=ref_cfg)

        live1 = np.array([True], dtype=np.bool_)
        hist_len = int(belief_100.model.config.hist_len)
        try:
            with (
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as prev_vec0,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as prev_vec1,
            ):
                prev_vecs = [prev_vec0, prev_vec1]
                g_local = 0
                while any(counts[name] < target_per_bucket for name, _, _ in BUCKETS):
                    game_seed = VAL_SEED + seed_offset + wid * 1000 + g_local
                    game_id = wid * 1000 + g_local
                    g_local += 1
                    vec.reset_paired(
                        np.array([game_seed], dtype=np.uint64),
                        np.array([g_local & 1], dtype=np.int32),
                    )
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    has_prev = [False, False]
                    last_pub: list[Any] = [None, None]
                    last_board: list[np.ndarray | None] = [None, None]
                    last_score = [0, 0]
                    last_spread = [0, 0]
                    hist_trackers = [
                        PublicHistoryTracker(hist_len=hist_len),
                        PublicHistoryTracker(hist_len=hist_len),
                    ]
                    # Track per-player public opponent-move history
                    opp_hist: dict[int, list[tuple[int, int, int, int, int, int]]] = {0: [], 1: []}
                    mid_sampled_in_game = 0
                    late_sampled_in_game = 0
                    ply = 0

                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                        board_before = obs.board_tiles[0].copy()

                        # Compute public belief posteriors from the immediately preceding opponent move
                        post_a: RackPosterior | None = None
                        post_b: RackPosterior | None = None
                        post_092: RackPosterior | None = None
                        if (
                            has_prev[mover]
                            and last_pub[mover] is not None
                            and last_board[mover] is not None
                            and int(belief_100.min_bag) <= bag <= int(belief_100.max_bag)
                        ):
                            h_arr = hist_trackers[mover].copy_array()
                            post_a = belief_100.infer(
                                obs,
                                prev_vecs[mover],
                                last_board[mover],
                                last_pub[mover],
                                last_score[mover],
                                h_arr,
                                np.random.default_rng(_derived_seed("belA", game_seed, ply)),
                            )
                            post_b = belief_100.infer(
                                obs,
                                prev_vecs[mover],
                                last_board[mover],
                                last_pub[mover],
                                last_score[mover],
                                h_arr,
                                np.random.default_rng(_derived_seed("belB", game_seed, ply)),
                            )
                            post_092 = belief_092.infer(
                                obs,
                                prev_vecs[mover],
                                last_board[mover],
                                last_pub[mover],
                                last_score[mover],
                                h_arr,
                                np.random.default_rng(_derived_seed("bel092", game_seed, ply)),
                            )

                        bname = _bucket_name(bag)
                        is_late_b = bag <= 14
                        phase_ok = (late_sampled_in_game < 1) if is_late_b else (mid_sampled_in_game < 1)
                        need_bucket = (
                            bname is not None
                            and counts[bname] < target_per_bucket
                            and phase_ok
                            and rng.random() < (0.95 if bag <= 7 else (0.75 if bag <= 14 else 0.30))
                        )

                        if need_bucket:
                            lo = int(csr.move_offsets[0])
                            hi = int(csr.move_offsets[1])
                            n_moves = hi - lo
                            # 1. Broad candidate universe C0: Q11-S top-48 (+ PEG parity on bag<=14)
                            all_legal_peg = bag <= 7
                            eff_pk = n_moves if all_legal_peg else min(48, n_moves)
                            force_inc = None
                            if bag <= 7:
                                pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                                if pass_i.size > 0:
                                    force_inc = np.array([int(pass_i[0])], dtype=np.int32)
                            # Get Q11-S full-move ranking to measure Q11 top-24 recall vs top-48
                            q_rank_all, q_wp_full, _ = as_pol.proposal_policy.score_all_moves(
                                obs, csr, live1
                            )
                            q_order = np.argsort(-q_rank_all[lo:hi].astype(np.float64))
                            q_rank_of_local = np.empty((n_moves,), dtype=np.int32)
                            q_rank_of_local[q_order] = np.arange(n_moves, dtype=np.int32)

                            _, c0_loc_2d, c0_wp_2d, c0_sp_2d, c0_nc_arr = as_pol.score_top_k(
                                obs,
                                csr,
                                live1,
                                top_k=eff_pk,
                                force_include_local=force_inc,
                            )
                            nc0 = int(c0_nc_arr[0])
                            if nc0 >= 2:
                                c0_loc = c0_loc_2d[0, :nc0].astype(np.int32)
                                c0_wp = c0_wp_2d[0, :nc0].astype(np.float64)
                                c0_sp = c0_sp_2d[0, :nc0].astype(np.float64)
                                rank_sc0 = compute_rank_score_from_wp(
                                    torch.from_numpy(c0_wp), torch.from_numpy(c0_sp / 100.0)
                                ).numpy()
                                ord0 = np.argsort(-rank_sc0)
                                c0_loc = c0_loc[ord0]
                                c0_wp = c0_wp[ord0]
                                c0_sp = c0_sp[ord0]

                                if 0.02 < float(c0_wp[0]) < 0.98:
                                    # Build Z4a's exact candidate set (Q top-24 in midgame / all-legal on bag<=7)
                                    if all_legal_peg:
                                        z4_mask = np.ones((nc0,), dtype=bool)
                                    else:
                                        z4_mask = q_rank_of_local[c0_loc] < 24
                                        if int(z4_mask.sum()) < 2:
                                            z4_mask[: min(2, nc0)] = True
                                    z4_idx_in_c0 = np.flatnonzero(z4_mask)
                                    z4_wp = c0_wp[z4_idx_in_c0]
                                    z4_loc = c0_loc[z4_idx_in_c0]
                                    prune_gap = 0.40 if bag <= 7 else 0.07
                                    keep_rel = np.flatnonzero((z4_wp[0] - z4_wp) <= prune_gap)
                                    if keep_rel.size < 2:
                                        keep_rel = np.arange(min(2, z4_loc.size), dtype=np.int64)
                                    max_m = 32 if bag <= 7 else 18
                                    keep_rel = keep_rel[:max_m]
                                    if force_inc is not None and force_inc.size > 0:
                                        f_set = set(int(x) for x in force_inc)
                                        k_set = set(keep_rel.tolist())
                                        f_pos = [
                                            i
                                            for i in range(z4_loc.size)
                                            if int(z4_loc[i]) in f_set and i not in k_set
                                        ]
                                        if f_pos:
                                            keep_rel = np.concatenate(
                                                [keep_rel, np.asarray(f_pos, dtype=np.int64)]
                                            )
                                    # Only sample turns where search actually has >=2 contenders
                                    # (and doesn't early-exit on midgame gap >= 0.08)
                                    would_early_exit = (bag > 7) and (
                                        float(z4_wp[0] - z4_wp[1]) >= 0.08
                                    )
                                    if keep_rel.size >= 2 and not would_early_exit:
                                        s1_c0_idx = z4_idx_in_c0[keep_rel]  # indices into C0
                                        s1_locs = c0_loc[s1_c0_idx]
                                        s1_as_wp = c0_wp[s1_c0_idx]
                                        M1 = int(s1_locs.size)

                                        # Score C0 top-min(nc0,48) with single AS12-a and single AS10-10L
                                        k_score = min(nc0, 48)
                                        c0_top = c0_loc[:k_score]

                                        def _score_exact_set(pol: AfterStateRerankerPolicy) -> np.ndarray:
                                            _, sl, sw, _, snc = pol.score_top_k(
                                                obs,
                                                csr,
                                                live1,
                                                top_k=1,
                                                force_include_local=c0_top,
                                                fast_single=True,
                                                model_idx=0,
                                            )
                                            m_wp = {
                                                int(sl[0, j]): float(sw[0, j])
                                                for j in range(int(snc[0]))
                                            }
                                            return np.asarray(
                                                [m_wp[int(loc_i)] for loc_i in c0_top],
                                                dtype=np.float64,
                                            )

                                        as12a_wp = _score_exact_set(as_pol)
                                        as10_wp = _score_exact_set(as10_pol)

                                        # 2. CachedVLeaf-10L evaluations on s1_locs (for bag >= 15)
                                        vleaf_b_s1_mean = None
                                        vleaf_b_fresh_mean = None
                                        vleaf_u_mean = None
                                        vleaf_b_s1_wp = None
                                        is_late = bag <= 14
                                        R1 = 64 if is_late else 256
                                        seeds_r1 = rng.integers(1, (1 << 63) - 1, size=R1, dtype=np.uint64)
                                        lv_r1_a, ex_r1_a = _sample_post_slice(post_a, rng, R1)

                                        if not is_late:
                                            vleaf_b_s1_wp = cv_eval.eval_worlds_for_cands(
                                                obs,
                                                csr,
                                                s1_locs,
                                                seeds_r1,
                                                use_spread=False,
                                                world_opp_leaves=lv_r1_a,
                                                world_opp_exch=ex_r1_a,
                                            )  # [M1, 256]
                                            vleaf_b_s1_mean = vleaf_b_s1_wp.mean(axis=1).astype(np.float32)

                                            seeds_bf = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                                            lv_bf, ex_bf = _sample_post_slice(post_b, rng, 256)
                                            vl_bf = cv_eval.eval_worlds_for_cands(
                                                obs,
                                                csr,
                                                s1_locs,
                                                seeds_bf,
                                                use_spread=False,
                                                world_opp_leaves=lv_bf,
                                                world_opp_exch=ex_bf,
                                            )
                                            vleaf_b_fresh_mean = vl_bf.mean(axis=1).astype(np.float32)

                                            seeds_u = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                                            vl_u = cv_eval.eval_worlds_for_cands(
                                                obs,
                                                csr,
                                                s1_locs,
                                                seeds_u,
                                                use_spread=False,
                                                world_opp_leaves=None,
                                                world_opp_exch=None,
                                            )
                                            vleaf_u_mean = vl_u.mean(axis=1).astype(np.float32)
                                            wp_s1 = vleaf_b_s1_wp
                                        else:
                                            s1_allow_late_as = M1 <= 8
                                            wp_s1 = srch_z4a._eval_worlds_for_cands(
                                                vec,
                                                mover,
                                                bag,
                                                s1_locs,
                                                seeds_r1,
                                                leaf_mode_override="as_ply2_k1",
                                                use_spread=False,
                                                world_opp_leaves=lv_r1_a,
                                                world_opp_exch=ex_r1_a,
                                                parent_obs=obs,
                                                parent_csr=csr,
                                                allow_late_as=s1_allow_late_as,
                                            )

                                        # Exact Z4a Stage-1 survivor selection (M2 = 6)
                                        tau_bag = srch_z4a._tau_for_bag(bag)
                                        post1 = srch_z4a._shrinkage_posterior_deltas(
                                            s1_as_wp, wp_s1, tau_override=tau_bag
                                        )
                                        M2 = min(6, M1)
                                        sub_idx = np.argsort(-post1)[:M2].astype(np.int32)
                                        if (bag <= 7 or not is_late) and 0 not in sub_idx:
                                            sub_idx[-1] = 0
                                        s2_locs = s1_locs[sub_idx]
                                        s2_as_wp = s1_as_wp[sub_idx]

                                        # 3. Exact Z4a Stage 2 split-half on TWO independent posterior sets (P_A, P_B)!
                                        R2_half = 128 if bag <= 7 else (80 if is_late else 192)
                                        seeds_s2_a = rng.integers(1, (1 << 63) - 1, size=R2_half, dtype=np.uint64)
                                        seeds_s2_b = rng.integers(1, (1 << 63) - 1, size=R2_half, dtype=np.uint64)
                                        lv_s2_a, ex_s2_a = _sample_post_slice(post_a, rng, R2_half)
                                        lv_s2_b, ex_s2_b = _sample_post_slice(post_b, rng, R2_half)

                                        racks_s2_a: dict[str, np.ndarray] | None = {} if not is_late else None
                                        racks_s2_b: dict[str, np.ndarray] | None = {} if not is_late else None
                                        s2_wp_a = srch_z4a._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            s2_locs,
                                            seeds_s2_a,
                                            leaf_mode_override="as_ply2_k1",
                                            use_spread=False,
                                            world_opp_leaves=lv_s2_a,
                                            world_opp_exch=ex_s2_a,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                            out_world_racks=racks_s2_a,
                                        )
                                        s2_wp_b = srch_z4a._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            s2_locs,
                                            seeds_s2_b,
                                            leaf_mode_override="as_ply2_k1",
                                            use_spread=False,
                                            world_opp_leaves=lv_s2_b,
                                            world_opp_exch=ex_s2_b,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                            out_world_racks=racks_s2_b,
                                        )

                                        # Fable's per-world V_leaf control variate check on EXACT C-dealt Stage-2 worlds!
                                        vl_on_s2_a = None
                                        vl_on_s2_b = None
                                        if not is_late and racks_s2_a is not None and racks_s2_b is not None:
                                            vl_on_s2_a = cv_eval.eval_explicit_racks(
                                                obs,
                                                csr,
                                                s2_locs,
                                                racks_s2_a["opp_mr"],
                                                racks_s2_a["my_mr"],
                                                use_spread=False,
                                            ).astype(np.float32)
                                            vl_on_s2_b = cv_eval.eval_explicit_racks(
                                                obs,
                                                csr,
                                                s2_locs,
                                                racks_s2_b["opp_mr"],
                                                racks_s2_b["my_mr"],
                                                use_spread=False,
                                            ).astype(np.float32)

                                        # Paired Stage-2 ablations on s2_locs:
                                        # (a) AS10-10L leaf swap on EXACT same worlds as s2_wp_a (midgame only)
                                        s2_as10_wp = None
                                        if not is_late:
                                            s2_as10_wp = srch_as10_leaf._eval_worlds_for_cands(
                                                vec,
                                                mover,
                                                bag,
                                                s2_locs,
                                                seeds_s2_a,
                                                leaf_mode_override="as_ply2_k1",
                                                use_spread=False,
                                                world_opp_leaves=lv_s2_a,
                                                world_opp_exch=ex_s2_a,
                                                parent_obs=obs,
                                                parent_csr=csr,
                                                allow_late_as=True,
                                            ).astype(np.float32)
                                        # (b) Belief OFF (uniform) & Belief v2 @ 0.92 on s2_locs
                                        s2_unif_wp = srch_z4a._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            s2_locs,
                                            seeds_s2_a,
                                            leaf_mode_override="as_ply2_k1",
                                            use_spread=False,
                                            world_opp_leaves=None,
                                            world_opp_exch=None,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                        ).astype(np.float32)
                                        lv_092, ex_092 = _sample_post_slice(post_092, rng, R2_half)
                                        s2_b092_wp = srch_z4a._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            s2_locs,
                                            seeds_s2_a,
                                            leaf_mode_override="as_ply2_k1",
                                            use_spread=False,
                                            world_opp_leaves=lv_092,
                                            world_opp_exch=ex_092,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                        ).astype(np.float32)

                                        # 4. Exact Z4a Stage 3 split-half on M3 = 3 survivors (for bag > 7)
                                        s2_wp_full = np.concatenate([s2_wp_a, s2_wp_b], axis=1)
                                        post2 = srch_z4a._shrinkage_posterior_deltas(
                                            s2_as_wp, s2_wp_full, tau_override=tau_bag
                                        )
                                        sub3 = None
                                        s3_wp_a = None
                                        s3_wp_b = None
                                        if bag > 7 and M2 >= 2:
                                            M3 = min(3, M2)
                                            sub3 = np.argsort(-post2)[:M3].astype(np.int32)
                                            s3_locs = s2_locs[sub3]
                                            R3_half = 80 if is_late else 192
                                            seeds_s3_a = rng.integers(
                                                1, (1 << 63) - 1, size=R3_half, dtype=np.uint64
                                            )
                                            seeds_s3_b = rng.integers(
                                                1, (1 << 63) - 1, size=R3_half, dtype=np.uint64
                                            )
                                            lv_s3_a, ex_s3_a = _sample_post_slice(post_a, rng, R3_half)
                                            lv_s3_b, ex_s3_b = _sample_post_slice(post_b, rng, R3_half)
                                            s3_wp_a = srch_z4a._eval_worlds_for_cands(
                                                vec,
                                                mover,
                                                bag,
                                                s3_locs,
                                                seeds_s3_a,
                                                leaf_mode_override="as_sym_de_ply2",
                                                use_spread=False,
                                                world_opp_leaves=lv_s3_a,
                                                world_opp_exch=ex_s3_a,
                                                parent_obs=obs,
                                                parent_csr=csr,
                                                allow_late_as=True,
                                            ).astype(np.float32)
                                            s3_wp_b = srch_z4a._eval_worlds_for_cands(
                                                vec,
                                                mover,
                                                bag,
                                                s3_locs,
                                                seeds_s3_b,
                                                leaf_mode_override="as_sym_de_ply2",
                                                use_spread=False,
                                                world_opp_leaves=lv_s3_b,
                                                world_opp_exch=ex_s3_b,
                                                parent_obs=obs,
                                                parent_csr=csr,
                                                allow_late_as=True,
                                            ).astype(np.float32)

                                        # 5. High-budget independent reference on union C_ref:
                                        #    s2_locs + top-6 AS12 (full C0) + top-2 AS10 + top-2 vleaf_b_fresh
                                        ref_set: list[int] = []
                                        seen_ref: set[int] = set()

                                        def _add_ref(loc_id: int) -> None:
                                            li = int(loc_id)
                                            if li not in seen_ref:
                                                seen_ref.add(li)
                                                ref_set.append(li)

                                        for li in s2_locs:
                                            _add_ref(int(li))
                                        for li in c0_loc[: min(6, nc0)]:
                                            _add_ref(int(li))
                                        for idx10 in np.argsort(-as10_wp)[: min(2, k_score)]:
                                            _add_ref(int(c0_top[int(idx10)]))
                                        if vleaf_b_fresh_mean is not None:
                                            for idxvl in np.argsort(-vleaf_b_fresh_mean)[: min(2, M1)]:
                                                _add_ref(int(s1_locs[int(idxvl)]))
                                        # Include top AS12 move outside Q top-24 if any exists in C0
                                        if not all_legal_peg:
                                            out24 = np.flatnonzero(q_rank_of_local[c0_loc] >= 24)
                                            if out24.size > 0:
                                                _add_ref(int(c0_loc[int(out24[0])]))

                                        ref_locs = np.asarray(ref_set, dtype=np.int32)
                                        true_opp = vec.get_opp_racks()[0].copy()
                                        lv_true = np.repeat(true_opp[None, :], r_ref_half, axis=0)
                                        seeds_ref_a = rng.integers(
                                            1, (1 << 63) - 1, size=r_ref_half, dtype=np.uint64
                                        )
                                        seeds_ref_b = rng.integers(
                                            1, (1 << 63) - 1, size=r_ref_half, dtype=np.uint64
                                        )
                                        ref_true_a = srch_ref._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            ref_locs,
                                            seeds_ref_a,
                                            leaf_mode_override="as_de_ply4",
                                            use_spread=False,
                                            world_opp_leaves=lv_true,
                                            world_opp_exch=None,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                        ).astype(np.float32)
                                        ref_true_b = srch_ref._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            ref_locs,
                                            seeds_ref_b,
                                            leaf_mode_override="as_de_ply4",
                                            use_spread=False,
                                            world_opp_leaves=lv_true,
                                            world_opp_exch=None,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                        ).astype(np.float32)

                                        # Independent 4-ply Belief reference on s2_locs (for offline kappa!)
                                        lv_rb, ex_rb = _sample_post_slice(post_b, rng, r_ref_half)
                                        seeds_rb = rng.integers(
                                            1, (1 << 63) - 1, size=r_ref_half, dtype=np.uint64
                                        )
                                        ref_belief_4ply = srch_ref._eval_worlds_for_cands(
                                            vec,
                                            mover,
                                            bag,
                                            s2_locs,
                                            seeds_rb,
                                            leaf_mode_override="as_de_ply4",
                                            use_spread=False,
                                            world_opp_leaves=lv_rb,
                                            world_opp_exch=ex_rb,
                                            parent_obs=obs,
                                            parent_csr=csr,
                                            allow_late_as=True,
                                        ).astype(np.float32)

                                        unseen = obs.unseen_counts[0].copy()
                                        opp_rs = int(obs.opp_rack_size[0])
                                        rec: dict[str, Any] = {
                                            "game_id": int(game_id),
                                            "game_seed": int(game_seed),
                                            "ply": int(ply),
                                            "bag": int(bag),
                                            "bucket": bname,
                                            "lead": int(lead_now),
                                            "opp_rack_size": opp_rs,
                                            "has_belief": post_a is not None,
                                            "belief_ess_100": float(post_a.ess) if post_a is not None else 0.0,
                                            "belief_ess_092": float(post_092.ess) if post_092 is not None else 0.0,
                                            "true_opp_rack": true_opp.astype(np.uint8),
                                            "unseen_counts": unseen.astype(np.uint8),
                                            "belief_marg_100": _posterior_rack_marginal(post_a, unseen, opp_rs),
                                            "belief_marg_092": _posterior_rack_marginal(post_092, unseen, opp_rs),
                                            "unif_marg": _posterior_rack_marginal(None, unseen, opp_rs),
                                            "opp_hist_vec": _make_opp_hist_vector(opp_hist[mover]),
                                            "c0_locals": c0_top.astype(np.int32),
                                            "c0_q11_rank": q_rank_of_local[c0_top].astype(np.int32),
                                            "c0_as12_wp": c0_wp[:k_score].astype(np.float32),
                                            "c0_as12a_wp": as12a_wp.astype(np.float32),
                                            "c0_as10_wp": as10_wp.astype(np.float32),
                                            "s1_locals": s1_locs.astype(np.int32),
                                            "s1_as_wp": s1_as_wp.astype(np.float32),
                                            "s1_vleaf_b_s1": vleaf_b_s1_mean,
                                            "s1_vleaf_b_fresh": vleaf_b_fresh_mean,
                                            "s1_vleaf_u": vleaf_u_mean,
                                            "sub_idx": sub_idx.astype(np.int32),
                                            "s2_locals": s2_locs.astype(np.int32),
                                            "s2_as_wp": s2_as_wp.astype(np.float32),
                                            "s2_wp_a": s2_wp_a.astype(np.float32),
                                            "s2_wp_b": s2_wp_b.astype(np.float32),
                                            "s2_vleaf_a": vl_on_s2_a,
                                            "s2_vleaf_b": vl_on_s2_b,
                                            "s2_as10_wp": s2_as10_wp,
                                            "s2_unif_wp": s2_unif_wp,
                                            "s2_b092_wp": s2_b092_wp,
                                            "sub3": sub3,
                                            "s3_wp_a": s3_wp_a,
                                            "s3_wp_b": s3_wp_b,
                                            "ref_locals": ref_locs.astype(np.int32),
                                            "ref_true_a_mean": ref_true_a.mean(axis=1).astype(np.float32),
                                            "ref_true_b_mean": ref_true_b.mean(axis=1).astype(np.float32),
                                            "ref_belief_4ply_mean": ref_belief_4ply.mean(axis=1).astype(np.float32),
                                        }
                                        records.append(rec)
                                        counts[bname] += 1
                                        if is_late_b:
                                            late_sampled_in_game += 1
                                        else:
                                            mid_sampled_in_game += 1

                        # Step game with fast Z4a search trajectory (same AS12/CachedVLeaf/Belief v2/bag0-2)
                        act = srch_step.choose_move(
                            vec,
                            obs,
                            csr,
                            det_seed=_derived_seed("z4a", game_seed, ply),
                            opp_posterior=post_a,
                        )
                        has_prev[mover] = False
                        last_pub[mover] = None

                        lo_step = int(csr.move_offsets[0])
                        move_idx = lo_step + int(act)
                        pub_m = extract_public_opp_move(board_before, bag, csr, move_idx)
                        prev_vecs[opp].copy_slot_from(vec, 0, 0)
                        last_board[opp] = board_before.copy()
                        last_pub[opp] = pub_m
                        last_score[opp] = int(csr.score[move_idx])
                        last_spread[opp] = lead_now
                        has_prev[opp] = True
                        opp_hist[opp].append(
                            (
                                int(pub_m.move_type),
                                int(pub_m.tiles_played),
                                int(csr.score[move_idx]),
                                int(csr.is_bingo[move_idx]),
                                int(bag),
                                int(lead_now),
                            )
                        )
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_moves=False,
                            sort_by_equity=False,
                        )
                        mt_o = int(pub_m.move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        if mt_o == 0:
                            dr_o = min(int(pub_m.bag_before), int(pub_m.tiles_played))
                            kk_o = max(0, opp_rs_o - dr_o)
                        elif mt_o == 1:
                            kk_o = max(0, 7 - int(pub_m.tiles_played))
                        else:
                            kk_o = opp_rs_o
                        hist_trackers[opp].push(pub_m, last_score[opp], last_spread[opp], kk_o)
                        ply += 1
        finally:
            srch_ref.close()
            srch_as10_leaf.close()
            srch_step.close()
            srch_z4a.close()
            belief_092.close()
            belief_100.close()
            cv_eval.close()
            ro4_pol.close()
            as10_pol.close()
            as_pol.close()

    print(f"  [worker {wid:02d} gpu {gpu_id}] done: {len(records)} pos ({counts})", flush=True)
    return records


# ---------------------------------------------------------------------------
# Fast CPU Analysis (game-clustered bootstrap CIs, zero-leak CV)
# ---------------------------------------------------------------------------


def _game_cluster_ci(
    game_ids: np.ndarray, values: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Mean and game-clustered 95% bootstrap CI + SE."""
    if values.size == 0:
        return {"mean": 0.0, "se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n": 0, "n_games": 0}
    uniq_g, inv = np.unique(game_ids, return_inverse=True)
    n_g = int(uniq_g.size)
    g_sum = np.bincount(inv, weights=values, minlength=n_g).astype(np.float64)
    g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    mean_val = float(values.mean())
    if n_g < 2:
        return {
            "mean": mean_val,
            "se": 0.0,
            "ci95_lo": mean_val,
            "ci95_hi": mean_val,
            "n": int(values.size),
            "n_games": n_g,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    b_means = g_sum[idx].sum(axis=1) / np.maximum(g_cnt[idx].sum(axis=1), 1.0)
    se = float(b_means.std(ddof=1))
    lo, hi = float(np.percentile(b_means, 2.5)), float(np.percentile(b_means, 97.5))
    return {
        "mean": mean_val,
        "se": se,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "n": int(values.size),
        "n_games": n_g,
    }


def _shrink_replay(
    prior: np.ndarray,
    world_wp: np.ndarray,
    tau: float,
    *,
    var_floor_c: float = 0.01,
    se_floor: float = 0.005,
) -> np.ndarray:
    """Replay EB shrinkage on [M, R] world_wp with configurable variance floor."""
    M, R = world_wp.shape
    tau2 = float(tau) ** 2
    se_fl2 = float(se_floor) ** 2
    post = np.zeros((M,), dtype=np.float64)
    for k in range(1, M):
        diffs = world_wp[k] - world_wp[0]
        d_bar = float(diffs.mean())
        if tau2 <= 0.0:
            post[k] = d_bar
            continue
        s2 = max(float(diffs.var(ddof=1)) / R, float(var_floor_c) / R, se_fl2) if R > 1 else max(0.04, se_fl2)
        w = tau2 / (tau2 + s2)
        post[k] = w * d_bar + (1.0 - w) * float(prior[k] - prior[0])
    return post


def _run_analyze(bank_path: Path, out_json: Path) -> None:
    payload = torch.load(str(bank_path), map_location="cpu", weights_only=False)
    recs: list[dict[str, Any]] = payload["records"]
    print(f"Loaded {len(recs)} positions from {bank_path}", flush=True)

    tau_v1 = {"bag>=35": 0.0098, "bag_15_34": 0.0176, "bag_8_14": 0.0341, "bag_3_7": 0.0861}

    # ------------------------------------------------------------------
    # 1. Exact Belief-ON split-half tau(b) calibration + 9A offline kill-gate
    #    + 0.01/R floor audit + per-world V_leaf CV correlation + offline kappa
    # ------------------------------------------------------------------
    cal_report: dict[str, Any] = {}
    s2_pairs_all: list[dict[str, Any]] = []
    s3_pairs_all: list[dict[str, Any]] = []
    floor_bind_cnt = 0
    floor_tot_cnt = 0
    cv_corrs_mid: list[float] = []
    cv_r2_mid: list[float] = []

    for r in recs:
        bname = str(r["bucket"])
        gid = int(r["game_id"])
        bag = int(r["bag"])
        s2_a = r["s2_wp_a"].astype(np.float64)
        s2_b = r["s2_wp_b"].astype(np.float64)
        s2_as = r["s2_as_wp"].astype(np.float64)
        sub_idx = r["sub_idx"]
        M2, R2h = s2_a.shape

        # Compute mu_b anchors (both fresh and S1-reused) for midgame positions where V_leaf exists
        has_vl = r["s1_vleaf_b_fresh"] is not None and r["s1_vleaf_u"] is not None
        if has_vl:
            vl_bf = r["s1_vleaf_b_fresh"][sub_idx].astype(np.float64)
            vl_bs1 = r["s1_vleaf_b_s1"][sub_idx].astype(np.float64)
            vl_u = r["s1_vleaf_u"][sub_idx].astype(np.float64)
            shift_fresh = vl_bf - vl_u
            shift_s1 = vl_bs1 - vl_u
            mu_b_fresh = s2_as + shift_fresh
            mu_b_s1 = s2_as + shift_s1
        else:
            shift_fresh = np.zeros_like(s2_as)
            shift_s1 = np.zeros_like(s2_as)
            mu_b_fresh = s2_as.copy()
            mu_b_s1 = s2_as.copy()

        ref_4ply = r["ref_belief_4ply_mean"].astype(np.float64)
        # Per-world V_leaf control variate correlation on Stage-2 worlds
        if r["s2_vleaf_a"] is not None and r["s2_vleaf_b"] is not None:
            vl_s2 = np.concatenate([r["s2_vleaf_a"], r["s2_vleaf_b"]], axis=1).astype(np.float64)
            ro_s2 = np.concatenate([s2_a, s2_b], axis=1)
            for k in range(1, M2):
                dv = vl_s2[k] - vl_s2[0]
                dr = ro_s2[k] - ro_s2[0]
                if dv.std() > 1e-6 and dr.std() > 1e-6:
                    c_kr = float(np.corrcoef(dv, dr)[0, 1])
                    if np.isfinite(c_kr):
                        cv_corrs_mid.append(c_kr)
                        cv_r2_mid.append(c_kr * c_kr)

        for k in range(1, M2):
            da = s2_a[k] - s2_a[0]
            db = s2_b[k] - s2_b[0]
            d_full = np.concatenate([da, db])
            v_emp = float(d_full.var(ddof=1))
            floor_tot_cnt += 1
            if v_emp < 0.01:
                floor_bind_cnt += 1
            d_a = float(da.mean())
            d_b = float(db.mean())
            mu0 = float(s2_as[k] - s2_as[0])
            d_shift_f = float(shift_fresh[k] - shift_fresh[0])
            d_shift_s1 = float(shift_s1[k] - shift_s1[0])
            mu_bf = mu0 + d_shift_f
            mu_bs1 = mu0 + d_shift_s1
            d_4ply = float(ref_4ply[k] - ref_4ply[0])
            se2_half = 0.5 * (float(da.var(ddof=1)) + float(db.var(ddof=1))) / float(R2h)
            s2_pairs_all.append(
                {
                    "game_id": gid,
                    "bag": bag,
                    "bucket": bname,
                    "has_belief": bool(r["has_belief"]),
                    "has_vl": has_vl,
                    "d_a": d_a,
                    "d_b": d_b,
                    "d_4ply": d_4ply,
                    "mu0": mu0,
                    "d_shift_f": d_shift_f,
                    "d_shift_s1": d_shift_s1,
                    "mu_bf": mu_bf,
                    "mu_bs1": mu_bs1,
                    "cov_blind": (d_a - mu0) * (d_b - mu0),
                    "cov_mub_f": (d_a - mu_bf) * (d_b - mu_bf),
                    "cov_mub_s1": (d_a - mu_bs1) * (d_b - mu_bs1),
                    "cov_cross_4ply": (d_a - mu0) * (d_4ply - mu0),
                    "se2_half": se2_half,
                    "world_var": v_emp,
                }
            )

        if r["s3_wp_a"] is not None and r["s3_wp_b"] is not None and r["sub3"] is not None:
            sub3 = r["sub3"]
            s3_a = r["s3_wp_a"].astype(np.float64)
            s3_b = r["s3_wp_b"].astype(np.float64)
            s3_as = s2_as[sub3]
            s3_mub_f = mu_b_fresh[sub3]
            s3_4ply = ref_4ply[sub3]
            M3, R3h = s3_a.shape
            for k in range(1, M3):
                da = s3_a[k] - s3_a[0]
                db = s3_b[k] - s3_b[0]
                d_a = float(da.mean())
                d_b = float(db.mean())
                mu0 = float(s3_as[k] - s3_as[0])
                mu_bf = float(s3_mub_f[k] - s3_mub_f[0])
                d_4ply = float(s3_4ply[k] - s3_4ply[0])
                se2_half = 0.5 * (float(da.var(ddof=1)) + float(db.var(ddof=1))) / float(R3h)
                s3_pairs_all.append(
                    {
                        "game_id": gid,
                        "bag": bag,
                        "bucket": bname,
                        "has_belief": bool(r["has_belief"]),
                        "has_vl": has_vl,
                        "d_a": d_a,
                        "d_b": d_b,
                        "d_4ply": d_4ply,
                        "mu0": mu0,
                        "mu_bf": mu_bf,
                        "cov_blind": (d_a - mu0) * (d_b - mu0),
                        "cov_mub_f": (d_a - mu_bf) * (d_b - mu_bf),
                        "cov_cross_4ply": (d_a - mu0) * (d_4ply - mu0),
                        "se2_half": se2_half,
                    }
                )

    def _summarize_stage_tau(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        print(f"\n=== Belief-ON Split-Half tau(b) — {label} ===", flush=True)
        for bname, _, _ in BUCKETS:
            sub = [x for x in rows if x["bucket"] == bname]
            if not sub:
                continue
            gids = np.asarray([x["game_id"] for x in sub], dtype=np.int64)
            c_bl = np.asarray([x["cov_blind"] for x in sub], dtype=np.float64)
            c_mb = np.asarray([x["cov_mub_f"] for x in sub], dtype=np.float64)
            c_4p = np.asarray([x["cov_cross_4ply"] for x in sub], dtype=np.float64)
            diff_tau2 = c_mb - c_bl  # negative => mu_b reduces residual variance!
            st_bl = _game_cluster_ci(gids, c_bl, seed=101)
            st_mb = _game_cluster_ci(gids, c_mb, seed=102)
            st_df = _game_cluster_ci(gids, diff_tau2, seed=103)
            st_4p = _game_cluster_ci(gids, c_4p, seed=104)
            tau_bl = math.sqrt(max(0.0, st_bl["mean"]))
            tau_mb = math.sqrt(max(0.0, st_mb["mean"]))
            kappa_hat = st_4p["mean"] / st_bl["mean"] if st_bl["mean"] > 1e-8 else float("nan")
            # Bootstrap kappa ratio across games
            uniq_g, inv = np.unique(gids, return_inverse=True)
            rng_k = np.random.default_rng(105)
            n_g = int(uniq_g.size)
            g_bl = np.bincount(inv, weights=c_bl, minlength=n_g)
            g_4p = np.bincount(inv, weights=c_4p, minlength=n_g)
            b_idx = rng_k.integers(0, n_g, size=(2000, n_g))
            num = g_4p[b_idx].sum(axis=1)
            den = g_bl[b_idx].sum(axis=1)
            valid_k = den > 1e-8
            k_lo = float(np.percentile(num[valid_k] / den[valid_k], 2.5)) if np.any(valid_k) else float("nan")
            k_hi = float(np.percentile(num[valid_k] / den[valid_k], 97.5)) if np.any(valid_k) else float("nan")
            out[bname] = {
                "n_pairs": len(sub),
                "n_games": n_g,
                "tau_v1": tau_v1[bname],
                "tau_blind": tau_bl,
                "tau_blind_ci95": [
                    math.sqrt(max(0.0, st_bl["ci95_lo"])),
                    math.sqrt(max(0.0, st_bl["ci95_hi"])),
                ],
                "tau_mub_fresh": tau_mb,
                "tau_mub_fresh_ci95": [
                    math.sqrt(max(0.0, st_mb["ci95_lo"])),
                    math.sqrt(max(0.0, st_mb["ci95_hi"])),
                ],
                "delta_tau2_mub_minus_blind": st_df,
                "kappa_4ply_over_2ply": kappa_hat,
                "kappa_ci95": [k_lo, k_hi],
            }
            print(
                f"  {bname:10s} (n={len(sub):4d}, g={n_g:3d}): "
                f"v1={tau_v1[bname]:.4f} | blind={tau_bl:.4f} [{out[bname]['tau_blind_ci95'][0]:.4f},{out[bname]['tau_blind_ci95'][1]:.4f}] | "
                f"mu_b={tau_mb:.4f} (d_tau2={st_df['mean']:+.2e} [{st_df['ci95_lo']:+.2e},{st_df['ci95_hi']:+.2e}]) | "
                f"kappa={kappa_hat:.2f} [{k_lo:.2f},{k_hi:.2f}]",
                flush=True,
            )
        return out

    cal_report["stage2"] = _summarize_stage_tau(s2_pairs_all, "Stage 2 (as_ply2_k1 / late-EG)")
    cal_report["stage3"] = _summarize_stage_tau(s3_pairs_all, "Stage 3 (as_sym_de_ply2 / late-EG)")

    # Fitted shift slope gamma on midgame Stage-2 pairs: regress (d_b - mu0) on d_shift_f & d_shift_s1
    mid_s2 = [x for x in s2_pairs_all if x["has_vl"] and x["has_belief"]]
    slope_report: dict[str, Any] = {}
    if mid_s2:
        gids_m = np.asarray([x["game_id"] for x in mid_s2], dtype=np.int64)
        y_res = np.asarray([0.5 * (x["d_a"] + x["d_b"]) - x["mu0"] for x in mid_s2], dtype=np.float64)
        x_sf = np.asarray([x["d_shift_f"] for x in mid_s2], dtype=np.float64)
        x_s1 = np.asarray([x["d_shift_s1"] for x in mid_s2], dtype=np.float64)
        uniq_g, inv = np.unique(gids_m, return_inverse=True)
        n_g = int(uniq_g.size)
        rng_s = np.random.default_rng(202)

        def _boot_slope(xv: np.ndarray, yv: np.ndarray) -> dict[str, float]:
            g_xy = np.bincount(inv, weights=xv * yv, minlength=n_g)
            g_xx = np.bincount(inv, weights=xv * xv, minlength=n_g)
            g_yy = np.bincount(inv, weights=yv * yv, minlength=n_g)
            slope = float(g_xy.sum() / max(g_xx.sum(), 1e-12))
            corr = float(g_xy.sum() / math.sqrt(max(g_xx.sum() * g_yy.sum(), 1e-18)))
            idx = rng_s.integers(0, n_g, size=(2000, n_g))
            bs = g_xy[idx].sum(axis=1) / np.maximum(g_xx[idx].sum(axis=1), 1e-12)
            return {
                "slope": slope,
                "ci95_lo": float(np.percentile(bs, 2.5)),
                "ci95_hi": float(np.percentile(bs, 97.5)),
                "corr": corr,
                "std_x": float(xv.std()),
            }

        slope_report["fresh_vleaf_shift"] = _boot_slope(x_sf, y_res)
        slope_report["s1_reused_vleaf_shift"] = _boot_slope(x_s1, y_res)
        # Also check prior slope on mu0 itself (Fable anti-eyeballing check!)
        x_mu0 = np.asarray([x["mu0"] for x in mid_s2], dtype=np.float64)
        y_db = np.asarray([x["d_b"] for x in mid_s2], dtype=np.float64)
        slope_report["prior_mu0_slope_on_halfB"] = _boot_slope(x_mu0, y_db)
        print("\n=== 9A Offline Kill-Gate: V_leaf Shift Slopes & Per-World CV ===", flush=True)
        for k_s, v_s in slope_report.items():
            print(
                f"  {k_s:26s}: slope={v_s['slope']:.3f} [{v_s['ci95_lo']:.3f}, {v_s['ci95_hi']:.3f}] "
                f"| corr={v_s['corr']:.3f} | std(x)={v_s['std_x']:.4f}",
                flush=True,
            )

    floor_rate = floor_bind_cnt / max(floor_tot_cnt, 1)
    cv_summary = {
        "n_pairs": len(cv_corrs_mid),
        "mean_corr": float(np.mean(cv_corrs_mid)) if cv_corrs_mid else 0.0,
        "median_corr": float(np.median(cv_corrs_mid)) if cv_corrs_mid else 0.0,
        "mean_r2": float(np.mean(cv_r2_mid)) if cv_r2_mid else 0.0,
        "median_r2": float(np.median(cv_r2_mid)) if cv_r2_mid else 0.0,
    }
    print(
        f"  Per-world V_leaf CV corr (midgame S2): mean r={cv_summary['mean_corr']:.3f} "
        f"(median={cv_summary['median_corr']:.3f}, mean R^2={cv_summary['mean_r2']:.3f})",
        flush=True,
    )
    print(
        f"  0.01/R variance floor binding rate (S2 diffs): {floor_bind_cnt}/{floor_tot_cnt} = {100.0 * floor_rate:.1f}%",
        flush=True,
    )

    # Game-grouped 5-fold CV predictive MSE on Stage-2 half-B for shrinkage variants:
    # (1) v1 tau + 0.01/R floor, (2) v1 tau + NO 0.01/R floor,
    # (3) Belief-ON tau + 0.01/R floor, (4) Belief-ON tau + NO 0.01/R floor,
    # (5) mu_b_fresh + its tau + NO 0.01/R floor, (6) per-world V_leaf CV + NO 0.01/R floor
    uniq_games = np.unique(np.asarray([r["game_id"] for r in recs], dtype=np.int64))
    g_to_fold = {int(g): int(i % 5) for i, g in enumerate(uniq_games)}
    cv_mse_rows: dict[str, list[tuple[int, float]]] = {
        "v1_tau_floor01": [],
        "v1_tau_nofloor": [],
        "bel_tau_floor01": [],
        "bel_tau_nofloor": [],
        "mub_f_tau_nofloor": [],
        "raw_no_shrink": [],
    }
    for fold in range(5):
        train_p = [x for x in s2_pairs_all if g_to_fold[x["game_id"]] != fold]
        test_p = [x for x in s2_pairs_all if g_to_fold[x["game_id"]] == fold]
        tau_bl_f = {}
        tau_mb_f = {}
        for bname, _, _ in BUCKETS:
            tb = [x["cov_blind"] for x in train_p if x["bucket"] == bname]
            tm = [x["cov_mub_f"] for x in train_p if x["bucket"] == bname]
            tau_bl_f[bname] = math.sqrt(max(1e-8, float(np.mean(tb)))) if tb else tau_v1[bname]
            tau_mb_f[bname] = math.sqrt(max(1e-8, float(np.mean(tm)))) if tm else tau_v1[bname]
        for x in test_p:
            bn = x["bucket"]
            gid = x["game_id"]
            # Estimate half-A variance from world_var / R_half
            R_h = 128 if bn == "bag_3_7" else (80 if bn == "bag_8_14" else 192)
            s2_fl = max(x["world_var"] / R_h, 0.01 / R_h, 0.005**2)
            s2_no = max(x["world_var"] / R_h, 0.005**2)
            y_b = x["d_b"]

            def _pred(mu: float, t: float, s2v: float) -> float:
                w = (t * t) / (t * t + s2v)
                return w * x["d_a"] + (1.0 - w) * mu

            cv_mse_rows["v1_tau_floor01"].append((gid, (_pred(x["mu0"], tau_v1[bn], s2_fl) - y_b) ** 2))
            cv_mse_rows["v1_tau_nofloor"].append((gid, (_pred(x["mu0"], tau_v1[bn], s2_no) - y_b) ** 2))
            cv_mse_rows["bel_tau_floor01"].append((gid, (_pred(x["mu0"], tau_bl_f[bn], s2_fl) - y_b) ** 2))
            cv_mse_rows["bel_tau_nofloor"].append((gid, (_pred(x["mu0"], tau_bl_f[bn], s2_no) - y_b) ** 2))
            cv_mse_rows["mub_f_tau_nofloor"].append((gid, (_pred(x["mu_bf"], tau_mb_f[bn], s2_no) - y_b) ** 2))
            cv_mse_rows["raw_no_shrink"].append((gid, (x["d_a"] - y_b) ** 2))

    cv_mse_summary: dict[str, Any] = {}
    print("\n=== Game-Grouped 5-Fold CV Predictive MSE (Half-A -> Half-B, x1e4) ===", flush=True)
    base_arr = np.asarray([v for _, v in cv_mse_rows["v1_tau_floor01"]], dtype=np.float64)
    base_gids = np.asarray([g for g, _ in cv_mse_rows["v1_tau_floor01"]], dtype=np.int64)
    for k_m, vals in cv_mse_rows.items():
        arr = np.asarray([v for _, v in vals], dtype=np.float64)
        st = _game_cluster_ci(base_gids, arr * 1e4, seed=301)
        st_d = _game_cluster_ci(base_gids, (arr - base_arr) * 1e4, seed=302)
        cv_mse_summary[k_m] = {"mse_x1e4": st, "delta_vs_v1_x1e4": st_d}
        print(
            f"  {k_m:20s}: MSE={st['mean']:.3f} | delta vs v1_floor01 = "
            f"{st_d['mean']:+.3f} [{st_d['ci95_lo']:+.3f}, {st_d['ci95_hi']:+.3f}]",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Search-Error Decomposition on True-Rack Reference (Split A/B!)
    # ------------------------------------------------------------------
    # Use ref_true_a to pick best candidate in C_ref, score ALL arms on independent ref_true_b!
    arm_names = [
        "Oracle_RefTrue_A",
        "AS10_single_C0",
        "AS12a_single_C0",
        "AS12_ens3TTA_C0",
        "AS12_ens3TTA_Qtop24",
        "Best_in_S2_surv",
        "Z4a_full_v1tau",
        "Z4a_nofloor01",
        "Z4a_BelTau_nofloor",
        "Z4a_MuB_fresh",
        "Z4a_VLeaf_CV_S2",
        "Z4a_S2_only_AS12",
        "Z4a_S2_only_AS10_leaf",
        "Z4a_S2_BeliefOFF",
        "Z4a_S2_Belief092",
        "Ref_Belief_4ply_S2",
    ]
    arm_vals: dict[str, list[tuple[int, str, float]]] = {a: [] for a in arm_names}

    # Global Belief-ON stage-2/3 taus from full bank (diagnostic; CV already verified above)
    tau_bl_s2 = {bn: cal_report["stage2"][bn]["tau_blind"] for bn, _, _ in BUCKETS if bn in cal_report["stage2"]}
    tau_mb_s2 = {bn: cal_report["stage2"][bn]["tau_mub_fresh"] for bn, _, _ in BUCKETS if bn in cal_report["stage2"]}
    tau_bl_s3 = {
        bn: cal_report["stage3"][bn]["tau_blind"] if bn in cal_report["stage3"] else tau_bl_s2[bn]
        for bn, _, _ in BUCKETS
        if bn in tau_bl_s2
    }
    tau_mb_s3 = {
        bn: cal_report["stage3"][bn]["tau_mub_fresh"] if bn in cal_report["stage3"] else tau_mb_s2[bn]
        for bn, _, _ in BUCKETS
        if bn in tau_mb_s2
    }

    for r in recs:
        gid = int(r["game_id"])
        bn = str(r["bucket"])
        bag = int(r["bag"])
        ref_locs = r["ref_locals"]
        ref_a = r["ref_true_a_mean"].astype(np.float64)
        ref_b = r["ref_true_b_mean"].astype(np.float64)
        loc_to_ref = {int(l): i for i, l in enumerate(ref_locs)}

        def _score_loc(loc_id: int) -> float:
            idx = loc_to_ref.get(int(loc_id))
            return float(ref_b[idx]) if idx is not None else float("nan")

        # Oracle ceiling (selected on ref_true_a, evaluated on independent ref_true_b -> zero optimism!)
        arm_vals["Oracle_RefTrue_A"].append((gid, bn, float(ref_b[int(np.argmax(ref_a))])))

        # Static single-pass arms (restricted to candidates inside ref_locs for exact fairness,
        # note top-6 AS12, top-2 AS10, and top out-of-Q24 are all inside ref_locs!)
        c0_locs = r["c0_locals"]
        c0_qrank = r["c0_q11_rank"]
        c0_as12 = r["c0_as12_wp"]
        c0_as12a = r["c0_as12a_wp"]
        c0_as10 = r["c0_as10_wp"]
        arm_vals["AS10_single_C0"].append((gid, bn, _score_loc(int(c0_locs[int(np.argmax(c0_as10))]))))
        arm_vals["AS12a_single_C0"].append((gid, bn, _score_loc(int(c0_locs[int(np.argmax(c0_as12a))]))))
        arm_vals["AS12_ens3TTA_C0"].append((gid, bn, _score_loc(int(c0_locs[int(np.argmax(c0_as12))]))))
        in24 = np.flatnonzero(c0_qrank < 24) if bag > 7 else np.arange(c0_locs.size)
        if in24.size == 0:
            in24 = np.arange(c0_locs.size)
        arm_vals["AS12_ens3TTA_Qtop24"].append(
            (gid, bn, _score_loc(int(c0_locs[int(in24[int(np.argmax(c0_as12[in24]))])])))
        )

        # Stage-2 survivor oracle (measures Stage-1 pruning loss!)
        s2_locs = r["s2_locals"]
        s2_ref_a = np.asarray([ref_a[loc_to_ref[int(l)]] for l in s2_locs], dtype=np.float64)
        s2_ref_b = np.asarray([ref_b[loc_to_ref[int(l)]] for l in s2_locs], dtype=np.float64)
        arm_vals["Best_in_S2_surv"].append((gid, bn, float(s2_ref_b[int(np.argmax(s2_ref_a))])))

        s2_as = r["s2_as_wp"].astype(np.float64)
        s2_full = np.concatenate([r["s2_wp_a"], r["s2_wp_b"]], axis=1).astype(np.float64)
        sub_idx = r["sub_idx"]
        has_vl = r["s1_vleaf_b_fresh"] is not None and r["s1_vleaf_u"] is not None
        mu_bf = (
            s2_as + (r["s1_vleaf_b_fresh"][sub_idx] - r["s1_vleaf_u"][sub_idx]).astype(np.float64)
            if has_vl
            else s2_as.copy()
        )

        def _pick_z4a(prior_s2: np.ndarray, t2: float, t3: float, vfl: float) -> float:
            p2 = _shrink_replay(prior_s2, s2_full, t2, var_floor_c=vfl)
            if r["s3_wp_a"] is not None and r["sub3"] is not None:
                sub3 = r["sub3"]
                s3_full = np.concatenate([r["s3_wp_a"], r["s3_wp_b"]], axis=1).astype(np.float64)
                # Note: on bag 8..14 Z4a pools Stage 2 into Stage 3; on midgame Stage 3 is fresh
                if bag <= 14:
                    ev3 = np.concatenate([s2_full[sub3], s3_full], axis=1)
                else:
                    ev3 = s3_full
                p3 = _shrink_replay(prior_s2[sub3], ev3, t3, var_floor_c=vfl)
                w3 = int(np.argmax(p3))
                return float(s2_ref_b[int(sub3[w3])])
            return float(s2_ref_b[int(np.argmax(p2))])

        arm_vals["Z4a_full_v1tau"].append((gid, bn, _pick_z4a(s2_as, tau_v1[bn], tau_v1[bn], 0.01)))
        arm_vals["Z4a_nofloor01"].append((gid, bn, _pick_z4a(s2_as, tau_v1[bn], tau_v1[bn], 0.0)))
        arm_vals["Z4a_BelTau_nofloor"].append(
            (gid, bn, _pick_z4a(s2_as, tau_bl_s2[bn], tau_bl_s3[bn], 0.0))
        )
        arm_vals["Z4a_MuB_fresh"].append(
            (gid, bn, _pick_z4a(mu_bf, tau_mb_s2[bn], tau_mb_s3[bn], 0.0))
        )

        # Cross-fitted per-world V_leaf control variate on Stage 2 (midgame only; falls back to Z4a_BelTau late)
        if r["s2_vleaf_a"] is not None and r["s2_vleaf_b"] is not None and has_vl:
            vl_s2 = np.concatenate([r["s2_vleaf_a"], r["s2_vleaf_b"]], axis=1).astype(np.float64)
            M2, R2 = s2_full.shape
            cv_wp = np.zeros_like(s2_full)
            cv_wp[0] = s2_full[0]
            # Cross-fit beta on the two halves (fit beta on half A, apply to half B and vice versa!)
            half = R2 // 2
            vl_pop = r["s1_vleaf_b_fresh"][sub_idx].astype(np.float64)
            for k in range(1, M2):
                dr_a = s2_full[k, :half] - s2_full[0, :half]
                dv_a = vl_s2[k, :half] - vl_s2[0, :half]
                dr_b = s2_full[k, half:] - s2_full[0, half:]
                dv_b = vl_s2[k, half:] - vl_s2[0, half:]
                beta_a = float(np.cov(dr_a, dv_a)[0, 1] / max(float(dv_a.var(ddof=1)), 1e-8))
                beta_b = float(np.cov(dr_b, dv_b)[0, 1] / max(float(dv_b.var(ddof=1)), 1e-8))
                beta_a = float(np.clip(beta_a, 0.0, 1.5))
                beta_b = float(np.clip(beta_b, 0.0, 1.5))
                mu_dv = float(vl_pop[k] - vl_pop[0])
                adj_a = dr_a - beta_b * (dv_a - mu_dv)
                adj_b = dr_b - beta_a * (dv_b - mu_dv)
                cv_wp[k] = cv_wp[0] + np.concatenate([adj_a, adj_b])
            p_cv = _shrink_replay(mu_bf, cv_wp, tau_mb_s2[bn], var_floor_c=0.0)
            arm_vals["Z4a_VLeaf_CV_S2"].append((gid, bn, float(s2_ref_b[int(np.argmax(p_cv))])))
        else:
            arm_vals["Z4a_VLeaf_CV_S2"].append(arm_vals["Z4a_MuB_fresh"][-1])

        # Stage-2 single-half paired comparisons (192w each, exact same seeds!)
        p_s2_a = _shrink_replay(s2_as, r["s2_wp_a"].astype(np.float64), tau_v1[bn], var_floor_c=0.01)
        arm_vals["Z4a_S2_only_AS12"].append((gid, bn, float(s2_ref_b[int(np.argmax(p_s2_a))])))
        if r["s2_as10_wp"] is not None:
            p_s2_10 = _shrink_replay(s2_as, r["s2_as10_wp"].astype(np.float64), tau_v1[bn], var_floor_c=0.01)
            arm_vals["Z4a_S2_only_AS10_leaf"].append((gid, bn, float(s2_ref_b[int(np.argmax(p_s2_10))])))
        else:
            arm_vals["Z4a_S2_only_AS10_leaf"].append((gid, bn, float(s2_ref_b[int(np.argmax(p_s2_a))])))
        p_s2_u = _shrink_replay(s2_as, r["s2_unif_wp"].astype(np.float64), tau_v1[bn], var_floor_c=0.01)
        arm_vals["Z4a_S2_BeliefOFF"].append((gid, bn, float(s2_ref_b[int(np.argmax(p_s2_u))])))
        p_s2_92 = _shrink_replay(s2_as, r["s2_b092_wp"].astype(np.float64), tau_v1[bn], var_floor_c=0.01)
        arm_vals["Z4a_S2_Belief092"].append((gid, bn, float(s2_ref_b[int(np.argmax(p_s2_92))])))
        arm_vals["Ref_Belief_4ply_S2"].append(
            (gid, bn, float(s2_ref_b[int(np.argmax(r["ref_belief_4ply_mean"]))]))
        )

    decomp_report: dict[str, Any] = {"overall": {}, "by_bucket": {}}
    oracle_all = np.asarray([v for _, _, v in arm_vals["Oracle_RefTrue_A"]], dtype=np.float64)
    z4a_all = np.asarray([v for _, _, v in arm_vals["Z4a_full_v1tau"]], dtype=np.float64)
    gids_all = np.asarray([g for g, _, _ in arm_vals["Z4a_full_v1tau"]], dtype=np.int64)
    buckets_all = [b for _, b, _ in arm_vals["Z4a_full_v1tau"]]

    print("\n=== Search-Error Decomposition (True-Rack 4-ply/EG Ref-B, pp WP) ===", flush=True)
    for name in arm_names:
        arr = np.asarray([v for _, _, v in arm_vals[name]], dtype=np.float64)
        valid = np.isfinite(arr)
        reg = (oracle_all[valid] - arr[valid]) * 100.0
        dvz = (arr[valid] - z4a_all[valid]) * 100.0
        st_reg = _game_cluster_ci(gids_all[valid], reg, seed=401)
        st_dvz = _game_cluster_ci(gids_all[valid], dvz, seed=402)
        decomp_report["overall"][name] = {"regret_pp": st_reg, "delta_vs_z4a_pp": st_dvz}
        print(
            f"  {name:24s}: regret={st_reg['mean']:6.3f} pp [{st_reg['ci95_lo']:5.3f},{st_reg['ci95_hi']:5.3f}] | "
            f"vs Z4a = {st_dvz['mean']:+6.3f} pp [{st_dvz['ci95_lo']:+6.3f},{st_dvz['ci95_hi']:+6.3f}]",
            flush=True,
        )

    for bname, _, _ in BUCKETS:
        bmask = np.asarray([b == bname for b in buckets_all], dtype=bool)
        if not np.any(bmask):
            continue
        decomp_report["by_bucket"][bname] = {}
        print(f"\n  --- Bucket {bname} (n={int(bmask.sum())}) ---", flush=True)
        for name in (
            "AS10_single_C0",
            "AS12a_single_C0",
            "AS12_ens3TTA_C0",
            "AS12_ens3TTA_Qtop24",
            "Best_in_S2_surv",
            "Z4a_full_v1tau",
            "Z4a_nofloor01",
            "Z4a_BelTau_nofloor",
            "Z4a_MuB_fresh",
            "Z4a_VLeaf_CV_S2",
            "Z4a_S2_only_AS12",
            "Z4a_S2_only_AS10_leaf",
            "Z4a_S2_BeliefOFF",
            "Z4a_S2_Belief092",
            "Ref_Belief_4ply_S2",
        ):
            arr = np.asarray([v for _, _, v in arm_vals[name]], dtype=np.float64)
            m = bmask & np.isfinite(arr)
            reg = (oracle_all[m] - arr[m]) * 100.0
            dvz = (arr[m] - z4a_all[m]) * 100.0
            st_reg = _game_cluster_ci(gids_all[m], reg, seed=410)
            st_dvz = _game_cluster_ci(gids_all[m], dvz, seed=411)
            decomp_report["by_bucket"][bname][name] = {"regret_pp": st_reg, "delta_vs_z4a_pp": st_dvz}
            print(
                f"    {name:22s}: regret={st_reg['mean']:6.3f} pp | vs Z4a={st_dvz['mean']:+6.3f} "
                f"[{st_dvz['ci95_lo']:+6.3f},{st_dvz['ci95_hi']:+6.3f}]",
                flush=True,
            )

    # ------------------------------------------------------------------
    # 3. Belief Marginal Quality (v2 @ 1.00 vs v2 @ 0.92 vs Uniform)
    # ------------------------------------------------------------------
    bm_recs = [r for r in recs if r["has_belief"]]
    belief_marg_report: dict[str, Any] = {}
    if bm_recs:
        g_bm = np.asarray([r["game_id"] for r in bm_recs], dtype=np.int64)
        l2_u = np.asarray([float(np.sum((r["true_opp_rack"] - r["unif_marg"]) ** 2)) for r in bm_recs])
        l2_100 = np.asarray([float(np.sum((r["true_opp_rack"] - r["belief_marg_100"]) ** 2)) for r in bm_recs])
        l2_092 = np.asarray([float(np.sum((r["true_opp_rack"] - r["belief_marg_092"]) ** 2)) for r in bm_recs])
        belief_marg_report = {
            "n": len(bm_recs),
            "unif_l2": _game_cluster_ci(g_bm, l2_u, seed=501),
            "v2_100_l2": _game_cluster_ci(g_bm, l2_100, seed=502),
            "v2_092_l2": _game_cluster_ci(g_bm, l2_092, seed=503),
            "delta_092_minus_100": _game_cluster_ci(g_bm, l2_092 - l2_100, seed=504),
            "mean_ess_100": float(np.mean([r["belief_ess_100"] for r in bm_recs])),
            "mean_ess_092": float(np.mean([r["belief_ess_092"] for r in bm_recs])),
        }
        print("\n=== Belief Rack Marginal L2 Error vs True Hidden Rack ===", flush=True)
        print(
            f"  Unif={belief_marg_report['unif_l2']['mean']:.4f} | "
            f"v2@1.00={belief_marg_report['v2_100_l2']['mean']:.4f} (ESS={belief_marg_report['mean_ess_100']:.1f}) | "
            f"v2@0.92={belief_marg_report['v2_092_l2']['mean']:.4f} (ESS={belief_marg_report['mean_ess_092']:.1f}) | "
            f"0.92-1.00={belief_marg_report['delta_092_minus_100']['mean']:+.4f} "
            f"[{belief_marg_report['delta_092_minus_100']['ci95_lo']:+.4f},{belief_marg_report['delta_092_minus_100']['ci95_hi']:+.4f}]",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Non-Circular Public-History Probe (H0/H1/H2/H3 on True-Rack Residual!)
    #    Target: y = (ref_true_mean[best_non0] - ref_true_mean[0]) - (AS12[best_non0] - AS12[0])
    #    on top-2 AS12 candidates — strictly non-circular (no belief in target!).
    # ------------------------------------------------------------------
    probe_report: dict[str, Any] = {}
    p_rows = []
    for r in bm_recs:
        c0_locs = r["c0_locals"]
        c0_as = r["c0_as12_wp"]
        ref_locs = r["ref_locals"]
        ref_mean = 0.5 * (r["ref_true_a_mean"] + r["ref_true_b_mean"])
        l2r = {int(l): i for i, l in enumerate(ref_locs)}
        if c0_locs.size < 2:
            continue
        i0, i1 = l2r.get(int(c0_locs[0])), l2r.get(int(c0_locs[1]))
        if i0 is None or i1 is None:
            continue
        y_res = float((ref_mean[i1] - ref_mean[i0]) - (c0_as[1] - c0_as[0]))
        f_base = np.array(
            [
                float(r["bag"]) / 86.0,
                float(r["lead"]) / 100.0,
                float(c0_as[0]),
                float(c0_as[1] - c0_as[0]),
            ],
            dtype=np.float64,
        )
        f_hist = r["opp_hist_vec"].astype(np.float64)
        f_bmarg = (r["belief_marg_100"] - r["unif_marg"]).astype(np.float64)
        p_rows.append((int(r["game_id"]), y_res, f_base, f_hist, f_bmarg))

    if len(p_rows) >= 50:
        g_p = np.asarray([x[0] for x in p_rows], dtype=np.int64)
        y_p = np.asarray([x[1] for x in p_rows], dtype=np.float64)
        X_base = np.stack([x[2] for x in p_rows], axis=0)
        X_hist = np.stack([x[3] for x in p_rows], axis=0)
        X_bm = np.stack([x[4] for x in p_rows], axis=0)
        rng_shuf = np.random.default_rng(601)
        X_hist_shuf = X_hist[rng_shuf.permutation(X_hist.shape[0])]

        ug_p = np.unique(g_p)
        gf_p = {int(g): int(i % 5) for i, g in enumerate(ug_p)}
        folds_p = np.asarray([gf_p[int(g)] for g in g_p], dtype=np.int32)

        def _ridge_cv(X: np.ndarray, lam: float = 10.0) -> np.ndarray:
            preds = np.zeros_like(y_p)
            for f in range(5):
                tr = folds_p != f
                te = folds_p == f
                Xtr = np.hstack([np.ones((int(tr.sum()), 1)), X[tr]])
                Xte = np.hstack([np.ones((int(te.sum()), 1)), X[te]])
                mu_x = Xtr[:, 1:].mean(axis=0, keepdims=True)
                sd_x = np.maximum(Xtr[:, 1:].std(axis=0, keepdims=True), 1e-6)
                Xtr[:, 1:] = (Xtr[:, 1:] - mu_x) / sd_x
                Xte[:, 1:] = (Xte[:, 1:] - mu_x) / sd_x
                reg = np.eye(Xtr.shape[1]) * lam
                reg[0, 0] = 0.0
                w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ y_p[tr])
                preds[te] = Xte @ w
            return (preds - y_p) ** 2

        arms_probe = {
            "H0_AS_base_only": X_base,
            "H1_AS_plus_RawPublicHist": np.hstack([X_base, X_hist]),
            "H1_shuf_neg_control": np.hstack([X_base, X_hist_shuf]),
            "H2_AS_plus_BeliefMarg": np.hstack([X_base, X_bm]),
            "H3_AS_plus_Hist_and_Belief": np.hstack([X_base, X_hist, X_bm]),
        }
        e0 = _ridge_cv(arms_probe["H0_AS_base_only"])
        print("\n=== Non-Circular Public-History Probe (5-Fold Game-Grouped CV MSE x1e4) ===", flush=True)
        for pn, Xp in arms_probe.items():
            ep = _ridge_cv(Xp)
            st = _game_cluster_ci(g_p, ep * 1e4, seed=610)
            std = _game_cluster_ci(g_p, (ep - e0) * 1e4, seed=611)
            probe_report[pn] = {"mse_x1e4": st, "delta_vs_H0_x1e4": std}
            print(
                f"  {pn:28s}: MSE={st['mean']:.3f} | vs H0={std['mean']:+.3f} "
                f"[{std['ci95_lo']:+.3f},{std['ci95_hi']:+.3f}]",
                flush=True,
            )

    full_report = {
        "bank_path": str(bank_path),
        "n_positions": len(recs),
        "n_games": int(uniq_games.size),
        "tau_calibration": cal_report,
        "vleaf_shift_slopes": slope_report,
        "per_world_vleaf_cv": cv_summary,
        "var_floor_001_bind_rate": floor_rate,
        "cv_predictive_mse": cv_mse_summary,
        "search_error_decomposition": decomp_report,
        "belief_marginal_quality": belief_marg_report,
        "public_history_probe": probe_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(full_report, indent=2) + "\n")
    print(f"\nWrote full Rung 9 Step 9.0 audit report -> {out_json}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rung 9 Step 9.0 Frozen Position Bank & Trace Audit")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--positions-per-bucket", type=int, default=256)
    pc.add_argument("--r-ref-half", type=int, default=64)
    pc.add_argument("--seed-offset", type=int, default=20_000)
    pc.add_argument("--workers", type=int, default=64)
    pc.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    pc.add_argument("--compile", action="store_true")
    pc.add_argument("--out", required=True)

    pa = sub.add_parser("analyze")
    pa.add_argument("--bank", required=True)
    pa.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.cmd == "analyze":
        _run_analyze(Path(args.bank), Path(args.out))
        return 0

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    per_w = max(1, (int(args.positions_per_bucket) + int(args.workers) - 1) // int(args.workers))
    cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "per_bucket": per_w,
            "seed_offset": int(args.seed_offset),
            "r_ref_half": int(args.r_ref_half),
            "compile": bool(args.compile),
        }
        for w in range(int(args.workers))
    ]
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=int(args.workers)) as pool:
        chunks = pool.map(_worker_collect, cfgs)
    all_recs = [rec for ch in chunks for rec in ch]
    elapsed = time.perf_counter() - t0

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(elapsed, 1),
            "args": vars(args),
            "records": all_recs,
        },
        str(out_p),
    )
    by_b = {bn: sum(1 for r in all_recs if r["bucket"] == bn) for bn, _, _ in BUCKETS}
    print(f"Collected {len(all_recs)} positions in {elapsed:.1f}s -> {out_p} ({by_b})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
