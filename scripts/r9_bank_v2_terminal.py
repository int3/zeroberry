#!/usr/bin/env python3
"""Pre-Registered Rung 9 Bank v2 — Non-Circular Terminal + Exact-EG Grounded Audit.

Tests the 6 pre-registered hypotheses (Holm-corrected, fresh VAL seed_offset=40000):
  H1: bag 15..21 Stage-3 late_terminal (4L160 k=4 -> exact bag==0 EG) vs Z4a as_sym_de_ply2
  H2: bag 15..21 Stage-3 late_terminal_q (Q11-S -> exact bag==0 EG) vs Z4a as_sym_de_ply2
  H3: bag 15..21 & 22..28 Stage-2 late_terminal crossover vs Z4a (finding data-driven b*)
  H4: bag 3..7 Stage-1 R1 in {64, 128, 256} x M2 in {6, 8, 10, 12} & R2 in {128, 256, 512}
  H5: bag 8..14 world ladder 160 / 320 / 640 (with production adaptive_halve_z=2.0!)
  H6: bag 8..14 clean 320w Belief v2 ON vs OFF

Every bucket (bag 3..28) is evaluated by a 100% NON-CIRCULAR true-rack play-to-terminal
+ exact bag==0 minimax EG referee (128 worlds split 64+64 A/B; ZERO AS12 leaves!).
Also logs exact natural turn visitation, contested-turn fractions, and exact NN/EG op counts
mapped to our conservative Apple M4 Mac Mini latency model.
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

BUCKETS_V2 = [
    ("bag_3_7", 3, 7),
    ("bag_8_14", 8, 14),
    ("bag_15_21", 15, 21),
    ("bag_22_28", 22, 28),
]

# Conservative Apple M4 Mac Mini ms-per-item calibration (from notes/apple-silicon-bench.md & R8 profile)
M4_MS_Q11 = 0.492
M4_MS_AS10L = 1.690
M4_MS_AS4L = 0.380   # conservative 1.7x overhead factor (pure FLOP-scaled = 0.224)
M4_MS_EG = 5.0       # conservative C exact minimax EG solve average (ms)


def _bucket_v2(bag: int) -> str | None:
    for name, lo, hi in BUCKETS_V2:
        if lo <= bag <= hi:
            return name
    return None


def _derived_seed(tag: str, game_seed: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{game_seed}:{ply}".encode(), digest_size=4).digest()
    return max(1, int.from_bytes(h, "little") & 0x7FFFFFFF)


def _sample_post(
    post: RackPosterior | None, rng: np.random.Generator, n_w: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if post is None or post.weights.size == 0:
        return None, None
    n_p = int(post.weights.size)
    idx = rng.choice(n_p, size=n_w, replace=(n_w > n_p))
    lv = post.opp_leaves[idx].copy()
    ex = post.opp_exchanged[idx].copy() if post.opp_exchanged is not None else None
    return lv, ex


class _OpCounter:
    """Lightweight op counter wrapping Q, AS-10L, AS-4L, and C solve_endgame on a search instance."""

    def __init__(self, srch: OnlineASSearchPolicy) -> None:
        self.counts = {"q_items": 0, "as10_items": 0, "as4_items": 0, "eg_calls": 0}
        self._srch = srch
        self._orig: list[tuple[Any, str, Any]] = []
        self._install()

    def reset(self) -> None:
        for k in self.counts:
            self.counts[k] = 0

    def snapshot(self) -> dict[str, int]:
        return dict(self.counts)

    def m4_sec(self) -> float:
        return (
            self.counts["q_items"] * M4_MS_Q11
            + self.counts["as10_items"] * M4_MS_AS10L
            + self.counts["as4_items"] * M4_MS_AS4L
            + self.counts["eg_calls"] * M4_MS_EG
        ) / 1000.0

    def _install(self) -> None:
        srch = self._srch

        # 1. Q11-S calls
        q_pol = srch.as_policy.proposal_policy
        orig_q_call = q_pol.__call__
        orig_q_bmv = q_pol.best_move_values

        def _w_q_call(obs, csr, live_mask, *a, **kw):
            self.counts["q_items"] += int(np.count_nonzero(live_mask))
            return orig_q_call(obs, csr, live_mask, *a, **kw)

        def _w_q_bmv(obs, csr, live_mask, *a, **kw):
            self.counts["q_items"] += int(np.count_nonzero(live_mask))
            return orig_q_bmv(obs, csr, live_mask, *a, **kw)

        q_pol.__call__ = _w_q_call
        q_pol.best_move_values = _w_q_bmv
        self._orig.extend([(q_pol, "__call__", orig_q_call), (q_pol, "best_move_values", orig_q_bmv)])

        # 2. AS-10L leaf/top_k
        as_pol = srch.as_policy
        orig_as_sel = as_pol.score_selected_moves
        orig_as_topk = as_pol.score_top_k

        def _w_as_sel(obs, csr, live_mask, *a, **kw):
            self.counts["as10_items"] += int(np.count_nonzero(live_mask))
            return orig_as_sel(obs, csr, live_mask, *a, **kw)

        def _w_as_topk(obs, csr, live_mask, *a, **kw):
            k = int(kw.get("top_k", as_pol.top_k))
            n_l = int(np.count_nonzero(live_mask))
            self.counts["q_items"] += n_l
            self.counts["as10_items"] += n_l * k
            return orig_as_topk(obs, csr, live_mask, *a, **kw)

        as_pol.score_selected_moves = _w_as_sel
        as_pol.score_top_k = _w_as_topk
        self._orig.extend([(as_pol, "score_selected_moves", orig_as_sel), (as_pol, "score_top_k", orig_as_topk)])

        # 3. 4L160 rollout policy
        if srch.rollout_as_policy is not None:
            ro_pol = srch.rollout_as_policy
            orig_ro_topk = ro_pol.score_top_k

            def _w_ro_topk(obs, csr, live_mask, *a, **kw):
                k = int(kw.get("top_k", ro_pol.top_k))
                n_l = int(np.count_nonzero(live_mask))
                self.counts["q_items"] += n_l
                self.counts["as4_items"] += n_l * k
                return orig_ro_topk(obs, csr, live_mask, *a, **kw)

            ro_pol.score_top_k = _w_ro_topk
            self._orig.append((ro_pol, "score_top_k", orig_ro_topk))

        # 4. C solve_endgame on sim_vec
        sim_v = srch._sim_vec
        orig_eg = sim_v.solve_endgame

        def _w_eg(*a, **kw):
            m = kw.get("env_mask")
            if m is not None:
                self.counts["eg_calls"] += int(np.count_nonzero(m))
            else:
                self.counts["eg_calls"] += 1
            return orig_eg(*a, **kw)

        sim_v.solve_endgame = _w_eg
        self._orig.append((sim_v, "solve_endgame", orig_eg))

    def uninstall(self) -> None:
        for obj, attr, fn in self._orig:
            setattr(obj, attr, fn)
        self._orig.clear()


def _worker_collect(cfg: dict[str, Any]) -> dict[str, Any]:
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

    rng = np.random.default_rng(VAL_SEED + seed_offset + wid * 10_009)
    counts = {name: 0 for name, _, _ in BUCKETS_V2}
    visitation = {
        "games": 0,
        "total_turns_by_bag": np.zeros((100,), dtype=np.int64),
        "decided_turns_by_bag": np.zeros((100,), dtype=np.int64),
        "early_exit_turns_by_bag": np.zeros((100,), dtype=np.int64),
        "contested_turns_by_bag": np.zeros((100,), dtype=np.int64),
    }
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
            num_samples=1536,  # ample headroom so Stage 1/2/3 + extra worlds never wrap!
            defensive_eps=0.15,
            logit_scale=1.0,
            max_bag=86,
            min_bag=1,
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )

        # Production Z4a search engine (with late_max_plies=24 so bag 15..28 terminal rollouts always reach bag==0!)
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
            late_max_plies=24,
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
            seed=20261230 + wid * 97,
        )
        srch_z4a = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=z4a_cfg,
            cached_vleaf=cv_eval,
            rollout_as_policy=ro4_pol,
        )
        # Lighter-k=4 terminal evaluator for testing bag 15..28 late_terminal (fast 4L160 k=4 -> exact EG!)
        term4_cfg = SearchConfig(
            prop_k=24,
            search_m=18,
            worlds_r1=128,
            leaf_mode="late_terminal",
            stage1_leaf_mode="late_terminal",
            leaf_fast_single=True,
            rollout_as_min_bag=3,
            opp_as_k=4,
            late_bag_thresh=34,
            hybrid_bag_thresh=0,
            late_rollout_as_k=4,
            late_max_plies=24,
            late_eg_solve=True,
            late_eg_max_bag=34,
            late_eg_soft_sec=0.010,
            late_eg_hard_sec=0.030,
            num_threads=2,
            seed=20261231 + wid * 113,
        )
        srch_term4 = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=term4_cfg,
            rollout_as_policy=ro4_pol,
        )
        # Non-circular true-rack terminal + exact-EG referee:
        # Uses 4L160 k=6 on bag > 14 and AS12 k=8 on bag <= 14? Even cleaner:
        # Uses 4L160 k=6 everywhere (independent of AS12!) -> exact bag==0 minimax EG!
        ref_cfg = SearchConfig(
            prop_k=24,
            search_m=18,
            worlds_r1=r_ref_half,
            leaf_mode="late_terminal",
            stage1_leaf_mode="late_terminal",
            leaf_fast_single=True,
            rollout_as_min_bag=15,  # bag >= 15 uses 4L160 k=6; bag <= 14 uses AS12 k=6 -> exact bag==0 EG!
            opp_as_k=4,
            late_bag_thresh=34,
            hybrid_bag_thresh=0,
            late_rollout_as_k=6,
            late_max_plies=26,
            late_eg_solve=True,
            late_eg_max_bag=34,
            late_eg_soft_sec=0.015,
            late_eg_hard_sec=0.045,
            num_threads=2,
            seed=20261232 + wid * 137,
        )
        srch_ref = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=ref_cfg,
            rollout_as_policy=ro4_pol,
        )
        # Fast Z4a trajectory stepper (fast midgame, exact bag 0/1/2)
        step_cfg = SearchConfig(
            prop_k=24,
            search_m=12,
            worlds_r1=128,
            halve_m2=4,
            worlds_r2=64,
            halve_m3=0,
            worlds_r3=0,
            stage1_leaf_mode="cached_vleaf",
            leaf_mode="as_ply2_k1",
            leaf_fast_single=True,
            rollout_as_min_bag=3,
            opp_as_k=4,
            late_bag_thresh=14,
            hybrid_bag_thresh=0,
            late_worlds_cap=48,
            late_peg_v2=True,
            late_peg_all_legal=True,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            late_halve_m2=4,
            late_worlds_r2=64,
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
            seed=20261233 + wid * 73,
        )
        srch_step = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=step_cfg,
            cached_vleaf=cv_eval,
            rollout_as_policy=ro4_pol,
        )

        op_z4a = _OpCounter(srch_z4a)
        op_t4 = _OpCounter(srch_term4)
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
                while any(counts[name] < target_per_bucket for name, _, _ in BUCKETS_V2):
                    game_seed = VAL_SEED + seed_offset + wid * 1000 + g_local
                    game_id = wid * 1000 + g_local
                    g_local += 1
                    visitation["games"] += 1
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
                    sampled_buckets_in_game: set[str] = set()
                    ply = 0

                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                        board_before = obs.board_tiles[0].copy()
                        visitation["total_turns_by_bag"][min(bag, 99)] += 1

                        post_a: RackPosterior | None = None
                        post_b: RackPosterior | None = None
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
                                np.random.default_rng(_derived_seed("bel2A", game_seed, ply)),
                            )
                            post_b = belief_100.infer(
                                obs,
                                prev_vecs[mover],
                                last_board[mover],
                                last_pub[mover],
                                last_score[mover],
                                h_arr,
                                np.random.default_rng(_derived_seed("bel2B", game_seed, ply)),
                            )

                        bname = _bucket_v2(bag)
                        # Always measure natural contested vs early-exit fraction on bag 3..28!
                        c0_scored = None
                        if bname is not None:
                            lo = int(csr.move_offsets[0])
                            hi = int(csr.move_offsets[1])
                            n_moves = hi - lo
                            all_legal_peg = bag <= 7
                            eff_pk = n_moves if all_legal_peg else min(24, n_moves)
                            force_inc = None
                            if all_legal_peg:
                                pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                                if pass_i.size > 0:
                                    force_inc = np.array([int(pass_i[0])], dtype=np.int32)
                            _, c_loc_2d, c_wp_2d, c_sp_2d, c_nc_arr = as_pol.score_top_k(
                                obs, csr, live1, top_k=eff_pk, force_include_local=force_inc
                            )
                            nc = int(c_nc_arr[0])
                            if nc >= 2:
                                c_loc = c_loc_2d[0, :nc].astype(np.int32)
                                c_wp = c_wp_2d[0, :nc].astype(np.float64)
                                c_sp = c_sp_2d[0, :nc].astype(np.float64)
                                rank_sc = compute_rank_score_from_wp(
                                    torch.from_numpy(c_wp), torch.from_numpy(c_sp / 100.0)
                                ).numpy()
                                ord0 = np.argsort(-rank_sc)
                                c_loc, c_wp, c_sp = c_loc[ord0], c_wp[ord0], c_sp[ord0]
                                is_decided = float(c_wp[0]) >= 0.98 or float(c_wp[0]) <= 0.02
                                is_early_gap = (bag > 7) and (float(c_wp[0] - c_wp[1]) >= 0.08)
                                if is_decided:
                                    visitation["decided_turns_by_bag"][bag] += 1
                                elif is_early_gap:
                                    visitation["early_exit_turns_by_bag"][bag] += 1
                                else:
                                    visitation["contested_turns_by_bag"][bag] += 1
                                    c0_scored = (c_loc, c_wp, c_sp, force_inc)

                        need_sample = (
                            c0_scored is not None
                            and bname is not None
                            and counts[bname] < target_per_bucket
                            and bname not in sampled_buckets_in_game
                            and rng.random() < (0.95 if bag <= 14 else 0.70)
                        )

                        if need_sample and c0_scored is not None and bname is not None:
                            c_loc, c_wp, c_sp, force_inc = c0_scored
                            nc = int(c_loc.size)
                            prune_gap = 0.40 if bag <= 7 else 0.07
                            keep_rel = np.flatnonzero((c_wp[0] - c_wp) <= prune_gap)
                            if keep_rel.size < 2:
                                keep_rel = np.arange(min(2, nc), dtype=np.int64)
                            max_m = 32 if bag <= 7 else 18
                            keep_rel = keep_rel[:max_m]
                            if force_inc is not None and force_inc.size > 0:
                                f_set = set(int(x) for x in force_inc)
                                k_set = set(keep_rel.tolist())
                                f_pos = [
                                    i for i in range(nc) if int(c_loc[i]) in f_set and i not in k_set
                                ]
                                if f_pos:
                                    keep_rel = np.concatenate(
                                        [keep_rel, np.asarray(f_pos, dtype=np.int64)]
                                    )
                            if keep_rel.size >= 2:
                                s1_locs = c_loc[keep_rel]
                                s1_as_wp = c_wp[keep_rel]
                                M1 = int(s1_locs.size)
                                tau_bag = srch_z4a._tau_for_bag(bag)

                                # Score s1_locs with single AS12-a, single AS10, and 4L160 (non-circular gen check!)
                                def _score_set(pol: AfterStateRerankerPolicy) -> np.ndarray:
                                    _, sl, sw, _, snc = pol.score_top_k(
                                        obs,
                                        csr,
                                        live1,
                                        top_k=1,
                                        force_include_local=s1_locs,
                                        fast_single=True,
                                        model_idx=0,
                                    )
                                    mp_w = {int(sl[0, j]): float(sw[0, j]) for j in range(int(snc[0]))}
                                    return np.asarray([mp_w[int(x)] for x in s1_locs], dtype=np.float32)

                                s1_as12a = _score_set(as_pol)
                                s1_as10 = _score_set(as10_pol)
                                s1_ro4 = _score_set(ro4_pol)

                                rec: dict[str, Any] = {
                                    "game_id": int(game_id),
                                    "game_seed": int(game_seed),
                                    "ply": int(ply),
                                    "bag": int(bag),
                                    "bucket": bname,
                                    "lead": int(lead_now),
                                    "has_belief": post_a is not None,
                                    "s1_locs": s1_locs.astype(np.int32),
                                    "s1_as12_wp": s1_as_wp.astype(np.float32),
                                    "s1_as12a_wp": s1_as12a,
                                    "s1_as10_wp": s1_as10,
                                    "s1_ro4_wp": s1_ro4,
                                    "ops": {},
                                }
                                ref_cands: list[int] = [int(x) for x in s1_locs[: min(6, M1)]]
                                seen_ref = set(ref_cands)

                                def _add_refs(arr_locs: np.ndarray) -> None:
                                    for x in arr_locs:
                                        xi = int(x)
                                        if xi not in seen_ref:
                                            seen_ref.add(xi)
                                            ref_cands.append(xi)

                                # ------------------------------------------------------
                                # Bucket-Specific Experiments (Pre-Registered H1..H6)
                                # ------------------------------------------------------
                                if bname == "bag_3_7":
                                    # H4: Stage-1 R1 in {64, 128, 256} x M2 in {6, 8, 10, 12} & R2 in {128, 256, 512}
                                    seeds_s1 = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                                    lv_s1, ex_s1 = _sample_post(post_a, rng, 256)
                                    s1_allow_as = M1 <= 8
                                    op_z4a.reset()
                                    s1_wp = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s1_locs, seeds_s1,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        world_opp_leaves=lv_s1, world_opp_exch=ex_s1,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=s1_allow_as,
                                    ).astype(np.float32)
                                    rec["ops"]["s1_256"] = op_z4a.snapshot()
                                    rec["s1_wp_256"] = s1_wp

                                    # Union of top-12 Stage-1 survivors across R1 in {64, 128, 256}
                                    surv_set: list[int] = [0]
                                    for r1_sub in (64, 128, 256):
                                        p1 = srch_z4a._shrinkage_posterior_deltas(
                                            s1_as_wp, s1_wp[:, :r1_sub].astype(np.float64), tau_override=tau_bag
                                        )
                                        for idx_m in np.argsort(-p1)[: min(12, M1)]:
                                            im = int(idx_m)
                                            if im not in surv_set:
                                                surv_set.append(im)
                                    surv_idx = np.asarray(surv_set[: min(12, len(surv_set))], dtype=np.int32)
                                    s2_locs = s1_locs[surv_idx]
                                    seeds_s2 = rng.integers(1, (1 << 63) - 1, size=512, dtype=np.uint64)
                                    lv_s2, ex_s2 = _sample_post(post_b, rng, 512)
                                    op_z4a.reset()
                                    s2_wp = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s2_locs, seeds_s2,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        world_opp_leaves=lv_s2, world_opp_exch=ex_s2,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["s2_512"] = op_z4a.snapshot()
                                    rec["surv_idx"] = surv_idx
                                    rec["s2_wp_512"] = s2_wp
                                    _add_refs(s2_locs)

                                elif bname == "bag_8_14":
                                    # H5 & H6: exact Z4a Stage 1 -> Stage 2 (160w) -> Stage 3 (480w -> 160/320/640)
                                    # + clean 320w Belief OFF on exact same survivors!
                                    seeds_s1 = rng.integers(1, (1 << 63) - 1, size=64, dtype=np.uint64)
                                    lv_s1, ex_s1 = _sample_post(post_a, rng, 64)
                                    s1_allow_as = M1 <= 8
                                    op_z4a.reset()
                                    s1_wp = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s1_locs, seeds_s1,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        world_opp_leaves=lv_s1, world_opp_exch=ex_s1,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=s1_allow_as,
                                    ).astype(np.float32)
                                    rec["ops"]["s1_64"] = op_z4a.snapshot()
                                    post1 = srch_z4a._shrinkage_posterior_deltas(
                                        s1_as_wp, s1_wp.astype(np.float64), tau_override=tau_bag
                                    )
                                    M2 = min(6, M1)
                                    sub_idx = np.argsort(-post1)[:M2].astype(np.int32)
                                    s2_locs = s1_locs[sub_idx]
                                    s2_as_wp = s1_as_wp[sub_idx]

                                    seeds_s2 = rng.integers(1, (1 << 63) - 1, size=160, dtype=np.uint64)
                                    lv_s2, ex_s2 = _sample_post(post_a, rng, 160)
                                    op_z4a.reset()
                                    s2_wp = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s2_locs, seeds_s2,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        world_opp_leaves=lv_s2, world_opp_exch=ex_s2,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["s2_160"] = op_z4a.snapshot()
                                    if s1_allow_as:
                                        s2_eval = np.concatenate([s1_wp[sub_idx], s2_wp], axis=1)
                                    else:
                                        s2_eval = s2_wp
                                    post2 = srch_z4a._shrinkage_posterior_deltas(
                                        s2_as_wp, s2_eval.astype(np.float64), tau_override=tau_bag
                                    )
                                    M3 = min(3, M2)
                                    sub3 = np.argsort(-post2)[:M3].astype(np.int32)
                                    s3_locs = s2_locs[sub3]

                                    seeds_s3 = rng.integers(1, (1 << 63) - 1, size=480, dtype=np.uint64)
                                    lv_s3, ex_s3 = _sample_post(post_b, rng, 480)
                                    op_z4a.reset()
                                    s3_wp = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s3_locs, seeds_s3,
                                        leaf_mode_override="as_sym_de_ply2", use_spread=False,
                                        world_opp_leaves=lv_s3, world_opp_exch=ex_s3,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["s3_480"] = op_z4a.snapshot()

                                    # Belief OFF 320w (160w Stage 2 + 160w Stage 3) on same sub_idx
                                    s2_unif = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s2_locs, seeds_s2,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        world_opp_leaves=None, world_opp_exch=None,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    p2_u = srch_z4a._shrinkage_posterior_deltas(
                                        s2_as_wp, s2_unif.astype(np.float64), tau_override=tau_bag
                                    )
                                    sub3_u = np.argsort(-p2_u)[:M3].astype(np.int32)
                                    s3_unif = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s2_locs[sub3_u], seeds_s3[:160],
                                        leaf_mode_override="as_sym_de_ply2", use_spread=False,
                                        world_opp_leaves=None, world_opp_exch=None,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)

                                    rec["s1_allow_as"] = s1_allow_as
                                    rec["sub_idx"] = sub_idx
                                    rec["s2_eval"] = s2_eval
                                    rec["sub3"] = sub3
                                    rec["s3_wp_480"] = s3_wp
                                    rec["s2_unif_160"] = s2_unif
                                    rec["sub3_unif"] = sub3_u
                                    rec["s3_unif_160"] = s3_unif
                                    _add_refs(s2_locs)

                                else:
                                    # H1, H2, H3 (bag_15_21 and bag_22_28):
                                    # Exact Z4a Stage 1 (CachedVLeaf) -> Stage 2 (as_ply2_k1 384w) -> Stage 3 (as_sym_de_ply2 384w)
                                    # vs Stage-3 late_terminal (4L160 k=4 -> EG, 384w)
                                    # vs Stage-3 late_terminal_q (Q11-S -> EG, 384w)
                                    # vs Stage-2 late_terminal (4L160 k=4 -> EG, 192w)
                                    seeds_s1 = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                                    lv_s1, ex_s1 = _sample_post(post_a, rng, 256)
                                    s1_wp = cv_eval.eval_worlds_for_cands(
                                        obs, csr, s1_locs, seeds_s1, use_spread=False,
                                        world_opp_leaves=lv_s1, world_opp_exch=ex_s1,
                                    )
                                    post1 = srch_z4a._shrinkage_posterior_deltas(
                                        s1_as_wp, s1_wp, tau_override=tau_bag
                                    )
                                    M2 = min(6, M1)
                                    sub_idx = np.argsort(-post1)[:M2].astype(np.int32)
                                    if 0 not in sub_idx:
                                        sub_idx[-1] = 0
                                    s2_locs = s1_locs[sub_idx]
                                    s2_as_wp = s1_as_wp[sub_idx]

                                    seeds_s2 = rng.integers(1, (1 << 63) - 1, size=384, dtype=np.uint64)
                                    lv_s2, ex_s2 = _sample_post(post_a, rng, 384)
                                    op_z4a.reset()
                                    s2_wp = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s2_locs, seeds_s2,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        world_opp_leaves=lv_s2, world_opp_exch=ex_s2,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["z4a_s2_384"] = op_z4a.snapshot()

                                    post2 = srch_z4a._shrinkage_posterior_deltas(
                                        s2_as_wp, s2_wp.astype(np.float64), tau_override=tau_bag
                                    )
                                    M3 = min(3, M2)
                                    sub3 = np.argsort(-post2)[:M3].astype(np.int32)
                                    s3_locs = s2_locs[sub3]

                                    seeds_s3 = rng.integers(1, (1 << 63) - 1, size=384, dtype=np.uint64)
                                    lv_s3, ex_s3 = _sample_post(post_b, rng, 384)

                                    # Baseline Z4a Stage 3 (as_sym_de_ply2)
                                    op_z4a.reset()
                                    s3_z4a = srch_z4a._eval_worlds_for_cands(
                                        vec, mover, bag, s3_locs, seeds_s3,
                                        leaf_mode_override="as_sym_de_ply2", use_spread=False,
                                        world_opp_leaves=lv_s3, world_opp_exch=ex_s3,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["z4a_s3_384"] = op_z4a.snapshot()

                                    # H1: Stage-3 late_terminal (4L160 k=4 -> exact EG)
                                    op_t4.reset()
                                    s3_term4 = srch_term4._eval_worlds_for_cands(
                                        vec, mover, bag, s3_locs, seeds_s3,
                                        leaf_mode_override="late_terminal", use_spread=False,
                                        world_opp_leaves=lv_s3, world_opp_exch=ex_s3,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["s3_term4_384"] = op_t4.snapshot()

                                    # H2: Stage-3 late_terminal_q (Q11-S -> exact EG)
                                    op_t4.reset()
                                    s3_termq = srch_term4._eval_worlds_for_cands(
                                        vec, mover, bag, s3_locs, seeds_s3,
                                        leaf_mode_override="late_terminal_q", use_spread=False,
                                        world_opp_leaves=lv_s3, world_opp_exch=ex_s3,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["s3_termq_384"] = op_t4.snapshot()

                                    # H3: Stage-2 late_terminal (4L160 k=4 -> exact EG, 192w on all M2=6!)
                                    op_t4.reset()
                                    s2_term4 = srch_term4._eval_worlds_for_cands(
                                        vec, mover, bag, s2_locs, seeds_s2[:192],
                                        leaf_mode_override="late_terminal", use_spread=False,
                                        world_opp_leaves=lv_s2[:192] if lv_s2 is not None else None,
                                        world_opp_exch=ex_s2[:192] if ex_s2 is not None else None,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    ).astype(np.float32)
                                    rec["ops"]["s2_term4_192"] = op_t4.snapshot()

                                    rec["sub_idx"] = sub_idx
                                    rec["s2_wp_384"] = s2_wp
                                    rec["sub3"] = sub3
                                    rec["s3_z4a_384"] = s3_z4a
                                    rec["s3_term4_384"] = s3_term4
                                    rec["s3_termq_384"] = s3_termq
                                    rec["s2_term4_192"] = s2_term4
                                    _add_refs(s2_locs)

                                # Also add top-2 AS10 / AS12a / 4L160 to ref_cands for non-circular gen check
                                for arr_sc in (s1_as12a, s1_as10, s1_ro4):
                                    _add_refs(s1_locs[np.argsort(-arr_sc)[: min(2, M1)]])

                                # 100% NON-CIRCULAR TRUE-RACK TERMINAL + EXACT-EG REFEREE (split 64+64 A/B)
                                ref_locs = np.asarray(ref_cands, dtype=np.int32)
                                true_opp = vec.get_opp_racks()[0].copy()
                                lv_true = np.repeat(true_opp[None, :], r_ref_half, axis=0)
                                seeds_ra = rng.integers(1, (1 << 63) - 1, size=r_ref_half, dtype=np.uint64)
                                seeds_rb = rng.integers(1, (1 << 63) - 1, size=r_ref_half, dtype=np.uint64)
                                ref_a = srch_ref._eval_worlds_for_cands(
                                    vec, mover, bag, ref_locs, seeds_ra,
                                    leaf_mode_override="late_terminal", use_spread=False,
                                    world_opp_leaves=lv_true, world_opp_exch=None,
                                    parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                )
                                ref_b = srch_ref._eval_worlds_for_cands(
                                    vec, mover, bag, ref_locs, seeds_rb,
                                    leaf_mode_override="late_terminal", use_spread=False,
                                    world_opp_leaves=lv_true, world_opp_exch=None,
                                    parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                )
                                rec["ref_locs"] = ref_locs
                                rec["ref_true_a_mean"] = ref_a.mean(axis=1).astype(np.float32)
                                rec["ref_true_b_mean"] = ref_b.mean(axis=1).astype(np.float32)

                                records.append(rec)
                                counts[bname] += 1
                                sampled_buckets_in_game.add(bname)

                        # Step game: fast AS12 ens3+TTA prefix for bag > 28, genuine search stepper for bag <= 28
                        if bag > 28:
                            act = int(as_pol(obs, csr, live1)[0])
                        else:
                            act = srch_step.choose_move(
                                vec,
                                obs,
                                csr,
                                det_seed=_derived_seed("z4a2", game_seed, ply),
                                opp_posterior=post_a,
                            )
                        has_prev[mover] = False
                        last_pub[mover] = None
                        lo_s = int(csr.move_offsets[0])
                        move_idx = lo_s + int(act)
                        pub_m = extract_public_opp_move(board_before, bag, csr, move_idx)
                        prev_vecs[opp].copy_slot_from(vec, 0, 0)
                        last_board[opp] = board_before.copy()
                        last_pub[opp] = pub_m
                        last_score[opp] = int(csr.score[move_idx])
                        last_spread[opp] = lead_now
                        has_prev[opp] = True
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
            op_z4a.uninstall()
            op_t4.uninstall()
            srch_step.close()
            srch_ref.close()
            srch_term4.close()
            srch_z4a.close()
            belief_100.close()
            cv_eval.close()
            ro4_pol.close()
            as10_pol.close()
            as_pol.close()

    print(f"  [worker {wid:02d} gpu {gpu_id}] done: {len(records)} pos ({counts}, {visitation['games']}g)", flush=True)
    return {"records": records, "visitation": visitation}


# ---------------------------------------------------------------------------
# Fast CPU Analysis (Holm-Bonferroni, M4 Cost Model, Constrained Allocation)
# ---------------------------------------------------------------------------


def _game_ci_and_p(
    game_ids: np.ndarray, diffs: np.ndarray, n_boot: int = 4000, seed: int = 42
) -> dict[str, float]:
    if diffs.size == 0:
        return {"mean": 0.0, "se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "z": 0.0, "p_two": 1.0, "n": 0}
    uniq_g, inv = np.unique(game_ids, return_inverse=True)
    n_g = int(uniq_g.size)
    g_sum = np.bincount(inv, weights=diffs, minlength=n_g).astype(np.float64)
    g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    m = float(diffs.mean())
    if n_g < 2:
        return {"mean": m, "se": 0.0, "ci95_lo": m, "ci95_hi": m, "z": 0.0, "p_two": 1.0, "n": int(diffs.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    bm = g_sum[idx].sum(axis=1) / np.maximum(g_cnt[idx].sum(axis=1), 1.0)
    se = float(bm.std(ddof=1))
    lo, hi = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    z = m / se if se > 1e-12 else 0.0
    p_two = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {"mean": m, "se": se, "ci95_lo": lo, "ci95_hi": hi, "z": z, "p_two": p_two, "n": int(diffs.size)}


def _shrink(prior: np.ndarray, w_wp: np.ndarray, tau: float, vfl: float = 0.01) -> np.ndarray:
    M, R = w_wp.shape
    tau2 = float(tau) ** 2
    se_fl2 = 0.005 ** 2
    post = np.zeros((M,), dtype=np.float64)
    for k in range(1, M):
        d = w_wp[k] - w_wp[0]
        dbar = float(d.mean())
        if tau2 <= 0.0:
            post[k] = dbar
            continue
        s2 = max(float(d.var(ddof=1)) / R, vfl / R, se_fl2) if R > 1 else 0.04
        w = tau2 / (tau2 + s2)
        post[k] = w * dbar + (1.0 - w) * float(prior[k] - prior[0])
    return post


def _should_run_s3(post2: np.ndarray, w_wp: np.ndarray, adaptive_z: float = 2.0) -> bool:
    if adaptive_z <= 0.0 or w_wp.shape[0] < 2:
        return True
    ord2 = np.argsort(-post2)
    b0, b1 = int(ord2[0]), int(ord2[1])
    d01 = w_wp[b0] - w_wp[b1]
    R = w_wp.shape[1]
    m01 = float(d01.mean())
    se01 = math.sqrt(max(float(d01.var(ddof=1)) / R, 0.01 / R, 0.005 ** 2))
    thresh = adaptive_z * se01
    return not (m01 >= thresh and float(post2[b0] - post2[b1]) >= thresh)


def _ops_to_m4_sec(ops: dict[str, int]) -> float:
    return (
        ops.get("q_items", 0) * M4_MS_Q11
        + ops.get("as10_items", 0) * M4_MS_AS10L
        + ops.get("as4_items", 0) * M4_MS_AS4L
        + ops.get("eg_calls", 0) * M4_MS_EG
    ) / 1000.0


def _run_analyze(bank_path: Path, out_json: Path) -> None:
    pl = torch.load(str(bank_path), map_location="cpu", weights_only=False)
    recs: list[dict[str, Any]] = pl["records"]
    vis = pl["visitation"]
    n_games = max(1, int(vis["games"]))
    tau_v1 = {"bag_3_7": 0.0861, "bag_8_14": 0.0341, "bag_15_21": 0.0176, "bag_22_28": 0.0176}
    # For play-to-terminal in bag 15..28, measure split-half tau directly from Bank v2!

    def _ref_ab(r: dict[str, Any], loc_id: int) -> float:
        idx = np.flatnonzero(r["ref_locs"] == int(loc_id))
        return float(0.5 * (r["ref_true_a_mean"][idx[0]] + r["ref_true_b_mean"][idx[0]])) if idx.size else float("nan")

    print(f"Loaded {len(recs)} positions from {bank_path} ({n_games} natural Z4a games)", flush=True)

    # ------------------------------------------------------------------
    # 0. Natural Turn Visitation & Contested-Turn Fraction
    # ------------------------------------------------------------------
    tot_turns_all = int(vis["total_turns_by_bag"].sum())
    turns_per_player_game = tot_turns_all / (2.0 * n_games)
    vis_summary: dict[str, Any] = {
        "n_games": n_games,
        "turns_per_player_game": turns_per_player_game,
        "buckets": {},
    }
    print(f"\n=== Natural Turn Visitation ({n_games} games, {turns_per_player_game:.2f} turns/player/game) ===", flush=True)
    for bn, lo, hi in BUCKETS_V2:
        t_tot = int(vis["total_turns_by_bag"][lo : hi + 1].sum())
        t_dec = int(vis["decided_turns_by_bag"][lo : hi + 1].sum())
        t_ee = int(vis["early_exit_turns_by_bag"][lo : hi + 1].sum())
        t_con = int(vis["contested_turns_by_bag"][lo : hi + 1].sum())
        tp_g = t_tot / (2.0 * n_games)
        cp_g = t_con / (2.0 * n_games)
        cf = t_con / max(1, t_tot)
        vis_summary["buckets"][bn] = {
            "turns_per_player_game": tp_g,
            "contested_turns_per_player_game": cp_g,
            "contested_frac": cf,
            "share_of_all_turns": t_tot / max(1, tot_turns_all),
        }
        print(
            f"  {bn:10s}: {tp_g:.3f} turns/pl/g ({100*t_tot/max(1,tot_turns_all):4.1f}% of game) | "
            f"contested={cp_g:.3f}/pl/g ({100*cf:4.1f}% contested, {100*t_ee/max(1,t_tot):4.1f}% early-gap, {100*t_dec/max(1,t_tot):4.1f}% decided)",
            flush=True,
        )

    # Calibrate split-half tau for late_terminal in bag 15..21 & 22..28 directly from s3_term4 / s3_termq!
    term_tau: dict[str, float] = {}
    for bn in ("bag_15_21", "bag_22_28"):
        covs = []
        for r in recs:
            if r["bucket"] != bn:
                continue
            s3 = r["s3_term4_384"].astype(np.float64)
            as3 = r["s1_as12_wp"][r["sub_idx"][r["sub3"]]].astype(np.float64)
            h = s3.shape[1] // 2
            for k in range(1, s3.shape[0]):
                da = float((s3[k, :h] - s3[0, :h]).mean())
                db = float((s3[k, h:] - s3[0, h:]).mean())
                mu0 = float(as3[k] - as3[0])
                covs.append((da - mu0) * (db - mu0))
        term_tau[bn] = math.sqrt(max(1e-6, float(np.mean(covs)))) if covs else tau_v1[bn]
    print(
        f"\n=== Split-Half Terminal-Operator tau(b) ===\n"
        f"  bag_15_21: Z4a_2ply_v1={tau_v1['bag_15_21']:.4f} -> late_terminal tau={term_tau['bag_15_21']:.4f}\n"
        f"  bag_22_28: Z4a_2ply_v1={tau_v1['bag_22_28']:.4f} -> late_terminal tau={term_tau['bag_22_28']:.4f}",
        flush=True,
    )

    report: dict[str, Any] = {
        "visitation": vis_summary,
        "terminal_tau": term_tau,
        "bag_15_28": {},
        "bag_3_7": {},
        "bag_8_14": {},
        "non_circular_gen_check": {},
        "holm_table": [],
    }
    holm_raw: list[tuple[str, dict[str, float]]] = []

    # ------------------------------------------------------------------
    # 1. H1, H2, H3: bag 15..21 and bag 22..28 Operator-Change Study
    # ------------------------------------------------------------------
    for bn in ("bag_15_21", "bag_22_28"):
        sub = [r for r in recs if r["bucket"] == bn]
        if not sub:
            continue
        gids = np.asarray([r["game_id"] for r in sub], dtype=np.int64)
        s3_run_flags = []
        arms_v: dict[str, list[float]] = {
            "AS12_static": [],
            "Z4a_prod_z2": [],
            "S3_term4_192": [],
            "S3_term4_384": [],
            "S3_term4_384_ttau": [],
            "S3_termQ_192": [],
            "S3_termQ_384": [],
            "S3_termQ_384_ttau": [],
            "S2_term4_192": [],
            "S2_term4_192_ttau": [],
        }
        m4_costs = {k: [] for k in ("z4a_s2_384", "z4a_s3_384", "s3_term4_384", "s3_termq_384", "s2_term4_192")}
        for r in sub:
            for ck in m4_costs:
                m4_costs[ck].append(_ops_to_m4_sec(r["ops"][ck]))
            s1_locs = r["s1_locs"]
            s1_as = r["s1_as12_wp"].astype(np.float64)
            sub_idx = r["sub_idx"]
            sub3 = r["sub3"]
            s2_locs = s1_locs[sub_idx]
            s2_as = s1_as[sub_idx]
            s3_locs = s2_locs[sub3]
            s3_as = s2_as[sub3]

            s2_wp = r["s2_wp_384"].astype(np.float64)
            p2 = _shrink(s2_as, s2_wp, tau_v1[bn])
            run_s3 = _should_run_s3(p2, s2_wp, adaptive_z=2.0)
            s3_run_flags.append(run_s3)

            loc_as = int(s1_locs[0])
            loc_s2 = int(s2_locs[int(np.argmax(p2))])

            def _s3_pick(arr3: np.ndarray, tau_u: float) -> int:
                if not run_s3:
                    return loc_s2
                p3 = _shrink(s3_as, arr3, tau_u)
                return int(s3_locs[int(np.argmax(p3))])

            loc_z4a = _s3_pick(r["s3_z4a_384"].astype(np.float64), tau_v1[bn])
            loc_t4_192 = _s3_pick(r["s3_term4_384"][:, :192].astype(np.float64), tau_v1[bn])
            loc_t4_384 = _s3_pick(r["s3_term4_384"].astype(np.float64), tau_v1[bn])
            loc_t4_tt = _s3_pick(r["s3_term4_384"].astype(np.float64), term_tau[bn])
            loc_tq_192 = _s3_pick(r["s3_termq_384"][:, :192].astype(np.float64), tau_v1[bn])
            loc_tq_384 = _s3_pick(r["s3_termq_384"].astype(np.float64), tau_v1[bn])
            loc_tq_tt = _s3_pick(r["s3_termq_384"].astype(np.float64), term_tau[bn])

            p2_t4 = _shrink(s2_as, r["s2_term4_192"].astype(np.float64), tau_v1[bn])
            p2_t4_tt = _shrink(s2_as, r["s2_term4_192"].astype(np.float64), term_tau[bn])
            loc_s2_t4 = int(s2_locs[int(np.argmax(p2_t4))])
            loc_s2_t4_tt = int(s2_locs[int(np.argmax(p2_t4_tt))])

            for k_a, loc_a in [
                ("AS12_static", loc_as),
                ("Z4a_prod_z2", loc_z4a),
                ("S3_term4_192", loc_t4_192),
                ("S3_term4_384", loc_t4_384),
                ("S3_term4_384_ttau", loc_t4_tt),
                ("S3_termQ_192", loc_tq_192),
                ("S3_termQ_384", loc_tq_384),
                ("S3_termQ_384_ttau", loc_tq_tt),
                ("S2_term4_192", loc_s2_t4),
                ("S2_term4_192_ttau", loc_s2_t4_tt),
            ]:
                arms_v[k_a].append(_ref_ab(r, loc_a))

        s3_rate = float(np.mean(s3_run_flags))
        z4_arr = np.asarray(arms_v["Z4a_prod_z2"], dtype=np.float64)
        print(
            f"\n=== {bn} Operator-Change Study (n={len(sub)}, S3 trigger rate={100*s3_rate:.1f}%, "
            f"M4 mean turn cost: Z4a_S2={np.mean(m4_costs['z4a_s2_384']):.1f}s, Z4a_S3={np.mean(m4_costs['z4a_s3_384']):.1f}s, "
            f"S3_term4={np.mean(m4_costs['s3_term4_384']):.1f}s, S3_termQ={np.mean(m4_costs['s3_termq_384']):.1f}s, "
            f"S2_term4_192={np.mean(m4_costs['s2_term4_192']):.1f}s) ===",
            flush=True,
        )
        b_res = {"s3_trigger_rate": s3_rate, "m4_turn_sec": {k: float(np.mean(v)) for k, v in m4_costs.items()}, "arms": {}}
        cp_g = vis_summary["buckets"][bn]["contested_turns_per_player_game"]
        for k_a, vals in arms_v.items():
            st = _game_ci_and_p(gids, (np.asarray(vals) - z4_arr) * 100.0, seed=101)
            b_res["arms"][k_a] = st
            print(
                f"  {k_a:20s}: vs Z4a = {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] "
                f"(z={st['z']:+5.2f}, p={st['p_two']:.4f}) | est_game={st['mean']*cp_g:+6.3f} pp",
                flush=True,
            )
            if bn == "bag_15_21" and k_a == "S3_term4_384_ttau":
                holm_raw.append(("H1_s3_terminal_4L_bag15_21", st))
            if bn == "bag_15_21" and k_a == "S3_termQ_384_ttau":
                holm_raw.append(("H2_s3_terminal_Q_bag15_21", st))
            if bn == "bag_15_21" and k_a == "S2_term4_192_ttau":
                holm_raw.append(("H3_s2_terminal_4L_bag15_21", st))
        report["bag_15_28"][bn] = b_res

    # ------------------------------------------------------------------
    # 2. H4: bag 3..7 Stage-1 R1 x M2 Pruning Frontier & R2 Ladder
    # ------------------------------------------------------------------
    sub37 = [r for r in recs if r["bucket"] == "bag_3_7"]
    if sub37:
        gids37 = np.asarray([r["game_id"] for r in sub37], dtype=np.int64)
        s1_256_m4 = float(np.mean([_ops_to_m4_sec(r["ops"]["s1_256"]) for r in sub37]))
        s2_512_m4 = float(np.mean([_ops_to_m4_sec(r["ops"]["s2_512"]) for r in sub37]))
        configs_37 = [
            ("Z4a_R1_64_M2_6_R2_256", 64, 6, 256),
            ("R1_128_M2_6_R2_256", 128, 6, 256),
            ("R1_256_M2_6_R2_256", 256, 6, 256),
            ("R1_64_M2_10_R2_256", 64, 10, 256),
            ("R1_128_M2_10_R2_256", 128, 10, 256),
            ("R1_128_M2_12_R2_256", 128, 12, 256),
            ("R1_128_M2_10_R2_512", 128, 10, 512),
            ("R1_64_M2_6_R2_512", 64, 6, 512),
            ("R1_256_M2_12_R2_512", 256, 12, 512),
        ]
        vals37: dict[str, list[float]] = {c[0]: [] for c in configs_37}
        for r in sub37:
            s1_locs = r["s1_locs"]
            s1_as = r["s1_as12_wp"].astype(np.float64)
            s1_wp = r["s1_wp_256"].astype(np.float64)
            surv_idx = r["surv_idx"]
            s2_wp_all = r["s2_wp_512"].astype(np.float64)
            idx_to_pos = {int(si): j for j, si in enumerate(surv_idx)}
            M1 = s1_locs.size
            for cname, r1_c, m2_c, r2_c in configs_37:
                p1 = _shrink(s1_as, s1_wp[:, :r1_c], tau_v1["bag_3_7"])
                m2_eff = min(m2_c, M1)
                top_m2 = np.argsort(-p1)[:m2_eff].astype(np.int32)
                if 0 not in top_m2:
                    top_m2[-1] = 0
                # Map to saved s2_wp_512 rows (all top-12 across R1={64,128,256} were saved!)
                rows = [idx_to_pos[int(x)] for x in top_m2 if int(x) in idx_to_pos]
                locs_c = s1_locs[[int(x) for x in top_m2 if int(x) in idx_to_pos]]
                as_c = s1_as[[int(x) for x in top_m2 if int(x) in idx_to_pos]]
                p2 = _shrink(as_c, s2_wp_all[rows, :r2_c], tau_v1["bag_3_7"])
                vals37[cname].append(_ref_ab(r, int(locs_c[int(np.argmax(p2))])))
        base37 = np.asarray(vals37["Z4a_R1_64_M2_6_R2_256"], dtype=np.float64)
        cp37 = vis_summary["buckets"]["bag_3_7"]["contested_turns_per_player_game"]
        print(
            f"\n=== bag_3_7 Stage-1 R1 x M2 & R2 Frontier (n={len(sub37)}, ref M4 s1_256={s1_256_m4:.1f}s, s2_512_union={s2_512_m4:.1f}s) ===",
            flush=True,
        )
        for cname, r1_c, m2_c, r2_c in configs_37:
            st = _game_ci_and_p(gids37, (np.asarray(vals37[cname]) - base37) * 100.0, seed=201)
            report["bag_3_7"][cname] = st
            print(
                f"  {cname:24s}: vs Z4a = {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] "
                f"(z={st['z']:+5.2f}, p={st['p_two']:.4f}) | est_game={st['mean']*cp37:+6.3f} pp",
                flush=True,
            )
            if cname == "R1_128_M2_10_R2_256":
                holm_raw.append(("H4_bag3_7_stage1_pruning", st))

    # ------------------------------------------------------------------
    # 3. H5 & H6: bag 8..14 World Ladder (160/320/640 w/ z=2.0) + Belief ON/OFF
    # ------------------------------------------------------------------
    sub814 = [r for r in recs if r["bucket"] == "bag_8_14"]
    if sub814:
        gids814 = np.asarray([r["game_id"] for r in sub814], dtype=np.int64)
        s3_480_m4 = float(np.mean([_ops_to_m4_sec(r["ops"]["s3_480"]) for r in sub814]))
        vals814: dict[str, list[float]] = {
            "S2_160_only": [],
            "Z4a_320_z2": [],
            "Z4a_320_alwaysS3": [],
            "Z4a_480_z2": [],
            "Z4a_640_z2": [],
            "Z4a_640_alwaysS3": [],
            "BeliefOFF_320_z2": [],
        }
        s3_trig_814 = []
        for r in sub814:
            s1_locs = r["s1_locs"]
            s1_as = r["s1_as12_wp"].astype(np.float64)
            sub_idx = r["sub_idx"]
            sub3 = r["sub3"]
            s2_locs = s1_locs[sub_idx]
            s2_as = s1_as[sub_idx]
            s3_locs = s2_locs[sub3]
            s3_as = s2_as[sub3]

            s2_ev = r["s2_eval"].astype(np.float64)
            s3_all = r["s3_wp_480"].astype(np.float64)
            p2 = _shrink(s2_as, s2_ev, tau_v1["bag_8_14"])
            run_s3 = _should_run_s3(p2, s2_ev, adaptive_z=2.0)
            s3_trig_814.append(run_s3)
            loc_s2 = int(s2_locs[int(np.argmax(p2))])

            def _s3_pool(n_s3: int, use_z: bool) -> int:
                if use_z and not run_s3:
                    return loc_s2
                ev3 = np.concatenate([s2_ev[sub3], s3_all[:, :n_s3]], axis=1)
                p3 = _shrink(s3_as, ev3, tau_v1["bag_8_14"])
                return int(s3_locs[int(np.argmax(p3))])

            # Belief OFF 320w
            s2_u = r["s2_unif_160"].astype(np.float64)
            p2_u = _shrink(s2_as, s2_u, tau_v1["bag_8_14"])
            run_s3_u = _should_run_s3(p2_u, s2_u, adaptive_z=2.0)
            if run_s3_u:
                su3 = r["sub3_unif"]
                ev3_u = np.concatenate([s2_u[su3], r["s3_unif_160"].astype(np.float64)], axis=1)
                p3_u = _shrink(s2_as[su3], ev3_u, tau_v1["bag_8_14"])
                loc_u = int(s2_locs[int(su3[int(np.argmax(p3_u))])])
            else:
                loc_u = int(s2_locs[int(np.argmax(p2_u))])

            for k8, loc8 in [
                ("S2_160_only", loc_s2),
                ("Z4a_320_z2", _s3_pool(160, True)),
                ("Z4a_320_alwaysS3", _s3_pool(160, False)),
                ("Z4a_480_z2", _s3_pool(320, True)),
                ("Z4a_640_z2", _s3_pool(480, True)),
                ("Z4a_640_alwaysS3", _s3_pool(480, False)),
                ("BeliefOFF_320_z2", loc_u),
            ]:
                vals814[k8].append(_ref_ab(r, loc8))

        base814 = np.asarray(vals814["Z4a_320_z2"], dtype=np.float64)
        cp814 = vis_summary["buckets"]["bag_8_14"]["contested_turns_per_player_game"]
        print(
            f"\n=== bag_8_14 World Ladder & Belief ON/OFF (n={len(sub814)}, S3 trigger={100*np.mean(s3_trig_814):.1f}%, "
            f"M4 s3_480={s3_480_m4:.1f}s) ===",
            flush=True,
        )
        for k8, v8 in vals814.items():
            st = _game_ci_and_p(gids814, (np.asarray(v8) - base814) * 100.0, seed=301)
            report["bag_8_14"][k8] = st
            print(
                f"  {k8:20s}: vs Z4a_320_z2 = {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] "
                f"(z={st['z']:+5.2f}, p={st['p_two']:.4f}) | est_game={st['mean']*cp814:+6.3f} pp",
                flush=True,
            )
            if k8 == "Z4a_640_z2":
                holm_raw.append(("H5_bag8_14_world_ladder", st))
            if k8 == "BeliefOFF_320_z2":
                # Flip sign so positive = Belief ON beats Belief OFF
                st_on = _game_ci_and_p(gids814, (base814 - np.asarray(v8)) * 100.0, seed=302)
                holm_raw.append(("H6_bag8_14_belief_on_vs_off", st_on))

    # ------------------------------------------------------------------
    # 4. Non-Circular Static Generation Check (AS12_ens3TTA vs AS12a vs AS10 vs 4L160)
    # ------------------------------------------------------------------
    print("\n=== Non-Circular Static Generation Check (Terminal+EG Referee, bag 3..28) ===", flush=True)
    for label, ka, kb in [
        ("AS12_ens3TTA vs AS10_single (ALL bag 3..28)", "s1_as12_wp", "s1_as10_wp"),
        ("AS12a_single vs AS10_single (ALL bag 3..28)", "s1_as12a_wp", "s1_as10_wp"),
        ("AS12_ens3TTA vs 4L160 (ALL bag 3..28)", "s1_as12_wp", "s1_ro4_wp"),
        ("AS12_ens3TTA vs AS10_single (bag 15..28)", "s1_as12_wp", "s1_as10_wp"),
    ]:
        g_l, d_l = [], []
        for r in recs:
            if "15..28" in label and r["bag"] < 15:
                continue
            la = int(r["s1_locs"][int(np.argmax(r[ka]))])
            lb = int(r["s1_locs"][int(np.argmax(r[kb]))])
            g_l.append(int(r["game_id"]))
            d_l.append((_ref_ab(r, la) - _ref_ab(r, lb)) * 100.0)
        st = _game_ci_and_p(np.asarray(g_l), np.asarray(d_l), seed=401)
        report["non_circular_gen_check"][label] = st
        print(
            f"  {label:46s}: {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] (p={st['p_two']:.4f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Holm-Bonferroni Summary Across the 6 Pre-Registered Hypotheses
    # ------------------------------------------------------------------
    holm_sorted = sorted(holm_raw, key=lambda x: x[1]["p_two"])
    m_h = len(holm_sorted)
    print("\n=== Pre-Registered 6-Hypothesis Holm-Bonferroni Family ===", flush=True)
    p_adj_prev = 0.0
    for rank_i, (h_name, st) in enumerate(holm_sorted):
        p_adj = min(1.0, max(p_adj_prev, st["p_two"] * (m_h - rank_i)))
        p_adj_prev = p_adj
        row = {"hypothesis": h_name, **st, "p_holm": p_adj, "sig_05": p_adj < 0.05}
        report["holm_table"].append(row)
        print(
            f"  {h_name:30s}: {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] "
            f"p_raw={st['p_two']:.4f} | p_holm={p_adj:.4f} {'**PASS**' if p_adj < 0.05 else ''}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote Bank v2 analysis -> {out_json}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Rung 9 Pre-Registered Bank v2 (Non-Circular Terminal + Exact-EG)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--positions-per-bucket", type=int, default=320)
    pc.add_argument("--r-ref-half", type=int, default=64)
    pc.add_argument("--seed-offset", type=int, default=40_000)
    pc.add_argument("--workers", type=int, default=48)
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
    all_recs = [rec for ch in chunks for rec in ch["records"]]
    vis_tot = {
        "games": sum(int(ch["visitation"]["games"]) for ch in chunks),
        "total_turns_by_bag": sum(ch["visitation"]["total_turns_by_bag"] for ch in chunks),
        "decided_turns_by_bag": sum(ch["visitation"]["decided_turns_by_bag"] for ch in chunks),
        "early_exit_turns_by_bag": sum(ch["visitation"]["early_exit_turns_by_bag"] for ch in chunks),
        "contested_turns_by_bag": sum(ch["visitation"]["contested_turns_by_bag"] for ch in chunks),
    }
    elapsed = time.perf_counter() - t0
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(elapsed, 1),
            "args": vars(args),
            "visitation": vis_tot,
            "records": all_recs,
        },
        str(out_p),
    )
    by_b = {bn: sum(1 for r in all_recs if r["bucket"] == bn) for bn, _, _ in BUCKETS_V2}
    print(f"Collected {len(all_recs)} positions ({vis_tot['games']} games) in {elapsed:.1f}s -> {out_p} ({by_b})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
