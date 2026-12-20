#!/usr/bin/env python3
"""Rung 9 Kill-Gate B (12-min 8xH100):
  Part 1 (bag 8..14, n=288): Fable + Astra's 2x2 Crossed Rollout-Policy (4L160 vs 6L192 vs AS12-a,
         matched k=8) x World Count (160/320/640) adjudicated by THREE independent non-circular
         true-rack terminal+EG referees (AS12 k=6, 4L160 k=6, 6L192 k=6).
  Part 2 (bag 15..50, n=288):
         (a) Astra Big Bet #2 Zero-Training Test: Ply-2 CachedVLeaf-10L (exact simulated both racks)
             vs matched-world Blind AS12-a ply-2 leaf on exact same 384 Stage-2 worlds!
         (b) Astra #1 Belief Ceiling Diagnostic: Belief OFF vs Belief v2 vs True-Retained-Leave Oracle
             (exact kept leave + unknown fresh draws) on matched 384 Stage-2 worlds!
         Adjudicated by non-circular true-rack terminal+EG referees (4L160 + 6L192).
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

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy, compute_rank_score_from_wp
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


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


def _eval_ply2_blind_and_vleaf_paired(
    srch: OnlineASSearchPolicy,
    cv_eval: CachedVLeafEvaluator,
    parent_vec: VecGameEnv,
    root_mover: int,
    cand_locals: np.ndarray,
    world_seeds: np.ndarray,
    world_opp_leaves: np.ndarray | None,
    world_opp_exch: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate BOTH Blind AS12-a AND Rack-Conditioned CachedVLeaf-10L on the EXACT SAME
    ply-2 simulated worlds (`[M, R]` blind_wp, `[M, R]` vleaf_wp), zero extra trunk passes!"""
    M = int(cand_locals.size)
    R = int(world_seeds.size)
    blind_wp = np.zeros((M, R), dtype=np.float64)
    vleaf_wp = np.zeros((M, R), dtype=np.float64)
    S = srch.sim_batch_size
    total = M * R

    src_buf = np.full((S,), -1, dtype=np.int32)
    cand_buf = np.zeros((S,), dtype=np.int32)
    seed_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_leaves is not None else None
    ex_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_exch is not None else None
    q_pol = srch.as_policy.proposal_policy

    def _term_wp(t_mask: np.ndarray, out_b: np.ndarray, out_v: np.ndarray) -> None:
        if not np.any(t_mask):
            return
        s0, s1 = srch._sim_vec.get_scores()
        ti = np.flatnonzero(t_mask)
        my_s = s0[ti] if root_mover == 0 else s1[ti]
        op_s = s1[ti] if root_mover == 0 else s0[ti]
        sp = my_s - op_s
        w = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
        out_b[ti] = w
        out_v[ti] = w

    for start in range(0, total, S):
        end = min(start + S, total)
        n_used = end - start
        src_buf[:n_used] = 0
        if n_used < S:
            src_buf[n_used:] = -1
        flat_idx = np.arange(start, end, dtype=np.int32)
        w_ids = flat_idx // M
        m_ids = flat_idx % M
        cand_buf[:n_used] = cand_locals[m_ids]
        seed_buf[:n_used] = world_seeds[w_ids]

        if lv_buf is not None and world_opp_leaves is not None:
            lv_buf[:n_used] = world_opp_leaves[w_ids]
            if ex_buf is not None and world_opp_exch is not None:
                ex_buf[:n_used] = world_opp_exch[w_ids]
            obs1, csr1 = srch._sim_vec.fork_crn_opp_leave_csr(
                parent_vec, src_buf, cand_buf, seed_buf, lv_buf, ex_buf,
                sort_by_equity=False, sort_moves=False,
            )
        else:
            obs1, csr1 = srch._sim_vec.fork_crn_csr(
                parent_vec, src_buf, cand_buf, seed_buf,
                sort_by_equity=False, sort_moves=False, preserve_opp_leave=False,
            )

        wb_c = np.zeros((n_used,), dtype=np.float64)
        wv_c = np.zeros((n_used,), dtype=np.float64)
        active = np.zeros((S,), dtype=bool)
        active[:n_used] = True
        term1 = active & (obs1.game_over == 1)
        live1 = active & (obs1.game_over == 0)
        _term_wp(term1, wb_c, wv_c)

        if np.any(live1):
            opp_acts = q_pol(obs1, csr1, live1)
            obs2, csr2 = srch._sim_vec.step_obs_gen_csr(
                move_indices=opp_acts, auto_reply_policy=Policy.NONE,
                env_mask=live1.astype(np.uint8), sort_by_equity=False, sort_moves=False,
            )
            term2 = live1 & (obs2.game_over == 1)
            live2 = live1 & (obs2.game_over == 0)
            _term_wp(term2, wb_c, wv_c)

            if np.any(live2):
                q_acts2 = q_pol(obs2, csr2, live2)
                l2_envs = np.flatnonzero(live2).astype(np.int32)
                L = int(l2_envs.size)
                # Opponent rack at obs2 is unchanged by root mover's ply-2 move q_acts2!
                opp_rack_ply2 = srch._sim_vec.get_opp_racks()[l2_envs].copy()

                # Compute ply-2 afterstate geometry BEFORE stepping q_acts2
                chosen_loc = q_acts2[l2_envs]
                flat_m = csr2.move_offsets[l2_envs] + chosen_loc
                pre_bt = obs2.board_tiles[l2_envs].reshape(L, BOARD_SQUARES)
                pre_bb = obs2.board_is_blank[l2_envs].reshape(L, BOARD_SQUARES)
                as_v = cv_eval._pool.compute(
                    pre_board_tiles=pre_bt,
                    pre_board_is_blank=pre_bb,
                    parent_idx=np.arange(L, dtype=np.int32),
                    move_type=csr2.move_type[flat_m],
                    row=csr2.row[flat_m],
                    col=csr2.col[flat_m],
                    direction=csr2.dir[flat_m],
                    tiles_length=csr2.tiles_length[flat_m],
                    tiles=csr2.tiles[flat_m],
                    tile_is_blank=csr2.tile_is_blank[flat_m],
                    copy_output=True,
                )
                pre_unseen = obs2.unseen_counts[l2_envs].copy()
                pre_rack = obs2.my_rack[l2_envs].copy()
                pre_sc = obs2.scalars[l2_envs, :6].copy()
                mt_arr = csr2.move_type[flat_m].copy()
                ms_arr = csr2.score[flat_m].copy()
                tp_arr = csr2.tiles_played[flat_m].copy()
                bg_arr = csr2.is_bingo[flat_m].copy()
                lv_arr = csr2.leave_counts[flat_m].copy()
                ex_m = mt_arr == 1
                if np.any(ex_m):
                    ret = pre_rack[ex_m].astype(np.int16) - lv_arr[ex_m].astype(np.int16)
                    pre_unseen[ex_m] = np.clip(pre_unseen[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

                # Step q_acts2 in C to obtain EXACT simulated refilled my_rack_after (and terminal check!)
                obs3, _ = srch._sim_vec.step_obs_gen_csr(
                    move_indices=q_acts2, auto_reply_policy=Policy.NONE,
                    env_mask=live2.astype(np.uint8), sort_by_equity=False, sort_moves=False,
                )
                # After q_acts2, obs3 is opponent's turn -> get_opp_racks() is root mover's refilled rack!
                my_rack_after_ply2 = srch._sim_vec.get_opp_racks()[l2_envs].copy()

                def _t(a: np.ndarray) -> torch.Tensor:
                    if not a.flags["C_CONTIGUOUS"]:
                        a = np.ascontiguousarray(a)
                    return torch.from_numpy(a).to(cv_eval.device, non_blocking=True)

                with torch.inference_mode(), torch.amp.autocast(
                    device_type=cv_eval.device.type, dtype=cv_eval.amp_dtype, enabled=cv_eval.use_amp
                ):
                    tout = cv_eval.as_model.forward_with_tokens(
                        board_tiles=_t(as_v.board_tiles),
                        board_is_blank=_t(as_v.board_is_blank),
                        cross_sets=_t(as_v.cross_sets.astype(np.int32, copy=False)),
                        cross_scores=_t(as_v.cross_scores),
                        anchors=_t(as_v.anchors),
                        newly_placed=_t(as_v.newly_placed),
                        leave_counts=_t(lv_arr),
                        unseen_counts=_t(pre_unseen),
                        pre_scalars=_t(pre_sc),
                        move_type=_t(mt_arr),
                        move_score=_t(ms_arr),
                        tiles_played=_t(tp_arr),
                        is_bingo=_t(bg_arr),
                    )
                    pb = torch.softmax(tout["base_wdl_logits"].float(), dim=-1)
                    wb_l = (pb[:, 2] + 0.5 * pb[:, 1]).cpu().numpy().astype(np.float64)

                    cache = cv_eval.vleaf_model.encode_cache(tout)
                    w_log, _, _ = cv_eval.vleaf_model.score_worlds(
                        cache, _t(opp_rack_ply2[:, None, :]), _t(my_rack_after_ply2[:, None, :])
                    )
                    pv = torch.softmax(w_log[:, 0, :].float(), dim=-1)
                    wv_l = (pv[:, 2] + 0.5 * pv[:, 1]).cpu().numpy().astype(np.float64)

                wb_c[l2_envs] = wb_l
                wv_c[l2_envs] = wv_l
                # Override exact terminals if q_acts2 ended the game (match blind vs vleaf cleanly)
                term3 = live2 & (obs3.game_over == 1)
                _term_wp(term3, wb_c, wv_c)

        blind_wp[m_ids, w_ids] = wb_c
        vleaf_wp[m_ids, w_ids] = wv_c

    return blind_wp, vleaf_wp


def _worker_collect(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)
        torch._dynamo.config.cache_size_limit = 64

    wid = int(cfg["worker_id"])
    n_target = int(cfg["per_worker"])
    seed_offset = int(cfg["seed_offset"])
    r_ref = int(cfg["r_ref"])
    compile_models = bool(cfg["compile"])

    rng = np.random.default_rng(VAL_SEED + seed_offset + wid * 10_037)
    recs_814: list[dict[str, Any]] = []
    recs_mid: list[dict[str, Any]] = []

    q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt"
    as_a = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
    as_b = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt"
    as_c = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-c.pt"
    ro4_ckpt = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
    ro6_ckpt = "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_final.pt"
    vleaf_ckpt = "artifacts/checkpoints/r8-cached-vleaf-10L/ckpt_best.pt"
    belief_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-3.8m.pt"
    obs_q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, as_ckpt=as_a, extra_as_ckpts=[as_b, as_c],
            top_k=24, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=21,
            tta_transpose=True, compile_models=compile_models, num_threads=2,
        )
        ro4_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=ro4_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=compile_models, num_threads=2,
        )
        ro6_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=ro6_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=compile_models, num_threads=2,
        )
        cv_eval = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt, ctx=ctx, device=device, use_bf16=True, num_threads=2,
        )
        belief_100 = NeuralRackBeliefPolicy.from_checkpoint(
            belief_ckpt, ctx=ctx, device=device, observer_q_ckpt=obs_q_ckpt,
            compile_observer=compile_models, use_bf16=True, num_samples=1536,
            defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2, q_policy=as_pol.proposal_policy,
        )

        def _make_late_srch(ro_pol: AfterStateRerankerPolicy | None, k_ro: int, seed_s: int) -> OnlineASSearchPolicy:
            cfg_s = SearchConfig(
                prop_k=24, search_m=18, worlds_r1=160, halve_m2=6, worlds_r2=160,
                leaf_mode="late_terminal", stage1_leaf_mode="late_terminal",
                leaf_fast_single=True, rollout_as_min_bag=3 if ro_pol is not None else 99,
                opp_as_k=4, late_bag_thresh=60, hybrid_bag_thresh=0,
                late_rollout_as_k=k_ro, late_max_plies=28,
                late_eg_solve=True, late_eg_max_bag=60,
                late_eg_soft_sec=0.010, late_eg_hard_sec=0.030,
                num_threads=2, seed=seed_s,
            )
            return OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=cfg_s, rollout_as_policy=ro_pol)

        srch_4L = _make_late_srch(ro4_pol, 8, 20261301 + wid * 31)
        srch_6L = _make_late_srch(ro6_pol, 8, 20261302 + wid * 37)
        srch_10L = _make_late_srch(None, 8, 20261303 + wid * 41)
        # 3 independent referees (k=6): AS12-10L, 4L160, 6L192!
        ref_4L = _make_late_srch(ro4_pol, 6, 20261304 + wid * 43)
        ref_6L = _make_late_srch(ro6_pol, 6, 20261305 + wid * 47)
        ref_10L = _make_late_srch(None, 6, 20261306 + wid * 53)

        mid_cfg = SearchConfig(
            prop_k=24, search_m=18, worlds_r1=256, halve_m2=6, worlds_r2=384,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1",
            leaf_fast_single=True, late_bag_thresh=14, hybrid_bag_thresh=0,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            num_threads=2, seed=20261307 + wid * 59,
        )
        srch_mid = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=mid_cfg, cached_vleaf=cv_eval)

        live1 = np.array([True], dtype=np.bool_)
        hist_len = int(belief_100.model.config.hist_len)

        try:
            with (
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1,
            ):
                pvecs = [pv0, pv1]
                g_local = 0
                while len(recs_814) < n_target or len(recs_mid) < n_target:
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
                    last_true_leave: list[np.ndarray | None] = [None, None]
                    last_was_exch = [False, False]
                    hist_trackers = [PublicHistoryTracker(hist_len=hist_len), PublicHistoryTracker(hist_len=hist_len)]
                    got_814_g = False
                    got_mid_g = False
                    ply = 0

                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                        board_before = obs.board_tiles[0].copy()

                        post_a: RackPosterior | None = None
                        post_b: RackPosterior | None = None
                        if (
                            has_prev[mover]
                            and last_pub[mover] is not None
                            and last_board[mover] is not None
                            and 1 <= bag <= 86
                        ):
                            h_arr = hist_trackers[mover].copy_array()
                            post_a = belief_100.infer(
                                obs, pvecs[mover], last_board[mover], last_pub[mover],
                                last_score[mover], h_arr, np.random.default_rng(_derived_seed("kbA", game_seed, ply)),
                            )
                            post_b = belief_100.infer(
                                obs, pvecs[mover], last_board[mover], last_pub[mover],
                                last_score[mover], h_arr, np.random.default_rng(_derived_seed("kbB", game_seed, ply)),
                            )

                        # Part 1: bag 8..14 2x2 crossed rollout policy x world count x 3 referees
                        if (
                            8 <= bag <= 14
                            and len(recs_814) < n_target
                            and not got_814_g
                            and post_a is not None
                            and rng.random() < 0.85
                        ):
                            _, cl2, cw2, cs2, cnc = as_pol.score_top_k(obs, csr, live1, top_k=24)
                            nc = int(cnc[0])
                            if nc >= 2:
                                cl = cl2[0, :nc].astype(np.int32)
                                cw = cw2[0, :nc].astype(np.float64)
                                cs = cs2[0, :nc].astype(np.float64)
                                rk = compute_rank_score_from_wp(torch.from_numpy(cw), torch.from_numpy(cs / 100.0)).numpy()
                                o0 = np.argsort(-rk)
                                cl, cw = cl[o0], cw[o0]
                                if 0.02 < float(cw[0]) < 0.98 and float(cw[0] - cw[1]) < 0.08:
                                    keep = np.flatnonzero((cw[0] - cw) <= 0.07)[:18]
                                    if keep.size >= 2:
                                        # Take top-6 AS candidates directly (matched candidate set across all 3 policies!)
                                        M2 = min(6, int(keep.size))
                                        c_locs = cl[keep[:M2]]
                                        c_as = cw[keep[:M2]]
                                        seeds_640 = rng.integers(1, (1 << 63) - 1, size=640, dtype=np.uint64)
                                        lv_640, ex_640 = _sample_post(post_a, rng, 640)
                                        w_4L = srch_4L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, seeds_640,
                                            leaf_mode_override="late_terminal", world_opp_leaves=lv_640,
                                            world_opp_exch=ex_640, parent_obs=obs, parent_csr=csr,
                                        ).astype(np.float32)
                                        w_6L = srch_6L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, seeds_640,
                                            leaf_mode_override="late_terminal", world_opp_leaves=lv_640,
                                            world_opp_exch=ex_640, parent_obs=obs, parent_csr=csr,
                                        ).astype(np.float32)
                                        w_10L = srch_10L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, seeds_640,
                                            leaf_mode_override="late_terminal", world_opp_leaves=lv_640,
                                            world_opp_exch=ex_640, parent_obs=obs, parent_csr=csr,
                                        ).astype(np.float32)

                                        # 3 independent true-rack terminal+EG referees (fresh seeds!)
                                        true_opp = vec.get_opp_racks()[0].copy()
                                        lv_tr = np.repeat(true_opp[None, :], r_ref, axis=0)
                                        s_ref4 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                        s_ref6 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                        s_ref10 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                        r4_m = ref_4L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, s_ref4, leaf_mode_override="late_terminal",
                                            world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                        ).mean(axis=1).astype(np.float32)
                                        r6_m = ref_6L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, s_ref6, leaf_mode_override="late_terminal",
                                            world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                        ).mean(axis=1).astype(np.float32)
                                        r10_m = ref_10L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, s_ref10, leaf_mode_override="late_terminal",
                                            world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                        ).mean(axis=1).astype(np.float32)

                                        recs_814.append({
                                            "game_id": int(game_id), "bag": int(bag),
                                            "c_as": c_as.astype(np.float32),
                                            "w_4L": w_4L, "w_6L": w_6L, "w_10L": w_10L,
                                            "ref_4L": r4_m, "ref_6L": r6_m, "ref_10L": r10_m,
                                        })
                                        got_814_g = True

                        # Part 2: bag 15..50 Ply-2 CachedVLeaf vs Blind AS12-a + Retained-Leave Oracle!
                        if (
                            15 <= bag <= 50
                            and len(recs_mid) < n_target
                            and not got_mid_g
                            and post_a is not None
                            and last_true_leave[mover] is not None
                            and not last_was_exch[mover]
                            and int(last_true_leave[mover].sum()) > 0
                            and rng.random() < 0.35
                        ):
                            _, cl2, cw2, cs2, cnc = as_pol.score_top_k(obs, csr, live1, top_k=24)
                            nc = int(cnc[0])
                            if nc >= 2:
                                cl = cl2[0, :nc].astype(np.int32)
                                cw = cw2[0, :nc].astype(np.float64)
                                cs = cs2[0, :nc].astype(np.float64)
                                rk = compute_rank_score_from_wp(torch.from_numpy(cw), torch.from_numpy(cs / 100.0)).numpy()
                                o0 = np.argsort(-rk)
                                cl, cw = cl[o0], cw[o0]
                                if 0.02 < float(cw[0]) < 0.98 and float(cw[0] - cw[1]) < 0.08:
                                    keep = np.flatnonzero((cw[0] - cw) <= 0.07)[:18]
                                    if keep.size >= 2:
                                        s1_locs = cl[keep]
                                        s1_as = cw[keep]
                                        # Exact Z4a Stage-1 CachedVLeaf -> top-6 survivors
                                        s_s1 = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                                        lv_s1, ex_s1 = _sample_post(post_a, rng, 256)
                                        w_s1 = cv_eval.eval_worlds_for_cands(
                                            obs, csr, s1_locs, s_s1, use_spread=False,
                                            world_opp_leaves=lv_s1, world_opp_exch=ex_s1,
                                        )
                                        tau_b = srch_mid._tau_for_bag(bag)
                                        p1 = srch_mid._shrinkage_posterior_deltas(s1_as, w_s1, tau_override=tau_b)
                                        M2 = min(6, int(keep.size))
                                        sub = np.argsort(-p1)[:M2].astype(np.int32)
                                        if 0 not in sub:
                                            sub[-1] = 0
                                        c_locs = s1_locs[sub]
                                        c_as = s1_as[sub]

                                        seeds_384 = rng.integers(1, (1 << 63) - 1, size=384, dtype=np.uint64)
                                        lv_b, ex_b = _sample_post(post_b, rng, 384)
                                        # 1. Paired Blind AS12-a vs Ply-2 CachedVLeaf-10L on EXACT SAME 384 Belief worlds!
                                        wp_bel_blind, wp_bel_vleaf = _eval_ply2_blind_and_vleaf_paired(
                                            srch_mid, cv_eval, vec, mover, c_locs, seeds_384, lv_b, ex_b
                                        )
                                        # 2. Belief OFF (uniform) on same seeds
                                        wp_off_blind, wp_off_vleaf = _eval_ply2_blind_and_vleaf_paired(
                                            srch_mid, cv_eval, vec, mover, c_locs, seeds_384, None, None
                                        )
                                        # 3. True-Retained-Leave Oracle (exact kept leave + unknown fresh draws!)
                                        true_lv = last_true_leave[mover]
                                        assert true_lv is not None
                                        lv_or = np.repeat(true_lv[None, :], 384, axis=0)
                                        wp_or_blind, wp_or_vleaf = _eval_ply2_blind_and_vleaf_paired(
                                            srch_mid, cv_eval, vec, mover, c_locs, seeds_384, lv_or, None
                                        )

                                        # Non-circular true-rack terminal+EG referees (4L160 + 6L192 -> ZERO AS12 leaf!)
                                        true_opp = vec.get_opp_racks()[0].copy()
                                        lv_tr = np.repeat(true_opp[None, :], r_ref, axis=0)
                                        s_ref4 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                        s_ref6 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                        r4_m = ref_4L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, s_ref4, leaf_mode_override="late_terminal",
                                            world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                        ).mean(axis=1).astype(np.float32)
                                        r6_m = ref_6L._eval_worlds_for_cands(
                                            vec, mover, bag, c_locs, s_ref6, leaf_mode_override="late_terminal",
                                            world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                        ).mean(axis=1).astype(np.float32)

                                        recs_mid.append({
                                            "game_id": int(game_id), "bag": int(bag),
                                            "k_keep": int(true_lv.sum()),
                                            "c_as": c_as.astype(np.float32),
                                            "wp_bel_blind": wp_bel_blind.astype(np.float32),
                                            "wp_bel_vleaf": wp_bel_vleaf.astype(np.float32),
                                            "wp_off_blind": wp_off_blind.astype(np.float32),
                                            "wp_off_vleaf": wp_off_vleaf.astype(np.float32),
                                            "wp_or_blind": wp_or_blind.astype(np.float32),
                                            "wp_or_vleaf": wp_or_vleaf.astype(np.float32),
                                            "ref_4L": r4_m, "ref_6L": r6_m,
                                        })
                                        got_mid_g = True

                        # Fast AS12 ens3+TTA trajectory stepping
                        act = int(as_pol(obs, csr, live1)[0])
                        has_prev[mover] = False
                        last_pub[mover] = None
                        lo_s = int(csr.move_offsets[0])
                        move_idx = lo_s + act
                        pub_m = extract_public_opp_move(board_before, bag, csr, move_idx)
                        pvecs[opp].copy_slot_from(vec, 0, 0)
                        last_board[opp] = board_before.copy()
                        last_pub[opp] = pub_m
                        last_score[opp] = int(csr.score[move_idx])
                        last_spread[opp] = lead_now
                        last_true_leave[opp] = csr.leave_counts[move_idx].copy()
                        last_was_exch[opp] = int(csr.move_type[move_idx]) == 1
                        has_prev[opp] = True

                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32),
                            auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False,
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
            srch_mid.close()
            ref_10L.close()
            ref_6L.close()
            ref_4L.close()
            srch_10L.close()
            srch_6L.close()
            srch_4L.close()
            belief_100.close()
            cv_eval.close()
            ro6_pol.close()
            ro4_pol.close()
            as_pol.close()

    print(f"  [worker {wid:02d} gpu {gpu_id}] done: 814={len(recs_814)}, mid={len(recs_mid)}", flush=True)
    return {"recs_814": recs_814, "recs_mid": recs_mid}


def _shrink(prior: np.ndarray, w_wp: np.ndarray, tau: float) -> np.ndarray:
    M, R = w_wp.shape
    tau2 = float(tau) ** 2
    se_fl2 = 0.005 ** 2
    post = np.zeros((M,), dtype=np.float64)
    for k in range(1, M):
        d = w_wp[k] - w_wp[0]
        s2 = max(float(d.var(ddof=1)) / R, 0.01 / R, se_fl2)
        w = tau2 / (tau2 + s2)
        post[k] = w * float(d.mean()) + (1.0 - w) * float(prior[k] - prior[0])
    return post


def _ci(gids: np.ndarray, diffs: np.ndarray, seed: int = 42) -> dict[str, float]:
    ug, inv = np.unique(gids, return_inverse=True)
    ng = int(ug.size)
    gs = np.bincount(inv, weights=diffs, minlength=ng).astype(np.float64)
    gc = np.bincount(inv, minlength=ng).astype(np.float64)
    m = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ng, size=(4000, ng))
    bm = gs[idx].sum(axis=1) / np.maximum(gc[idx].sum(axis=1), 1.0)
    se = float(bm.std(ddof=1))
    z = m / se if se > 1e-12 else 0.0
    p = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return {
        "mean": m, "se": se,
        "ci95_lo": float(np.percentile(bm, 2.5)),
        "ci95_hi": float(np.percentile(bm, 97.5)),
        "z": z, "p": p, "n": int(diffs.size),
    }


def _analyze(recs_814: list[dict[str, Any]], recs_mid: list[dict[str, Any]], out_json: Path) -> None:
    report: dict[str, Any] = {"part1_bag8_14": {}, "part2_midgame_vleaf_and_oracle": {}}

    # Part 1: 2x2x3 Crossed Rollout Policy x World Count x Referee
    g8 = np.asarray([r["game_id"] for r in recs_814], dtype=np.int64)
    print(f"\n=== PART 1: bag 8..14 Crossed Rollout-Policy x World Count x 3 Referees (n={len(recs_814)}) ===", flush=True)
    for ref_k in ("ref_4L", "ref_6L", "ref_10L"):
        print(f"  --- Referee = {ref_k} ---", flush=True)
        # Baseline: 4L160 @ 320w
        base_v = np.asarray([
            float(r[ref_k][int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["w_4L"][:, :320].astype(np.float64), 0.0341)))])
            for r in recs_814
        ])
        report["part1_bag8_14"][ref_k] = {}
        for pol_k in ("w_4L", "w_6L", "w_10L"):
            for rw in (160, 320, 640):
                av = np.asarray([
                    float(r[ref_k][int(np.argmax(_shrink(r["c_as"].astype(np.float64), r[pol_k][:, :rw].astype(np.float64), 0.0341)))])
                    for r in recs_814
                ])
                st = _ci(g8, (av - base_v) * 100.0, seed=101)
                report["part1_bag8_14"][ref_k][f"{pol_k}_{rw}"] = st
                print(
                    f"    {pol_k:6s} @{rw:3d}w vs 4L_320: {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] (p={st['p']:.4f})",
                    flush=True,
                )

    # Part 2: Midgame Ply-2 CachedVLeaf vs Blind AS12-a & Retained-Leave Oracle Ceiling!
    gm = np.asarray([r["game_id"] for r in recs_mid], dtype=np.int64)
    print(f"\n=== PART 2: Midgame (bag 15..50, n={len(recs_mid)}) Ply-2 VLeaf & Retained-Leave Oracle ===", flush=True)
    # Also report per-world paired variance ratio: Var(vleaf_k - vleaf_0) / Var(blind_k - blind_0)
    var_ratios = []
    for r in recs_mid:
        vb = r["wp_bel_blind"].astype(np.float64)
        vv = r["wp_bel_vleaf"].astype(np.float64)
        for k in range(1, vb.shape[0]):
            v1 = float((vb[k] - vb[0]).var(ddof=1))
            v2 = float((vv[k] - vv[0]).var(ddof=1))
            if v1 > 1e-6:
                var_ratios.append(v2 / v1)
    med_vr = float(np.median(var_ratios)) if var_ratios else 1.0
    print(f"  Median paired-diff variance ratio Var(Ply2-VLeaf) / Var(Ply2-Blind): {med_vr:.3f}x", flush=True)
    report["part2_midgame_vleaf_and_oracle"]["vleaf_vs_blind_var_ratio"] = med_vr

    for ref_label in ("ref_4L_6L_mean", "ref_4L", "ref_6L"):
        def _ref_v(r: dict[str, Any], idx: int) -> float:
            if ref_label == "ref_4L_6L_mean":
                return 0.5 * (float(r["ref_4L"][idx]) + float(r["ref_6L"][idx]))
            return float(r[ref_label][idx])

        def _tau(bag: int) -> float:
            return 0.0098 if bag >= 35 else 0.0176

        arms_m = [
            ("AS12_static", lambda r: 0),
            ("Z4a_Bel_BlindAS12", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["wp_bel_blind"].astype(np.float64), _tau(r["bag"]))))),
            ("Z4a_Bel_Ply2VLeaf", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["wp_bel_vleaf"].astype(np.float64), _tau(r["bag"]))))),
            ("Z4a_Bel_50_50_Mix", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), 0.5 * (r["wp_bel_blind"] + r["wp_bel_vleaf"]).astype(np.float64), _tau(r["bag"]))))),
            ("Z4a_BelOFF_Blind", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["wp_off_blind"].astype(np.float64), _tau(r["bag"]))))),
            ("Z4a_BelOFF_VLeaf", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["wp_off_vleaf"].astype(np.float64), _tau(r["bag"]))))),
            ("Oracle_TrueLeave_Blind", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["wp_or_blind"].astype(np.float64), _tau(r["bag"]))))),
            ("Oracle_TrueLeave_VLeaf", lambda r: int(np.argmax(_shrink(r["c_as"].astype(np.float64), r["wp_or_vleaf"].astype(np.float64), _tau(r["bag"]))))),
        ]
        vals_m = {name: np.asarray([_ref_v(r, fn(r)) for r in recs_mid]) for name, fn in arms_m}
        base_m = vals_m["Z4a_Bel_BlindAS12"]
        print(f"  --- Referee = {ref_label} ---", flush=True)
        report["part2_midgame_vleaf_and_oracle"][ref_label] = {}
        for name, _ in arms_m:
            st = _ci(gm, (vals_m[name] - base_m) * 100.0, seed=202)
            report["part2_midgame_vleaf_and_oracle"][ref_label][name] = st
            print(
                f"    {name:24s}: vs Z4a_Bel_Blind = {st['mean']:+6.3f} pp [{st['ci95_lo']:+6.3f},{st['ci95_hi']:+6.3f}] (z={st['z']:+5.2f}, p={st['p']:.4f})",
                flush=True,
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote Kill-Gate B report -> {out_json}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=288)
    p.add_argument("--r-ref", type=int, default=64)
    p.add_argument("--seed-offset", type=int, default=60_000)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out", default="runs/r9-killgate-b-cross-vleaf/report.json")
    args = p.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    per_w = max(1, (int(args.positions) + int(args.workers) - 1) // int(args.workers))
    cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "per_worker": per_w,
            "seed_offset": int(args.seed_offset),
            "r_ref": int(args.r_ref),
            "compile": bool(args.compile),
        }
        for w in range(int(args.workers))
    ]
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=int(args.workers)) as pool:
        chunks = pool.map(_worker_collect, cfgs)
    r814 = [r for ch in chunks for r in ch["recs_814"]]
    rmid = [r for ch in chunks for r in ch["recs_mid"]]
    print(f"Collected 814={len(r814)}, mid={len(rmid)} in {time.perf_counter()-t0:.1f}s", flush=True)
    _analyze(r814, rmid, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
