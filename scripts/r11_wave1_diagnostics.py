#!/usr/bin/env python3
"""Rung 11 Wave 1 Diagnostics — All 3 High-ROI Scribblez/DeepBot Kill-Gates on Disjoint TRAIN Seeds.

1. AIVAT Draw-Luck Variance Feasibility (#1):
   Plays fresh v1.1 single-pass AS games (strictly post-dating CachedVLeaf-10L training),
   tracks exact true pre-draw bag B_s and actual draw D_s, scores [actual, rand_1..rand_128]
   using frozen CachedVLeaf-10L, and measures 5-fold game-cross-fitted beta*, variance reduction
   (R^2 & effective sample multiplier 1/(1-R^2)), [0,1] excursion rate, and compute break-even
   for BOTH AS/Q targets (s >= t) and CachedVLeaf targets (s > t).

2. POV Calibration Drift Audit (#2A):
   Measures signed (pred - actual) WP and spread bias with game-clustered 95% CIs across
   AS-a, AS-b, AS-c, AS-4L160, AS-6L192, and CachedVLeaf-10L by bag stratum and
   bag_after == 0 vs bag_after > 0.

3. ZeroBerry-Q Top-24 Blind-Spot Surveyor (#2B):
   On bag >= 8 turns, runs all-legal AS-a vs Q top-24 to measure miss rates & rank histogram;
   whenever an off-top-24 move is within 0.07 WP of top-24 #1 under AS-a, discovers the best
   off-top-24 challenger on Half A (R=64 CRN worlds) and adjudicates it against the top-24
   winner on independent Half B (R=128 fresh CRN worlds) — zero winner's curse!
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

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.manifest import load_release_defaults


def _sample_true_bag_draws(
    true_bag: np.ndarray, k_draw: int, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample `n_draws` i.i.d. `k_draw`-tile multisets without replacement from exact `true_bag` [27]."""
    out = np.zeros((n_draws, ALPHABET_SIZE), dtype=np.uint8)
    tot = int(true_bag.sum())
    if k_draw <= 0 or tot <= 0:
        return out
    k_eff = min(k_draw, tot)
    pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), true_bag.astype(np.int64))
    for i in range(n_draws):
        if k_eff == tot:
            out[i] = true_bag
        else:
            pick = rng.choice(tot, size=k_eff, replace=False)
            np.add.at(out[i], pool[pick], 1)
    return out


def _encode_vleaf_cache_pre_step(cv, obs, csr, cand_local: int):
    """Encode CachedVLeaf board cache BEFORE stepping `vec` (which mutates obs/csr in place)."""
    import torch

    lo0 = int(csr.move_offsets[0])
    flat_idx = np.array([lo0 + int(cand_local)], dtype=np.int64)
    parent_ci = np.zeros((1,), dtype=np.int32)
    pre_bt = obs.board_tiles[0:1].reshape(1, BOARD_SQUARES)
    pre_bb = obs.board_is_blank[0:1].reshape(1, BOARD_SQUARES)
    mt_arr = csr.move_type[flat_idx]
    ms_arr = csr.score[flat_idx]
    tp_arr = csr.tiles_played[flat_idx]
    bg_arr = csr.is_bingo[flat_idx]
    lv_arr = csr.leave_counts[flat_idx]

    as_v = cv._pool.compute(
        pre_board_tiles=pre_bt,
        pre_board_is_blank=pre_bb,
        parent_idx=parent_ci,
        move_type=mt_arr,
        row=csr.row[flat_idx],
        col=csr.col[flat_idx],
        direction=csr.dir[flat_idx],
        tiles_length=csr.tiles_length[flat_idx],
        tiles=csr.tiles[flat_idx],
        tile_is_blank=csr.tile_is_blank[flat_idx],
        copy_output=False,
    )
    un_after = obs.unseen_counts[0:1].copy()
    if int(mt_arr[0]) == 1:
        ret = obs.my_rack[0:1].astype(np.int16) - lv_arr.astype(np.int16)
        un_after = np.clip(un_after.astype(np.int16) + ret, 0, 255).astype(np.uint8)

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(cv.device, non_blocking=True)

    sc_rep = obs.scalars[0:1, :6]
    with torch.inference_mode(), torch.amp.autocast(
        device_type=cv.device.type, dtype=cv.amp_dtype, enabled=cv.use_amp
    ):
        tout = cv.as_model.forward_with_tokens(
            board_tiles=_t(as_v.board_tiles),
            board_is_blank=_t(as_v.board_is_blank),
            cross_sets=_t(as_v.cross_sets.astype(np.int32, copy=False)),
            cross_scores=_t(as_v.cross_scores),
            anchors=_t(as_v.anchors),
            newly_placed=_t(as_v.newly_placed),
            leave_counts=_t(lv_arr),
            unseen_counts=_t(un_after),
            pre_scalars=_t(sc_rep),
            move_type=_t(mt_arr),
            move_score=_t(ms_arr),
            tiles_played=_t(tp_arr),
            is_bingo=_t(bg_arr),
        )
        cache = cv.vleaf_model.encode_cache(tout)
    base_p = torch.softmax(tout["base_wdl_logits"][0].float(), dim=-1)
    as_a_wp = float((base_p[2] + 0.5 * base_p[1]).item())
    as_a_sp = float(tout["base_spread_pred"][0].float().item()) * 100.0
    return cache, as_a_wp, as_a_sp


def _score_vleaf_cache(cv, cache, opp_mr: np.ndarray, my_mr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import torch

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(cv.device, non_blocking=True)

    with torch.inference_mode(), torch.amp.autocast(
        device_type=cv.device.type, dtype=cv.amp_dtype, enabled=cv.use_amp
    ):
        w_log, sp_p, _ = cv.vleaf_model.score_worlds(cache, _t(opp_mr), _t(my_mr))
    probs = torch.softmax(w_log[0].float(), dim=-1)
    vl_wp = (probs[:, 2] + 0.5 * probs[:, 1]).cpu().numpy().astype(np.float64)
    vl_sp = (sp_p[0].float().cpu().numpy().astype(np.float64)) * 100.0
    return vl_wp, vl_sp


def _worker(cfg: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    import torch
    from zeroberry.models.afterstate import AfterStateRerankerPolicy
    from zeroberry.models.vleaf import CachedVLeafEvaluator
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig

    torch.set_num_threads(2)
    wid = int(cfg["worker_id"])
    device = f"cuda:{int(cfg['gpu_id'])}"
    torch.cuda.set_device(int(cfg["gpu_id"]))
    rel = load_release_defaults(cfg["weights_dir"], preset="search")
    n_draws = int(cfg["aivat_draws"])
    m_counts = (16, 32, 64, n_draws)

    # Compact column buffers for calibration + AIVAT
    rows_g: list[int] = []
    rows_bag: list[int] = []
    rows_bag_after: list[int] = []
    rows_y_wp: list[float] = []
    rows_y_sp: list[float] = []
    # Predictions: [as_a, as_b, as_c, as_4l, as_6l, vleaf_actual]
    rows_pred_wp: list[list[float]] = []
    rows_pred_sp: list[list[float]] = []
    # Per-turn AIVAT sums (for each m in m_counts): [C_ge_wp, C_gt_wp, C_ge_sp, C_gt_sp]
    rows_c_ge_wp: list[list[float]] = []
    rows_c_gt_wp: list[list[float]] = []
    rows_c_ge_sp: list[list[float]] = []
    rows_c_gt_sp: list[list[float]] = []
    raw_step_luck_wp: list[float] = []
    raw_step_luck_sp: list[float] = []

    bs_by_stratum: dict[str, dict[str, Any]] = {
        k: {
            "turns": 0,
            "miss_top1": 0,
            "miss_top6": 0,
            "miss_gap07": 0,
            "adj_count": 0,
            "adj_dwp_vals": [],
            "miss_ranks": [],
            "miss_types": {"place": 0, "exch": 0, "pass": 0},
        }
        for k in ("bag_8_14", "bag_15_34", "bag_35_86")
    }
    t_selfplay_sec = 0.0
    t_aivat_sec = 0.0
    n_sanity_ok = 0
    n_sanity_fail = 0

    ckpt_6l = Path("artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_best.pt")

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
            hybrid_bag_threshold=0,
            tta_transpose=False,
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
            hybrid_bag_threshold=0,
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
        )
        as_6l = (
            AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                proposal_policy=as_pol.proposal_policy,
                as_ckpt=str(ckpt_6l),
                top_k=int(rel["as_top_k"]),
                device=device,
                use_bf16=True,
                rank_mode="wp",
                hybrid_bag_threshold=0,
                tta_transpose=False,
                compile_models=False,
                num_threads=2,
            )
            if ckpt_6l.is_file()
            else None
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
            search_m=10,
            worlds_r1=64,
            leaf_mode="as_ply2_k1",
            leaf_fast_single=True,
            rollout_as_min_bag=3,
            opp_as_k=4,
            late_bag_thresh=14,
            late_rollout_as_k=8,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_movegen_budget=8_000,
            num_threads=2,
            seed=1_610_000 + wid * 997,
        )
        srch = OnlineASSearchPolicy(
            ctx=ctx, as_policy=as_pol, cfg=s_cfg, cached_vleaf=cached_vleaf, rollout_as_policy=rollout_as
        )
        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for g_idx, g_seed in enumerate(cfg["seeds"]):
                    rng_g = np.random.default_rng(int(g_seed) * 1_000_003 + 41)
                    vec.reset_paired(np.array([g_seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    survey_game = bool(cfg["do_blindspot"]) and (g_idx < int(cfg["blindspot_games_per_worker"]))

                    turns: list[dict[str, Any]] = []
                    ply = 0
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        lo = int(csr.move_offsets[0])
                        hi = int(csr.move_offsets[1])
                        n_moves = hi - lo

                        t0 = time.perf_counter()
                        _, c_loc, _, _, c_nc = as_pol.score_top_k(
                            obs, csr, live1, top_k=24, fast_single=True, model_idx=0
                        )
                        mv_local = int(c_loc[0, 0]) if int(c_nc[0]) > 0 else 0
                        t_selfplay_sec += time.perf_counter() - t0

                        # --- Diagnostic #2B: Q Top-24 Blind-Spot Surveyor (bag >= 8) ---
                        if survey_game and bag >= 8 and n_moves > 24:
                            sname = "bag_8_14" if bag <= 14 else ("bag_15_34" if bag <= 34 else "bag_35_86")
                            bs = bs_by_stratum[sname]
                            bs["turns"] += 1
                            q_rank_sc, _, _ = as_pol.proposal_policy.score_all_moves(obs, csr, live1)
                            q_ord = np.argsort(-q_rank_sc[lo:hi], kind="stable")
                            q_rank_of = np.empty((n_moves,), dtype=np.int32)
                            q_rank_of[q_ord] = np.arange(n_moves, dtype=np.int32)
                            top24_set = set(int(x) for x in q_ord[:24])

                            _, al_loc, al_wp, _, al_nc = as_pol.score_top_k(
                                obs, csr, live1, top_k=n_moves, fast_single=True, model_idx=0
                            )
                            na = int(al_nc[0])
                            al_l = al_loc[0, :na]
                            al_w = al_wp[0, :na]
                            in24_mask = np.array([int(x) in top24_set for x in al_l], dtype=bool)
                            best_in24_pos = int(np.flatnonzero(in24_mask)[0])
                            best_in24_loc = int(al_l[best_in24_pos])
                            best_in24_wp = float(al_w[best_in24_pos])

                            if int(al_l[0]) not in top24_set:
                                bs["miss_top1"] += 1
                                bs["miss_ranks"].append(int(q_rank_of[int(al_l[0])]))
                                mt0 = int(csr.move_type[lo + int(al_l[0])])
                                bs["miss_types"]["place" if mt0 == 0 else ("exch" if mt0 == 1 else "pass")] += 1
                            if any(int(x) not in top24_set for x in al_l[: min(6, na)]):
                                bs["miss_top6"] += 1

                            if 0.01 < best_in24_wp < 0.99:
                                off_idxs = [
                                    i for i in range(na)
                                    if (not in24_mask[i]) and (best_in24_wp - float(al_w[i])) <= 0.07
                                ][:8]
                                if off_idxs:
                                    bs["miss_gap07"] += 1
                                    off_locs = np.array([int(al_l[i]) for i in off_idxs], dtype=np.int32)
                                    disc_cands = np.concatenate([np.array([best_in24_loc], dtype=np.int32), off_locs])
                                    seeds_disc = rng_g.integers(1, (1 << 63) - 1, size=64, dtype=np.uint64)
                                    wp_disc = srch._eval_worlds_for_cands(
                                        vec, mover, bag, disc_cands, seeds_disc,
                                        leaf_mode_override="as_ply2_k1", use_spread=False,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    disc_means = wp_disc.mean(axis=1)
                                    best_off_j = 1 + int(np.argmax(disc_means[1:]))
                                    if float(disc_means[best_off_j]) > float(disc_means[0]):
                                        adj_cands = np.array([best_in24_loc, int(disc_cands[best_off_j])], dtype=np.int32)
                                        seeds_adj = rng_g.integers(1, (1 << 63) - 1, size=128, dtype=np.uint64)
                                        wp_adj = srch._eval_worlds_for_cands(
                                            vec, mover, bag, adj_cands, seeds_adj,
                                            leaf_mode_override="as_ply2_k1", use_spread=False,
                                            parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                        )
                                        dwp = float((wp_adj[1] - wp_adj[0]).mean())
                                        bs["adj_count"] += 1
                                        bs["adj_dwp_vals"].append((int(g_seed), dwp))

                        # --- Pre-step capture for #1 AIVAT & #2A Calibration ---
                        mv_flat = lo + mv_local
                        mtype = int(csr.move_type[mv_flat])
                        tplay = int(csr.tiles_played[mv_flat])
                        leave_cnt = csr.leave_counts[mv_flat].copy()
                        opp_rack_true = vec.get_opp_racks()[0].copy()
                        unseen_pre = obs.unseen_counts[0].copy()
                        true_bag = np.maximum(unseen_pre.astype(np.int16) - opp_rack_true.astype(np.int16), 0).astype(np.uint8)
                        bag_after = bag if mtype != 0 else max(0, bag - tplay)
                        k_draw = (min(bag, tplay) if mtype == 0 else (tplay if mtype == 1 else 0))

                        acts1 = np.array([mv_local], dtype=np.int32)
                        _, w_b, s_b = as_pol.score_selected_moves(obs, csr, live1, acts1, fast_single=True, model_idx=1)
                        _, w_c, s_c = as_pol.score_selected_moves(obs, csr, live1, acts1, fast_single=True, model_idx=2)
                        _, w_4l, s_4l = rollout_as.score_selected_moves(obs, csr, live1, acts1, fast_single=True, model_idx=0)
                        if as_6l is not None:
                            _, w_6l, s_6l = as_6l.score_selected_moves(obs, csr, live1, acts1, fast_single=True, model_idx=0)
                            p6_wp = float(w_6l[0, 2] + 0.5 * w_6l[0, 1])
                            p6_sp = float(s_6l[0])
                        else:
                            p6_wp, p6_sp = float("nan"), float("nan")

                        t_av0 = time.perf_counter()
                        vl_cache, as_a_wp, as_a_sp = _encode_vleaf_cache_pre_step(cached_vleaf, obs, csr, mv_local)
                        t_aivat_sec += time.perf_counter() - t_av0

                        # Step game to reveal actual refill!
                        obs, csr = vec.step_obs_gen_csr(
                            acts1, auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        if int(obs.player_on_turn[0]) != mover:
                            actual_my_after = vec.get_opp_racks()[0].copy()
                        else:
                            actual_my_after = obs.my_rack[0].copy()

                        t_av1 = time.perf_counter()
                        has_random_draw = (k_draw > 0) and (int(true_bag.sum()) > k_draw)
                        if has_random_draw:
                            actual_draw = actual_my_after.astype(np.int16) - leave_cnt.astype(np.int16)
                            if int(actual_draw.sum()) == k_draw and np.all(actual_draw >= 0):
                                n_sanity_ok += 1
                            else:
                                n_sanity_fail += 1
                            rand_draws = _sample_true_bag_draws(true_bag, k_draw, n_draws, rng_g)
                            my_mr = np.empty((1, 1 + n_draws, ALPHABET_SIZE), dtype=np.uint8)
                            my_mr[0, 0] = actual_my_after
                            my_mr[0, 1:] = np.clip(leave_cnt[None, :].astype(np.int16) + rand_draws.astype(np.int16), 0, 255).astype(np.uint8)
                            opp_mr = np.broadcast_to(opp_rack_true[None, None, :], (1, 1 + n_draws, ALPHABET_SIZE)).copy()
                            vl_wp, vl_sp = _score_vleaf_cache(cached_vleaf, vl_cache, opp_mr, my_mr)
                            vl_act_wp = float(vl_wp[0])
                            vl_act_sp = float(vl_sp[0])
                            luck_wp_by_m = [float(vl_wp[0] - vl_wp[1 : 1 + mk].mean()) for mk in m_counts]
                            luck_sp_by_m = [float(vl_sp[0] - vl_sp[1 : 1 + mk].mean()) for mk in m_counts]
                            raw_step_luck_wp.append(luck_wp_by_m[-1])
                            raw_step_luck_sp.append(luck_sp_by_m[-1])
                        else:
                            # Deterministic draw (or bag==0 / pass): luck == 0 identically; still evaluate actual racks for #2A!
                            opp_mr = opp_rack_true[None, None, :].copy()
                            my_mr = actual_my_after[None, None, :].copy()
                            vl_wp, vl_sp = _score_vleaf_cache(cached_vleaf, vl_cache, opp_mr, my_mr)
                            vl_act_wp = float(vl_wp[0])
                            vl_act_sp = float(vl_sp[0])
                            luck_wp_by_m = [0.0 for _ in m_counts]
                            luck_sp_by_m = [0.0 for _ in m_counts]
                        t_aivat_sec += time.perf_counter() - t_av1

                        sign_p0 = 1.0 if mover == 0 else -1.0
                        turns.append({
                            "mover": mover,
                            "bag": bag,
                            "bag_after": bag_after,
                            "pred_wp": [
                                as_a_wp,
                                float(w_b[0, 2] + 0.5 * w_b[0, 1]),
                                float(w_c[0, 2] + 0.5 * w_c[0, 1]),
                                float(w_4l[0, 2] + 0.5 * w_4l[0, 1]),
                                p6_wp,
                                vl_act_wp,
                            ],
                            "pred_sp": [as_a_sp, float(s_b[0]), float(s_c[0]), float(s_4l[0]), p6_sp, vl_act_sp],
                            "luck_p0_wp": [sign_p0 * x for x in luck_wp_by_m],
                            "luck_p0_sp": [sign_p0 * x for x in luck_sp_by_m],
                        })
                        ply += 1

                    # Final game scores (exact terminal outcome!)
                    s0, s1 = vec.get_scores()
                    sp0 = float(int(s0[0]) - int(s1[0]))
                    y0_wp = 1.0 if sp0 > 0 else (0.5 if sp0 == 0 else 0.0)

                    # Suffix sums of P0-POV draw lucks
                    T = len(turns)
                    suf_wp = np.zeros((T + 1, len(m_counts)), dtype=np.float64)
                    suf_sp = np.zeros((T + 1, len(m_counts)), dtype=np.float64)
                    for i in range(T - 1, -1, -1):
                        suf_wp[i] = suf_wp[i + 1] + np.asarray(turns[i]["luck_p0_wp"], dtype=np.float64)
                        suf_sp[i] = suf_sp[i + 1] + np.asarray(turns[i]["luck_p0_sp"], dtype=np.float64)

                    for i, tr in enumerate(turns):
                        m_i = int(tr["mover"])
                        sgn = 1.0 if m_i == 0 else -1.0
                        y_wp = y0_wp if m_i == 0 else (1.0 - y0_wp)
                        y_sp = sp0 if m_i == 0 else -sp0
                        rows_g.append(int(g_seed))
                        rows_bag.append(int(tr["bag"]))
                        rows_bag_after.append(int(tr["bag_after"]))
                        rows_y_wp.append(y_wp)
                        rows_y_sp.append(y_sp)
                        rows_pred_wp.append(tr["pred_wp"])
                        rows_pred_sp.append(tr["pred_sp"])
                        rows_c_ge_wp.append((sgn * suf_wp[i]).tolist())
                        rows_c_gt_wp.append((sgn * suf_wp[i + 1]).tolist())
                        rows_c_ge_sp.append((sgn * suf_sp[i]).tolist())
                        rows_c_gt_sp.append((sgn * suf_sp[i + 1]).tolist())
        finally:
            srch.close(); cached_vleaf.close()
            if as_6l is not None:
                as_6l.close()
            rollout_as.close(); as_pol.close()

    return {
        "game_id": np.asarray(rows_g, dtype=np.int64),
        "bag": np.asarray(rows_bag, dtype=np.int32),
        "bag_after": np.asarray(rows_bag_after, dtype=np.int32),
        "y_wp": np.asarray(rows_y_wp, dtype=np.float64),
        "y_sp": np.asarray(rows_y_sp, dtype=np.float64),
        "pred_wp": np.asarray(rows_pred_wp, dtype=np.float64),
        "pred_sp": np.asarray(rows_pred_sp, dtype=np.float64),
        "c_ge_wp": np.asarray(rows_c_ge_wp, dtype=np.float64),
        "c_gt_wp": np.asarray(rows_c_gt_wp, dtype=np.float64),
        "c_ge_sp": np.asarray(rows_c_ge_sp, dtype=np.float64),
        "c_gt_sp": np.asarray(rows_c_gt_sp, dtype=np.float64),
        "raw_step_luck_wp": np.asarray(raw_step_luck_wp, dtype=np.float64),
        "raw_step_luck_sp": np.asarray(raw_step_luck_sp, dtype=np.float64),
        "bs": bs_by_stratum,
        "t_selfplay_sec": t_selfplay_sec,
        "t_aivat_sec": t_aivat_sec,
        "n_sanity_ok": n_sanity_ok,
        "n_sanity_fail": n_sanity_fail,
    }


def _cluster_mean_ci(vals: np.ndarray, games: np.ndarray, n_boot: int = 2000, seed: int = 19) -> tuple[float, float, float]:
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    ug, inv = np.unique(games, return_inverse=True)
    n_g = ug.size
    g_sum = np.bincount(inv, weights=vals, minlength=n_g)
    g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    est = float(g_sum.sum() / g_cnt.sum())
    if n_g <= 1:
        return est, est, est
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boots = g_sum[idx].sum(axis=1) / np.maximum(g_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return est, float(lo), float(hi)


def _eval_aivat_cv(
    y: np.ndarray, pred: np.ndarray, c: np.ndarray, games: np.ndarray, is_wp: bool
) -> dict[str, Any]:
    """5-fold game-grouped cross-fitted beta* variance reduction + beta=0, beta=1 controls."""
    r = y - pred  # conditional training residual!
    ug = np.unique(games)
    rng = np.random.default_rng(1101)
    perm = rng.permutation(ug)
    g2f = {int(g): int(i % 5) for i, g in enumerate(perm)}
    f_arr = np.array([g2f[int(g)] for g in games], dtype=np.int32)

    oof_r_bstar = np.empty_like(r)
    oof_y_bstar = np.empty_like(y)
    betas = []
    for kf in range(5):
        tr = f_arr != kf
        va = f_arr == kf
        var_c = float(np.var(c[tr]))
        cov_rc = float(np.cov(r[tr], c[tr])[0, 1]) if var_c > 1e-12 else 0.0
        b_hat = cov_rc / var_c if var_c > 1e-12 else 0.0
        betas.append(b_hat)
        oof_r_bstar[va] = r[va] - b_hat * c[va]
        oof_y_bstar[va] = y[va] - b_hat * c[va]

    var_r0 = float(np.var(r))
    var_r1 = float(np.var(r - c))
    var_rstar = float(np.var(oof_r_bstar))
    r2_b1 = 1.0 - var_r1 / max(var_r0, 1e-12)
    r2_bstar = 1.0 - var_rstar / max(var_r0, 1e-12)
    mult_bstar = 1.0 / max(1.0 - r2_bstar, 1e-6)
    mult_b1 = 1.0 / max(1.0 - r2_b1, 1e-6)
    out: dict[str, Any] = {
        "n_rows": int(y.size),
        "beta_star_mean": round(float(np.mean(betas)), 4),
        "beta_star_folds": [round(b, 3) for b in betas],
        "var_raw_resid": round(var_r0, 6),
        "r2_beta1": round(r2_b1, 4),
        "r2_beta_star": round(r2_bstar, 4),
        "eff_sample_mult_beta1": round(mult_b1, 3),
        "eff_sample_mult_beta_star": round(mult_bstar, 3),
    }
    if is_wp:
        out["frac_outside_01_beta1"] = round(float(np.mean((y - c < 0.0) | (y - c > 1.0))), 4)
        out["frac_outside_01_beta_star"] = round(float(np.mean((oof_y_bstar < 0.0) | (oof_y_bstar > 1.0))), 4)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", default="artifacts/weights/v1.1/nwl23")
    p.add_argument("--games", type=int, default=256)
    p.add_argument("--blindspot-games", type=int, default=128)
    p.add_argument("--seed-start", type=int, default=1_610_000)
    p.add_argument("--aivat-draws", type=int, default=128)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", default="runs/r11-wave1-diagnostics/diagnostics.json")
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.games)))
    n_w = min(int(args.workers), len(all_seeds))
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    bs_per_w = max(0, (int(args.blindspot_games) + n_w - 1) // n_w)
    cfgs = [
        {
            "worker_id": i,
            "gpu_id": gpus[i % len(gpus)],
            "seeds": chunks[i],
            "weights_dir": args.weights_dir,
            "aivat_draws": int(args.aivat_draws),
            "do_blindspot": bs_per_w > 0,
            "blindspot_games_per_worker": bs_per_w,
        }
        for i in range(n_w)
    ]

    t0 = time.perf_counter()
    print(
        f"[R11-Diag] Launching {args.games} TRAIN games ({args.blindspot_games} w/ Q top-24 survey, "
        f"{n_w} GPU workers, AIVAT draws={args.aivat_draws})...",
        flush=True,
    )
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_w) as pool:
        parts = pool.map(_worker, cfgs)
    elapsed = time.perf_counter() - t0

    game_id = np.concatenate([x["game_id"] for x in parts])
    bag = np.concatenate([x["bag"] for x in parts])
    bag_after = np.concatenate([x["bag_after"] for x in parts])
    y_wp = np.concatenate([x["y_wp"] for x in parts])
    y_sp = np.concatenate([x["y_sp"] for x in parts])
    pred_wp = np.concatenate([x["pred_wp"] for x in parts], axis=0)
    pred_sp = np.concatenate([x["pred_sp"] for x in parts], axis=0)
    c_ge_wp = np.concatenate([x["c_ge_wp"] for x in parts], axis=0)
    c_gt_wp = np.concatenate([x["c_gt_wp"] for x in parts], axis=0)
    c_ge_sp = np.concatenate([x["c_ge_sp"] for x in parts], axis=0)
    c_gt_sp = np.concatenate([x["c_gt_sp"] for x in parts], axis=0)
    raw_l_wp = np.concatenate([x["raw_step_luck_wp"] for x in parts])
    raw_l_sp = np.concatenate([x["raw_step_luck_sp"] for x in parts])
    t_sp_tot = sum(float(x["t_selfplay_sec"]) for x in parts)
    t_av_tot = sum(float(x["t_aivat_sec"]) for x in parts)
    n_ok = sum(int(x["n_sanity_ok"]) for x in parts)
    n_fail = sum(int(x["n_sanity_fail"]) for x in parts)

    # --- 1. AIVAT Report ---
    m_counts = (16, 32, 64, int(args.aivat_draws))
    print(f"\n=== #1 AIVAT Draw-Luck Variance Feasibility ({game_id.size:,} turns, {args.games} games, sanity={n_ok}/{n_ok+n_fail}) ===", flush=True)
    print(f"  Zero-mean sanity (step luck): WP mean={raw_l_wp.mean():+.5f} (se={raw_l_wp.std()/math.sqrt(max(1,raw_l_wp.size)):.5f}), "
          f"SP mean={raw_l_sp.mean():+.3f} (se={raw_l_sp.std()/math.sqrt(max(1,raw_l_sp.size)):.3f})", flush=True)
    print(f"  Compute ratio: AIVAT={t_av_tot:.1f}s vs AS-selfplay={t_sp_tot:.1f}s (overhead={t_av_tot/max(t_sp_tot,1e-9):.2f}x)", flush=True)
    aivat_report: dict[str, Any] = {
        "sanity_ok": n_ok,
        "sanity_fail": n_fail,
        "step_luck_wp_mean": float(raw_l_wp.mean()),
        "step_luck_sp_mean": float(raw_l_sp.mean()),
        "t_selfplay_sec": round(t_sp_tot, 2),
        "t_aivat_sec": round(t_av_tot, 2),
        "aivat_overhead_vs_selfplay": round(t_av_tot / max(t_sp_tot, 1e-9), 3),
        "by_target": {},
    }
    # Evaluate across all non-bag0 turns (bag >= 1) AND by phase (early bag>=35, mid 15..34, late 1..14)
    for tgt_name, y_v, p_v, c_mat, is_wp in [
        ("AS_WP_ge_t", y_wp, pred_wp[:, 0], c_ge_wp, True),
        ("AS_SP_ge_t", y_sp, pred_sp[:, 0], c_ge_sp, False),
        ("VLeaf_WP_gt_t", y_wp, pred_wp[:, 5], c_gt_wp, True),
        ("VLeaf_SP_gt_t", y_sp, pred_sp[:, 5], c_gt_sp, False),
    ]:
        aivat_report["by_target"][tgt_name] = {}
        print(f"  [{tgt_name}]", flush=True)
        for seg_name, seg_mask in [
            ("all_bag>=1", bag >= 1),
            ("bag_35_86", bag >= 35),
            ("bag_15_34", (bag >= 15) & (bag <= 34)),
            ("bag_1_14", (bag >= 1) & (bag <= 14)),
        ]:
            aivat_report["by_target"][tgt_name][seg_name] = {}
            for mi, mk in enumerate(m_counts):
                res_m = _eval_aivat_cv(y_v[seg_mask], p_v[seg_mask], c_mat[seg_mask, mi], game_id[seg_mask], is_wp)
                aivat_report["by_target"][tgt_name][seg_name][f"m={mk}"] = res_m
                if mk == m_counts[-1] or seg_name == "all_bag>=1":
                    ex_str = f" | out01={res_m['frac_outside_01_beta_star']*100:.1f}%" if is_wp else ""
                    print(
                        f"    {seg_name:10s} m={mk:3d}: beta*={res_m['beta_star_mean']:.3f} | "
                        f"R2(b*)={res_m['r2_beta_star']*100:5.2f}% (mult={res_m['eff_sample_mult_beta_star']:.3f}x) | "
                        f"R2(b=1)={res_m['r2_beta1']*100:5.2f}%{ex_str}",
                        flush=True,
                    )

    # --- 2. #2A POV Calibration Drift Audit ---
    model_names = ["AS-a (10L)", "AS-b (10L)", "AS-c (10L)", "AS-4L160", "AS-6L192", "CachedVLeaf-10L"]
    print("\n=== #2A POV Calibration Drift Audit (pred - actual, Game-Clustered 95% CI) ===", flush=True)
    cal_report: dict[str, Any] = {}
    for mi, mname in enumerate(model_names):
        if np.all(np.isnan(pred_wp[:, mi])):
            continue
        cal_report[mname] = {}
        print(f"  [{mname}]", flush=True)
        for seg_name, seg_mask in [
            ("all", bag >= 0),
            ("bag>=35", bag >= 35),
            ("bag_15_34", (bag >= 15) & (bag <= 34)),
            ("bag_1_14_nonempty", (bag >= 1) & (bag <= 14) & (bag_after > 0)),
            ("bag_1_14_empty0", (bag >= 1) & (bag <= 14) & (bag_after == 0)),
            ("bag_0", bag == 0),
        ]:
            if not np.any(seg_mask):
                continue
            ew = pred_wp[seg_mask, mi] - y_wp[seg_mask]
            es = pred_sp[seg_mask, mi] - y_sp[seg_mask]
            w_pt, w_lo, w_hi = _cluster_mean_ci(ew, game_id[seg_mask])
            s_pt, s_lo, s_hi = _cluster_mean_ci(es, game_id[seg_mask])
            cal_report[mname][seg_name] = {
                "n": int(seg_mask.sum()),
                "wp_bias": round(w_pt, 5),
                "wp_ci95": [round(w_lo, 5), round(w_hi, 5)],
                "sp_bias_pts": round(s_pt, 3),
                "sp_ci95_pts": [round(s_lo, 3), round(s_hi, 3)],
            }
            wsig = "*" if (w_lo > 0 or w_hi < 0) else " "
            ssig = "*" if (s_lo > 0 or s_hi < 0) else " "
            print(
                f"    {seg_name:18s} (n={int(seg_mask.sum()):4d}): "
                f"WP={w_pt*100:+6.2f}% [{w_lo*100:+6.2f},{w_hi*100:+6.2f}]{wsig} | "
                f"SP={s_pt:+6.2f} [{s_lo:+6.2f},{s_hi:+6.2f}] pts{ssig}",
                flush=True,
            )

    # --- 3. #2B Q Top-24 Blind-Spot Surveyor ---
    print("\n=== #2B ZeroBerry-Q Top-24 Blind-Spot Surveyor (Split-World Unbiased Adjudication) ===", flush=True)
    bs_report: dict[str, Any] = {}
    for sname in ("bag_8_14", "bag_15_34", "bag_35_86"):
        turns_s = sum(int(x["bs"][sname]["turns"]) for x in parts)
        m1 = sum(int(x["bs"][sname]["miss_top1"]) for x in parts)
        m6 = sum(int(x["bs"][sname]["miss_top6"]) for x in parts)
        mg07 = sum(int(x["bs"][sname]["miss_gap07"]) for x in parts)
        adj_n = sum(int(x["bs"][sname]["adj_count"]) for x in parts)
        adj_pairs = [pair for x in parts for pair in x["bs"][sname]["adj_dwp_vals"]]
        ranks = [r for x in parts for r in x["bs"][sname]["miss_ranks"]]
        mtypes = {k: sum(int(x["bs"][sname]["miss_types"][k]) for x in parts) for k in ("place", "exch", "pass")}
        # Game-clustered unbiased missed WP/turn across ALL surveyed games
        surveyed_games = sorted(set(int(s) for c in cfgs for s in c["seeds"][: int(c["blindspot_games_per_worker"])]))
        g2i = {g: i for i, g in enumerate(surveyed_games)}
        g_sum = np.zeros((len(surveyed_games),), dtype=np.float64)
        for gid, dwp in adj_pairs:
            if gid in g2i:
                g_sum[g2i[gid]] += dwp
        denom = float(max(1, turns_s))
        est = float(g_sum.sum() / denom)
        rng_b = np.random.default_rng(77)
        idx_b = rng_b.integers(0, max(1, len(surveyed_games)), size=(2000, max(1, len(surveyed_games))))
        boots = g_sum[idx_b].sum(axis=1) / denom if surveyed_games else np.zeros((1,))
        lo_b, hi_b = np.quantile(boots, [0.025, 0.975])
        med_rank = float(np.median(ranks)) if ranks else 0.0
        p90_rank = float(np.percentile(ranks, 90)) if ranks else 0.0
        bs_report[sname] = {
            "turns": turns_s,
            "miss_top1": m1,
            "miss_top1_pct": round(100.0 * m1 / max(1, turns_s), 2),
            "miss_top6": m6,
            "miss_top6_pct": round(100.0 * m6 / max(1, turns_s), 2),
            "miss_gap07": mg07,
            "adj_count": adj_n,
            "unbiased_missed_wp_per_turn_bps": round(est * 1e4, 2),
            "ci95_bps": [round(float(lo_b) * 1e4, 2), round(float(hi_b) * 1e4, 2)],
            "miss_top1_q_rank_p50": round(med_rank, 1),
            "miss_top1_q_rank_p90": round(p90_rank, 1),
            "miss_top1_move_types": mtypes,
        }
        print(
            f"  {sname:10s} (turns={turns_s:4d}): AS#1 outside top24 = {m1:3d} ({100*m1/max(1,turns_s):4.1f}%, "
            f"Q-rank p50={med_rank:.0f}/p90={p90_rank:.0f}, types={mtypes}) | "
            f"adj={adj_n:3d} | unbiased missed WP = {est*1e4:+6.2f} [{float(lo_b)*1e4:+6.2f}, {float(hi_b)*1e4:+6.2f}] bps/turn",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "elapsed_sec": round(elapsed, 1),
        "args": vars(args),
        "aivat": aivat_report,
        "calibration": cal_report,
        "q_blindspots": bs_report,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[R11-Diag] Wrote full Wave 1 diagnostics to {out_p} in {elapsed:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
