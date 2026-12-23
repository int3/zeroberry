#!/usr/bin/env python3
"""Zero-Training Audits Recommended by Fable + Astra 6.3 (all on VAL, zero model training):

  Audit 1 — Remaining `bag 1–2` Flip Diagnosis & Candidate Completeness (`bag1_m=48` / `bag2_m=28`):
    (a) Replays ALL 9 Phase 1B `bag 1–2` flips (`bel_delta > 0.01`) under `late_eg_retry=True`,
        recording Macondo's Stage-1 `AS` rank and whether `late_eg_retry=True` fixes each turn.
    (b) Fresh 64-turn `bag 1–2` candidate-completeness check (`32` `bag == 1`: `m=48` vs ALL legal;
        `32` `bag == 2`: `m=28` vs `m=96`, all with `late_eg_retry=True`), reporting exact flip rate
        and Astra's game-level bound (`ΔWR <= p`).

  Audit 2 — Zero-Training `ens3+2×TTA` Inner-Leaf Ceiling Gate (`leaf_fast_single=False` vs `True`):
    Tests putting the ACTUAL 6-pass `ens3 + 2×TTA` teacher on Stage 2.2/2.3 inner leaves across
    128 fresh non-decided `bag >= 15` roots (identical Stage 1 & identical CRN worlds), adjudicating
    every changed root decision with an independent `R_ref = 192` `late_terminal_q` referee.

  Audit 3 — Offline `crn_sim.py` `tried_eg` Label-Contamination Check (Fable's catch):
    Runs `CRN2PlyEvaluator(..., late_terminal_bag_thresh=14, late_eg_movegen_budget=8000)` with
    `late_eg_retry=False` vs `True` across 256 real `bag 1..14` positions (`K=8, R=16`), measuring
    exact WDL/spread distortion and top-1 label flip rate in historical training targets.

  Audit 4 — Midgame Search vs. Static `AS #1` Ceiling (`bag >= 15`):
    Measures the held-out `R_ref = 192` `late_terminal_q` gain of `v1.2` full search over static
    `AS #1` on the same 128 fresh midgame roots — upper-bounding what a Gen-13 distillation can gain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.crn_sim import CRN2PlyEvaluator
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.macondo_bridge import csr_move_to_siu, siu_move_to_csr_idx
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, start_seat: int, ply: int, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}:{extra}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _sample_leaves(opp_post, n_w: int, rng: np.random.Generator):
    if opp_post is None or opp_post.weights.size == 0:
        return None, None
    n_p = int(opp_post.opp_leaves.shape[0])
    idx = rng.permutation(n_p)[:n_w] if n_w <= n_p else rng.choice(n_p, size=n_w, replace=True)
    lv = opp_post.opp_leaves[idx]
    ex = opp_post.opp_exchanged[idx] if opp_post.opp_exchanged is not None else None
    return lv, ex


def _make_cfg(rel: dict[str, Any], num_threads: int = 2, ov: dict[str, Any] | None = None) -> SearchConfig:
    spec = dict(rel)
    if ov:
        spec.update(ov)
    return SearchConfig(
        prop_k=int(spec.get("as_top_k", 24)),
        search_m=int(spec.get("search_m", 18)),
        worlds_r1=int(spec.get("search_r1", 256)),
        halve_m2=int(spec.get("search_halve_m2", 6)),
        worlds_r2=int(spec.get("search_r2", 384)),
        halve_m3=int(spec.get("search_halve_m3", 3)),
        worlds_r3=int(spec.get("search_r3", 384)),
        leaf_mode=str(spec.get("search_leaf_mode", "as_ply2_k1")),
        stage1_leaf_mode=str(spec.get("search_stage1_leaf_mode", "cached_vleaf")),
        stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=bool(spec.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=3,
        opp_as_k=2,
        late_bag_thresh=14,
        late_max_plies=int(spec.get("search_late_max_plies", 20)),
        hybrid_bag_thresh=0,
        late_worlds_cap=160,
        late_search_m=18,
        late_halve_m2=6,
        late_worlds_r2=256,
        late_stage1_tau_wp=0.08,
        late_prior_tau_wp=-1.0,
        late_rollout_as_k=4,
        late_peg_v2=True,
        late_peg_all_legal=True,
        late_peg_prop_k=0,
        calibrated_tau=tuple(spec["search_calibrated_tau"]),
        prior_tau_wp=0.045,
        early_exit_wp_gap=0.08,
        prune_wp_gap=0.07,
        adaptive_halve_z=2.0,
        eoc_stop_eps=float(spec.get("search_eoc_stop_eps", 0.0002)),
        eoc_chunk_worlds=96,
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=256000,
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8000)),
        late_eg_retry=bool(spec.get("late_eg_retry", True)),
        use_exact_bag1=True,
        bag1_m=int(spec.get("search_bag1_m", 48)),
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=int(spec.get("search_bag2_m", 28)),
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32000)),
        bag12_branch_and_bound=bool(spec.get("search_bag12_bnb", True)),
        num_threads=num_threads,
    )


def _replay_to_ply(vec: VecGameEnv, pv0: VecGameEnv, g: dict[str, Any], seed: int, target_ply: int, hist_len: int):
    start_seat = int(g["start_seat"])
    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    ht = PublicHistoryTracker(hist_len=hist_len)
    has_prev = False; last_pub = None; last_board = None; last_sc = 0; last_sp_bef = 0
    for t in g["turns"]:
        ply = int(t["ply"])
        lo = int(csr.move_offsets[0])
        board_before = obs.board_tiles[0].copy()
        blank_before = obs.board_is_blank[0].copy()
        if ply == target_ply:
            return obs, csr, has_prev, last_pub, last_board, last_sc, ht.copy_array()
        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
        ml = mi - lo
        if int(t["mover"]) == 1:
            pv0.copy_slot_from(vec, 0, 0)
            last_board = board_before.copy()
            last_pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
            last_sc = int(csr.score[mi])
            last_sp_bef = int(obs.my_score[0]) - int(obs.opp_score[0])
            has_prev = True
        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
        if int(t["mover"]) == 1 and last_pub is not None and not bool(obs.game_over[0]):
            mt_o = int(last_pub.move_type); opp_rs_o = int(obs.opp_rack_size[0])
            if mt_o == 0:
                kk_o = max(0, opp_rs_o - min(int(last_pub.bag_before), int(last_pub.tiles_played)))
            elif mt_o == 1:
                kk_o = max(0, 7 - int(last_pub.tiles_played))
            else:
                kk_o = opp_rs_o
            ht.push(last_pub, last_sc, last_sp_bef, kk_o)
    return None


def _worker(wid: int, gpu_id: int, weights_dir: str, task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
        cv_pol = CachedVLeafEvaluator.from_checkpoint(
            rel["cached_vleaf_checkpoint"], ctx=ctx, base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
            device=device, use_bf16=True, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        sr_ret = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": True, "search_leaf_fast_single": True}), cached_vleaf=cv_pol, rollout_as_policy=ro_pol)
        sr_ens = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": True, "search_leaf_fast_single": False}), cached_vleaf=cv_pol, rollout_as_policy=ro_pol)
        sr_ref = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {"late_eg_retry": True, "search_stage1_leaf_mode": "", "search_late_max_plies": 40, "search_late_eg_movegen_budget": 8000}),
            rollout_as_policy=ro_pol,
        )
        crn_off = CRN2PlyEvaluator(
            ctx=ctx, policy=as_pol.proposal_policy, top_k=8, num_worlds=16, sim_batch_size=128, num_threads=2,
            seed=13401, late_terminal_bag_thresh=14, late_num_worlds=16, late_max_plies=20,
            late_eg_solve=True, late_eg_movegen_budget=8000, late_eg_retry=False,
        )
        crn_on = CRN2PlyEvaluator(
            ctx=ctx, policy=as_pol.proposal_policy, top_k=8, num_worlds=16, sim_batch_size=128, num_threads=2,
            seed=13401, late_terminal_bag_thresh=14, late_num_worlds=16, late_max_plies=20,
            late_eg_solve=True, late_eg_movegen_budget=8000, late_eg_retry=True,
        )
        live1 = np.array([True], dtype=np.bool_)
        hl = int(belief_pol.model.config.hist_len)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    kind = it["kind"]
                    pair_idx = int(it["pair_idx"]); seed = int(it["seed"])
                    g_idx = int(it["g_idx"]); ply = int(it["ply"]); g = it["game"]
                    start_seat = int(g["start_seat"])
                    st = _replay_to_ply(vec, pv0, g, seed, ply, hl)
                    if st is None:
                        continue
                    obs, csr, has_prev, last_pub, last_board, last_sc, hist_arr = st
                    bag = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_moves = hi - lo

                    if kind == "audit3_crn":
                        crn_off._rng = np.random.default_rng(_dseed("r13_a3", seed, start_seat, ply))
                        crn_on._rng = np.random.default_rng(_dseed("r13_a3", seed, start_seat, ply))
                        b_off = crn_off.evaluate_batch(vec, obs, csr, live1)
                        b_on = crn_on.evaluate_batch(vec, obs, csr, live1)
                        k_c = int(b_off.num_cands[0])
                        wp_off = b_off.sim_wdl[0, :k_c, 2] + 0.5 * b_off.sim_wdl[0, :k_c, 1]
                        wp_on = b_on.sim_wdl[0, :k_c, 2] + 0.5 * b_on.sim_wdl[0, :k_c, 1]
                        sp_off = b_off.sim_spread[0, :k_c]
                        sp_on = b_on.sim_spread[0, :k_c]
                        res_q.put({
                            "kind": "audit3_crn",
                            "bag": bag,
                            "stratum": "bag_1_2" if bag <= 2 else ("bag_3_7" if bag <= 7 else "bag_8_14"),
                            "k_cands": k_c,
                            "wp_rmse": float(np.sqrt(np.mean((wp_off - wp_on) ** 2))),
                            "wp_max_abs": float(np.max(np.abs(wp_off - wp_on))),
                            "sp_rmse": float(np.sqrt(np.mean((sp_off - sp_on) ** 2))),
                            "top1_wp_flip": bool(int(np.argmax(wp_off)) != int(np.argmax(wp_on))),
                            "top1_sp_flip": bool(int(np.argmax(sp_off)) != int(np.argmax(sp_on))),
                            "regret_on_wp_bps": float((wp_on.max() - wp_on[int(np.argmax(wp_off))]) * 1e4),
                        })
                        continue

                    opp_post = None
                    if has_prev and last_pub is not None and last_board is not None:
                        inf_s = _dseed("r13_aud_bel", seed, start_seat, ply)
                        opp_post = belief_pol.infer(obs, pv0, last_board, last_pub, last_sc, hist_arr, np.random.default_rng(inf_s))

                    if kind == "audit1_flip":
                        # Check Macondo move's AS rank and whether retry_only now beats/matches it
                        pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                        f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                        _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_moves, force_include_local=f_inc)
                        nc = int(nc2[0])
                        c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
                        rank_map = {int(c_loc[i]): i for i in range(nc)}
                        mac_loc = siu_move_to_csr_idx(str(it["mac_siu"]), obs.board_tiles[0], obs.board_is_blank[0], csr, 0) - lo
                        zb_old_loc = siu_move_to_csr_idx(str(it["zb_siu"]), obs.board_tiles[0], obs.board_is_blank[0], csr, 0) - lo
                        dt = {}
                        pk_ret = int(sr_ret.choose_move(vec, obs, csr, det_seed=_dseed("r13_a1", seed, start_seat, ply), opp_posterior=opp_post, out_details=dt))
                        # Exact eval (256k + retry) of [zb_old, pk_ret, mac_loc]
                        u_locs = sorted({zb_old_loc, pk_ret, mac_loc})
                        u_arr = np.asarray(u_locs, dtype=np.int32)
                        sr_chk = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": True, "search_stage1_leaf_mode": "", "search_bag12_bnb": False, "search_bag1_eg_movegen_budget": 256000, "search_bag2_eg_movegen_budget": 256000}), rollout_as_policy=ro_pol)
                        o_chk = {}
                        p0 = np.full((len(u_locs),), 0.5, dtype=np.float32); s0 = np.zeros((len(u_locs),), dtype=np.float32)
                        if bag == 1:
                            sr_chk._solve_bag1_exact(vec, obs, int(obs.player_on_turn[0]), u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_chk)
                        else:
                            sr_chk._solve_bag2_exact(vec, obs, csr, int(obs.player_on_turn[0]), u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_chk)
                        sr_chk.close()
                        wmap = {int(u_arr[i]): float(o_chk["exact_wp"][i]) for i in range(len(u_locs))}
                        res_q.put({
                            "kind": "audit1_flip",
                            "pair_idx": pair_idx, "g_idx": g_idx, "ply": ply, "bag": bag,
                            "old_bel_delta": float(it["old_bel_delta"]),
                            "old_mode": it["old_mode"],
                            "n_legal": n_moves,
                            "mac_as_rank": rank_map.get(mac_loc, -1),
                            "zb_old_as_rank": rank_map.get(zb_old_loc, -1),
                            "cap": 48 if bag == 1 else 28,
                            "mac_outside_cap": bool(rank_map.get(mac_loc, 9999) >= (48 if bag == 1 else 28)),
                            "ret_mode": dt.get("mode"),
                            "ret_siu": csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + pk_ret),
                            "zb_old_siu": it["zb_siu"], "mac_siu": it["mac_siu"],
                            "wp_zb_old": round(wmap[zb_old_loc], 4),
                            "wp_zb_ret": round(wmap[pk_ret], 4),
                            "wp_mac": round(wmap[mac_loc], 4),
                            "rem_gap_mac_minus_ret": round(wmap[mac_loc] - wmap[pk_ret], 4),
                        })
                    elif kind == "audit1_cap":
                        pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                        f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                        _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_moves, force_include_local=f_inc)
                        nc = int(nc2[0])
                        c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
                        if float(c_wp[0]) >= 0.99 or float(c_wp[0]) <= 0.01:
                            continue
                        m_prod = min(48 if bag == 1 else 28, nc)
                        m_wide = nc if bag == 1 else min(96, nc)
                        if m_wide <= m_prod:
                            res_q.put({"kind": "audit1_cap", "bag": bag, "cap_bound": False, "flipped": False, "regret_bps": 0.0})
                            continue
                        k_p = np.arange(m_prod, dtype=np.int64)
                        k_w = np.arange(m_wide, dtype=np.int64)
                        if f_inc is not None:
                            for arr_name in ("p", "w"):
                                a = k_p if arr_name == "p" else k_w
                                fpos = [i for i in range(nc) if int(c_loc[i]) == int(f_inc[0]) and i >= a.size]
                                if fpos:
                                    a = np.concatenate([a, np.asarray(fpos, dtype=np.int64)])
                                if arr_name == "p": k_p = a
                                else: k_w = a
                        o_p, o_w = {}, {}
                        rm = int(obs.player_on_turn[0])
                        if bag == 1:
                            pk_p = int(sr_ret._solve_bag1_exact(vec, obs, rm, c_loc[k_p], c_wp[k_p], c_sp[k_p], opp_posterior=opp_post, out_exact_wp=o_p))
                            pk_w = int(sr_ret._solve_bag1_exact(vec, obs, rm, c_loc[k_w], c_wp[k_w], c_sp[k_w], opp_posterior=opp_post, out_exact_wp=o_w))
                        else:
                            pk_p = int(sr_ret._solve_bag2_exact(vec, obs, csr, rm, c_loc[k_p], c_wp[k_p], c_sp[k_p], opp_posterior=opp_post, out_exact_wp=o_p))
                            pk_w = int(sr_ret._solve_bag2_exact(vec, obs, csr, rm, c_loc[k_w], c_wp[k_w], c_sp[k_w], opp_posterior=opp_post, out_exact_wp=o_w))
                        reg = 0.0
                        if pk_p != pk_w:
                            # Adjudicate (pk_p, pk_w) WITHOUT BnB pruning at 256k + retry so pruned
                            # candidates never report partial win_so_far as exact_wp.
                            u_pair = np.asarray([pk_p, pk_w], dtype=np.int32)
                            sr_chk = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": True, "search_stage1_leaf_mode": "", "search_bag12_bnb": False, "search_bag1_eg_movegen_budget": 256000, "search_bag2_eg_movegen_budget": 256000}), rollout_as_policy=ro_pol)
                            o_chk = {}
                            p0 = np.full((2,), 0.5, dtype=np.float32); s0 = np.zeros((2,), dtype=np.float32)
                            if bag == 1:
                                sr_chk._solve_bag1_exact(vec, obs, rm, u_pair, p0, s0, opp_posterior=opp_post, out_exact_wp=o_chk)
                            else:
                                sr_chk._solve_bag2_exact(vec, obs, csr, rm, u_pair, p0, s0, opp_posterior=opp_post, out_exact_wp=o_chk)
                            sr_chk.close()
                            reg = float(o_chk["exact_wp"][1] - o_chk["exact_wp"][0]) * 1e4
                        res_q.put({
                            "kind": "audit1_cap", "pair_idx": pair_idx, "ply": ply, "bag": bag,
                            "n_legal": n_moves, "cap_bound": True, "flipped": bool(pk_p != pk_w),
                            "regret_bps": round(reg, 2),
                        })
                    elif kind == "audit24_mid":
                        det_s = _dseed("r13_a24", seed, start_seat, ply)
                        d_s, d_e = {}, {}
                        pk_s = int(sr_ret.choose_move(vec, obs, csr, det_seed=det_s, opp_posterior=opp_post, out_details=d_s))
                        if d_s.get("mode") != "midgame_crn":
                            continue
                        pk_as1 = int(d_s["stage1_locs"][0])
                        pk_e = int(sr_ens.choose_move(vec, obs, csr, det_seed=det_s, opp_posterior=opp_post, out_details=d_e))
                        u_locs = sorted({pk_as1, pk_s, pk_e})
                        if len(u_locs) == 1:
                            res_q.put({"kind": "audit24_mid", "bag": bag, "ens_flipped": False, "search_flipped": False, "ens_gain_bps": 0.0, "search_gain_bps": 0.0})
                            continue
                        # Independent terminal referee (R_ref=192, late_terminal_q!)
                        rng_r = np.random.default_rng(_dseed("r13_a24_ref", seed, start_seat, ply))
                        seeds_r = rng_r.integers(1, (1 << 63) - 1, size=192, dtype=np.uint64)
                        lv_r, ex_r = _sample_leaves(opp_post, 192, rng_r)
                        w_ref = sr_ref._eval_worlds_for_cands(
                            vec, int(obs.player_on_turn[0]), bag, np.asarray(u_locs, dtype=np.int32), seeds_r,
                            leaf_mode_override="late_terminal_q", use_spread=False,
                            world_opp_leaves=lv_r, world_opp_exch=ex_r, parent_obs=obs, parent_csr=csr,
                        )
                        rmap = {int(u_locs[i]): float(w_ref[i].mean()) for i in range(len(u_locs))}
                        res_q.put({
                            "kind": "audit24_mid", "pair_idx": pair_idx, "bag": bag,
                            "ens_flipped": bool(pk_e != pk_s),
                            "search_flipped": bool(pk_s != pk_as1),
                            "ens_gain_bps": round((rmap[pk_e] - rmap[pk_s]) * 1e4, 2),
                            "search_gain_bps": round((rmap[pk_s] - rmap[pk_as1]) * 1e4, 2),
                        })
        finally:
            crn_on.close(); crn_off.close()
            sr_ref.close(); sr_ens.close(); sr_ret.close()
            belief_pol.close(); cv_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--meta", default="artifacts/r13/phase1b_meta.json")
    ap.add_argument("--stage2", default="artifacts/r13/phase1b_stage2.json")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--out", default="runs/r13-zero-train-audits/report.json")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    t0 = time.perf_counter()

    meta = json.loads(Path(args.meta).read_text())
    sampled_set = set(int(x) for x in meta["sampled_pair_indices"])
    st2 = json.loads(Path(args.stage2).read_text())
    pairs = [json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()]
    pair_by_id = {int(p["pair_idx"]): p for p in pairs}

    tasks = []
    # Audit 1a: all 9 Phase 1B bag 1-2 flips (bel_delta > 0.01)
    for r in st2["bag12_audits"]:
        if float(r["bel_delta"]) > 0.01:
            p = pair_by_id[int(r["pair_idx"])]
            tasks.append({
                "kind": "audit1_flip", "pair_idx": int(r["pair_idx"]), "seed": int(p["seed"]),
                "g_idx": int(r["g_idx"]), "ply": int(r["ply"]), "game": p["games"][int(r["g_idx"])],
                "old_bel_delta": float(r["bel_delta"]), "old_mode": r["zb_mode"],
                "zb_siu": r["zb_siu"], "mac_siu": r["mac_siu"],
            })

    # Audit 1b: 64 fresh bag 1-2 turns (32 bag==1 + 32 bag==2 from unsampled split pairs)
    c1, c2 = 0, 0
    for p in pairs:
        if int(p["pair_idx"]) in sampled_set:
            continue
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) != 0: continue
                b = int(t["bag_before"])
                if b == 1 and c1 < 32:
                    tasks.append({"kind": "audit1_cap", "pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    c1 += 1
                elif b == 2 and c2 < 32:
                    tasks.append({"kind": "audit1_cap", "pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    c2 += 1

    # Audit 2 + 4: 160 fresh midgame (bag >= 15) crn_search roots from unsampled split pairs
    cm = 0
    for p in pairs:
        if int(p["pair_idx"]) in sampled_set:
            continue
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) == 0 and int(t["bag_before"]) >= 15 and t.get("zb_mode") == "midgame_crn" and cm < 128:
                    tasks.append({"kind": "audit24_mid", "pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    cm += 1

    # Audit 3: 256 real bag 1..14 turns (stratified: 64 bag 1-2, 96 bag 3-7, 96 bag 8-14)
    a3_cnt = {"12": 0, "37": 0, "814": 0}
    a3_cap = {"12": 64, "37": 96, "814": 96}
    for p in pairs:
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) != 0: continue
                b = int(t["bag_before"])
                k = "12" if b in (1, 2) else ("37" if 3 <= b <= 7 else ("814" if 8 <= b <= 14 else None))
                if k and a3_cnt[k] < a3_cap[k]:
                    tasks.append({"kind": "audit3_crn", "pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    a3_cnt[k] += 1

    print(f"[Zero-Train Audits] Launching {len(tasks)} tasks (A1a={sum(x['kind']=='audit1_flip' for x in tasks)}, A1b={c1+c2}, A2/4={cm}, A3={sum(a3_cnt.values())})", flush=True)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for it in tasks: tq.put(it)
    for _ in range(nw): tq.put(None)
    procs = [ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, tq, rq)) for w in range(nw)]
    for pr in procs: pr.start()

    res_by_kind: dict[str, list[dict[str, Any]]] = {"audit1_flip": [], "audit1_cap": [], "audit24_mid": [], "audit3_crn": []}
    dw = 0
    while dw < nw:
        m = rq.get()
        if m["kind"] == "error":
            tq.cancel_join_thread(); rq.cancel_join_thread()
            for pr in procs:
                if pr.is_alive(): pr.kill()
            print(f"FATAL worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
        if m["kind"] == "done": dw += 1
        else: res_by_kind[m["kind"]].append(m)
    for pr in procs: pr.join()

    def _ci(arr: list[float]) -> dict[str, Any]:
        a = np.asarray(arr, dtype=np.float64)
        if a.size == 0: return {"n": 0}
        m = float(a.mean())
        se = float(a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0
        return {"n": int(a.size), "mean": round(m, 3), "se": round(se, 3), "ci95": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)]}

    # Summarize all 4 audits
    a1a = sorted(res_by_kind["audit1_flip"], key=lambda x: x["old_bel_delta"], reverse=True)
    a1b = res_by_kind["audit1_cap"]
    a1b_sum = {}
    for label, cond in [("bag1_m48_vs_all", lambda x: x["bag"] == 1), ("bag2_m28_vs_m96", lambda x: x["bag"] == 2)]:
        sub = [x for x in a1b if cond(x)]
        a1b_sum[label] = {
            "n_turns": len(sub),
            "n_cap_bound": sum(1 for x in sub if x["cap_bound"]),
            "n_flipped": sum(1 for x in sub if x["flipped"]),
            "flip_rate_pct": round(100.0 * sum(1 for x in sub if x["flipped"]) / max(len(sub), 1), 2),
            "regret_bps": _ci([x["regret_bps"] for x in sub]),
        }

    a24 = res_by_kind["audit24_mid"]
    a24_sum = {
        "n_mid_roots": len(a24),
        "ens_teacher_flips": sum(1 for x in a24 if x["ens_flipped"]),
        "ens_teacher_flip_pct": round(100.0 * sum(1 for x in a24 if x["ens_flipped"]) / max(len(a24), 1), 2),
        "ens_teacher_gain_bps": _ci([x["ens_gain_bps"] for x in a24]),
        "search_vs_as1_flips": sum(1 for x in a24 if x["search_flipped"]),
        "search_vs_as1_flip_pct": round(100.0 * sum(1 for x in a24 if x["search_flipped"]) / max(len(a24), 1), 2),
        "search_vs_as1_gain_bps": _ci([x["search_gain_bps"] for x in a24]),
    }

    a3 = res_by_kind["audit3_crn"]
    a3_sum = {}
    for st_k in ("ALL", "bag_1_2", "bag_3_7", "bag_8_14"):
        sub = a3 if st_k == "ALL" else [x for x in a3 if x["stratum"] == st_k]
        a3_sum[st_k] = {
            "n_states": len(sub),
            "mean_wp_rmse": round(float(np.mean([x["wp_rmse"] for x in sub])), 5) if sub else 0.0,
            "mean_wp_max_abs": round(float(np.mean([x["wp_max_abs"] for x in sub])), 5) if sub else 0.0,
            "mean_sp_rmse": round(float(np.mean([x["sp_rmse"] for x in sub])), 3) if sub else 0.0,
            "top1_wp_flip_pct": round(100.0 * sum(1 for x in sub if x["top1_wp_flip"]) / max(len(sub), 1), 2),
            "top1_sp_flip_pct": round(100.0 * sum(1 for x in sub if x["top1_sp_flip"]) / max(len(sub), 1), 2),
            "old_label_regret_bps": _ci([x["regret_on_wp_bps"] for x in sub]),
        }

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "audit1a_remaining_bag12_flips": a1a,
        "audit1b_bag12_candidate_completeness": a1b_sum,
        "audit2_and_4_midgame_ens_leaf_and_search_ceiling": a24_sum,
        "audit3_crn_sim_label_contamination": a3_sum,
    }
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[Zero-Train Audits DONE in {report['elapsed_sec']}s] -> {out_p}", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
