#!/usr/bin/env python3
"""Rung 13 Phase 1B (Stage 2 — 8xH100):
  1. ZeroBerry shadow moves on Macondo turns (`mover == 1`) across the sampled arms
     (with exact replayed Belief v2 history so ZB sees the identical public state).
  2. Exact `bag == 0` solver audit at 2,000,000 movegens on EVERY sampled ZB `bag == 0` turn
     (flags ANY proven-exact WDL flip where ZB's logged `zb_exact_solve["is_exact"]` was True).
  3. Exact `bag in (1, 2)` solver audit at 256,000 movegens on EVERY sampled ZB `bag in (1, 2)` turn
     comparing `[a_ZB, a_MAC]` (and top-M exact) under both Belief v2 and exact hypergeometric prior.
  4. Exact zero-mean R11 AIVAT draw-luck covariate (`CachedVLeaf-10L`, M=64 exchangeable draws from
     true pre-draw bag B_s) across ALL 512 pairs (1,024 games).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.macondo_bridge import csr_move_to_siu, siu_move_to_csr_idx
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, start_seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _sample_true_bag_draws(true_bag: np.ndarray, k_draw: int, m_draws: int, rng: np.random.Generator) -> np.ndarray:
    pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), true_bag.astype(np.int64))
    n = int(pool.size)
    out = np.zeros((m_draws, ALPHABET_SIZE), dtype=np.uint8)
    if k_draw <= 0 or n < k_draw:
        return out
    for i in range(m_draws):
        pick = rng.choice(n, size=k_draw, replace=False)
        np.add.at(out[i], pool[pick], 1)
    return out


def _encode_vleaf_cache_pre_step(
    cv: CachedVLeafEvaluator, obs, csr, move_local: int
) -> tuple[dict[str, Any], float, float]:
    """Encode CachedVLeaf board cache BEFORE stepping `vec` (which mutates obs/csr in place)."""
    lo0 = int(csr.move_offsets[0])
    flat_idx = np.array([lo0 + int(move_local)], dtype=np.int64)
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


def _score_vleaf_cache(
    cv: CachedVLeafEvaluator, cache: dict[str, Any], opp_mr: np.ndarray, my_mr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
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


def _make_search_cfg(rel: dict[str, Any], num_threads: int = 2, ov: dict[str, Any] | None = None) -> SearchConfig:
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
        rollout_as_min_bag=int(spec.get("search_rollout_as_min_bag", 3)),
        opp_as_k=int(spec.get("search_opp_as_k", 2)),
        late_bag_thresh=int(spec.get("search_late_bag", 14)),
        hybrid_bag_thresh=int(spec.get("search_hybrid_bag", 0)),
        late_worlds_cap=int(spec.get("search_late_worlds_cap", 160)),
        late_search_m=int(spec.get("search_late_search_m", 18)),
        late_halve_m2=int(spec.get("search_late_halve_m2", 6)),
        late_worlds_r2=int(spec.get("search_late_worlds_r2", 256)),
        late_stage1_tau_wp=float(spec.get("search_late_stage1_tau_wp", 0.08)),
        late_prior_tau_wp=float(spec.get("search_late_tau_wp", -1.0)),
        late_rollout_as_k=int(spec.get("search_late_rollout_as_k", 4)),
        late_peg_v2=True,
        late_peg_all_legal=True,
        late_peg_prop_k=0,
        calibrated_tau=tuple(spec["search_calibrated_tau"]),
        prior_tau_wp=float(spec.get("search_tau_wp", 0.045)),
        early_exit_wp_gap=float(spec.get("search_early_gap", 0.08)),
        prune_wp_gap=float(spec.get("search_prune_gap", 0.07)),
        adaptive_halve_z=float(spec.get("search_adaptive_halve_z", 2.0)),
        eoc_stop_eps=float(spec.get("search_eoc_stop_eps", 2e-4)),
        eoc_chunk_worlds=int(spec.get("search_eoc_chunk_worlds", 96)),
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=int(spec.get("eg_movegen_budget", 256000)),
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8000)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32000)),
        bag12_branch_and_bound=True,
        num_threads=num_threads,
    )


def _eval_move_eg_2m(
    vec: VecGameEnv,
    tmp_vec: VecGameEnv,
    move_siu: str,
    root_mover: int,
    budget: int = 2_000_000,
) -> dict[str, Any]:
    """Evaluate a specific bag==0 root move at 2M movegen budget by stepping 1 ply and solving opp reply."""
    tmp_vec.copy_slot_from(vec, 0, 0)
    obs0, csr0 = tmp_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    mi0 = siu_move_to_csr_idx(move_siu, obs0.board_tiles[0], obs0.board_is_blank[0], csr0, env_idx=0)
    ml0 = mi0 - int(csr0.move_offsets[0])
    obs1, _ = tmp_vec.step_obs_gen_csr(
        np.array([int(ml0)], dtype=np.int32),
        auto_reply_policy=Policy.NONE,
        sort_moves=False,
        sort_by_equity=False,
    )
    if bool(obs1.game_over[0]):
        s0, s1 = tmp_vec.get_scores()
        sp = (int(s0[0]) - int(s1[0])) if root_mover == 0 else (int(s1[0]) - int(s0[0]))
        return {
            "final_spread": int(sp),
            "wdl": 1.0 if sp > 0 else (0.5 if sp == 0 else 0.0),
            "is_exact": True,
            "depth": 1,
        }
    # Opponent is now on turn! Solve opponent's exact WDL (`first_win=True`, [-1, +1] window) at 2M movegens.
    b_idx, b_sp, b_dep, b_st = tmp_vec.solve_endgame(
        plies=0,
        movegen_budget=int(budget),
        first_win=True,
        return_stats=True,
    )
    opp_lead_now = int(obs1.my_score[0]) - int(obs1.opp_score[0])
    opp_final_sp = opp_lead_now + int(b_sp[0])
    my_final_sp = -opp_final_sp
    is_ex = bool(b_st["is_exact"][0])
    return {
        "final_spread": int(my_final_sp),
        "wdl": 1.0 if my_final_sp > 0 else (0.5 if my_final_sp == 0 else 0.0),
        "is_exact": bool(is_ex),
        "depth": int(b_dep[0]),
    }


def _worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    sampled_set: set[int],
    shadow_mac_map: dict[int, dict[str, Any]],
    aivat_draws: int,
    eg2m_budget: int,
    bag12_budget: int,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=True,
            compile_models=False,
            num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
            coarse_filter_k=int(rel.get("coarse_q_k", 64)),
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
        )
        cv_pol = CachedVLeafEvaluator.from_checkpoint(
            rel["cached_vleaf_checkpoint"],
            ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
            device=device,
            use_bf16=True,
            num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"],
            ctx=ctx,
            device=device,
            observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True,
            num_samples=int(rel.get("belief_samples", 1024)),
            defensive_eps=float(rel.get("belief_eps", 0.15)),
            logit_scale=float(rel.get("belief_scale", 1.0)),
            max_bag=86,
            min_bag=1,
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )
        srch_prod = OnlineASSearchPolicy(
            ctx, as_pol, _make_search_cfg(rel, num_threads=2), cached_vleaf=cv_pol, rollout_as_policy=ro_pol
        )
        srch_b12_ref = OnlineASSearchPolicy(
            ctx,
            as_pol,
            _make_search_cfg(
                rel,
                num_threads=2,
                ov={
                    "search_bag1_eg_movegen_budget": int(bag12_budget),
                    "search_bag2_eg_movegen_budget": int(bag12_budget),
                    "search_bag12_bnb": False,  # evaluate BOTH exact [a_ZB, a_MAC] without pruning
                },
            ),
            cached_vleaf=cv_pol,
            rollout_as_policy=ro_pol,
        )

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as tmp_vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
                pvs = [pv0, pv1]
                while True:
                    pair = task_q.get()
                    if pair is None:
                        break
                    pair_idx = int(pair["pair_idx"])
                    seed = int(pair["seed"])
                    is_sampled = pair_idx in sampled_set
                    mac_sh_turns = shadow_mac_map.get(pair_idx, {})

                    pair_aivat_games: list[dict[str, Any]] = []
                    pair_zb_shadow_mac_turns: dict[str, dict[str, Any]] = {}
                    pair_bag0_audits: list[dict[str, Any]] = []
                    pair_bag12_audits: list[dict[str, Any]] = []

                    for g_idx, g in enumerate(pair["games"]):
                        start_seat = int(g["start_seat"])
                        rng_av = np.random.default_rng(_dseed("r13_aivat", seed, start_seat, 0))
                        vec.reset_paired(
                            np.array([seed], dtype=np.uint64),
                            np.array([start_seat], dtype=np.int32),
                        )
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in range(2)]
                        has_prev = [False, False]
                        last_pub = [None, None]
                        last_board = [None, None]
                        last_sc = [0, 0]
                        last_sp_bef = [0, 0]

                        aivat_zb_wp_sum = 0.0
                        aivat_mac_wp_sum = 0.0
                        aivat_zb_sp_sum = 0.0
                        aivat_mac_sp_sum = 0.0
                        # Track opening deal luck? (paired deal cancels opening deal in pair diff, but keep draw luck!)
                        for t in g["turns"]:
                            ply = int(t["ply"])
                            mover = int(t["mover"])
                            opp = 1 - mover
                            bag = int(obs.bag_size[0])
                            lo = int(csr.move_offsets[0])
                            board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy()

                            move_idx = siu_move_to_csr_idx(
                                str(t["siu_move"]), board_before, blank_before, csr, env_idx=0
                            )
                            move_local = move_idx - lo

                            # Build Belief v2 posterior for `mover` if sampled & needed
                            opp_post = None
                            if (
                                is_sampled
                                and 1 <= bag <= 86
                                and has_prev[mover]
                                and last_pub[mover] is not None
                                and last_board[mover] is not None
                            ):
                                inf_s = _dseed("r13_s2_bel", seed, start_seat, ply)
                                opp_post = belief_pol.infer(
                                    obs,
                                    pvs[mover],
                                    last_board[mover],
                                    last_pub[mover],
                                    last_sc[mover],
                                    ht[mover].copy_array(),
                                    np.random.default_rng(inf_s),
                                )

                            # (1) ZeroBerry shadow move on Macondo turns (mover == 1) in sampled arms
                            if is_sampled and mover == 1:
                                det_s = _dseed("r13_zb_shadow", seed, start_seat, ply)
                                zb_det: dict[str, Any] = {}
                                zb_mv_loc = srch_prod.choose_move(
                                    vec, obs, csr, det_seed=det_s, opp_posterior=opp_post, out_details=zb_det
                                )
                                zb_siu = csr_move_to_siu(
                                    board_before, blank_before, csr, lo + int(zb_mv_loc), is_opponent_last_move=False
                                )
                                pair_zb_shadow_mac_turns[f"{g_idx}:{ply}"] = {
                                    "zb_shadow_siu": zb_siu,
                                    "zb_shadow_mode": str(zb_det.get("mode", "")),
                                    "agrees_exact_str": (zb_siu == str(t["siu_move"])),
                                }

                            # (2) Exact bag==0 2M-movegen audit on sampled ZeroBerry turns
                            if is_sampled and mover == 0 and bag == 0:
                                key = f"{g_idx}:{ply}"
                                mac_sh_siu = (mac_sh_turns.get(key) or {}).get("mac_shadow_siu")
                                my_sc = int(obs.my_score[0])
                                opp_sc = int(obs.opp_score[0])
                                lead_now = my_sc - opp_sc
                                # Solve root WDL exact (`first_win=True`) at 2M movegens!
                                b_idx, b_sp, b_dep, b_st = vec.solve_endgame(
                                    plies=0,
                                    movegen_budget=int(eg2m_budget),
                                    first_win=True,
                                    return_stats=True,
                                )
                                opt_exact = bool(b_st["is_exact"][0])
                                opt_loc = int(b_idx[0])
                                opt_sp = lead_now + int(b_sp[0])
                                opt_wdl = 1.0 if opt_sp > 0 else (0.5 if opt_sp == 0 else 0.0)
                                opt_siu = (
                                    csr_move_to_siu(
                                        board_before, blank_before, csr, lo + opt_loc, is_opponent_last_move=False
                                    )
                                    if opt_loc >= 0
                                    else ""
                                )
                                zb_siu_now = str(t["siu_move"])
                                if opt_loc >= 0 and opt_loc == move_local:
                                    zb_ev = {
                                        "final_spread": int(opt_sp),
                                        "wdl": float(opt_wdl),
                                        "is_exact": bool(opt_exact),
                                        "depth": int(b_dep[0]),
                                    }
                                else:
                                    zb_ev = _eval_move_eg_2m(
                                        vec, tmp_vec, zb_siu_now, 0, budget=eg2m_budget
                                    )
                                mac_ev = None
                                if mac_sh_siu is not None:
                                    mac_mi = siu_move_to_csr_idx(
                                        str(mac_sh_siu), board_before, blank_before, csr, env_idx=0
                                    )
                                    if (mac_mi - lo) == move_local:
                                        mac_ev = zb_ev
                                    elif opt_loc >= 0 and (mac_mi - lo) == opt_loc:
                                        mac_ev = {
                                            "final_spread": int(opt_sp),
                                            "wdl": float(opt_wdl),
                                            "is_exact": bool(opt_exact),
                                            "depth": int(b_dep[0]),
                                        }
                                    else:
                                        mac_ev = _eval_move_eg_2m(
                                            vec, tmp_vec, str(mac_sh_siu), 0, budget=eg2m_budget
                                        )
                                logged_ex = t.get("zb_exact_solve") or {}
                                pair_bag0_audits.append(
                                    {
                                        "pair_idx": pair_idx,
                                        "seed": seed,
                                        "arm": pair["arm"],
                                        "g_idx": g_idx,
                                        "ply": ply,
                                        "lead_now": lead_now,
                                        "zb_siu": str(t["siu_move"]),
                                        "mac_siu": mac_sh_siu,
                                        "opt_siu": opt_siu,
                                        "zb_claimed_exact": bool(logged_ex.get("is_exact", False)),
                                        "zb_logged_mode": str(t.get("zb_mode", "")),
                                        "opt_is_exact": bool(opt_exact),
                                        "opt_final_spread": int(opt_sp),
                                        "opt_wdl": float(opt_wdl),
                                        "zb_eval": zb_ev,
                                        "mac_eval": mac_ev,
                                        "proven_wdl_flip": bool(
                                            opt_exact and zb_ev["is_exact"] and (opt_wdl > zb_ev["wdl"] + 1e-6)
                                        ),
                                        "proven_bug_claimed_exact": bool(
                                            bool(logged_ex.get("is_exact", False))
                                            and opt_exact
                                            and zb_ev["is_exact"]
                                            and (opt_wdl > zb_ev["wdl"] + 1e-6)
                                        ),
                                    }
                                )

                            # (3) Exact bag in (1, 2) 256k-movegen audit on sampled disagreeing ZB turns
                            if is_sampled and mover == 0 and bag in (1, 2):
                                key = f"{g_idx}:{ply}"
                                mac_sh_siu = (mac_sh_turns.get(key) or {}).get("mac_shadow_siu")
                                agrees = (mac_sh_siu is None) or (mac_sh_siu == str(t["siu_move"]))
                                if not agrees:
                                    mac_mi = siu_move_to_csr_idx(
                                        mac_sh_siu, board_before, blank_before, csr, env_idx=0
                                    )
                                    mac_loc = mac_mi - lo
                                    cands = np.array([move_local, mac_loc], dtype=np.int32)
                                    pri_wp = np.array([0.5, 0.5], dtype=np.float32)
                                    pri_sp = np.array([0.0, 0.0], dtype=np.float32)
                                    out_bel: dict[str, Any] = {}
                                    out_unif: dict[str, Any] = {}
                                    if bag == 1:
                                        srch_b12_ref._solve_bag1_exact(
                                            vec, obs, 0, cands, pri_wp, pri_sp,
                                            opp_posterior=opp_post, out_exact_wp=out_bel,
                                        )
                                        srch_b12_ref._solve_bag1_exact(
                                            vec, obs, 0, cands, pri_wp, pri_sp,
                                            opp_posterior=None, out_exact_wp=out_unif,
                                        )
                                    else:
                                        srch_b12_ref._solve_bag2_exact(
                                            vec, obs, csr, 0, cands, pri_wp, pri_sp,
                                            opp_posterior=opp_post, out_exact_wp=out_bel,
                                        )
                                        srch_b12_ref._solve_bag2_exact(
                                            vec, obs, csr, 0, cands, pri_wp, pri_sp,
                                            opp_posterior=None, out_exact_wp=out_unif,
                                        )
                                    bel_wp = out_bel.get("exact_wp", np.array([0.5, 0.5]))
                                    uni_wp = out_unif.get("exact_wp", np.array([0.5, 0.5]))
                                    pair_bag12_audits.append(
                                        {
                                            "pair_idx": pair_idx,
                                            "seed": seed,
                                            "arm": pair["arm"],
                                            "g_idx": g_idx,
                                            "ply": ply,
                                            "bag": bag,
                                            "zb_siu": str(t["siu_move"]),
                                            "mac_siu": mac_sh_siu,
                                            "zb_mode": str(t.get("zb_mode", "")),
                                            "bel_zb_wp": float(bel_wp[0]),
                                            "bel_mac_wp": float(bel_wp[1]),
                                            "bel_delta": float(bel_wp[1] - bel_wp[0]),
                                            "unif_zb_wp": float(uni_wp[0]),
                                            "unif_mac_wp": float(uni_wp[1]),
                                            "unif_delta": float(uni_wp[1] - uni_wp[0]),
                                            "worlds": int(out_bel.get("worlds", 0)),
                                        }
                                    )

                            # (4) Exact R11 AIVAT draw-luck covariate (ALL 512 pairs!)
                            mtype = int(csr.move_type[move_idx])
                            tplay = int(csr.tiles_played[move_idx])
                            leave_cnt = csr.leave_counts[move_idx].copy()
                            opp_rack_true = vec.get_opp_racks()[0].copy()
                            unseen_pre = obs.unseen_counts[0].copy()
                            true_bag = np.maximum(
                                unseen_pre.astype(np.int16) - opp_rack_true.astype(np.int16), 0
                            ).astype(np.uint8)
                            k_draw = min(bag, tplay) if mtype == 0 else (tplay if mtype == 1 else 0)
                            has_rand_draw = (k_draw > 0) and (int(true_bag.sum()) > k_draw)
                            vl_cache = None
                            if has_rand_draw:
                                vl_cache, _, _ = _encode_vleaf_cache_pre_step(cv_pol, obs, csr, move_local)

                            # Snapshot prev_vec for opponent's belief tracker BEFORE stepping
                            if is_sampled:
                                pvs[opp].copy_slot_from(vec, 0, 0)
                                last_board[opp] = board_before.copy()
                                last_pub[opp] = extract_public_opp_move(board_before, bag, csr, move_idx)
                                last_sc[opp] = int(csr.score[move_idx])
                                last_sp_bef[opp] = int(obs.my_score[0]) - int(obs.opp_score[0])
                                has_prev[opp] = True

                            obs, csr = vec.step_obs_gen_csr(
                                np.array([move_local], dtype=np.int32),
                                auto_reply_policy=Policy.NONE,
                                sort_moves=False,
                                sort_by_equity=False,
                            )

                            if has_rand_draw and vl_cache is not None:
                                if int(obs.player_on_turn[0]) != mover:
                                    actual_my_after = vec.get_opp_racks()[0].copy()
                                else:
                                    actual_my_after = obs.my_rack[0].copy()
                                rand_draws = _sample_true_bag_draws(true_bag, k_draw, aivat_draws, rng_av)
                                my_mr = np.empty((1, 1 + aivat_draws, ALPHABET_SIZE), dtype=np.uint8)
                                my_mr[0, 0] = actual_my_after
                                my_mr[0, 1:] = np.clip(
                                    leave_cnt[None, :].astype(np.int16) + rand_draws.astype(np.int16), 0, 255
                                ).astype(np.uint8)
                                opp_mr = np.broadcast_to(
                                    opp_rack_true[None, None, :], (1, 1 + aivat_draws, ALPHABET_SIZE)
                                ).copy()
                                vl_wp, vl_sp = _score_vleaf_cache(cv_pol, vl_cache, opp_mr, my_mr)
                                dl_wp = float(vl_wp[0] - vl_wp[1:].mean())
                                dl_sp = float(vl_sp[0] - vl_sp[1:].mean())
                                if mover == 0:
                                    aivat_zb_wp_sum += dl_wp
                                    aivat_zb_sp_sum += dl_sp
                                else:
                                    aivat_mac_wp_sum += dl_wp
                                    aivat_mac_sp_sum += dl_sp

                            if is_sampled and last_pub[opp] is not None and not bool(obs.game_over[0]):
                                mt_o = int(last_pub[opp].move_type)
                                opp_rs_o = int(obs.opp_rack_size[0])
                                if mt_o == 0:
                                    dr_o = min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played))
                                    kk_o = max(0, opp_rs_o - dr_o)
                                elif mt_o == 1:
                                    kk_o = max(0, 7 - int(last_pub[opp].tiles_played))
                                else:
                                    kk_o = opp_rs_o
                                ht[opp].push(last_pub[opp], last_sc[opp], last_sp_bef[opp], kk_o)

                        pair_aivat_games.append(
                            {
                                "start_seat": start_seat,
                                "win": float(g["win"]),
                                "spread": int(g["spread"]),
                                "aivat_zb_wp": round(aivat_zb_wp_sum, 6),
                                "aivat_mac_wp": round(aivat_mac_wp_sum, 6),
                                "aivat_net_wp": round(aivat_zb_wp_sum - aivat_mac_wp_sum, 6),
                                "aivat_zb_sp": round(aivat_zb_sp_sum, 3),
                                "aivat_mac_sp": round(aivat_mac_sp_sum, 3),
                                "aivat_net_sp": round(aivat_zb_sp_sum - aivat_mac_sp_sum, 3),
                            }
                        )

                    res_q.put(
                        {
                            "kind": "pair",
                            "pair_idx": pair_idx,
                            "seed": seed,
                            "arm": pair["arm"],
                            "is_sampled": is_sampled,
                            "aivat_games": pair_aivat_games,
                            "zb_shadow_mac_turns": pair_zb_shadow_mac_turns,
                            "bag0_audits": pair_bag0_audits,
                            "bag12_audits": pair_bag12_audits,
                        }
                    )
        finally:
            srch_b12_ref.close()
            srch_prod.close()
            belief_pol.close()
            cv_pol.close()
            ro_pol.close()
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback

        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rung 13 Phase 1B Stage 2: ZB shadow, exact bag 0/1/2 audit & AIVAT.")
    p.add_argument("--traces", required=True)
    p.add_argument("--shadow-mac", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    p.add_argument("--out", required=True)
    p.add_argument("--aivat-draws", type=int, default=64)
    p.add_argument("--eg2m-budget", type=int, default=2_000_000)
    p.add_argument("--bag12-budget", type=int, default=256_000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-pairs", type=int, default=0, help="Optional cap on pairs for fast smoke testing (0 = all).")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    meta = json.loads(Path(args.meta).read_text())
    sampled_set = set(int(x) for x in meta["sampled_pair_indices"])

    shadow_mac_map: dict[int, dict[str, Any]] = {}
    with open(args.shadow_mac, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                shadow_mac_map[int(r["pair_idx"])] = r["shadow_zb_turns"]

    pairs: list[dict[str, Any]] = []
    with open(args.traces, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                pairs.append(json.loads(ln))
    pairs.sort(key=lambda r: int(r["pair_idx"]))
    if int(args.max_pairs) > 0:
        # Pick sampled pairs first so smoke test exercises shadow, bag0, bag12 & AIVAT!
        samp_p = [p for p in pairs if int(p["pair_idx"]) in sampled_set]
        pairs = samp_p[: int(args.max_pairs)] if samp_p else pairs[: int(args.max_pairs)]

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    n_workers = min(int(args.workers), len(pairs))
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for p in pairs:
        task_q.put(p)
    for _ in range(n_workers):
        task_q.put(None)

    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(
                w,
                gpu_ids[w % len(gpu_ids)],
                args.weights_dir,
                sampled_set,
                shadow_mac_map,
                int(args.aivat_draws),
                int(args.eg2m_budget),
                int(args.bag12_budget),
                task_q,
                res_q,
            ),
        )
        for w in range(n_workers)
    ]
    for pr in procs:
        pr.start()

    done_w = 0
    done_p = 0
    aivat_by_pair: dict[str, Any] = {}
    zb_shadow_by_pair: dict[str, Any] = {}
    bag0_all: list[dict[str, Any]] = []
    bag12_all: list[dict[str, Any]] = []

    while done_w < n_workers:
        msg = res_q.get()
        if msg["kind"] == "error":
            task_q.cancel_join_thread()
            res_q.cancel_join_thread()
            for pr in procs:
                if pr.is_alive():
                    pr.kill()
            for pr in procs:
                pr.join(timeout=2.0)
            print(f"FATAL Worker {msg['wid']} failed:\n{msg['error']}", flush=True)
            os._exit(1)
        if msg["kind"] == "done":
            done_w += 1
        else:
            done_p += 1
            p_key = str(msg["pair_idx"])
            aivat_by_pair[p_key] = {
                "seed": msg["seed"],
                "arm": msg["arm"],
                "games": msg["aivat_games"],
            }
            if msg["is_sampled"]:
                zb_shadow_by_pair[p_key] = msg["zb_shadow_mac_turns"]
                bag0_all.extend(msg["bag0_audits"])
                bag12_all.extend(msg["bag12_audits"])
            if done_p % 32 == 0 or done_p == len(pairs):
                el = time.perf_counter() - t0
                n_b0_bug = sum(1 for x in bag0_all if x["proven_bug_claimed_exact"])
                n_b0_flip = sum(1 for x in bag0_all if x["proven_wdl_flip"])
                print(
                    f"  [{done_p}/{len(pairs)} pairs | {el:.1f}s] bag0={len(bag0_all)} (flips={n_b0_flip}, claimed_exact_bugs={n_b0_bug}) bag12_disagree={len(bag12_all)}",
                    flush=True,
                )

    for pr in procs:
        pr.join()

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "aivat_by_pair": aivat_by_pair,
        "zb_shadow_by_pair": zb_shadow_by_pair,
        "bag0_audits": bag0_all,
        "bag12_audits": bag12_all,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Phase 1B-S2] DONE in {out['elapsed_sec']:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
