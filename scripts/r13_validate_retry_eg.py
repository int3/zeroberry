#!/usr/bin/env python3
"""Rung 13 Validation Suite for `late_eg_retry` (Fable + Astra 6.3 + Opus pre-registered banks).

Validates the isolated `late_eg_retry=True` fix across three clean, leak-free banks:
  - Bank A1/A2 (`bag 1–2`): sampled regression + fresh unsampled split turns vs `ref_budget`
    (`late_eg_retry=False`) proven-exact-ply0 reference.
  - Bank B (`bag 3..14` at `8k`): 128 fresh non-decided `bag 3..14` roots with per-worker warmup,
    rotated arm order (`v12_current` vs `retry_only`), paired SE/95% CIs, and an independent
    `256k` `late_eg_retry=False, late_max_plies=20` reference.
  - Bank C (Phase 1 `bag 3..14` sensitivity): re-referees all 400 sampled `bag 3..14` turns
    with `late_eg_retry=True`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.macondo_bridge import csr_move_to_siu, siu_move_to_csr_idx
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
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
        stage1_leaf_mode="",
        stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=bool(spec.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=int(spec.get("search_rollout_as_min_bag", 3)),
        opp_as_k=int(spec.get("search_opp_as_k", 2)),
        late_bag_thresh=int(spec.get("search_late_bag", 14)),
        late_max_plies=int(spec.get("search_late_max_plies", 20)),
        hybrid_bag_thresh=0,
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
        adaptive_halve_z=0.0,
        eoc_stop_eps=0.0,
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=256000,
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8000)),
        late_eg_retry=bool(spec.get("late_eg_retry", False)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32000)),
        bag12_branch_and_bound=bool(spec.get("search_bag12_bnb", True)),
        num_threads=num_threads,
    )


def _worker_bank_a(
    wid: int, gpu_id: int, weights_dir: str, ref_budget: int, task_q: mp.Queue, res_q: mp.Queue
) -> None:
    """Bank A: bag 1-2 full-candidate exact search + proven-exact-ply0 2M ref."""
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
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        sr_cur = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": False}), rollout_as_policy=ro_pol)
        sr_ret = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": True}), rollout_as_policy=ro_pol)
        sr_ref = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {
                "late_eg_retry": False, "search_bag12_bnb": False,
                "search_bag1_eg_movegen_budget": int(ref_budget),
                "search_bag2_eg_movegen_budget": int(ref_budget),
            }),
            rollout_as_policy=ro_pol,
        )
        live1 = np.array([True], dtype=np.bool_)

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    pair_idx = int(it["pair_idx"])
                    seed = int(it["seed"])
                    g_idx = int(it["g_idx"])
                    g = it["game"]
                    target_ply = int(it["ply"])
                    split_tag = str(it["split_tag"])
                    start_seat = int(g["start_seat"])

                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len))
                    has_prev = False; last_pub = None; last_board = None; last_sc = 0; last_sp_bef = 0

                    for t in g["turns"]:
                        ply = int(t["ply"])
                        lo = int(csr.move_offsets[0]); hi = int(csr.move_offsets[1])
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        if ply == target_ply:
                            bag = int(obs.bag_size[0])
                            n_moves = hi - lo
                            if bag not in (1, 2) or n_moves < 2:
                                break
                            opp_post = None
                            if has_prev and last_pub is not None and last_board is not None:
                                inf_s = _dseed("r13_va_bel", seed, start_seat, ply)
                                opp_post = belief_pol.infer(obs, pv0, last_board, last_pub, last_sc, ht.copy_array(), np.random.default_rng(inf_s))

                            # Run Stage-1 all-legal AS once (shared across all 3 arms!)
                            pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                            f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                            _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_moves, force_include_local=f_inc)
                            nc = int(nc2[0])
                            c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
                            if float(c_wp[0]) >= 0.99 or float(c_wp[0]) <= 0.01:
                                break

                            m_cap = min(48 if bag == 1 else 28, nc)
                            keep = np.arange(m_cap, dtype=np.int64)
                            if f_inc is not None:
                                fpos = [i for i in range(nc) if int(c_loc[i]) == int(f_inc[0]) and i >= m_cap]
                                if fpos:
                                    keep = np.concatenate([keep, np.asarray(fpos, dtype=np.int64)])
                            cl_k = c_loc[keep]; cw_k = c_wp[keep]; cs_k = c_sp[keep]

                            arm_picks: dict[str, int] = {}
                            arm_ms: dict[str, float] = {}
                            arm_stats: dict[str, dict[str, int]] = {}
                            arm_list = [("v12_current", sr_cur), ("retry_only", sr_ret)]
                            if (pair_idx + ply) % 2 == 1:
                                arm_list = arm_list[::-1]
                            for aname, sr in arm_list:
                                sr.bag1_exact_worlds = sr.bag1_fallback_worlds = sr.bag1_retry_exact_worlds = 0
                                sr.bag2_exact_worlds = sr.bag2_fallback_worlds = sr.bag2_retry_exact_worlds = 0
                                torch.cuda.synchronize(device)
                                t0 = time.perf_counter()
                                if bag == 1:
                                    pk = sr._solve_bag1_exact(vec, obs, 0, cl_k, cw_k, cs_k, opp_posterior=opp_post)
                                else:
                                    pk = sr._solve_bag2_exact(vec, obs, csr, 0, cl_k, cw_k, cs_k, opp_posterior=opp_post)
                                torch.cuda.synchronize(device)
                                arm_ms[aname] = round((time.perf_counter() - t0) * 1000.0, 2)
                                arm_picks[aname] = int(pk)
                                arm_stats[aname] = {
                                    "exact_ply0": int(sr.bag1_exact_worlds if bag == 1 else sr.bag2_exact_worlds),
                                    "fallback_ply0": int(sr.bag1_fallback_worlds if bag == 1 else sr.bag2_fallback_worlds),
                                    "retry_exact": int(sr.bag1_retry_exact_worlds if bag == 1 else sr.bag2_retry_exact_worlds),
                                }

                            # Check bit-identical parity when ply0 had zero fallbacks!
                            all_ply0_exact = (arm_stats["v12_current"]["fallback_ply0"] == 0)
                            parity_ok = (arm_picks["v12_current"] == arm_picks["retry_only"]) if all_ply0_exact else True

                            # Evaluate the distinct arm picks (only when arms disagree!) at 2M movegens!
                            uniq_picks = sorted(set(arm_picks.values()))
                            ref_eval: dict[str, Any] | None = None
                            if len(uniq_picks) >= 2:
                                sr_ref.bag1_exact_worlds = sr_ref.bag1_fallback_worlds = sr_ref.bag1_retry_exact_worlds = 0
                                sr_ref.bag2_exact_worlds = sr_ref.bag2_fallback_worlds = sr_ref.bag2_retry_exact_worlds = 0
                                u_arr = np.asarray(uniq_picks, dtype=np.int32)
                                p0 = np.full((len(uniq_picks),), 0.5, dtype=np.float32)
                                s0 = np.zeros((len(uniq_picks),), dtype=np.float32)
                                o_ref: dict[str, Any] = {}
                                if bag == 1:
                                    sr_ref._solve_bag1_exact(vec, obs, 0, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_ref)
                                else:
                                    sr_ref._solve_bag2_exact(vec, obs, csr, 0, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_ref)
                                fb_ref = int(sr_ref.bag1_fallback_worlds if bag == 1 else sr_ref.bag2_fallback_worlds)
                                wp_map = {int(u_arr[i]): float(o_ref["exact_wp"][i]) for i in range(len(uniq_picks))}
                                best_wp = max(wp_map.values())
                                ref_eval = {
                                    "ref_all_ply0_exact": (fb_ref == 0),
                                    "ref_fallback_ply0": fb_ref,
                                    "regret_bps": {k: round((best_wp - wp_map[v]) * 1e4, 2) for k, v in arm_picks.items()},
                                    "wp_by_arm": {k: round(wp_map[v], 6) for k, v in arm_picks.items()},
                                }
                            if max(arm_ms.values()) > 15000.0:
                                print(f"  [SLOW Bank A] pair={pair_idx} g={g_idx} ply={ply} bag={bag} ms={arm_ms} stats={arm_stats}", flush=True)
                            res_q.put({
                                "kind": "row",
                                "pair_idx": pair_idx, "g_idx": g_idx, "ply": ply, "bag": bag,
                                "split_tag": split_tag,
                                "all_ply0_exact": all_ply0_exact, "parity_ok": parity_ok,
                                "disagree": len(uniq_picks) >= 2,
                                "arm_ms": arm_ms, "arm_stats": arm_stats, "ref_eval": ref_eval,
                            })
                            break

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
        finally:
            sr_ref.close(); sr_ret.close(); sr_cur.close()
            belief_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _worker_bank_bc(
    wid: int, gpu_id: int, weights_dir: str, task_q: mp.Queue, res_q: mp.Queue
) -> None:
    """Bank B (bag 3..14 at 8k timing + accuracy) AND Bank C (Phase 1 bag 3..14 re-referee with retry)."""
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
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        sr_cur = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": False}), rollout_as_policy=ro_pol)
        sr_ret = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": True}), rollout_as_policy=ro_pol)
        # Unbiased 256k reference (late_eg_retry=False, late_max_plies=20 — matches arm plies & avoids shared retry!)
        sr_ref256 = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {"late_eg_retry": False, "search_late_eg_movegen_budget": 256000, "search_late_max_plies": 20}),
            rollout_as_policy=ro_pol,
        )
        sr_ref_c = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {"late_eg_retry": True, "search_late_eg_movegen_budget": 8000, "search_late_max_plies": 40}),
            rollout_as_policy=ro_pol,
        )
        # Explicit worker warmup (GPU kernels + C++ thread pool) before timing any Bank B root!
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as wv:
            wv.reset_paired(np.array([100001], dtype=np.uint64), np.array([0], dtype=np.int32))
            w_obs, w_csr = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            _ = as_pol.score_top_k(w_obs, w_csr, np.array([True], dtype=np.bool_), top_k=4)
            _ = ro_pol.score_top_k(w_obs, w_csr, np.array([True], dtype=np.bool_), top_k=4)
            torch.cuda.synchronize(device)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    kind = it["kind"]
                    pair_idx = int(it["pair_idx"]); seed = int(it["seed"])
                    g_idx = int(it["g_idx"]); g = it["game"]
                    target_ply = int(it["ply"]); start_seat = int(g["start_seat"])

                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len))
                    has_prev = False; last_pub = None; last_board = None; last_sc = 0; last_sp_bef = 0

                    for t in g["turns"]:
                        ply = int(t["ply"]); lo = int(csr.move_offsets[0])
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        if ply == target_ply:
                            bag = int(obs.bag_size[0])
                            opp_post = None
                            if has_prev and last_pub is not None and last_board is not None:
                                inf_s = _dseed("r13_vbc_bel", seed, start_seat, ply)
                                opp_post = belief_pol.infer(obs, pv0, last_board, last_pub, last_sc, ht.copy_array(), np.random.default_rng(inf_s))

                            if kind == "bank_b":
                                scands = t.get("zb_searched_cands") or []
                                if len(scands) < 2:
                                    break
                                c0 = siu_move_to_csr_idx(scands[0][0], board_before, blank_before, csr, 0) - lo
                                c1 = siu_move_to_csr_idx(scands[1][0], board_before, blank_before, csr, 0) - lo
                                cands = np.array([c0, c1], dtype=np.int32)
                                rng_b = np.random.default_rng(_dseed("r13_vb_w", seed, start_seat, ply))
                                seeds = rng_b.integers(1, (1 << 63) - 1, size=64, dtype=np.uint64)
                                lv, ex = _sample_leaves(opp_post, 64, rng_b)
                                ms_map = {}; wp_map = {}
                                arm_order = [("v12_current", sr_cur), ("retry_only", sr_ret)]
                                if (pair_idx + ply) % 2 == 1:
                                    arm_order = arm_order[::-1]
                                for aname, sr in arm_order:
                                    torch.cuda.synchronize(device)
                                    t0 = time.perf_counter()
                                    w = sr._eval_worlds_for_cands(vec, 0, bag, cands, seeds, leaf_mode_override="as_ply2_k1", use_spread=False, world_opp_leaves=lv, world_opp_exch=ex, parent_obs=obs, parent_csr=csr, allow_late_as=True)
                                    torch.cuda.synchronize(device)
                                    ms_map[aname] = round((time.perf_counter() - t0) * 1000.0, 2)
                                    wp_map[aname] = w
                                w_ref = sr_ref256._eval_worlds_for_cands(vec, 0, bag, cands, seeds, leaf_mode_override="as_ply2_k1", use_spread=False, world_opp_leaves=lv, world_opp_exch=ex, parent_obs=obs, parent_csr=csr, allow_late_as=True)
                                res_q.put({
                                    "kind": "bank_b",
                                    "pair_idx": pair_idx, "bag": bag,
                                    "stratum": "bag_3_7" if bag <= 7 else "bag_8_14",
                                    "ms": ms_map,
                                    "flips": {k: int((wp_map[k] != w_ref).sum()) for k in wp_map},
                                    "n_worlds": int(w_ref.size),
                                    "mae_bps": {k: round(float(np.abs(wp_map[k] - w_ref).mean()) * 1e4, 2) for k in wp_map},
                                    "mean_diff_err_bps": {k: round(float(abs((wp_map[k][1] - wp_map[k][0]).mean() - (w_ref[1] - w_ref[0]).mean())) * 1e4, 2) for k in wp_map},
                                })
                            else:
                                # Bank C: Phase 1 bag 3..14 re-referee with late_eg_retry=True
                                zb_loc = siu_move_to_csr_idx(str(it["zb_siu"]), board_before, blank_before, csr, 0) - lo
                                mac_loc = siu_move_to_csr_idx(str(it["mac_siu"]), board_before, blank_before, csr, 0) - lo
                                cands = np.array([zb_loc, mac_loc], dtype=np.int32)
                                r_h = 192
                                rng_a = np.random.default_rng(_dseed("r13_refA", seed, start_seat, ply))
                                rng_b = np.random.default_rng(_dseed("r13_refB", seed, start_seat, ply))
                                sa = rng_a.integers(1, (1 << 63) - 1, size=r_h, dtype=np.uint64)
                                sb = rng_b.integers(1, (1 << 63) - 1, size=r_h, dtype=np.uint64)
                                lva, exa = _sample_leaves(opp_post, r_h, rng_a)
                                lvb, exb = _sample_leaves(opp_post, r_h, rng_b)
                                wa = sr_ref_c._eval_worlds_for_cands(vec, 0, bag, cands, sa, leaf_mode_override="late_terminal", use_spread=False, world_opp_leaves=lva, world_opp_exch=exa, parent_obs=obs, parent_csr=csr, allow_late_as=True)
                                wb = sr_ref_c._eval_worlds_for_cands(vec, 0, bag, cands, sb, leaf_mode_override="late_terminal", use_spread=False, world_opp_leaves=lvb, world_opp_exch=exb, parent_obs=obs, parent_csr=csr, allow_late_as=True)
                                da = float((wa[1] - wa[0]).mean()); db = float((wb[1] - wb[0]).mean())
                                res_q.put({
                                    "kind": "bank_c",
                                    "pair_idx": pair_idx, "arm": it["arm"], "phase": it["phase"],
                                    "delta_a": da, "delta_b": db,
                                })
                            break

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
        finally:
            sr_ref_c.close(); sr_ref256.close(); sr_ret.close(); sr_cur.close()
            belief_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--meta", default="artifacts/r13/phase1b_meta.json")
    ap.add_argument("--turns", default="artifacts/r13/phase1b_turns.jsonl")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--out", default="runs/r13-retry-eg-val/report.json")
    ap.add_argument("--ref-budget", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--only-bank-b", action="store_true", help="Run only warmed/rotated Bank B (bag 3..14).")
    args = ap.parse_args()
    t0 = time.perf_counter()

    meta = json.loads(Path(args.meta).read_text())
    sampled_set = set(int(x) for x in meta["sampled_pair_indices"])
    pairs = [json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()]
    pair_by_id = {int(p["pair_idx"]): p for p in pairs}

    # Bank A items: bag 1-2 ZB turns split into regression (sampled) vs FRESH (unsampled 287 split pairs!)
    bank_a_items = []
    for p in pairs:
        tag = "regression_sampled" if int(p["pair_idx"]) in sampled_set else "fresh_unsampled_split"
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) == 0 and int(t["bag_before"]) in (1, 2):
                    bank_a_items.append({"pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g, "split_tag": tag})

    # Bank B items: 128 fresh bag 3..14 roots (64 bag 3..7 + 64 bag 8..14 from unsampled split pairs!)
    b_37, b_814 = [], []
    for p in pairs:
        if int(p["pair_idx"]) in sampled_set:
            continue
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) != 0 or t.get("zb_mode") != "late_peg":
                    continue
                b = int(t["bag_before"])
                if 3 <= b <= 7 and len(b_37) < 64:
                    b_37.append({"kind": "bank_b", "pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                elif 8 <= b <= 14 and len(b_814) < 64:
                    b_814.append({"kind": "bank_b", "pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})

    # Bank C items: ALL bag 3..14 disagreeing ZB turns from Phase 1B
    bank_c_items = []
    for ln in open(args.turns, encoding="utf-8"):
        r = json.loads(ln)
        if r["role"] == "zb_turn" and (not r["agrees"]) and 3 <= int(r["bag"]) <= 14:
            p = pair_by_id[int(r["pair_idx"])]
            bank_c_items.append({
                "kind": "bank_c", "pair_idx": int(r["pair_idx"]), "seed": int(p["seed"]),
                "g_idx": int(r["g_idx"]), "ply": int(r["ply"]), "game": p["games"][int(r["g_idx"])],
                "arm": r["arm"], "phase": r["phase"], "zb_siu": r["zb_siu"], "mac_siu": r["mac_siu"],
            })

    print(
        f"[R13 retry_eg Val] Bank A={len(bank_a_items)} bag1-2 turns "
        f"(fresh={sum(x['split_tag']=='fresh_unsampled_split' for x in bank_a_items)}, reg={sum(x['split_tag']=='regression_sampled' for x in bank_a_items)}), "
        f"Bank B={len(b_37)+len(b_814)} fresh bag3-14 roots, Bank C={len(bank_c_items)} Phase1 bag3-14 re-referee turns",
        flush=True,
    )

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    ctx_mp = mp.get_context("spawn")

    # Run Bank A
    rows_a = []
    if not args.only_bank_b:
        nw_a = min(int(args.workers), len(bank_a_items))
        tq_a: mp.Queue = ctx_mp.Queue(); rq_a: mp.Queue = ctx_mp.Queue()
        for it in bank_a_items:
            tq_a.put(it)
        for _ in range(nw_a):
            tq_a.put(None)
        procs_a = [ctx_mp.Process(target=_worker_bank_a, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, int(args.ref_budget), tq_a, rq_a)) for w in range(nw_a)]
        for pr in procs_a: pr.start()
        dw = 0
        while dw < nw_a:
            m = rq_a.get()
            if m["kind"] == "error":
                tq_a.cancel_join_thread(); rq_a.cancel_join_thread()
                for pr in procs_a:
                    if pr.is_alive(): pr.kill()
                print(f"FATAL Bank A worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
            if m["kind"] == "done": dw += 1
            else:
                rows_a.append(m)
                if len(rows_a) % 100 == 0:
                    print(f"  [Bank A] {len(rows_a)} rows ({time.perf_counter()-t0:.1f}s)...", flush=True)
        for pr in procs_a: pr.join()
        print(f"  [Bank A done | {time.perf_counter()-t0:.1f}s] evaluated {len(rows_a)} non-decided bag 1-2 turns", flush=True)

    # Run Bank B + Bank C together
    bc_items = (b_37 + b_814) if args.only_bank_b else (b_37 + b_814 + bank_c_items)
    nw_bc = min(int(args.workers), len(bc_items))
    tq_bc: mp.Queue = ctx_mp.Queue(); rq_bc: mp.Queue = ctx_mp.Queue()
    for it in bc_items:
        tq_bc.put(it)
    for _ in range(nw_bc):
        tq_bc.put(None)
    procs_bc = [ctx_mp.Process(target=_worker_bank_bc, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, tq_bc, rq_bc)) for w in range(nw_bc)]
    for pr in procs_bc: pr.start()
    rows_b, rows_c = [], []; dw = 0
    while dw < nw_bc:
        m = rq_bc.get()
        if m["kind"] == "error":
            tq_bc.cancel_join_thread(); rq_bc.cancel_join_thread()
            for pr in procs_bc:
                if pr.is_alive(): pr.kill()
            print(f"FATAL Bank BC worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
        if m["kind"] == "done": dw += 1
        elif m["kind"] == "bank_b": rows_b.append(m)
        else: rows_c.append(m)
    for pr in procs_bc: pr.join()
    print(f"  [Bank B+C done | {time.perf_counter()-t0:.1f}s] B={len(rows_b)} roots, C={len(rows_c)} turns", flush=True)

    # Summarize Bank A (split into fresh vs regression vs pooled!)
    def _sum_a(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub: return {}
        parity_elig = [x for x in sub if x["all_ply0_exact"]]
        parity_pass = sum(1 for x in parity_elig if x["parity_ok"])
        arms = ("v12_current", "retry_only")
        out_arms = {}
        # Paired regret against proven-exact-ply0 ref (all turns where arms agreed have 0 regret!)
        for a in arms:
            ms = np.array([x["arm_ms"][a] for x in sub], dtype=np.float64)
            ex0 = sum(x["arm_stats"][a]["exact_ply0"] for x in sub)
            fb0 = sum(x["arm_stats"][a]["fallback_ply0"] for x in sub)
            ret = sum(x["arm_stats"][a]["retry_exact"] for x in sub)
            reg_ex = []
            reg_all = []
            for x in sub:
                if not x["disagree"]:
                    reg_ex.append(0.0); reg_all.append(0.0)
                elif x["ref_eval"] is not None:
                    r_val = float(x["ref_eval"]["regret_bps"][a])
                    reg_all.append(r_val)
                    if x["ref_eval"]["ref_all_ply0_exact"]:
                        reg_ex.append(r_val)
            ra = np.asarray(reg_ex, dtype=np.float64)
            out_arms[a] = {
                "mean_ms": round(float(ms.mean()), 1),
                "p50_ms": round(float(np.percentile(ms, 50)), 1),
                "p95_ms": round(float(np.percentile(ms, 95)), 1),
                "exact_ply0_pct": round(100.0 * ex0 / max(ex0 + fb0, 1), 2),
                "eventual_exact_pct": round(100.0 * (ex0 + ret) / max(ex0 + fb0, 1), 2),
                "regret_proven_exact_ref_bps": round(float(ra.mean()), 2) if ra.size else 0.0,
                "regret_proven_exact_se_bps": round(float(ra.std(ddof=1) / math.sqrt(ra.size)), 2) if ra.size > 1 else 0.0,
                "regret_all_ref_bps": round(float(np.mean(reg_all)), 2) if reg_all else 0.0,
                "n_proven_exact_ref": int(ra.size),
            }
        diffs_cr = []
        for x in sub:
            if not x["disagree"]:
                diffs_cr.append(0.0)
            elif x["ref_eval"] is not None and x["ref_eval"]["ref_all_ply0_exact"]:
                rg = x["ref_eval"]["regret_bps"]
                diffs_cr.append(float(rg["v12_current"]) - float(rg["retry_only"]))
        d_cr = np.asarray(diffs_cr, dtype=np.float64)
        return {
            "n_turns": len(sub),
            "n_disagree_across_arms": sum(1 for x in sub if x["disagree"]),
            "parity_ply0_exact": f"{parity_pass}/{len(parity_elig)}",
            "arms": out_arms,
            "paired_gain_retry_over_cur_bps": round(float(d_cr.mean()), 2) if d_cr.size else 0.0,
            "paired_gain_retry_over_cur_ci95": [
                round(float(d_cr.mean() - 1.96 * d_cr.std(ddof=1) / math.sqrt(d_cr.size)), 2),
                round(float(d_cr.mean() + 1.96 * d_cr.std(ddof=1) / math.sqrt(d_cr.size)), 2),
            ] if d_cr.size > 1 else [0.0, 0.0],
        }

    bank_a_summary = {
        "fresh_unsampled_split": _sum_a([x for x in rows_a if x["split_tag"] == "fresh_unsampled_split"]),
        "regression_sampled": _sum_a([x for x in rows_a if x["split_tag"] == "regression_sampled"]),
        "pooled_all_512p": _sum_a(rows_a),
    }

    # Summarize Bank B (with paired deltas & 95% CIs!)
    def _paired_ci(arr: np.ndarray) -> dict[str, Any]:
        m = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
        return {"mean": round(m, 3), "se": round(se, 3), "ci95": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)]}

    def _sum_b(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub: return {}
        tot_w = sum(x["n_worlds"] for x in sub)
        out_arms = {}
        for a in ("v12_current", "retry_only"):
            ms = np.array([x["ms"][a] for x in sub], dtype=np.float64)
            fl = sum(x["flips"][a] for x in sub)
            out_arms[a] = {
                "mean_ms": round(float(ms.mean()), 1),
                "p50_ms": round(float(np.percentile(ms, 50)), 1),
                "p95_ms": round(float(np.percentile(ms, 95)), 1),
                "world_flip_pct": round(100.0 * fl / max(tot_w, 1), 3),
                "mae_bps": round(float(np.mean([x["mae_bps"][a] for x in sub])), 2),
                "mean_diff_err_bps": round(float(np.mean([x["mean_diff_err_bps"][a] for x in sub])), 2),
            }
        ms_cur = np.array([x["ms"]["v12_current"] for x in sub], dtype=np.float64)
        ms_ret = np.array([x["ms"]["retry_only"] for x in sub], dtype=np.float64)
        fl_cur = np.array([100.0 * x["flips"]["v12_current"] / max(x["n_worlds"], 1) for x in sub], dtype=np.float64)
        fl_ret = np.array([100.0 * x["flips"]["retry_only"] / max(x["n_worlds"], 1) for x in sub], dtype=np.float64)
        mae_cur = np.array([x["mae_bps"]["v12_current"] for x in sub], dtype=np.float64)
        mae_ret = np.array([x["mae_bps"]["retry_only"] for x in sub], dtype=np.float64)
        de_cur = np.array([x["mean_diff_err_bps"]["v12_current"] for x in sub], dtype=np.float64)
        de_ret = np.array([x["mean_diff_err_bps"]["retry_only"] for x in sub], dtype=np.float64)
        return {
            "n_roots": len(sub),
            "total_worlds": tot_w,
            "arms": out_arms,
            "paired_v12_minus_retry": {
                "ms_saved": _paired_ci(ms_cur - ms_ret),
                "speedup_ratio_mean": round(float(ms_cur.mean() / max(ms_ret.mean(), 1e-6)), 3),
                "flip_pct_reduction": _paired_ci(fl_cur - fl_ret),
                "mae_bps_reduction": _paired_ci(mae_cur - mae_ret),
                "mean_diff_err_bps_reduction": _paired_ci(de_cur - de_ret),
            },
        }

    bank_b_summary = {
        "ALL_3_14": _sum_b(rows_b),
        "bag_3_7": _sum_b([x for x in rows_b if x["stratum"] == "bag_3_7"]),
        "bag_8_14": _sum_b([x for x in rows_b if x["stratum"] == "bag_8_14"]),
    }

    # Summarize Bank C (Phase 1 bag 3..14 re-referee weighted population estimate!)
    w_arm = {k: float(v) for k, v in meta["arm_weights"].items()}
    n_tot_g = 2.0 * float(meta["n_total_pairs"])
    bank_c_summary = {}
    for ph in ("bag_3_7", "bag_8_14"):
        sub = [x for x in rows_c if x["phase"] == ph]
        s_sum = sum(w_arm[x["arm"]] * 0.5 * (x["delta_a"] + x["delta_b"]) for x in sub)
        f_sum = sum(
            w_arm[x["arm"]] * 0.5 * (
                (x["delta_b"] if x["delta_a"] > 0 else 0.0) + (x["delta_a"] if x["delta_b"] > 0 else 0.0)
            )
            for x in sub
        )
        bank_c_summary[ph] = {
            "n_disagree": len(sub),
            "retry_ref_signed_pp_per_game": round(100.0 * s_sum / n_tot_g, 4),
            "retry_ref_fixable_pp_per_game": round(100.0 * f_sum / n_tot_g, 4),
        }

    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    report = {
        "git_sha": git_sha,
        "ref_budget": int(args.ref_budget),
        "only_bank_b": bool(args.only_bank_b),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bank_a_bag12": bank_a_summary,
        "bank_b_bag3_14": bank_b_summary,
        "bank_c_phase1_sensitivity": bank_c_summary,
    }
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
