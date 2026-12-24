#!/usr/bin/env python3
"""Rung 16 — Paired Belief Decision Bank (`C1_linear_sp` vs `v1.3` vs `unif`, Zero Winner's Curse).

Directly compares 3 rack-belief arms inside the REAL production W1-exact `OnlineASSearchPolicy`:
  1. `unif`:  exact uniform hypergeometric (`opp_posterior=None`)
  2. `v13`:   frozen `v1.3` `ZeroPriorLaggedBMAPolicy` (`utility_mode='logit_wp'`, `eps=0.2585`, `N=128`)
  3. `c1_sp`: locked Gate C `C1_linear_sp` `ZeroPriorLaggedBMAPolicy` (`utility_mode='spread'`, `N=128`)

Evaluates across 240 fresh disjoint VAL games (`pair_offset=98000`) spanning 3 opponent types:
  - `strong_as10` (160 games): strong `AS-10L` ensemble opponent (`top_k=12`)
  - `greedy` (40 games): parameter-free highest-immediate-score opponent (`argmax(score)`)
  - `partial_dict` (40 games): `AS-10L` opponent who deterministically knows 60% of words per game

On every non-trivial turn, runs all 3 arms with IDENTICAL `det_seed`. Whenever ANY two arms
disagree (`|set(picks)| > 1`), evaluates ONLY the distinct picked moves on `R_eval=256` DISJOINT
true-leave CRN worlds (zero winner's curse!):
  - `bag 1..14`: plays to `bag == 0` with `as_ro` + exact alpha-beta `solve_endgame`
  - `bag >= 15`: 2-ply rollout (`as_ro`) + full 3-model `AS-10L` ensemble leaf

Reports exact game-clustered paired differences (bps/turn & bps/game, 95% CIs, z-scores) overall,
by opponent population, and stratified by bag size (`bag 1..2, 3..7, 8..14, <=14, >=15, ALL`).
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

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import (
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

ARMS = ("unif", "v13", "c1_sp")


def _det_seed(tag: str, gseed: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{gseed}:{ply}".encode("ascii"), digest_size=8).digest()
    return max(1, int.from_bytes(h[:4], "little") & 0x7FFFFFFF)


def _word_known(gseed: int, tiles_row: np.ndarray, tlen: int, p_know: float) -> bool:
    h = hashlib.blake2b(
        f"pdict:{gseed}:".encode("ascii") + bytes(tiles_row[:tlen].tolist()),
        digest_size=8,
    ).digest()
    u = int.from_bytes(h, "little") / float(1 << 64)
    return u < p_know


def _eval_moves_true_leave(
    *,
    pvec: VecGameEnv,
    sim_vec: VecGameEnv,
    obs0: Any,
    cands_ml: list[int],
    as_ro: AfterStateRerankerPolicy,
    as_ens: AfterStateRerankerPolicy,
    true_opp_leave: np.ndarray,
    eval_seeds: np.ndarray,
    eg_budget: int,
) -> np.ndarray:
    """Evaluate `M = len(cands_ml)` moves on `R = len(eval_seeds)` disjoint true-leave CRN worlds."""
    M = len(cands_ml)
    R = int(eval_seeds.size)
    S = int(sim_vec.batch_size)
    bag0 = int(obs0.bag_size[0])
    root_mover = int(obs0.player_on_turn[0])

    c_arr = np.asarray(cands_ml, dtype=np.int32)
    lv_rep = np.repeat(true_opp_leave[None, :], R, axis=0)
    out = np.zeros((M, R), dtype=np.float64)

    all_m = np.repeat(np.arange(M, dtype=np.int32), R)
    all_r = np.tile(np.arange(R, dtype=np.int32), M)
    src_buf = np.full((S,), -1, dtype=np.int32)
    c_buf = np.zeros((S,), dtype=np.int32)
    s_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)

    for st in range(0, all_m.size, S):
        en = min(st + S, all_m.size)
        nu = en - st
        bm, br = all_m[st:en], all_r[st:en]
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        c_buf[:nu] = c_arr[bm]
        s_buf[:nu] = eval_seeds[br]
        lv_buf[:nu] = lv_rep[br]
        if nu < S:
            lv_buf[nu:] = 0

        obs_s, csr_s = sim_vec.fork_crn_opp_leave_csr(
            pvec, src_buf, c_buf, s_buf, lv_buf, None,
            sort_by_equity=False, sort_moves=False,
        )
        active = np.zeros((S,), dtype=bool)
        active[:nu] = True
        done = (~active) | (obs_s.game_over != 0)
        w_res = np.full((S,), 0.5, dtype=np.float64)

        fin0 = active & (obs_s.game_over != 0)
        if np.any(fin0):
            sp = np.where(
                obs_s.player_on_turn[fin0] == root_mover,
                obs_s.my_score[fin0].astype(np.int32) - obs_s.opp_score[fin0].astype(np.int32),
                obs_s.opp_score[fin0].astype(np.int32) - obs_s.my_score[fin0].astype(np.int32),
            )
            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))

        if bag0 <= 14:
            step_i = 0
            while np.any(~done) and step_i < 24:
                eg_m = (~done) & (obs_s.bag_size == 0)
                if np.any(eg_m):
                    eb_i, eb_sp, _eb_d, eb_st = sim_vec.solve_endgame(
                        env_mask=eg_m.astype(np.uint8),
                        plies=0,
                        movegen_budget=eg_budget,
                        first_win=True,
                        return_stats=True,
                    )
                    exact_ok = eg_m & (eb_i >= 0) & np.asarray(eb_st["is_exact"], dtype=bool)
                    if np.any(exact_ok):
                        mov = obs_s.player_on_turn[exact_ok]
                        lead_m = obs_s.my_score[exact_ok].astype(np.int32) - obs_s.opp_score[exact_ok].astype(np.int32)
                        fin_m = lead_m + eb_sp[exact_ok].astype(np.int32)
                        fin_sp = np.where(mov == root_mover, fin_m, -fin_m)
                        w_res[exact_ok] = np.where(fin_sp > 0, 1.0, np.where(fin_sp < 0, 0.0, 0.5))
                        done[exact_ok] = True
                rem = ~done
                if not np.any(rem):
                    break
                _, cl_r, _, _, _ = as_ro.score_top_k(obs_s, csr_s, rem, top_k=4)
                acts = np.zeros((S,), dtype=np.int32)
                for ri, si in enumerate(np.flatnonzero(rem)):
                    acts[int(si)] = int(cl_r[ri, 0])
                obs_s, csr_s = sim_vec.step_obs_gen_csr(
                    acts, auto_reply_policy=Policy.NONE, env_mask=rem.astype(np.uint8),
                    sort_by_equity=False, sort_moves=False,
                )
                newly = rem & (obs_s.game_over != 0)
                if np.any(newly):
                    sp = np.where(
                        obs_s.player_on_turn[newly] == root_mover,
                        obs_s.my_score[newly].astype(np.int32) - obs_s.opp_score[newly].astype(np.int32),
                        obs_s.opp_score[newly].astype(np.int32) - obs_s.my_score[newly].astype(np.int32),
                    )
                    w_res[newly] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                    done[newly] = True
                step_i += 1
            if np.any(~done):
                rem = ~done
                _, _, cw_f, _, _ = as_ens.score_top_k(obs_s, csr_s, rem, top_k=4)
                mov = obs_s.player_on_turn[rem]
                wp_m = cw_f[:, 0].astype(np.float64)
                w_res[rem] = np.where(mov == root_mover, wp_m, 1.0 - wp_m)
        else:
            for _ply in range(2):
                rem = ~done
                if not np.any(rem):
                    break
                _, cl_r, _, _, _ = as_ro.score_top_k(obs_s, csr_s, rem, top_k=4)
                acts = np.zeros((S,), dtype=np.int32)
                for ri, si in enumerate(np.flatnonzero(rem)):
                    acts[int(si)] = int(cl_r[ri, 0])
                obs_s, csr_s = sim_vec.step_obs_gen_csr(
                    acts, auto_reply_policy=Policy.NONE, env_mask=rem.astype(np.uint8),
                    sort_by_equity=False, sort_moves=False,
                )
                newly = rem & (obs_s.game_over != 0)
                if np.any(newly):
                    sp = np.where(
                        obs_s.player_on_turn[newly] == root_mover,
                        obs_s.my_score[newly].astype(np.int32) - obs_s.opp_score[newly].astype(np.int32),
                        obs_s.opp_score[newly].astype(np.int32) - obs_s.my_score[newly].astype(np.int32),
                    )
                    w_res[newly] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                    done[newly] = True
            if np.any(~done):
                rem = ~done
                _, _, cw_f, _, _ = as_ens.score_top_k(obs_s, csr_s, rem, top_k=4)
                mov = obs_s.player_on_turn[rem]
                wp_m = cw_f[:, 0].astype(np.float64)
                w_res[rem] = np.where(mov == root_mover, wp_m, 1.0 - wp_m)

        out[bm, br] = w_res[:nu]

    return out.mean(axis=1)


def _worker(
    wid: int,
    gpu_id: int,
    args_d: dict[str, Any],
    game_specs: list[tuple[int, str]],
    out_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    try:
        rel = load_release_defaults(args_d["weights_dir"], preset="search")
        with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
            as_ens = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=int(rel["as_top_k"]),
                device=device,
                use_bf16=True,
                rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]),
                compile_models=bool(args_d["compile"]),
                num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as_ro = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                proposal_policy=as_ens.proposal_policy,
                as_ckpt=rel["rollout_as_checkpoint"],
                top_k=int(rel["as_top_k"]),
                device=device,
                use_bf16=True,
                rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=False,
                compile_models=bool(args_d["compile"]),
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
                leaf_fast_single=bool(rel.get("search_leaf_fast_single", True)),
                rollout_as_min_bag=int(rel.get("search_rollout_as_min_bag", 3)),
                opp_as_k=int(rel["search_opp_as_k"]),
                late_bag_thresh=int(rel["search_late_bag"]),
                hybrid_bag_thresh=int(rel.get("search_hybrid_bag", 0)),
                late_worlds_cap=int(rel["search_late_worlds_cap"]),
                late_include_stick=bool(rel["search_late_include_stick"]),
                late_peg_v2=bool(rel["search_late_peg_v2"]),
                late_peg_all_legal=bool(rel["search_late_peg_all_legal"]),
                late_peg_prop_k=int(rel["search_late_peg_prop_k"]),
                late_halve_m2=int(rel["search_late_halve_m2"]),
                late_worlds_r2=int(rel["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=int(rel["search_late_search_m"]),
                late_prior_tau_wp=float(rel["search_late_tau_wp"]),
                late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
                prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=float(rel["search_early_gap"]),
                prune_wp_gap=float(rel["search_prune_gap"]),
                adaptive_halve_z=float(rel["search_adaptive_halve_z"]),
                eoc_stop_eps=float(rel.get("search_eoc_stop_eps", 0.0002)),
                eoc_chunk_worlds=int(rel.get("search_eoc_chunk_worlds", 96)),
                use_endgame_solver=True,
                eg_plies=int(rel["eg_plies"]),
                eg_movegen_budget=int(rel["eg_movegen_budget"]),
                eg_close_fw_margin=int(rel["eg_close_fw_margin"]),
                eg_close_fw_exact_only=True,
                eg_margin=0,
                late_eg_solve=True,
                late_eg_max_bag=int(rel["search_late_eg_max_bag"]),
                late_eg_movegen_budget=int(rel["search_late_eg_movegen_budget"]),
                late_eg_retry=True,
                late_eg_no_trunc_fw=True,
                bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True,
                bag1_m=int(rel["search_bag1_m"]),
                bag1_eg_movegen_budget=int(rel["search_bag1_eg_movegen_budget"]),
                use_exact_bag2=True,
                bag2_m=int(rel["search_bag2_m"]),
                bag2_eg_movegen_budget=int(rel["search_bag2_eg_movegen_budget"]),
                bag12_branch_and_bound=True,
                infer_importance_weight=False,
                infer_max_bag=86,
                num_threads=2,
                seed=20261224 + wid * 997,
            )
            search_pol = OnlineASSearchPolicy(
                ctx=ctx,
                as_policy=as_ens,
                cfg=s_cfg,
                cached_vleaf=cached_vleaf,
                rollout_as_policy=as_ro,
            )

            # Shared read-only Belief v5 neural model wrapped in two isolated ZeroPriorLaggedBMAPolicy states
            bel_v5 = NeuralRackBeliefPolicy.from_checkpoint(
                rel["belief_checkpoint"],
                ctx=ctx, device=device,
                observer_q_ckpt=rel["belief_observer_q"],
                compile_observer=False, use_bf16=True,
                defensive_eps=float(rel.get("belief_eps", 0.1102)),
                logit_scale=float(rel.get("belief_scale", 1.0)),
                num_samples=int(rel.get("belief_samples", 1024)),
                min_bag=1, max_bag=86,
                num_threads=2, q_policy=as_ens.proposal_policy,
            )
            bma_v13 = ZeroPriorLogitBMAInferrer(
                ctx=ctx, q_policy=as_ens.proposal_policy,
                num_particles=int(args_d["bma_particles"]),
                defensive_eps=float(rel.get("belief_bma_eps", DEFAULT_LOGIT_Q_DEFENSIVE_EPS)),
                utility_mode="logit_wp",
                min_bag=1, max_bag=86, num_threads=2,
            )
            bma_c1_sp = ZeroPriorLogitBMAInferrer(
                ctx=ctx, q_policy=as_ens.proposal_policy,
                num_particles=int(args_d["bma_particles"]),
                utility_mode="spread",
                min_bag=1, max_bag=86, num_threads=2,
            )
            bel_v13 = ZeroPriorLaggedBMAPolicy(bel_v5, bma_v13)
            bel_c1 = ZeroPriorLaggedBMAPolicy(bel_v5, bma_c1_sp)

            recs: list[dict[str, Any]] = []
            r_eval = int(args_d["eval_worlds"])
            eg_budget = int(args_d["eg_budget"])

            with (
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as prev_vec,
                VecGameEnv(ctx, batch_size=256, num_threads=2, include_diagnostics=False) as sim_vec,
            ):
                for g_pos, (gi, opp_kind) in enumerate(game_specs):
                    t_g0 = time.perf_counter()
                    gseed = int(VAL_SEED + int(args_d["pair_offset"]) + gi)
                    vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([gi & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    bel_v13.reset()
                    bel_c1.reset()
                    hist = PublicHistoryTracker(hist_len=int(bel_v5.model.config.hist_len))
                    has_prev = False
                    pub_mv = None
                    bt_b = None
                    last_sc = 0
                    true_opp_leave = None
                    ply = 0

                    while not bool(obs.game_over[0]):
                        mover = int(obs.player_on_turn[0])
                        bag = int(obs.bag_size[0])
                        if mover == 0:
                            if has_prev and 1 <= bag <= 86 and pub_mv is not None and true_opp_leave is not None:
                                _, _, cw0, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=4)
                                top1_wp = float(cw0[0, 0])
                                inf_s = _det_seed("r16_bel", gseed, ply)
                                post_v13 = bel_v13.infer(
                                    obs, prev_vec, bt_b, pub_mv, last_sc,
                                    hist.copy_array(), np.random.default_rng(inf_s),
                                )
                                post_c1 = bel_c1.infer(
                                    obs, prev_vec, bt_b, pub_mv, last_sc,
                                    hist.copy_array(), np.random.default_rng(inf_s),
                                )
                                if (0.03 < top1_wp < 0.97) or (bag <= 7):
                                    posts = {"unif": None, "v13": post_v13, "c1_sp": post_c1}
                                    det_s = _det_seed("r16_srch", gseed, ply)
                                    picks: dict[str, int] = {}
                                    for name in ARMS:
                                        picks[name] = int(
                                            search_pol.choose_move(
                                                vec, obs, csr, det_seed=det_s, opp_posterior=posts[name]
                                            )
                                        )
                                    uniq = sorted(set(picks.values()))
                                    if len(uniq) == 1:
                                        arm_wps = {name: 0.0 for name in ARMS}
                                    else:
                                        ev_rng = np.random.default_rng(_det_seed("r16_eval", gseed, ply))
                                        ev_seeds = ev_rng.integers(1, (1 << 63) - 1, size=r_eval, dtype=np.uint64)
                                        vals = _eval_moves_true_leave(
                                            pvec=vec, sim_vec=sim_vec, obs0=obs,
                                            cands_ml=uniq, as_ro=as_ro, as_ens=as_ens,
                                            true_opp_leave=true_opp_leave,
                                            eval_seeds=ev_seeds, eg_budget=eg_budget,
                                        )
                                        vmap = {mv: float(vals[i]) for i, mv in enumerate(uniq)}
                                        arm_wps = {name: vmap[picks[name]] for name in ARMS}
                                    recs.append({
                                        "game_id": gi,
                                        "opp_kind": opp_kind,
                                        "game_seed": gseed,
                                        "ply": ply,
                                        "bag": bag,
                                        "disagreed": len(uniq) > 1,
                                        "n_uniq": len(uniq),
                                        "picks": picks,
                                        "wp": {k: round(v, 6) for k, v in arm_wps.items()},
                                    })
                                    # Follow v13 trajectory so trajectory is neutral & fixed to baseline!
                                    act = picks["v13"]
                                else:
                                    _, cl_a, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=4)
                                    act = int(cl_a[0, 0])
                            else:
                                _, cl_a, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=4)
                                act = int(cl_a[0, 0])
                            has_prev = False
                        else:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            bt_b = obs.board_tiles[0].copy()
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if opp_kind == "strong_as10":
                                _, cl_o, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl_o[0, 0])
                            elif opp_kind == "greedy":
                                scores = csr.score[lo:hi]
                                act = int(np.argmax(scores))
                            elif opp_kind == "partial_dict":
                                _, cl_o, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=24)
                                act = int(cl_o[0, 0])
                                for k_i in range(cl_o.shape[1]):
                                    cand_loc = int(cl_o[0, k_i])
                                    if cand_loc < 0:
                                        break
                                    g_i = lo + cand_loc
                                    if int(csr.move_type[g_i]) != 0 or _word_known(
                                        gseed, csr.tiles[g_i], int(csr.tiles_length[g_i]), 0.60
                                    ):
                                        act = cand_loc
                                        break
                            else:
                                raise ValueError(opp_kind)

                            pub_mv = extract_public_opp_move(bt_b, bag, csr, lo + act)
                            last_sc = int(csr.score[lo + act])
                            true_opp_leave = csr.leave_counts[lo + act].copy()
                            kk_o = int(true_opp_leave.sum())
                            hist.push(pub_mv, last_sc, sc_b, kk_o)
                            has_prev = True

                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32), Policy.NONE,
                            sort_by_equity=False, sort_moves=False,
                        )
                        ply += 1
                    if wid == 0:
                        print(
                            f"  [w0] game {g_pos+1}/{len(game_specs)} (id={gi}, opp={opp_kind}) "
                            f"done in {time.perf_counter()-t_g0:.1f}s (cum_turns={len(recs)})",
                            flush=True,
                        )

            bma_v13.close()
            bma_c1_sp.close()
            bel_v5.close()
            search_pol.close()
            cached_vleaf.close()
            as_ro.close()
            as_ens.close()
        out_q.put(("ok", wid, recs))
    except Exception:
        import traceback
        out_q.put(("err", wid, traceback.format_exc()))


def _cluster_pair_stats(
    recs: list[dict[str, Any]],
    a: str,
    b: str,
    game_ids_pop: list[int],
) -> dict[str, Any]:
    n_games_total = len(game_ids_pop)
    if not recs or n_games_total == 0:
        return {"n_turns": 0, "n_disagree": 0}
    by_g: dict[int, float] = {gid: 0.0 for gid in game_ids_pop}
    dis = 0
    diffs_t: list[float] = []
    for r in recs:
        if r["picks"][a] != r["picks"][b]:
            dis += 1
            d = (r["wp"][a] - r["wp"][b]) * 10000.0
        else:
            d = 0.0
        diffs_t.append(d)
        gid = int(r["game_id"])
        by_g[gid] = by_g.get(gid, 0.0) + d

    arr_t = np.asarray(diffs_t, dtype=np.float64)
    g_vals = np.asarray([by_g[gid] for gid in game_ids_pop], dtype=np.float64)
    mean_g = float(g_vals.mean())
    se_g = float(g_vals.std(ddof=1) / math.sqrt(n_games_total)) if n_games_total > 1 else 0.0
    mean_t = float(arr_t.mean())
    t_per_g = len(recs) / max(1, n_games_total)
    se_t_cl = se_g / max(1e-9, t_per_g)
    z = mean_g / se_g if se_g > 0 else 0.0
    return {
        "n_turns": len(recs),
        "n_disagree": dis,
        "disagree_pct": round(100.0 * dis / len(recs), 2),
        "delta_bps_turn": round(mean_t, 2),
        "se_bps_turn_cl": round(se_t_cl, 2),
        "delta_bps_game": round(mean_g, 2),
        "ci95_bps_game": round(1.96 * se_g, 2),
        "z_game": round(z, 2),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--strong-games", type=int, default=160)
    p.add_argument("--greedy-games", type=int, default=40)
    p.add_argument("--pdict-games", type=int, default=40)
    p.add_argument("--pair-offset", type=int, default=98000)
    p.add_argument("--eval-worlds", type=int, default=256)
    p.add_argument("--eg-budget", type=int, default=32000)
    p.add_argument("--bma-particles", type=int, default=128)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out", default="runs/r16-belief-decision-bank/report.json")
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    n_workers = len(gpus) * int(args.workers_per_gpu)
    game_specs: list[tuple[int, str]] = []
    gid = 0
    for _ in range(int(args.strong_games)):
        game_specs.append((gid, "strong_as10"))
        gid += 1
    for _ in range(int(args.greedy_games)):
        game_specs.append((gid, "greedy"))
        gid += 1
    for _ in range(int(args.pdict_games)):
        game_specs.append((gid, "partial_dict"))
        gid += 1

    shards = [game_specs[i::n_workers] for i in range(n_workers)]
    print(
        f"[R16 Belief Decision Bank] {len(game_specs)} VAL games "
        f"({args.strong_games} strong_as10 + {args.greedy_games} greedy + {args.pdict_games} partial_dict; "
        f"{args.eval_worlds} disjoint eval worlds/disagreement) across {n_workers} workers on GPUs {gpus}...",
        flush=True,
    )
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = []
    args_d = vars(args)
    for wid in range(n_workers):
        pr = ctx_mp.Process(target=_worker, args=(wid, gpus[wid % len(gpus)], args_d, shards[wid], out_q))
        pr.start()
        procs.append(pr)

    all_recs: list[dict[str, Any]] = []
    for _ in range(n_workers):
        kind, wid, payload = out_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Worker {wid} failed:\n{payload}")
        all_recs.extend(payload)
    for pr in procs:
        pr.join()
    elapsed = time.perf_counter() - t0

    strata = [
        ("ALL", lambda r: True),
        ("bag_1_2", lambda r: 1 <= r["bag"] <= 2),
        ("bag_3_7", lambda r: 3 <= r["bag"] <= 7),
        ("bag_8_14", lambda r: 8 <= r["bag"] <= 14),
        ("bag_le14", lambda r: r["bag"] <= 14),
        ("bag_ge15", lambda r: r["bag"] >= 15),
    ]
    pops = [
        ("ALL_240g", [g for g, _ in game_specs], lambda r: True),
        ("strong_as10", [g for g, k in game_specs if k == "strong_as10"], lambda r: r["opp_kind"] == "strong_as10"),
        ("greedy", [g for g, k in game_specs if k == "greedy"], lambda r: r["opp_kind"] == "greedy"),
        ("partial_dict", [g for g, k in game_specs if k == "partial_dict"], lambda r: r["opp_kind"] == "partial_dict"),
        ("transfer_80g", [g for g, k in game_specs if k != "strong_as10"], lambda r: r["opp_kind"] != "strong_as10"),
    ]
    pairs = [("c1_sp", "v13"), ("c1_sp", "unif"), ("v13", "unif")]

    summary: dict[str, Any] = {}
    print(f"\n=== R16 PAIRED BELIEF DECISION BANK ({elapsed:.1f}s, {len(all_recs)} turns / {len(game_specs)}g) ===", flush=True)
    for pop_name, pop_gids, pop_fn in pops:
        pop_recs = [r for r in all_recs if pop_fn(r)]
        summary[pop_name] = {}
        print(f"\n================ {pop_name} ({len(pop_gids)}g, {len(pop_recs)} turns) ================", flush=True)
        for pa, pb in pairs:
            pkey = f"{pa}_vs_{pb}"
            summary[pop_name][pkey] = {}
            print(f"  --- {pa.upper()} minus {pb.upper()} ---", flush=True)
            for sname, sfn in strata:
                sub = [r for r in pop_recs if sfn(r)]
                st = _cluster_pair_stats(sub, pa, pb, pop_gids)
                summary[pop_name][pkey][sname] = st
                if st["n_turns"] > 0:
                    print(
                        f"    {sname:10s} (n={st['n_turns']:4d}, dis={st['n_disagree']:3d} [{st['disagree_pct']:5.1f}%]) "
                        f"| {st['delta_bps_turn']:+6.2f} +/- {1.96*st['se_bps_turn_cl']:5.2f} bps/turn "
                        f"| {st['delta_bps_game']:+6.1f} +/- {st['ci95_bps_game']:5.1f} bps/game (z={st['z_game']:+.2f})",
                        flush=True,
                    )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "elapsed_sec": round(elapsed, 1),
                "games": len(game_specs),
                "n_turns": len(all_recs),
                "eval_worlds": int(args.eval_worlds),
                "summary": summary,
                "turns": all_recs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
