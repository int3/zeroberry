#!/usr/bin/env python3
"""Rung 16 — Astra 6.3 + Fable First-Principles Gate A: Conditional Predictive Stacking vs Action-Evidence BMA.

Directly tests Astra 6.3's information-theoretic diagnosis of `v1.3`'s over-hedging on `ALLETEN` Ply 22
and strong players (`macondo_fresh_dev`, `human_dev_repaired`; 69 `human_sealed_test` UNTOUCHED!):

  E_R KL(P(a|R) || Q(a|R)) = KL(P(a) || Q(a)) + E_a KL(P(R|a) || Q(R|a))

Shipped `v1.3` weights its 8 per-temperature posteriors `B_k(R|a)` by marginal action evidence `Z_k(a)`,
which optimizes `P(a)` and collapses to low `beta` whenever `1-ply Q` undervalues an observed move across
all racks (e.g. Mike Johnson's 1-tile fish `J11.(WO)E +6`: `beta=16` has `P(S)=96.5%, P(E)=99.9%, EIRSTU=3.10%`,
yet `Z_k(a)` collapses `eff_beta` to `2.86` and static `eps=0.2585` caps `P_max(S)` at `85.2%`!).

Conditional Predictive Stacking (`B_w(R|a) = w_0 U(R) + sum_k w_k B_k(R|a)`) is:
  - 100% invariant to common-offset `exp(-beta * c(a))` action-evidence collapse,
  - strictly convex in `w in Delta^8`,
  - zero new training, zero extra GPU calls,
  - calibrated strictly on zero-prior self-play families (`seed >= 7.8M`, leak-free LOO `Belief v5`).

Evaluates Astra's complete Gate A (`A0..A7`) across 6 zero-prior families + 128 fresh Macondo + 58g/531t `human_dev`
+ exact `ALLETEN` Ply 22 marginal diagnostics (`P(S), P(E), P(ERS), EIRSTU`).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
from r16_consideration_set_gate import _extract_move_formed_words, _word_recognized  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402
from r16_crab2_prior_lik_diag import _eval_turn_components, _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    compute_lagged_neural_log_prior_ratios,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

BETA_GRID_8 = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)


def _det_seed(name: str, salt: int = 0) -> int:
    return int((zlib.crc32(name.encode("utf-8")) + salt) & 0xFFFFFFFF)


def _turn_ratios_from_rec(rec: dict[str, Any], seat: int = 0) -> dict[str, Any]:
    """Extract per-beta normalized posterior ratios `r_k = B_k(L_true | a) / P_0(L_true)`, evidences `ev_k`,
    and Fable diagnostics (`kl_b16` action informativeness, `r_min_eff` common-offset proxy)."""
    log_q_w = rec["log_q_w"].astype(np.float64)
    log_jac = rec["log_jac"].astype(np.float64)
    log_v5 = rec["log_v5"].astype(np.float64)
    lp_q = rec["lp_q"].astype(np.float64)  # [8, U+1]
    U = log_q_w.size
    base_u = log_q_w + log_jac[:U] + log_v5[:U]
    base_t = float(log_jac[U] + log_v5[U])
    l_z_prior = float(_lse(base_u, axis=0))
    l_num = base_t + lp_q[:, U]
    l_den = _lse(base_u[None, :] + lp_q[:, :U], axis=1)
    lr = l_num - l_den  # [8] log(B_k(L_true) / P_0(L_true))
    ev = l_den - l_z_prior  # [8] log Z_k(a)
    r_k = np.exp(np.clip(lr, -700.0, 700.0))  # [8]
    ev_n = ev - float(_lse(ev, axis=0))
    wk = np.exp(np.clip(ev_n, -700.0, 0.0))
    wk /= float(wk.sum())
    r_bma = float(np.dot(wk, r_k))

    p_prior_u = np.exp(log_q_w - float(_lse(log_q_w, axis=0)))
    lp_b16_u = base_u + lp_q[5, :U]
    p_b16_u = np.exp(lp_b16_u - float(_lse(lp_b16_u, axis=0)))
    kl_b16 = float(np.sum(np.where(p_b16_u > 1e-12, p_b16_u * np.log2(np.maximum(p_b16_u, 1e-12) / np.maximum(p_prior_u, 1e-12)), 0.0)))
    r_min_eff = float(-np.max(lp_q[5, :U]) / 16.0)
    return {
        "bag": int(rec["bag"]),
        "seat": int(seat),
        "r_k": r_k.astype(np.float32),
        "ev": ev.astype(np.float32),
        "r_bma": float(r_bma),
        "eff_beta": float(np.dot(wk, BETA_GRID_8)),
        "kl_b16": round(kl_b16, 4),
        "r_min_eff": round(r_min_eff, 4),
    }


def _collect_bundle(bundle: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    out = []
    for job in bundle["jobs"]:
        out.append(_collect_worker(job))
        torch.cuda.empty_cache()
    return out


def _collect_worker(cfg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    weights_dir = str(cfg["weights_dir"])
    v5_ckpt = str(cfg["v5_ckpt"])
    n_prop = int(cfg["n_prop"])

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        v5_ckpt, ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()

    as10 = as4 = sp_late = cached_vleaf = None
    if pop in ("sp_as10", "sp_vocab", "sp_late_search", "sp_partial_dict"):
        as10 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["as_checkpoint"], top_k=18, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
    if pop in ("sp_as4", "sp_late_search"):
        as4 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=12, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
    if pop == "sp_late_search":
        cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt=rel["cached_vleaf_checkpoint"], ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"], device=device, use_bf16=True, num_threads=2,
        )
        scfg = _build_v13_search_cfg(rel, stratified=False)
        scfg.late_worlds_cap = 32
        scfg.late_worlds_r2 = 32
        scfg.late_peg_all_legal = False
        scfg.bag1_m = 16
        scfg.bag2_m = 12
        scfg.late_eg_movegen_budget = 8000
        scfg.bag1_eg_movegen_budget = 8000
        scfg.bag2_eg_movegen_budget = 8000
        scfg.num_threads = 4
        sp_late = OnlineASSearchPolicy(ctx, as10, scfg, rollout_as_policy=as4, cached_vleaf=cached_vleaf)

    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:

            for it in items:
                g_turns: list[dict[str, Any]] = []
                if pop in ("sp_as10", "sp_as4", "sp_vocab", "sp_late_search", "sp_greedy", "sp_partial_dict"):
                    if pop == "sp_partial_dict":
                        seed = int(it["seed"])
                        p_dict = float(it["p_dict"])
                        dict_salt = _det_seed(f"pdict_salt_{seed}", 777)
                    else:
                        seed = int(it)
                        p_dict = 0.0
                        dict_salt = 0
                    rng = np.random.default_rng(_det_seed(f"{pop}_{seed}", 17))
                    rng_act = np.random.default_rng(_det_seed(f"{pop}_{seed}", 99))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                    prev_v5s: list[dict | None] = [None, None]
                    for ply in range(80):
                        if bool(obs.game_over[0]):
                            break
                        seat = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_m = hi - lo
                        if n_m <= 0:
                            break
                        bt_b = obs.board_tiles[0].copy()
                        if pop == "sp_greedy":
                            act = int(np.argmax(csr.score[lo:hi]))
                        elif pop == "sp_as10":
                            _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                        elif pop == "sp_as4":
                            _, cl, _, _, _ = as4.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                        elif pop == "sp_vocab":
                            _, cl, _, _, nc_a = as10.score_top_k(obs, csr, np.array([True]), top_k=18)
                            nc_i = int(nc_a[0])
                            act = int(cl[0, int(rng_act.integers(1, nc_i))]) if (nc_i > 1 and float(rng_act.random()) < 0.25) else int(cl[0, 0])
                        elif pop == "sp_partial_dict":
                            if seat == 0:
                                _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])
                            else:
                                bt2d = bt_b.reshape(BOARD_DIM, BOARD_DIM)
                                rec_locs: list[int] = []
                                for loc_k in range(n_m):
                                    g_abs = lo + loc_k
                                    if int(csr.move_type[g_abs]) != 0:
                                        rec_locs.append(loc_k)
                                    else:
                                        ws = _extract_move_formed_words(
                                            bt2d, int(csr.row[g_abs]), int(csr.col[g_abs]),
                                            int(csr.dir[g_abs]), int(csr.tiles_length[g_abs]), csr.tiles[g_abs],
                                        )
                                        if all(_word_recognized(w, dict_salt, p_dict) for w in ws):
                                            rec_locs.append(loc_k)
                                if not rec_locs:
                                    rec_locs = [0]
                                with torch.inference_mode():
                                    _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32))
                                q_seg = q_wp_t[lo:hi].cpu().numpy()
                                rec_arr = np.asarray(rec_locs, dtype=np.int32)
                                cand_rec = rec_arr[np.argpartition(-q_seg[rec_arr], 18)[:18]] if rec_arr.size > 18 else rec_arr
                                _, cl, _, _, nc_a = as10.score_top_k(obs, csr, np.array([True]), top_k=1, force_include_local=cand_rec)
                                rec_set = set(int(x) for x in cand_rec.tolist())
                                act = int(cand_rec[0])
                                for ci in range(int(nc_a[0])):
                                    if int(cl[0, ci]) in rec_set:
                                        act = int(cl[0, ci])
                                        break
                        else:
                            if 1 <= bag_bef <= 14:
                                act = int(sp_late.choose_move(vec, obs, csr, det_seed=_det_seed(f"sl_{seed}_{ply}")))
                            else:
                                _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])

                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            do_eval = (pop != "sp_partial_dict") or (seat == 1)
                            if do_eval and int(pub.move_type) == 0:
                                rec = _eval_turn_components(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                    n_prop=n_prop, rng=rng,
                                )
                                if rec is not None:
                                    g_turns.append(_turn_ratios_from_rec(rec, seat))
                            prev_v5s[seat] = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                    if g_turns:
                        games_out.append({"gid": f"{pop}_{seed}", "turns": g_turns})

                elif pop == "macondo_fresh_dev":
                    seed = int(it["seed"])
                    g = it["game"]
                    rng = np.random.default_rng(_det_seed(str(it["gid"]), 19))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([int(g["start_seat"])], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                    prev_v5_st: dict | None = None
                    for t in g["turns"]:
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        bt_b = obs.board_tiles[0].copy()
                        bb_b = obs.board_is_blank[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            lv_true = csr.leave_counts[mi].copy()
                            hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                if int(pub.move_type) == 0:
                                    rec = _eval_turn_components(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                        prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                        n_prop=n_prop, rng=rng,
                                    )
                                    if rec is not None:
                                        g_turns.append(_turn_ratios_from_rec(rec, 1))
                                prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    if g_turns:
                        games_out.append({"gid": str(it["gid"]), "turns": g_turns})

                elif pop == "human_dev_repaired":
                    gcg_path = Path(str(it))
                    headers, raw_turns = elb._clean_gcg_lines(gcg_path.read_text(encoding="utf-8", errors="replace"))
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    rng = np.random.default_rng(_det_seed(gcg_path.name, 31))
                    hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                    prev_v5s = [None, None]
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)

                    def _find_next_rack(start_idx: int, want_seat: int) -> str:
                        for j in range(start_idx, len(states)):
                            if int(states[j]["seat"]) == want_seat:
                                return str(states[j]["my_rack"])
                        return ""

                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        opp_r = _find_next_rack(idx_s + 1, 1 - seat)
                        if not opp_r:
                            break
                        cgp = elb._cgp_from_board_racks(
                            bt_cur, bb_cur, str(st_tr["my_rack"]), opp_r,
                            int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]),
                        )
                        try:
                            vec.load_cgp(cgp, slot=0, turn_number=idx_s)
                        except Exception:
                            break
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ml = int(st_tr["played_ml"])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if ml < 0 or ml >= (hi - lo):
                            break
                        mi = lo + ml
                        bt_b = obs.board_tiles[0].copy()
                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                        last_sc = int(csr.score[mi])
                        lv_true = csr.leave_counts[mi].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        bt_cur = obs_a.board_tiles[0].copy()
                        bb_cur = obs_a.board_is_blank[0].copy()
                        if idx_s + 1 < len(states) and not bool(obs_a.game_over[0]):
                            if int(states[idx_s + 1]["seat"]) == 1 - seat:
                                st_us = states[idx_s + 1]
                                opp_r_after = _find_next_rack(idx_s + 2, seat)
                                if opp_r_after:
                                    cgp_us = elb._cgp_from_board_racks(
                                        bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_after,
                                        int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                    )
                                    try:
                                        vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                        obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                        if int(obs_us.bag_size[0]) >= 1:
                                            if int(pub.move_type) == 0:
                                                rec = _eval_turn_components(
                                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                                    n_prop=n_prop, rng=rng,
                                                )
                                                if rec is not None:
                                                    g_turns.append(_turn_ratios_from_rec(rec, seat))
                                            prev_v5s[seat] = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                                    except Exception:
                                        prev_v5s[seat] = None
                                else:
                                    prev_v5s[seat] = None
                            else:
                                prev_v5s[seat] = None
                    if g_turns:
                        games_out.append({"gid": gcg_path.name, "turns": g_turns})
    finally:
        if sp_late is not None: sp_late.close()
        if as10 is not None: as10.close()
        if as4 is not None: as4.close()
        v5_pol.close()
        ctx.close()
    return pop, games_out


def _fit_stacking_weights(
    fam_games: dict[str, list[dict[str, Any]]],
    include_uniform: bool = True,
    minimax: bool = False,
    min_u: float = 0.0,
) -> np.ndarray:
    """Strictly convex optimization of conditional stacking weights `w` in `Delta` (equal-family mean or minimax).

    Returns `w` of shape `[9]` (`w[0]` = uniform weight, `w[1..8]` = weights on `B_0..B_7`).
    """
    fams = list(fam_games.keys())
    fam_mats = []
    for f in fams:
        ts = [t for g in fam_games[f] for t in g["turns"]]
        rk = np.stack([t["r_k"].astype(np.float64) for t in ts], axis=0)  # [N, 8]
        mat = np.concatenate([np.ones((rk.shape[0], 1), dtype=np.float64), rk], axis=1)  # [N, 9]
        fam_mats.append(mat)

    K = 9 if include_uniform else 8

    def _unpack(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - np.max(z))
        p = e / float(e.sum())
        if include_uniform:
            if min_u > 0.0:
                w = np.empty((9,), dtype=np.float64)
                w[0] = min_u + (1.0 - min_u) * p[0]
                w[1:] = (1.0 - min_u) * p[1:]
                return w
            return p
        return np.concatenate([[0.0], p])

    if not minimax:
        # Smooth strictly convex negative log-likelihood in softmax logits (exact gradient!)
        def _obj_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            w = _unpack(z)
            loss = 0.0
            dw = np.zeros((9,), dtype=np.float64)
            inv_f = 1.0 / len(fam_mats)
            for mat in fam_mats:
                mix = np.maximum(mat @ w, 1e-15)
                loss -= inv_f * float(np.mean(np.log(mix)))
                dw -= inv_f * np.mean(mat / mix[:, None], axis=0)
            if include_uniform:
                p = w if min_u == 0.0 else np.concatenate([[(w[0] - min_u) / (1.0 - min_u)], w[1:] / (1.0 - min_u)])
                dp = dw * (1.0 - min_u)
            else:
                p = w[1:]
                dp = dw[1:]
            dz = p * (dp - float(np.dot(p, dp)))
            return loss, dz
        res = minimize(_obj_grad, x0=np.zeros((K,), dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-12})
        return _unpack(res.x)
    else:
        # Smooth minimax via logsumexp over -family_mean_bits (or SLSQP directly on simplex)
        def _obj_mm(w_sub: np.ndarray) -> float:
            w = w_sub if include_uniform else np.concatenate([[0.0], w_sub])
            vals = [float(np.mean(np.log2(np.maximum(mat @ w, 1e-15)))) for mat in fam_mats]
            return -min(vals)
        x0 = np.full((K,), 1.0 / K, dtype=np.float64)
        bounds = [(min_u if (include_uniform and i == 0) else 0.0, 1.0) for i in range(K)]
        res = minimize(
            _obj_mm, x0=x0, method="SLSQP", bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x)) - 1.0}],
            options={"maxiter": 300, "ftol": 1e-9},
        )
        w = np.clip(res.x, 0.0, 1.0)
        w /= float(w.sum())
        return w if include_uniform else np.concatenate([[0.0], w])


def _score_model(games: list[dict[str, Any]], fn) -> list[np.ndarray]:
    out = []
    for g in games:
        vals = [math.log2(max(1e-12, float(fn(t)))) for t in g["turns"]]
        if vals:
            out.append(np.asarray(vals, dtype=np.float64))
    return out


def _paired_vs_v13(games: list[dict[str, Any]], fn) -> dict[str, Any]:
    arm_g = _score_model(games, fn)
    base_g = _score_model(games, lambda t: (1.0 - EPS_V13) * t["r_bma"] + EPS_V13)
    aa = np.concatenate(arm_g)
    ab = np.concatenate(base_g)
    miss_thr = math.log2(EPS_V13) + 0.20  # fixed -1.75b severe-miss bar!
    miss_a = int(np.sum(aa <= miss_thr))
    miss_b = int(np.sum(ab <= miss_thr))
    n5 = max(1, int(math.ceil(0.05 * aa.size)))
    cvar_a = float(np.sort(aa)[:n5].mean())
    cvar_b = float(np.sort(ab)[:n5].mean())
    rng = np.random.default_rng(42)
    ng = len(arm_g)
    bm = np.empty((2000,))
    for i in range(2000):
        idx = rng.integers(0, ng, size=ng)
        sa = np.concatenate([arm_g[j] for j in idx])
        sb = np.concatenate([base_g[j] for j in idx])
        bm[i] = sa.mean() - sb.mean()
    return {
        "n_games": ng,
        "n_turns": int(aa.size),
        "mean_bits": round(float(aa.mean()), 4),
        "base_bits": round(float(ab.mean()), 4),
        "delta_bits": round(float(aa.mean() - ab.mean()), 4),
        "delta_ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
        "cvar5": round(cvar_a, 4),
        "cvar5_base": round(cvar_b, 4),
        "min_bits": round(float(aa.min()), 4),
        "miss_n": miss_a,
        "miss_base_n": miss_b,
        "miss_pct": round(100.0 * miss_a / aa.size, 2),
    }


def _alleten_marginals(weights_dir: str, gpu_id: int, weight_dict: dict[str, np.ndarray]) -> dict[str, Any]:
    """Exact ALLETEN Ply 22 (`U = 1,201`) P(S), P(E), P(ERS), EIRSTU, and leave bits for all stacked models."""
    rel = load_release_defaults(weights_dir, preset="search")
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)

    device = f"cuda:{gpu_id}"
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(42)

    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_p, \
             VecGameEnv(ctx, batch_size=512, num_threads=2) as work_vec:

            vec_a.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number)
            obs_20, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vec_p.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            v5_p20 = {}
            v5_pol.infer(obs_20, vec_p, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
            prev_v5 = {
                "pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0),
                "f_logits": (v5_p20["f_keep"].detach().cpu().float() * float(v5_p20["eff_scale"])).unsqueeze(0),
                "k_keep": int(v5_p20["k_keep"]),
                "u_after": obs_20.unseen_counts[0].copy(),
                "eps": float(v5_pol.defensive_eps),
            }

            vec_a.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number)
            obs_22, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vec_p.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

            unseen = obs_22.unseen_counts[0].copy()
            uniq_lvs = g2b._enumerate_multiset_leaves(unseen, 6)
            log_p0 = g2b._log_p0_leaves(uniq_lvs, unseen, 6)
            p0 = np.exp(log_p0); p0 /= p0.sum()
            U = uniq_lvs.shape[0]
            placed = pub_22.last_public_opp_move.placed_counts.astype(np.uint8)
            racks = uniq_lvs + placed[None, :]
            log_jac = g2b._log_rack_leave_jacobian(uniq_lvs, placed)
            log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb)

            lp_q = np.full((8, U), -1e9, dtype=np.float64)
            for st in range(0, U, 512):
                en = min(st + 512, U); nu = en - st
                src = np.full((512,), -1, dtype=np.int32); src[:nu] = 0
                rp = np.zeros((512, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[st:en]
                oi, ci = work_vec.fork_set_mover_rack_csr(vec_p, src, rp, sort_by_equity=False, sort_moves=False)
                with torch.inference_mode():
                    _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(512, dtype=np.int32))
                q_wp = q_wp_t.cpu().numpy().astype(np.float64)
                offs = ci.move_offsets
                for i in range(nu):
                    lo, hi = int(offs[i]), int(offs[i + 1])
                    ml = _match_placement_in_csr(ci, lo, hi, pub_22.last_public_opp_move)
                    seg = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
                    lgt = np.log(seg / (1.0 - seg))
                    bl = float(lgt.max()); dl = lgt - bl; adl = float(lgt[ml]) - bl
                    lse_b = np.log(np.sum(np.exp(np.clip(BETA_GRID_8[:, None] * dl[None, :], -700.0, 0.0)), axis=1))
                    lp_q[:, st + i] = BETA_GRID_8 * adl - lse_b

            base = log_p0 + log_jac + log_v5_lag
            B_mat = np.zeros((9, U), dtype=np.float64)
            B_mat[0] = p0
            evs = np.zeros((8,), dtype=np.float64)
            for k in range(8):
                lk = base + lp_q[k]
                evs[k] = float(_lse(lk, axis=0))
                B_mat[k + 1] = np.exp(lk - evs[k])
            evs -= float(_lse(evs, axis=0))
            wk = np.exp(evs); wk /= wk.sum()
            p_bma = wk @ B_mat[1:]
            p_v13 = (1.0 - EPS_V13) * p_bma + EPS_V13 * p0

            def _lv_str(c):
                return "".join(("?" if t == 0 else chr(ord("A") + t - 1)) * int(c[t]) for t in range(27))
            lv_strs = [_lv_str(uniq_lvs[i]) for i in range(U)]
            eirstu_i = lv_strs.index("EIRSTU")
            s_i, e_i, r_i = [ord(c) - ord("A") + 1 for c in "SER"]

            def _summ(p):
                pS = float(np.sum(p[uniq_lvs[:, s_i] > 0]))
                pE = float(np.sum(p[uniq_lvs[:, e_i] > 0]))
                pERS = float(np.sum(p[(uniq_lvs[:, s_i] > 0) & (uniq_lvs[:, e_i] > 0) & (uniq_lvs[:, r_i] > 0)]))
                bits = math.log2(max(1e-12, p[eirstu_i] / p0[eirstu_i]))
                return {
                    "P_S": round(100.0 * pS, 1),
                    "P_E": round(100.0 * pE, 1),
                    "P_ERS": round(100.0 * pERS, 1),
                    "EIRSTU_pct": round(100.0 * p[eirstu_i], 2),
                    "EIRSTU_bits": round(bits, 3),
                }

            out = {"A0_v13": _summ(p_v13), "A1_bma_raw": _summ(p_bma)}
            for name, w in weight_dict.items():
                out[name] = _summ(w @ B_mat)
            return out
    finally:
        v5_pol.close()
        ctx.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-sp", type=int, default=64)
    ap.add_argument("--n-macondo", type=int, default=128)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-conditional-stacking-gate/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    rel = load_release_defaults(args.weights_dir, preset="search")

    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    all_tr = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_fresh_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(all_tr) >= 256 + args.n_macondo:
                break
    mac_fresh = all_tr[256 : 256 + args.n_macondo]

    v5_loo_f0 = "artifacts/checkpoints/r14-belief-v5-loo-f0/ckpt_final.pt"
    v5_loo_f4 = "artifacts/checkpoints/r14-belief-v5-loo-f4/ckpt_final.pt"
    v5_loo_f5 = "artifacts/checkpoints/r14-belief-v5-loo-f5/ckpt_final.pt"
    v5_prod = str(rel["belief_checkpoint"])

    pop_v5 = {
        "sp_as10": v5_loo_f5, "sp_as4": v5_loo_f4, "sp_vocab": v5_loo_f5,
        "sp_late_search": v5_loo_f5, "sp_greedy": v5_loo_f0, "sp_partial_dict": v5_loo_f5,
        "macondo_fresh_dev": v5_prod, "human_dev_repaired": v5_prod,
    }
    pop_items: dict[str, list[Any]] = {
        "sp_as10": [7_800_000 + i for i in range(args.n_sp)],
        "sp_as4": [7_810_000 + i for i in range(args.n_sp)],
        "sp_vocab": [7_820_000 + i for i in range(args.n_sp)],
        "sp_late_search": [7_830_000 + i for i in range(args.n_sp)],
        "sp_greedy": [7_840_000 + i for i in range(args.n_sp)],
        "sp_partial_dict": [{"seed": 7_850_000 + i, "p_dict": (i + 0.5) / float(args.n_sp)} for i in range(args.n_sp)],
        "macondo_fresh_dev": mac_fresh,
        "human_dev_repaired": hum_dev_paths,
    }

    worker_gpus = gpus + gpus
    n_workers = len(worker_gpus)
    pop_order = ("sp_late_search", "sp_partial_dict", "macondo_fresh_dev", "human_dev_repaired", "sp_as10", "sp_as4", "sp_vocab", "sp_greedy")
    bundles = [{"gpu_id": g, "jobs": []} for g in worker_gpus]
    for pop in pop_order:
        items = pop_items[pop]
        for ci in range(n_workers):
            sub = items[ci :: n_workers]
            if sub:
                bundles[ci]["jobs"].append({
                    "gpu_id": worker_gpus[ci], "pop": pop, "items": sub,
                    "weights_dir": args.weights_dir, "v5_ckpt": pop_v5[pop], "n_prop": args.n_prop,
                })
    active = [b for b in bundles if b["jobs"]]
    print(f"[R16 Conditional Stacking Gate A] Collecting 6 zero-prior families ({args.n_sp}g) + 128 fresh Macondo + {len(hum_dev_paths)} human_dev (69 sealed UNTOUCHED) across {len(active)} pinned workers...", flush=True)
    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(active)) as pool:
        for wi, res_list in enumerate(pool.imap_unordered(_collect_bundle, active), 1):
            for pop, ch in res_list:
                pop_games[pop].extend(ch)
            if wi % 4 == 0 or wi == len(active):
                print(f"  [worker {wi:2d}/{len(active)} done] ({time.perf_counter()-t0:5.1f}s)", flush=True)
    for k in pop_games:
        pop_games[k].sort(key=lambda g: str(g["gid"]))
        # Precompute Fable's per-game pooled-beta BMA ratios (both prefix-only and online-cum!) per seat!
        for g in pop_games[k]:
            cum_ev = {0: np.zeros((8,), dtype=np.float64), 1: np.zeros((8,), dtype=np.float64)}
            for t in g["turns"]:
                s = int(t.get("seat", 0))
                ev_t = t["ev"].astype(np.float64)
                rk = t["r_k"].astype(np.float64)
                lw_pre = cum_ev[s] - float(_lse(cum_ev[s], axis=0))
                w_pre = np.exp(np.clip(lw_pre, -700.0, 0.0)); w_pre /= w_pre.sum()
                t["r_pool_prefix"] = float(np.dot(w_pre, rk))
                cum_ev[s] = cum_ev[s] + ev_t
                lw_cum = cum_ev[s] - float(_lse(cum_ev[s], axis=0))
                w_cum = np.exp(np.clip(lw_cum, -700.0, 0.0)); w_cum /= w_cum.sum()
                t["r_pool_cum"] = float(np.dot(w_cum, rk))

    # Fit strictly zero-prior conditional stacking weights across different opponent conditioning regimes!
    strong5 = ("sp_as10", "sp_as4", "sp_late_search", "sp_vocab", "sp_partial_dict")
    all6 = strong5 + ("sp_greedy",)
    pure_bot3 = ("sp_as10", "sp_as4", "sp_late_search")
    imp_vis2 = ("sp_vocab", "sp_partial_dict")

    fitted_w: dict[str, np.ndarray] = {
        "A4_eq8_raw": np.array([0.0] + [0.125] * 8, dtype=np.float64),
        "A4_eq8_e05": np.array([0.05] + [0.95 / 8.0] * 8, dtype=np.float64),
        "A5_stack8_strong": _fit_stacking_weights({f: pop_games[f] for f in strong5}, include_uniform=False),
        "A6_stack9_strong": _fit_stacking_weights({f: pop_games[f] for f in strong5}, include_uniform=True),
        "A6_stack9_strong_mm": _fit_stacking_weights({f: pop_games[f] for f in strong5}, include_uniform=True, minimax=True),
        "A6_stack9_all6": _fit_stacking_weights({f: pop_games[f] for f in all6}, include_uniform=True),
        "A6_stack9_mm6": _fit_stacking_weights({f: pop_games[f] for f in all6}, include_uniform=True, minimax=True),
        "A7_stack9_pure_bot": _fit_stacking_weights({f: pop_games[f] for f in pure_bot3}, include_uniform=True),
        "A7_stack9_imp_vis": _fit_stacking_weights({f: pop_games[f] for f in imp_vis2}, include_uniform=True),
    }

    print("\n=== FITTED ZERO-PRIOR CONDITIONAL STACKING WEIGHTS [w_unif, b=0.5, 1, 2, 4, 8, 16, 32, 64] ===", flush=True)
    for name, w in fitted_w.items():
        print(f"  {name:20s}: {[round(float(x), 4) for x in w]}", flush=True)

    # Strict LOFO check on strong5 (fit on 4 strong families, eval on held-out 5th!)
    lofo_strong5: dict[str, Any] = {}
    for fam in strong5:
        w_f = _fit_stacking_weights({f2: pop_games[f2] for f2 in strong5 if f2 != fam}, include_uniform=True)
        st = _paired_vs_v13(pop_games[fam], lambda t, _w=w_f: float(_w[0] + np.dot(_w[1:], t["r_k"])))
        lofo_strong5[fam] = {"w": [round(float(x), 4) for x in w_f], **st}
    print("\n=== STRICT LOFO CHECK ON STRONG-5 ZERO-PRIOR FAMILIES (A6_stack9_strong vs v1.3) ===", flush=True)
    for fam, st in lofo_strong5.items():
        print(f"  {fam:18s}: bits={st['mean_bits']:+.4f} d={st['delta_bits']:+.4f} {st['delta_ci95']} CVaR5={st['cvar5']:+.3f} (vs {st['cvar5_base']:+.3f}) miss={st['miss_n']} (vs {st['miss_base_n']})", flush=True)

    # Complete Gate A evaluation across OOD populations + all self-play families!
    eval_table: dict[str, Any] = {}
    for pop in ("human_dev_repaired", "macondo_fresh_dev", "sp_partial_dict", "sp_as10", "sp_late_search", "sp_greedy"):
        eval_table[pop] = {}
        print(f"\n=== GATE A ({pop}, paired vs A0_v13) ===", flush=True)
        models: list[tuple[str, Any]] = [
            ("A0_v13", lambda t: (1.0 - EPS_V13) * t["r_bma"] + EPS_V13),
            ("A1_bma_raw", lambda t: t["r_bma"]),
            ("A8_pool_prefix_raw", lambda t: t["r_pool_prefix"]),
            ("A8_pool_prefix_e05", lambda t: 0.95 * t["r_pool_prefix"] + 0.05),
            ("A8_pool_cum_raw", lambda t: t["r_pool_cum"]),
            ("A8_pool_cum_e05", lambda t: 0.95 * t["r_pool_cum"] + 0.05),
        ]
        for k, b in enumerate(BETA_GRID_8):
            models.append((f"A2_b{b:g}_raw", lambda t, _k=k: float(t["r_k"][_k])))
        for k, b in enumerate(BETA_GRID_8):
            if b in (4.0, 8.0, 16.0, 32.0):
                models.append((f"A3_b{b:g}_v13fl", lambda t, _k=k: (1.0 - EPS_V13) * float(t["r_k"][_k]) + EPS_V13))
        for name, w in fitted_w.items():
            models.append((name, lambda t, _w=w: float(_w[0] + np.dot(_w[1:], t["r_k"]))))

        for mname, mfn in models:
            st = _paired_vs_v13(pop_games[pop], mfn)
            eval_table[pop][mname] = st
            print(
                f"  {mname:20s} | bits={st['mean_bits']:+.4f} d={st['delta_bits']:+.4f} {st['delta_ci95']} | "
                f"CVaR5={st['cvar5']:+.3f} (vs {st['cvar5_base']:+.3f}) min={st['min_bits']:+.2f} | "
                f"miss={st['miss_n']:2d} ({st['miss_pct']:.2f}% vs {st['miss_base_n']})",
                flush=True,
            )

    w_s9 = fitted_w["A6_stack9_strong"]
    fable_diag: dict[str, Any] = {}
    print("\n=== FABLE PRE-REGISTERED MECHANISM TEST: `A6_stack9_strong - A1_bma_raw` (and `- A0_v13`) BY STRATUM ===", flush=True)
    for pop in ("human_dev_repaired", "macondo_fresh_dev", "sp_late_search", "sp_partial_dict"):
        ts = [t for g in pop_games[pop] for t in g["turns"]]
        kl_med = float(np.median([t["kl_b16"] for t in ts]))
        rm_med = float(np.median([t["r_min_eff"] for t in ts]))
        fable_diag[pop] = {}
        print(f"  --- {pop} (kl_med={kl_med:.2f}b, r_min_eff_med={rm_med:.3f}) ---", flush=True)
        for sname, fn in (
            ("low_info_KL", lambda t, m=kl_med: t["kl_b16"] < m),
            ("HIGH_info_KL", lambda t, m=kl_med: t["kl_b16"] >= m),
            ("low_rmin", lambda t, m=rm_med: t["r_min_eff"] < m),
            ("HIGH_rmin", lambda t, m=rm_med: t["r_min_eff"] >= m),
            ("bag_ge15", lambda t: t["bag"] >= 15),
            ("bag_le14", lambda t: t["bag"] <= 14),
        ):
            sub = [t for t in ts if fn(t)]
            b_s9 = np.array([math.log2(max(1e-12, float(w_s9[0] + np.dot(w_s9[1:], t["r_k"])))) for t in sub])
            b_bma = np.array([math.log2(max(1e-12, t["r_bma"])) for t in sub])
            b_v13 = np.array([math.log2((1.0 - EPS_V13) * t["r_bma"] + EPS_V13) for t in sub])
            fable_diag[pop][sname] = {
                "n": len(sub),
                "stack_minus_bma_raw": round(float((b_s9 - b_bma).mean()), 4),
                "stack_minus_v13": round(float((b_s9 - b_v13).mean()), 4),
                "mean_eff_beta": round(float(np.mean([t["eff_beta"] for t in sub])), 2),
            }
            print(
                f"    {sname:14s} (n={len(sub):4d}, eff_b={fable_diag[pop][sname]['mean_eff_beta']:5.2f}): "
                f"stack-bma_raw={fable_diag[pop][sname]['stack_minus_bma_raw']:+.4f}b | stack-v13={fable_diag[pop][sname]['stack_minus_v13']:+.4f}b",
                flush=True,
            )

    print("\n=== ALLETEN PLY 22 MARGINALS & TRUE-LEAVE (`EIRSTU`) SCORE ===", flush=True)
    alleten = _alleten_marginals(args.weights_dir, gpus[0], fitted_w)
    for k, v in alleten.items():
        print(f"  {k:20s}: P(S)={v['P_S']:5.1f}% P(E)={v['P_E']:5.1f}% P(ERS)={v['P_ERS']:5.1f}% | EIRSTU={v['EIRSTU_pct']:4.2f}% ({v['EIRSTU_bits']:+.3f}b)", flush=True)

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "fitted_w": {k: [round(float(x), 5) for x in w] for k, w in fitted_w.items()},
        "lofo_strong5": lofo_strong5,
        "eval_table": eval_table,
        "fable_mechanism_diag": fable_diag,
        "alleten_marginals": alleten,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} in {out_d['elapsed_sec']}s cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
