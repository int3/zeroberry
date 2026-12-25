#!/usr/bin/env python3
"""Rung 18 Step 3a — Strictly Zero-Prior Benchmark of Shtarkov Posterior NML vs Neutral Controls.

ZERO human data, ZERO Macondo data, ZERO hand-picked lapse simulators (`sp_partial_dict`/`sp_vocab`),
ZERO fitted stacking weights, ZERO inherited `0.1102` or `0.2585` constants!

Evaluates 12 strictly zero-prior predictors + frozen `v1.3`/`v1.4` references across 5 completely
parameter-free zero-prior self-play families (`seed >= 2_600_000`, 64 games each = 320 games, N=1024 JK):
  1. `AS-10L`          (strongest self-play ensemble)
  2. `AS-4L160`        (smaller self-play net)
  3. `ZeroBerry-Q`     (pre-move 1-ply self-play net)
  4. `greedy`          (`argmax(score)`, 0-param rule-book)
  5. `AS10L_miss_top1` (Astra's 0-constant "Single Missed Move" stress test: AS-10L with #1 move removed -> plays #2!)

Predictors:
  - `A2_hg_spbma`:       HG prior + exact 8-beta spread BMA (0 params)
  - `A3_lagv5_spbma`:    lag_v5(eps=0) + exact 8-beta spread BMA (0 params)
  - `A3_2prior_spbma`:   50/50 exact evidence BMA over {HG, lag_v5(eps=0)} + spread BMA (0 params)
  - `A4_eq50_A2`:        Neutral 1-bit control: 0.5 * HG + 0.5 * A2 (0 params)
  - `A4_eq50_A3`:        Neutral 1-bit control: 0.5 * HG + 0.5 * A3 (0 params)
  - `A6_NML2_A2`:        Shtarkov NML(HG, A2) (0 params, exact -1.000b floor!)
  - `A7_NML2_A3`:        Shtarkov NML(HG, A3) (0 params, exact -1.000b floor!)
  - `A7b_NML2_2prior`:   Shtarkov NML(HG, A3_2prior) (0 params, exact -1.000b floor!)
  - `A8_NML3_full`:      Shtarkov NML(HG, A2, A3) (0 params, exact -1.585b floor!)
  - `C_eps25_A3`:        1-scalar control: 0.25 * HG + 0.75 * A3 (-2.00b floor)
  - `C_eps125_A3`:       1-scalar control: 0.125 * HG + 0.875 * A3 (-3.00b floor)
  - `C_eps25_2prior`:    1-scalar control: 0.25 * HG + 0.75 * A3_2prior (-2.00b floor)
  - `REF_v13`, `REF_v14`: Historical references only.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16_gate_b_zeroprior as gb  # noqa: E402
from r16_crab2_prior_lik_diag import _lse  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.safe_subgame import log_rack_leave_jacobian  # noqa: E402

BETAS_SP8 = tuple(DEFAULT_SPREAD_Q_BETA_GRID)
BETAS_LGT8 = tuple(DEFAULT_LOGIT_Q_BETA_GRID)

PREDICTORS = (
    "A2_hg_spbma",
    "A3_lagv5_spbma",
    "A3_2prior_spbma",
    "A4_eq50_A2",
    "A4_eq50_A3",
    "A6_NML2_A2",
    "A7_NML2_A3",
    "A7b_NML2_2prior",
    "A8_NML3_full",
    "C_eps25_A3",
    "C_eps125_A3",
    "C_eps25_2prior",
    "REF_v13",
    "REF_v14",
)


def _expert_ratios(
    lpr_u: np.ndarray,
    lpr_t: float,
    lp_u: np.ndarray,
    lp_t: np.ndarray,
    lq_u: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute exact BMA density ratios `(r_u [U], r_t scalar, log_marg_ev)` relative to HG."""
    K = lp_u.shape[0]
    lw_b = lq_u + lpr_u
    lz_pr = _lse(lw_b, axis=0)
    log_ev = np.empty(K, dtype=np.float64)
    r_k_u = np.empty((K, lpr_u.size), dtype=np.float64)
    r_k_t = np.empty(K, dtype=np.float64)
    for k in range(K):
        lj = lw_b + lp_u[k]
        lz = _lse(lj, axis=0)
        log_ev[k] = lz - lz_pr
        r_k_u[k] = np.exp(np.clip((lpr_u + lp_u[k]) - lz, -700.0, 700.0))
        r_k_t[k] = math.exp(max(-700.0, min(700.0, (lpr_t + float(lp_t[k])) - lz)))
    lw_m = log_ev - _lse(log_ev, axis=0)
    wm = np.exp(np.clip(lw_m, -700.0, 0.0)); wm /= wm.sum()
    r_u = wm @ r_k_u
    r_t = float(wm @ r_k_t)
    # Total marginal log-evidence of this prior+BMA family (average over K models)
    log_marg = float(_lse(log_ev, axis=0) - math.log(float(K)))
    return r_u, r_t, log_marg


def _nml_bits(q_u: np.ndarray, r_u_list: list[np.ndarray], r_t_list: list[float]) -> tuple[float, float]:
    """Compute exact Shtarkov NML `(bits, Z_normalizer)` for experts `r_0=1, r_1, ...`."""
    u_u = np.ones_like(q_u)
    u_t = 1.0
    for ru, rt in zip(r_u_list, r_t_list):
        u_u = np.maximum(u_u, ru)
        if rt > u_t:
            u_t = rt
    Z = float(q_u @ u_u)
    return math.log2(max(1e-300, u_t / max(1e-300, Z))), Z


def _eval_turn(
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    pm: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_0: dict[str, Any] | None,
    prev_v5_14: dict[str, Any] | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
    b_sp8_t: torch.Tensor,
    b_lgt8_t: torch.Tensor,
) -> dict[str, Any] | None:
    bag_a = int(obs_after.bag_size[0]); bag_bef = int(pm.bag_before)
    if bag_a < 1 or bag_bef <= 0 or pm.move_type != 0 or pm.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(bag_bef, int(pm.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=n_prop)
    is_exact = 0 < n_dist <= n_prop
    if is_exact:
        uniq_lvs = enumerate_multiset_leaves(unseen, k_keep)
        log_q_f = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
        log_q_a = log_q_b = sub_a = sub_b = None
    else:
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        if int(pool.size) < k_keep:
            return None
        half = n_prop // 2
        raw = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool[rng.choice(pool.size, size=k_keep, replace=False)]
            raw[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, inv = np.unique(raw, axis=0, return_inverse=True)
        U = int(uniq_lvs.shape[0])
        c_f = np.bincount(inv, minlength=U).astype(np.float64)
        c_a = np.bincount(inv[:half], minlength=U).astype(np.float64)
        c_b = np.bincount(inv[half:], minlength=U).astype(np.float64)
        log_q_f = np.log(c_f) - math.log(float(n_prop))
        sub_a = np.flatnonzero(c_a > 0); sub_b = np.flatnonzero(c_b > 0)
        log_q_a = np.log(np.maximum(c_a, 1e-300)) - math.log(float(half))
        log_q_b = np.log(np.maximum(c_b, 1e-300)) - math.log(float(half))

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = pm.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    B_w = int(work_vec.batch_size); dev = b_sp8_t.device
    lp_sp8 = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_lgt8 = np.full((8, M_tot), -1e9, dtype=np.float64)
    valid_all = np.zeros((M_tot,), dtype=bool)

    for s0 in range(0, M_tot, B_w):
        s1 = min(s0 + B_w, M_tot); nu = s1 - s0
        src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = all_racks[s0:s1]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(prev_vec, src, rp, sort_by_equity=False, sort_moves=False)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
            )
        offsets = csr_inf.move_offsets; total_m = int(offsets[nu])
        if total_m <= 0:
            continue
        act_idx = np.zeros((nu,), dtype=np.int64); valid = np.zeros((nu,), dtype=bool)
        for i in range(nu):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                continue
            ml = _match_placement_in_csr(csr_inf, lo, hi, pm)
            if ml >= 0:
                act_idx[i] = lo + ml; valid[i] = True
        valid_all[s0:s1] = valid
        env_ids = np.repeat(np.arange(nu, dtype=np.int64), np.diff(offsets[: nu + 1]))
        ei_t = torch.from_numpy(env_ids).to(dev)
        act_t = torch.from_numpy(act_idx).to(dev); val_t = torch.from_numpy(valid).to(dev)
        wp_f = q_wp_t[:total_m].double().clamp(1e-4, 1.0 - 1e-4)
        lgt_f = torch.log(wp_f / (1.0 - wp_f))
        sp_f = q_sp_t[:total_m].double()
        lp_lgt8[:, s0:s1] = gb._gpu_batch_lse(lgt_f, ei_t, nu, b_lgt8_t, act_t, val_t)
        lp_sp8[:, s0:s1] = gb._gpu_batch_lse(sp_f, ei_t, nu, b_sp8_t, act_t, val_t)

    if not valid_all[-1]:
        return None

    log_jac = log_rack_leave_jacobian(all_leaves, placed)
    u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
    l_v5_0 = compute_lagged_neural_log_prior_ratios(prev_v5_0, u_bef, all_racks, log_comb_cpu) if prev_v5_0 is not None else np.zeros(M_tot)
    l_v5_14 = compute_lagged_neural_log_prior_ratios(prev_v5_14, u_bef, all_racks, log_comb_cpu) if prev_v5_14 is not None else np.zeros(M_tot)

    lpr_hg = log_jac
    lpr_0 = log_jac + l_v5_0
    lpr_14 = log_jac + l_v5_14

    def _score_split(lq: np.ndarray, sub: np.ndarray | None) -> tuple[dict[str, float], dict[str, float]]:
        lq_u = lq[sub] if sub is not None else lq
        q_u = np.exp(lq_u - _lse(lq_u, axis=0)); q_u /= q_u.sum()
        lp_su = lp_sp8[:, :-1][:, sub] if sub is not None else lp_sp8[:, :-1]
        lp_lu = lp_lgt8[:, :-1][:, sub] if sub is not None else lp_lgt8[:, :-1]
        lhg_u = lpr_hg[:-1][sub] if sub is not None else lpr_hg[:-1]
        l0_u = lpr_0[:-1][sub] if sub is not None else lpr_0[:-1]
        l14_u = lpr_14[:-1][sub] if sub is not None else lpr_14[:-1]

        # Expert A2: HG + spread BMA8
        r_a2_u, r_a2_t, ev_a2 = _expert_ratios(lhg_u, float(lpr_hg[-1]), lp_su, lp_sp8[:, -1], lq_u)
        # Expert A3: lag_v5(eps=0) + spread BMA8
        r_a3_u, r_a3_t, ev_a3 = _expert_ratios(l0_u, float(lpr_0[-1]), lp_su, lp_sp8[:, -1], lq_u)
        # Expert A3_2prior: exact 50/50 Bayes evidence mixture of A2 & A3 (self-correcting v5 floor!)
        ev_mx = max(ev_a2, ev_a3)
        w_a2 = math.exp(ev_a2 - ev_mx); w_a3 = math.exp(ev_a3 - ev_mx)
        w_a2 /= (w_a2 + w_a3); w_a3 = 1.0 - w_a2
        r_2p_u = w_a2 * r_a2_u + w_a3 * r_a3_u
        r_2p_t = w_a2 * r_a2_t + w_a3 * r_a3_t

        # Reference v1.3 & v1.4
        _, r_lgt_t, _ = _expert_ratios(l14_u, float(lpr_14[-1]), lp_lu, lp_lgt8[:, -1], lq_u)
        eps13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
        b13 = math.log2(max(1e-300, (1.0 - eps13) * r_lgt_t + eps13))

        lw_14 = lq_u + l14_u
        r_s14 = np.empty(8)
        for k in range(8):
            lz = _lse(lw_14 + lp_su[k], axis=0)
            r_s14[k] = math.exp(max(-700.0, min(700.0, (lpr_14[-1] + lp_sp8[k, -1]) - lz)))
        xb = float(bag_bef) / 86.0
        w0 = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64); w0 /= w0.sum()
        w1 = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64); w1 /= w1.sum()
        wb = (1.0 - xb) * w0 + xb * w1
        b14 = math.log2(max(1e-300, float(wb[0]) + float(wb[1:] @ r_s14)))

        b_nml2_a2, z2_a2 = _nml_bits(q_u, [r_a2_u], [r_a2_t])
        b_nml2_a3, z2_a3 = _nml_bits(q_u, [r_a3_u], [r_a3_t])
        b_nml2_2p, z2_2p = _nml_bits(q_u, [r_2p_u], [r_2p_t])
        b_nml3, z3 = _nml_bits(q_u, [r_a2_u, r_a3_u], [r_a2_t, r_a3_t])

        bits = {
            "A2_hg_spbma": math.log2(max(1e-300, r_a2_t)),
            "A3_lagv5_spbma": math.log2(max(1e-300, r_a3_t)),
            "A3_2prior_spbma": math.log2(max(1e-300, r_2p_t)),
            "A4_eq50_A2": math.log2(max(1e-300, 0.5 + 0.5 * r_a2_t)),
            "A4_eq50_A3": math.log2(max(1e-300, 0.5 + 0.5 * r_a3_t)),
            "A6_NML2_A2": b_nml2_a2,
            "A7_NML2_A3": b_nml2_a3,
            "A7b_NML2_2prior": b_nml2_2p,
            "A8_NML3_full": b_nml3,
            "C_eps25_A3": math.log2(max(1e-300, 0.25 + 0.75 * r_a3_t)),
            "C_eps125_A3": math.log2(max(1e-300, 0.125 + 0.875 * r_a3_t)),
            "C_eps25_2prior": math.log2(max(1e-300, 0.25 + 0.75 * r_2p_t)),
            "REF_v13": b13,
            "REF_v14": b14,
        }
        zs = {"Z_NML2_A2": z2_a2, "Z_NML2_A3": z2_a3, "Z_NML3": z3}
        return bits, zs

    sf, zf = _score_split(log_q_f, None)
    if is_exact:
        sjk = dict(sf)
    else:
        sa, _ = _score_split(log_q_a, sub_a)
        sb, _ = _score_split(log_q_b, sub_b)
        sjk = {k: 2.0 * sf[k] - 0.5 * (sa[k] + sb[k]) for k in PREDICTORS}
    return {"bag_after": bag_a, "full": sf, "jk": sjk, "Z": zf}


def _worker(args_t: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, n_prop, fam, seeds = args_t
    os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"; torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_10 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=8, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    as_4 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=8,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_sp8_t = torch.tensor(BETAS_SP8, dtype=torch.float64, device=device)
    b_lgt8_t = torch.tensor(BETAS_LGT8, dtype=torch.float64, device=device)
    rng = np.random.default_rng(26000 + gpu_id * 17)
    games_out = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as env, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=256, num_threads=8) as wv:
            for sd in seeds:
                env.reset_paired(np.array([sd], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = env.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                hists = {0: PublicHistoryTracker(hist_len=12), 1: PublicHistoryTracker(hist_len=12)}
                prev_v5_0: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                prev_v5_14: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                turns_out = []
                for _ply in range(55):
                    if obs.game_over[0] != 0:
                        break
                    vp.copy_slot_from(env, 0, 0)
                    vp.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    seat_m = int(obs.player_on_turn[0])
                    prev_bt = obs.board_tiles[0].copy()
                    prev_rk = obs.my_rack[0].copy()
                    prev_sc = int(obs.my_score[0])
                    prev_sp = prev_sc - int(obs.opp_score[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_m = hi - lo

                    if seat_m == 0:
                        _, cl, _, _, _ = as_10.score_top_k(obs, csr, np.array([True]), top_k=8)
                        ml = int(cl[0, 0])
                    else:
                        if fam == "AS10L":
                            _, cl, _, _, _ = as_10.score_top_k(obs, csr, np.array([True]), top_k=8)
                            ml = int(cl[0, 0])
                        elif fam == "AS4L160":
                            _, cl, _, _, _ = as_4.score_top_k(obs, csr, np.array([True]), top_k=8)
                            ml = int(cl[0, 0])
                        elif fam == "QNet":
                            with torch.inference_mode():
                                _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False)
                            ml = int(torch.argmax(q_wp_t[lo:hi]).item())
                        elif fam == "greedy":
                            ml = int(np.argmax(csr.score[lo:hi]))
                        elif fam == "AS10L_miss_top1":
                            # Astra's zero-constant "Single Missed Move" stress test: drop #1 move -> play #2!
                            _, cl, _, _, nc = as_10.score_top_k(obs, csr, np.array([True]), top_k=8)
                            ml = int(cl[0, 1]) if int(nc[0]) >= 2 else int(cl[0, 0])
                        else:
                            raise ValueError(fam)

                    pm = extract_public_opp_move(prev_bt, int(obs.bag_size[0]), csr, lo + ml)
                    obs, csr = env.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, env_mask=np.array([1], dtype=np.uint8), sort_by_equity=False, sort_moves=False)
                    move_sc = int(obs.opp_score[0]) - prev_sc
                    drawn = min(int(pm.bag_before), int(pm.tiles_played))
                    k_k = max(0, int(obs.opp_rack_size[0]) - drawn) if pm.move_type == 0 else (max(0, 7 - int(pm.tiles_played)) if pm.move_type == 1 else int(obs.opp_rack_size[0]))
                    hists[seat_m].push(pm, move_sc, prev_sp, k_k)

                    if obs.game_over[0] == 0 and seat_m == 1:
                        if pm.move_type == 0 and pm.placed_counts is not None:
                            true_lv = prev_rk.astype(np.int32) - pm.placed_counts.astype(np.int32)
                            if np.all(true_lv >= 0):
                                res = _eval_turn(
                                    wv, vp, obs, pm, true_lv.astype(np.uint8), q_pol,
                                    prev_v5_0[seat_m], prev_v5_14[seat_m], log_comb_cpu,
                                    n_prop, rng, b_sp8_t, b_lgt8_t,
                                )
                                if res is not None:
                                    turns_out.append(res)
                        if int(obs.bag_size[0]) >= 1:
                            v5_p: dict[str, Any] = {}
                            v5_pol.infer(obs, vp, prev_bt, pm, move_sc, hists[seat_m].hist, rng, out_params=v5_p, skip_sampling=True)
                            if pm.move_type == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                                base_d = {
                                    "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                    "f_logits": (v5_p["f_keep"].detach().cpu().float() * float(v5_p["eff_scale"])).unsqueeze(0),
                                    "k_keep": int(v5_p["k_keep"]),
                                    "u_after": obs.unseen_counts[0].copy(),
                                }
                                prev_v5_0[seat_m] = dict(base_d, eps=0.0)
                                prev_v5_14[seat_m] = dict(base_d, eps=0.1102)
                            else:
                                prev_v5_0[seat_m] = prev_v5_14[seat_m] = None
                if turns_out:
                    games_out.append({"game_id": f"{fam}_{sd}", "turns": turns_out})
    finally:
        v5_pol.close(); as_4.close(); as_10.close(); ctx.close()
    return games_out


def _summarize_fam(fam: str, games: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [t for g in games for t in g["turns"]]
    print(f"\n=== FAMILY: {fam} ({len(games)}g, {len(turns)}t, N=1024 JK) ===", flush=True)
    out = {}
    for m in PREDICTORS:
        jk = np.array([t["jk"][m] for t in turns], dtype=np.float64)
        fl = np.array([t["full"][m] for t in turns], dtype=np.float64)
        k5 = max(1, int(math.ceil(0.05 * fl.size)))
        cvar5 = float(np.sort(fl)[:k5].mean())
        q01 = float(np.percentile(fl, 1))
        out[m] = {
            "jk_bits": round(float(jk.mean()), 4),
            "cvar5": round(cvar5, 3),
            "q01": round(q01, 3),
            "min_bits": round(float(fl.min()), 3),
        }
        print(f"  {m:18s}: JK={jk.mean():+.4f}b | CVaR5={cvar5:+.3f}b | q01={q01:+.3f}b | min={fl.min():+.3f}b", flush=True)
    z2 = float(np.mean([t["Z"]["Z_NML2_A3"] for t in turns]))
    z3 = float(np.mean([t["Z"]["Z_NML3"] for t in turns]))
    print(f"  Mean NML normalizers: Z_NML2_A3={z2:.3f} (<=2), Z_NML3={z3:.3f} (<=3)", flush=True)
    return out


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    n_gpus = min(8, torch.cuda.device_count())
    n_prop = 1024
    ctx_mp = mp.get_context("spawn")

    families = [
        ("AS10L", 2_600_000),
        ("AS4L160", 2_610_000),
        ("QNet", 2_620_000),
        ("greedy", 2_630_000),
        ("AS10L_miss_top1", 2_640_000),
    ]
    print("[R18 Step 3a] Strictly Zero-Prior 5-Family Benchmark (ZERO human data, ZERO fitted params)...", flush=True)
    report: dict[str, Any] = {}
    with ctx_mp.Pool(n_gpus) as pool:
        for fam, sbase in families:
            seeds = [sbase + i for i in range(64)]
            res = pool.map(_worker, [(g, weights_dir, n_prop, fam, seeds[g::n_gpus]) for g in range(n_gpus)])
            games = [g for sub in res for g in sub]
            report[fam] = _summarize_fam(fam, games)

    # Macro-average & worst-family summary across all 5 zero-prior families
    print("\n=== MACRO SUMMARY ACROSS ALL 5 ZERO-PRIOR FAMILIES ===", flush=True)
    macro = {}
    for m in PREDICTORS:
        jks = [report[f][m]["jk_bits"] for f, _ in families]
        cvs = [report[f][m]["cvar5"] for f, _ in families]
        mns = [report[f][m]["min_bits"] for f, _ in families]
        # Strong-3 mean (AS10L, AS4L160, QNet) vs Robustness-2 mean (greedy, AS10L_miss_top1)
        s3 = float(np.mean(jks[:3]))
        r2 = float(np.mean(jks[3:]))
        macro[m] = {
            "macro5_jk": round(float(np.mean(jks)), 4),
            "strong3_jk": round(s3, 4),
            "robust2_jk": round(r2, 4),
            "worst_cvar5": round(float(min(cvs)), 3),
            "worst_min": round(float(min(mns)), 3),
        }
        print(f"  {m:18s}: macro5={np.mean(jks):+.4f}b | strong3={s3:+.4f}b | robust2={r2:+.4f}b | worst_CVaR5={min(cvs):+.3f}b | worst_min={min(mns):+.3f}b", flush=True)

    out_p = Path("runs/r18-step3a-nml-zeroprior/report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "families": report, "macro": macro}, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
