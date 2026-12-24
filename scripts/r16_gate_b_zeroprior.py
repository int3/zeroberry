#!/usr/bin/env python3
"""Rung 16 — Astra 6.3 + Fable Strictly Zero-Prior Gate B (Unit Diagnostics + Convex Bag-Linear Stacking + lv_S_only).

Pre-registered protocol (100% strictly zero-prior: ZERO human games, ZERO Macondo games, ZERO ALLETEN!):
  - Fresh disjoint self-play seeds (`seed >= 8_500_000`, disjoint from Belief v5 training and Gate A `7_800_000`).
  - Pre-registered strong-5 zero-prior families:
      `strong5 = ("sp_as10", "sp_as4", "sp_late_search", "sp_vocab", "sp_partial_dict")`
  - 96 games/family (480 total), strictly split 50/50 by game into FIT (48g/fam) and VAL (48g/fam),
    plus strict 5-fold LOFO across the 5 families on all 96g/fam.
  - Leak-free LOO `Belief v5` lagged prior (exact DP closed form).

Part 1 — Fable's First-Principles Diagnostics (computed on FIT, zero model selection):
  1. Continuous MLE `beta_hat(b)` per bag bin in THREE utility units from the EXACT SAME `ZeroBerry-Q` pass
     (0 extra GPU calls): `logit_wp`, `wp`, and `spread` (points). Also measures local slope `d logit(WP)/d spread`.
  2. Tail vs bulk decomposition in `bag <= 14` (floor-hits vs non-floor turns).
  3. Astra's exact directional derivative `E[L(R)/P(R) - 1] / ln(2)` (game-clustered SE) for `lv_S_only`
     relative to the static `B0` incumbent on held-out VAL.

Part 2 — Astra + Fable Nested Gate B Comparison (Minimax REGRET primary + Raw Minimax control):
  Fixed per-family reference benchmark `S_f^*` = family `f`'s unconstrained best static stack on `U + B_beta(logit_wp)`
  (fit on FIT; evaluated on held-out VAL). Primary objective: maximize `min_f (S_f(w) - S_f^*)` (minimax regret).
  Also prints active constraints & dual weights, plus game-clustered paired CIs vs `B0` and vs `v1.3`.

  Nested candidates:
    - `v13_ctrl`        : Shipped v1.3 (action-evidence BMA + eps=0.2585)
    - `B0_static_lgt`   : Static `{U, B_beta(logit_wp)}` (8 free params)
    - `B0_static_sp`    : Static `{U, B_beta(spread)}` (8 free params — Fable's 0-extra-param unit test)
    - `B0_static_wp`    : Static `{U, B_beta(wp)}` (8 free params)
    - `B1_linear_lgt`   : Astra's convex Bernstein linear `w(b)=(1-x)w0 + x*w1`, `x=b/86`, `{U, B_beta(logit_wp)}` (16 params)
    - `B1_linear_sp`    : Linear `w(b)` on `{U, B_beta(spread)}` (16 params)
    - `B2_static_lgt_lv`: Static `{U, B_beta(logit_wp), B_lv_eq(logit_wp)}` (9 params)
    - `B2_static_sp_lv` : Static `{U, B_beta(spread), B_lv_eq(spread)}` (9 params)
    - `B3_linear_lgt_lv`: Linear `w(b)` on `{U, B_beta(logit_wp), B_lv_eq(logit_wp)}` (18 params)
    - `B3_linear_sp_lv` : Linear `w(b)` on `{U, B_beta(spread), B_lv_eq(spread)}` (18 params)
    - `B2_static_lgt_lv8`: Static `{U, B_beta(logit_wp), B_lv_beta[8](logit_wp)}` (16 params — check if per-beta lv adds value)

  Caches all per-turn arrays to `artifacts/tmp/r16_gate_b_zp_cache.npz` for instant (<2s) downstream checks.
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
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
from r16_consideration_set_gate import _extract_move_formed_words, _word_recognized  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    PublicOppMove,
    compute_lagged_neural_log_prior_ratios,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

STRONG5 = ("sp_as10", "sp_as4", "sp_late_search", "sp_vocab", "sp_partial_dict")
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
B_MAX = 86.0

# Clean power-of-2 beta grids (zero hand-picked constants!)
BETA_LGT = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)        # [0.5, 1, 2, 4, 8, 16, 32, 64]
BETA_WP = 4.0 * BETA_LGT                                                   # [2, 4, 8, 16, 32, 64, 128, 256] (exact p=0.5 slope match)
BETA_SP = (2.0 ** np.arange(-7, 1, dtype=np.float64))                      # [1/128..1.0] / pt (T = 128..1 pts)

# Fine 21-point log2 grids for Fable's continuous MLE beta(b) diagnostic
FINE_LGT = 2.0 ** np.linspace(-2.0, 8.0, 21)   # [0.25 .. 256]
FINE_WP = 2.0 ** np.linspace(0.0, 10.0, 21)    # [1.0 .. 1024]
FINE_SP = 2.0 ** np.linspace(-8.0, 2.0, 21)    # [1/256 .. 4.0] / pt


# Fixed 64-bit random hash weights for exact O(1) int64 leave-group hashing
_H28 = np.random.default_rng(20261224).integers(1, (1 << 53) - 1, size=(28,), dtype=np.int64)


def _gpu_batch_lse(
    u_t: torch.Tensor,
    ei_t: torch.Tensor,
    nu: int,
    betas_t: torch.Tensor,
    act_idx_t: torch.Tensor,
    valid_mask_t: torch.Tensor,
) -> np.ndarray:
    """Exact FP64 GPU batched `beta * (u[act] - max_u) - logsumexp(beta * (u - max_u))` -> `[K, nu]`."""
    K = int(betas_t.shape[0])
    dev = u_t.device
    max_u = torch.full((nu,), -1e9, device=dev, dtype=torch.float64)
    max_u.scatter_reduce_(0, ei_t, u_t, reduce="amax", include_self=True)
    du = u_t - max_u[ei_t]
    # Compute sum_m exp(beta * du_m) per env in chunks if very large to cap VRAM
    sum_e = torch.zeros((K, nu), device=dev, dtype=torch.float64)
    n_m = int(u_t.shape[0])
    step = 65536
    for s0 in range(0, n_m, step):
        s1 = min(s0 + step, n_m)
        e_chunk = torch.exp((betas_t[:, None] * du[None, s0:s1]).clamp(-700.0, 0.0))
        sum_e.scatter_add_(1, ei_t[None, s0:s1].expand(K, -1), e_chunk)
    lse = torch.log(sum_e.clamp_min(1e-300))
    act_u = u_t[act_idx_t]
    act_du = act_u - max_u
    out = betas_t[:, None] * act_du[None, :] - lse
    out = torch.where(valid_mask_t[None, :], out, torch.full_like(out, -1e9))
    return out.cpu().numpy()


def _det_seed(tag: str, salt: int = 0) -> int:
    return (zlib.crc32(tag.encode("utf-8")) + int(salt) * 2654435761) & 0x7FFFFFFF


def _posterior_ratios_from_lp(
    log_q_w: np.ndarray,
    log_jac: np.ndarray,
    log_v5: np.ndarray,
    lp_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(r_k [K], log_ev [K])` where `r_k = B_k(R_true) / P_0(R_true)`.

    `lp_mat` has shape `[K, U + 1]`: columns `0..U-1` are pure `P_0` denominator leaves (`log_q_w`),
    and column `U` is the exact `true_leave` numerator (`P_0(R_true)` cancels exactly!).
    """
    U = int(log_q_w.size)
    K = int(lp_mat.shape[0])
    log_prior_u = log_q_w + log_jac[:U] + log_v5[:U]
    log_num_base = float(log_jac[U] + log_v5[U])
    log_z_prior = float(_lse(log_prior_u, axis=0))
    r_k = np.empty((K,), dtype=np.float64)
    log_ev = np.empty((K,), dtype=np.float64)
    for k in range(K):
        lj_u = log_prior_u + lp_mat[k, :U]
        lz = float(_lse(lj_u, axis=0))
        log_ev[k] = lz - log_z_prior
        r_k[k] = math.exp(max(-700.0, min(700.0, log_num_base + float(lp_mat[k, U]) - lz)))
    return r_k, log_ev


def _eval_turn_multiunit(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    public_move: PublicOppMove,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_state: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
    score_diff_before: int,
) -> dict[str, Any] | None:
    """One batched `ZeroBerry-Q` pass extracting `logit_wp`, `wp`, `spread`, `lv_S_only`, and fine MLE grids."""
    bag_after = int(obs_after.bag_size[0])
    bag_before = int(public_move.bag_before)
    if bag_after < 1 or bag_before < 1 or int(public_move.move_type) != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(bag_before, int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].astype(np.uint8).copy()
    if np.any(true_leave > unseen):
        return None

    # Exact enumeration when <= n_prop distinct leaves (1 single batch!), else pure P_0 MC denominator + index U = true_leave
    n_dist = g2b._count_distinct_multiset_leaves(unseen, k_keep)
    if 0 < n_dist <= n_prop:
        uniq_lvs = g2b._enumerate_multiset_leaves(unseen, k_keep)
        log_q_w = g2b._log_p0_leaves(uniq_lvs, unseen, k_keep)
    else:
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), unseen.astype(np.int64))
        n_pool = int(pool.size)
        if n_pool < k_keep:
            return None
        raw = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for i in range(n_prop):
            pick = pool[rng.choice(n_pool, size=k_keep, replace=False)]
            raw[i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, counts = np.unique(raw, axis=0, return_counts=True)
        log_q_w = np.log(counts.astype(np.float64)) - math.log(float(n_prop))

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    racks = all_leaves + placed[None, :]
    M_tot = U + 1
    true_idx = U
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
    if prev_v5_state is not None:
        log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5_state, u_bef, racks, log_comb_cpu)
        if not np.all(np.isfinite(log_v5_lag)):
            log_v5_lag = np.zeros((M_tot,), dtype=np.float64)
    else:
        log_v5_lag = np.zeros((M_tot,), dtype=np.float64)

    # Batched forward pass of ZeroBerry-Q extracting BOTH q_wp AND q_sp (0 extra GPU calls!)
    lp_lgt = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_wp = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_sp = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_lv_lgt = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_lv_sp = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_lgt_f = np.full((21, M_tot), -1e9, dtype=np.float64)
    lp_wp_f = np.full((21, M_tot), -1e9, dtype=np.float64)
    lp_sp_f = np.full((21, M_tot), -1e9, dtype=np.float64)

    dev = q_pol.device
    b_lgt_t = torch.tensor(BETA_LGT, device=dev, dtype=torch.float64)
    b_wp_t = torch.tensor(BETA_WP, device=dev, dtype=torch.float64)
    b_sp_t = torch.tensor(BETA_SP, device=dev, dtype=torch.float64)
    f_lgt_t = torch.tensor(FINE_LGT, device=dev, dtype=torch.float64)
    f_wp_t = torch.tensor(FINE_WP, device=dev, dtype=torch.float64)
    f_sp_t = torch.tensor(FINE_SP, device=dev, dtype=torch.float64)

    local_slope_true = float("nan")
    B_w = work_vec.batch_size
    for st in range(0, M_tot, B_w):
        en = min(st + B_w, M_tot)
        nu = en - st
        src = np.full((B_w,), -1, dtype=np.int32)
        src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
        rp[:nu] = racks[st:en]
        oi, ci = work_vec.fork_set_mover_rack_csr(prev_vec, src, rp, sort_by_equity=False, sort_moves=False)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(B_w, dtype=np.int32))
        offs = ci.move_offsets
        n_total_m = int(offs[nu])
        if n_total_m <= 0:
            continue

        # Match observed placement once per env on CPU
        act_global = np.zeros((nu,), dtype=np.int64)
        valid_env = np.zeros((nu,), dtype=bool)
        for loc_i in range(nu):
            lo, hi = int(offs[loc_i]), int(offs[loc_i + 1])
            if hi <= lo:
                continue
            m_loc = _match_placement_in_csr(ci, lo, hi, public_move)
            if m_loc >= 0:
                act_global[loc_i] = lo + m_loc
                valid_env[loc_i] = True

        # Exact FP64 GPU batched LSE for all 3 units (8-tier + 21-tier fine grids) in <0.5ms!
        wp_d = q_wp_t[:n_total_m].double().clamp(1e-4, 1.0 - 1e-4)
        lgt_d = torch.log(wp_d / (1.0 - wp_d))
        sp_d = q_sp_t[:n_total_m].double()
        ei_d = torch.from_numpy(ci.move_env_idx[:n_total_m].astype(np.int64)).to(dev)
        act_t = torch.from_numpy(act_global).to(dev)
        val_t = torch.from_numpy(valid_env).to(dev)

        lp_lgt[:, st:en] = _gpu_batch_lse(lgt_d, ei_d, nu, b_lgt_t, act_t, val_t)
        lp_wp[:, st:en] = _gpu_batch_lse(wp_d, ei_d, nu, b_wp_t, act_t, val_t)
        lp_sp[:, st:en] = _gpu_batch_lse(sp_d, ei_d, nu, b_sp_t, act_t, val_t)
        lp_lgt_f[:, st:en] = _gpu_batch_lse(lgt_d, ei_d, nu, f_lgt_t, act_t, val_t)
        lp_wp_f[:, st:en] = _gpu_batch_lse(wp_d, ei_d, nu, f_wp_t, act_t, val_t)
        lp_sp_f[:, st:en] = _gpu_batch_lse(sp_d, ei_d, nu, f_sp_t, act_t, val_t)

        # Kept-leave strategic posterior `lv_S_only` (fast int64-hashed leave grouping)
        q_lgt_np = lgt_d.cpu().numpy()
        q_sp_np = sp_d.cpu().numpy()
        mtypes_all = ci.move_type[:n_total_m].astype(np.int64)
        leaves_all = ci.leave_counts[:n_total_m].astype(np.int64)
        lv_hash_all = mtypes_all * _H28[0] + leaves_all @ _H28[1:]

        for loc_i in range(nu):
            if not valid_env[loc_i]:
                continue
            g_i = st + loc_i
            lo, hi = int(offs[loc_i]), int(offs[loc_i + 1])
            m_loc = int(act_global[loc_i]) - lo
            seg_lgt = q_lgt_np[lo:hi]
            seg_sp = q_sp_np[lo:hi]

            if g_i == true_idx and (hi - lo) >= 2:
                sp_var = float(np.var(seg_sp))
                if sp_var > 1e-6:
                    cov = float(np.mean((seg_sp - seg_sp.mean()) * (seg_lgt - seg_lgt.mean())))
                    local_slope_true = cov / sp_var

            _, inv_lv = np.unique(lv_hash_all[lo:hi], return_inverse=True)
            n_clv = int(inv_lv.max()) + 1
            obs_c_lv = int(inv_lv[m_loc])

            vmax_l = np.full((n_clv,), -1e9, dtype=np.float64)
            np.maximum.at(vmax_l, inv_lv, seg_lgt)
            vl_max = float(vmax_l.max())
            vl_d = vmax_l - vl_max
            ovl_d = float(vmax_l[obs_c_lv]) - vl_max
            lp_lv_lgt[:, g_i] = BETA_LGT * ovl_d - np.log(np.sum(np.exp(np.clip(BETA_LGT[:, None] * vl_d[None, :], -700.0, 0.0)), axis=1))

            vmax_s = np.full((n_clv,), -1e9, dtype=np.float64)
            np.maximum.at(vmax_s, inv_lv, seg_sp)
            vs_max = float(vmax_s.max())
            vs_d = vmax_s - vs_max
            ovs_d = float(vmax_s[obs_c_lv]) - vs_max
            lp_lv_sp[:, g_i] = BETA_SP * ovs_d - np.log(np.sum(np.exp(np.clip(BETA_SP[:, None] * vs_d[None, :], -700.0, 0.0)), axis=1))

    if float(lp_lgt[0, true_idx]) < -1e8:
        return None

    r_lgt, ev_lgt = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_lgt)
    r_wp, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_wp)
    r_sp, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_sp)
    r_lv_lgt, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_lv_lgt)
    r_lv_sp, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_lv_sp)
    r_lgt_f, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_lgt_f)
    r_wp_f, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_wp_f)
    r_sp_f, _ = _posterior_ratios_from_lp(log_q_w, log_jac, log_v5_lag, lp_sp_f)

    # Shipped v1.3 BMA ratio
    ev_c = ev_lgt - float(_lse(ev_lgt, axis=0))
    wm = np.exp(np.clip(ev_c, -700.0, 0.0))
    wm /= float(wm.sum())
    r_bma = float(np.dot(wm, r_lgt))

    return {
        "bag_before": bag_before,
        "bag_after": bag_after,
        "score_diff": int(score_diff_before),
        "slope": float(local_slope_true),
        "r_bma": r_bma,
        "r_lgt": r_lgt.astype(np.float64),
        "r_wp": r_wp.astype(np.float64),
        "r_sp": r_sp.astype(np.float64),
        "r_lv_lgt": r_lv_lgt.astype(np.float64),
        "r_lv_sp": r_lv_sp.astype(np.float64),
        "r_lgt_f": r_lgt_f.astype(np.float64),
        "r_wp_f": r_wp_f.astype(np.float64),
        "r_sp_f": r_sp_f.astype(np.float64),
    }


def _collect_worker_bundle(args: tuple) -> list[tuple[str, list[dict[str, Any]]]]:
    gpu_id, weights_dir, n_prop, jobs = args
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    as10 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], top_k=18, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=4,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
    as4 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=12, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=4,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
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
    scfg.num_threads = 16
    sp_late = OnlineASSearchPolicy(ctx, as10, scfg, rollout_as_policy=as4, cached_vleaf=cached_vleaf)

    out_bundle: list[tuple[str, list[dict[str, Any]]]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:
            for pop, items in jobs:
                t_pop = time.time()
                games_out: list[dict[str, Any]] = []
                for it in items:
                    g_turns: list[dict[str, Any]] = []
                    if pop == "sp_partial_dict":
                        seed = int(it["seed"])
                        p_dict = float(it["p_dict"])
                        dict_salt = _det_seed(f"gb_pdict_{seed}", 777)
                    else:
                        seed = int(it)
                        p_dict = 0.0
                        dict_salt = 0
                    rng = np.random.default_rng(_det_seed(f"gb_{pop}_{seed}", 17))
                    rng_act = np.random.default_rng(_det_seed(f"gb_{pop}_{seed}", 99))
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
                        if pop == "sp_as10":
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
                                for ci_k in range(int(nc_a[0])):
                                    if int(cl[0, ci_k]) in rec_set:
                                        act = int(cl[0, ci_k])
                                        break
                        else:  # sp_late_search
                            if 1 <= bag_bef <= 14:
                                act = int(sp_late.choose_move(vec, obs, csr, det_seed=_det_seed(f"gb_sl_{seed}_{ply}")))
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
                                rec = _eval_turn_multiunit(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                    n_prop=n_prop, rng=rng, score_diff_before=sc_b,
                                )
                                if rec is not None:
                                    g_turns.append(rec)
                            prev_v5s[seat] = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                    if g_turns:
                        games_out.append({"seed": seed, "turns": g_turns})
                print(f"  [gpu{gpu_id}] {pop:16s}: {len(games_out)}g in {time.time()-t_pop:.1f}s", flush=True)
                out_bundle.append((pop, games_out))
    finally:
        sp_late.close()
        cached_vleaf.close()
        as10.close()
        as4.close()
        v5_pol.close()
        ctx.close()
    return out_bundle


# ---------------------------------------------------------------------------
# Strictly convex conditional predictive stacking solvers (static & Bernstein linear)
# ---------------------------------------------------------------------------
def _build_basis_matrix(turns: list[dict[str, Any]], basis_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R [N, M], x [N])` where `R[:, 0] == 1.0` (uniform prior U) and `x = bag_before / 86.0`."""
    N = len(turns)
    x = np.array([min(1.0, max(0.0, float(t["bag_before"]) / B_MAX)) for t in turns], dtype=np.float64)
    ones = np.ones((N, 1), dtype=np.float64)
    if basis_name == "lgt":
        B = np.stack([t["r_lgt"] for t in turns], axis=0)
        return np.hstack([ones, B]), x
    if basis_name == "sp":
        B = np.stack([t["r_sp"] for t in turns], axis=0)
        return np.hstack([ones, B]), x
    if basis_name == "wp":
        B = np.stack([t["r_wp"] for t in turns], axis=0)
        return np.hstack([ones, B]), x
    if basis_name == "lgt_lv":
        B = np.stack([t["r_lgt"] for t in turns], axis=0)
        L = np.array([[float(np.mean(t["r_lv_lgt"]))] for t in turns], dtype=np.float64)
        return np.hstack([ones, B, L]), x
    if basis_name == "sp_lv":
        B = np.stack([t["r_sp"] for t in turns], axis=0)
        L = np.array([[float(np.mean(t["r_lv_sp"]))] for t in turns], dtype=np.float64)
        return np.hstack([ones, B, L]), x
    if basis_name == "lgt_lv8":
        B = np.stack([t["r_lgt"] for t in turns], axis=0)
        L8 = np.stack([t["r_lv_lgt"] for t in turns], axis=0)
        return np.hstack([ones, B, L8]), x
    if basis_name == "sp_lv8":
        B = np.stack([t["r_sp"] for t in turns], axis=0)
        L8 = np.stack([t["r_lv_sp"] for t in turns], axis=0)
        return np.hstack([ones, B, L8]), x
    raise ValueError(basis_name)


def _eval_weights_on_basis(R: np.ndarray, x: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Evaluate per-turn bits `log2(sum_k w_k(b) R_k)` with mathematical floor assertion."""
    if params["mode"] == "static":
        w = np.asarray(params["w"], dtype=np.float64)
        mix = R @ w
        w0_min = float(w[0])
    else:
        w0 = np.asarray(params["w0"], dtype=np.float64)
        w1 = np.asarray(params["w1"], dtype=np.float64)
        mix = (1.0 - x) * (R @ w0) + x * (R @ w1)
        w0_min = min(float(w0[0]), float(w1[0]))
    bits = np.log2(np.maximum(1e-12, mix))
    if w0_min > 1e-6:
        theo_floor = math.log2(w0_min)
        assert float(bits.min()) >= theo_floor - 1e-6, f"Floor violation: {bits.min()} < {theo_floor}"
    return bits


def _fit_single_family_max(R: np.ndarray, x: np.ndarray, linear: bool) -> tuple[dict[str, Any], float]:
    """Strictly convex maximization of mean log2-score on one dataset."""
    M = R.shape[1]
    inv_ln2 = 1.0 / math.log(2.0)

    if not linear:
        def obj(w):
            mix = np.maximum(1e-12, R @ w)
            val = -float(np.mean(np.log2(mix)))
            grad = -inv_ln2 * (R.T @ (1.0 / mix)) / R.shape[0]
            return val, grad

        res = minimize(
            obj, np.full((M,), 1.0 / M), jac=True, method="SLSQP",
            bounds=[(0.0, 1.0)] * M,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones((M,))}],
            options={"ftol": 1e-11, "maxiter": 400},
        )
        w = np.maximum(0.0, res.x)
        w /= float(w.sum())
        return {"mode": "static", "w": w.tolist()}, float(np.mean(np.log2(np.maximum(1e-12, R @ w))))

    def obj_lin(z):
        w0, w1 = z[:M], z[M:]
        mix = np.maximum(1e-12, (1.0 - x) * (R @ w0) + x * (R @ w1))
        val = -float(np.mean(np.log2(mix)))
        inv_m = 1.0 / mix
        g0 = -inv_ln2 * (R.T @ ((1.0 - x) * inv_m)) / R.shape[0]
        g1 = -inv_ln2 * (R.T @ (x * inv_m)) / R.shape[0]
        return val, np.concatenate([g0, g1])

    z0 = np.full((2 * M,), 1.0 / M)
    c0 = np.concatenate([np.ones((M,)), np.zeros((M,))])
    c1 = np.concatenate([np.zeros((M,)), np.ones((M,))])
    res = minimize(
        obj_lin, z0, jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * (2 * M),
        constraints=[
            {"type": "eq", "fun": lambda z: float(np.sum(z[:M]) - 1.0), "jac": lambda z: c0},
            {"type": "eq", "fun": lambda z: float(np.sum(z[M:]) - 1.0), "jac": lambda z: c1},
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    w0 = np.maximum(0.0, res.x[:M]); w0 /= float(w0.sum())
    w1 = np.maximum(0.0, res.x[M:]); w1 /= float(w1.sum())
    sc = float(np.mean(np.log2(np.maximum(1e-12, (1.0 - x) * (R @ w0) + x * (R @ w1)))))
    return {"mode": "linear", "w0": w0.tolist(), "w1": w1.tolist()}, sc


def _fit_minimax_convex(
    fam_data: dict[str, tuple[np.ndarray, np.ndarray]],
    benchmarks: dict[str, float],
    linear: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact convex epigraph solver: max_{w, t} t  s.t.  S_f(w) - benchmarks[f] >= t  for all f.

    Uses smooth-min warm-start + exact epigraph SLSQP polish + 2 random restarts to verify global convexity.
    Returns `(params, diagnostics_with_dual_weights)`.
    """
    fams = list(fam_data.keys())
    F = len(fams)
    M = fam_data[fams[0]][0].shape[1]
    inv_ln2 = 1.0 / math.log(2.0)
    D = (2 * M) if linear else M

    def fam_scores_and_grads(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc = np.empty((F,), dtype=np.float64)
        gr = np.empty((F, D), dtype=np.float64)
        for fi, f in enumerate(fams):
            Rf, xf = fam_data[f]
            if not linear:
                mix = np.maximum(1e-12, Rf @ z)
                sc[fi] = float(np.mean(np.log2(mix))) - benchmarks[f]
                gr[fi] = inv_ln2 * (Rf.T @ (1.0 / mix)) / Rf.shape[0]
            else:
                w0, w1 = z[:M], z[M:]
                mix = np.maximum(1e-12, (1.0 - xf) * (Rf @ w0) + xf * (Rf @ w1))
                sc[fi] = float(np.mean(np.log2(mix))) - benchmarks[f]
                im = 1.0 / mix
                gr[fi, :M] = inv_ln2 * (Rf.T @ ((1.0 - xf) * im)) / Rf.shape[0]
                gr[fi, M:] = inv_ln2 * (Rf.T @ (xf * im)) / Rf.shape[0]
        return sc, gr

    best_t = -1e18
    best_z = None
    for restart in range(3):
        if restart == 0:
            z_init = np.full((D,), 1.0 / M, dtype=np.float64)
        else:
            rng = np.random.default_rng(100 + restart)
            if not linear:
                z_init = rng.dirichlet(np.ones((M,)))
            else:
                z_init = np.concatenate([rng.dirichlet(np.ones((M,))), rng.dirichlet(np.ones((M,)))])
        # Smooth-min warm-start (tau = 20 -> 100)
        z_cur = z_init.copy()
        for tau in (20.0, 100.0):
            def sm_obj(z):
                sc, gr = fam_scores_and_grads(z)
                u = -tau * sc
                um = float(np.max(u))
                eu = np.exp(np.clip(u - um, -700.0, 0.0))
                sm = (um + math.log(float(eu.sum()))) / tau
                lam = eu / float(eu.sum())
                g = -(lam @ gr)
                return sm, g

            eq_cons = (
                [{"type": "eq", "fun": lambda z: float(np.sum(z) - 1.0), "jac": lambda z: np.ones((M,))}]
                if not linear
                else [
                    {"type": "eq", "fun": lambda z: float(np.sum(z[:M]) - 1.0), "jac": lambda z: np.concatenate([np.ones((M,)), np.zeros((M,))])},
                    {"type": "eq", "fun": lambda z: float(np.sum(z[M:]) - 1.0), "jac": lambda z: np.concatenate([np.zeros((M,)), np.ones((M,))])},
                ]
            )
            r_sm = minimize(sm_obj, z_cur, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * D, constraints=eq_cons, options={"ftol": 1e-10, "maxiter": 300})
            z_cur = np.clip(r_sm.x, 0.0, 1.0)
            if not linear:
                z_cur /= float(z_cur.sum())
            else:
                z_cur[:M] /= float(z_cur[:M].sum())
                z_cur[M:] /= float(z_cur[M:].sum())

        # Exact epigraph polish: variables y = [z (D), t (1)], minimize -t
        sc0, _ = fam_scores_and_grads(z_cur)
        y0 = np.concatenate([z_cur, [float(sc0.min())]])
        c_epi = []
        for fi in range(F):
            def _cf(y, _fi=fi):
                sc, _ = fam_scores_and_grads(y[:D])
                return float(sc[_fi] - y[D])
            def _cj(y, _fi=fi):
                _, gr = fam_scores_and_grads(y[:D])
                return np.concatenate([gr[_fi], [-1.0]])
            c_epi.append({"type": "ineq", "fun": _cf, "jac": _cj})
        if not linear:
            c_epi.append({"type": "eq", "fun": lambda y: float(np.sum(y[:M]) - 1.0), "jac": lambda y: np.concatenate([np.ones((M,)), [0.0]])})
        else:
            c_epi.append({"type": "eq", "fun": lambda y: float(np.sum(y[:M]) - 1.0), "jac": lambda y: np.concatenate([np.ones((M,)), np.zeros((M,)), [0.0]])})
            c_epi.append({"type": "eq", "fun": lambda y: float(np.sum(y[M:2*M]) - 1.0), "jac": lambda y: np.concatenate([np.zeros((M,)), np.ones((M,)), [0.0]])})

        obj_g = np.zeros((D + 1,), dtype=np.float64); obj_g[D] = -1.0
        r_ep = minimize(
            lambda y: (-float(y[D]), obj_g), y0, jac=True, method="SLSQP",
            bounds=[(0.0, 1.0)] * D + [(-10.0, 10.0)], constraints=c_epi,
            options={"ftol": 1e-11, "maxiter": 400},
        )
        z_sol = np.clip(r_ep.x[:D], 0.0, 1.0)
        if not linear:
            z_sol /= float(z_sol.sum())
        else:
            z_sol[:M] /= float(z_sol[:M].sum())
            z_sol[M:] /= float(z_sol[M:].sum())
        sc_sol, _ = fam_scores_and_grads(z_sol)
        t_sol = float(sc_sol.min())
        if t_sol > best_t:
            best_t = t_sol
            best_z = z_sol.copy()

    assert best_z is not None
    sc_fin, gr_fin = fam_scores_and_grads(best_z)
    # Estimate KKT dual weights on active constraints (families within 1e-3 of min)
    slack = sc_fin - float(sc_fin.min())
    active = [fams[i] for i in range(F) if slack[i] < 1e-3]
    # Solve min_{lam >= 0, sum lam = 1, lam_inactive = 0} || sum_f lam_f * grad_f_proj ||^2 for dual weights
    act_idx = [i for i in range(F) if slack[i] < 1e-3]
    dual = {f: 0.0 for f in fams}
    if len(act_idx) == 1:
        dual[fams[act_idx[0]]] = 1.0
    elif len(act_idx) > 1:
        # Project gradients onto active support of simplex
        G_act = gr_fin[act_idx]  # [A, D]
        if not linear:
            supp = best_z > 1e-5
            G_p = G_act[:, supp] - G_act[:, supp].mean(axis=1, keepdims=True)
        else:
            s0 = best_z[:M] > 1e-5
            s1 = best_z[M:] > 1e-5
            G_p = np.hstack([
                G_act[:, :M][:, s0] - G_act[:, :M][:, s0].mean(axis=1, keepdims=True),
                G_act[:, M:][:, s1] - G_act[:, M:][:, s1].mean(axis=1, keepdims=True),
            ])
        A = len(act_idx)
        r_d = minimize(
            lambda l: float(np.sum((l @ G_p) ** 2)),
            np.full((A,), 1.0 / A), method="SLSQP",
            bounds=[(0.0, 1.0)] * A,
            constraints=[{"type": "eq", "fun": lambda l: float(np.sum(l) - 1.0)}],
        )
        ld = np.maximum(0.0, r_d.x); ld /= max(1e-12, float(ld.sum()))
        for j, fi in enumerate(act_idx):
            dual[fams[fi]] = round(float(ld[j]), 4)

    params = (
        {"mode": "static", "w": best_z.tolist()}
        if not linear
        else {"mode": "linear", "w0": best_z[:M].tolist(), "w1": best_z[M:].tolist()}
    )
    diag = {
        "min_margin": round(float(sc_fin.min()), 4),
        "margins": {fams[i]: round(float(sc_fin[i]), 4) for i in range(F)},
        "active": active,
        "dual_weights": dual,
    }
    return params, diag


def _paired_game_stats(
    games: list[dict[str, Any]],
    basis_a: str,
    params_a: dict[str, Any],
    basis_b: str | None = None,
    params_b: dict[str, Any] | None = None,
    bag_filter: str = "all",
) -> dict[str, Any]:
    """Game-clustered paired evaluation against `params_b` (or `v1.3` if `params_b is None`)."""
    arm_g: list[np.ndarray] = []
    base_g: list[np.ndarray] = []
    for g in games:
        ts = g["turns"]
        if bag_filter == "le14":
            ts = [t for t in ts if int(t["bag_before"]) <= 14]
        elif bag_filter == "ge15":
            ts = [t for t in ts if int(t["bag_before"]) >= 15]
        if not ts:
            continue
        Ra, xa = _build_basis_matrix(ts, basis_a)
        ba = _eval_weights_on_basis(Ra, xa, params_a)
        if params_b is None:
            bb = np.array([math.log2(max(1e-12, (1.0 - EPS_V13) * t["r_bma"] + EPS_V13)) for t in ts], dtype=np.float64)
        else:
            assert basis_b is not None
            Rb, xb = _build_basis_matrix(ts, basis_b)
            bb = _eval_weights_on_basis(Rb, xb, params_b)
        arm_g.append(ba)
        base_g.append(bb)

    if not arm_g:
        return {"n_games": 0, "n_turns": 0, "mean": 0.0, "delta": 0.0, "se": 0.0, "ci95": [0.0, 0.0], "cvar5": 0.0, "cvar5_base": 0.0}
    aa = np.concatenate(arm_g)
    ab = np.concatenate(base_g)
    n5 = max(1, int(math.ceil(0.05 * aa.size)))
    cvar_a = float(np.sort(aa)[:n5].mean())
    cvar_b = float(np.sort(ab)[:n5].mean())
    rng = np.random.default_rng(42)
    ng = len(arm_g)
    bm = np.empty((1500,), dtype=np.float64)
    for bi in range(1500):
        idx = rng.integers(0, ng, size=ng)
        sa = np.concatenate([arm_g[j] for j in idx])
        sb = np.concatenate([base_g[j] for j in idx])
        bm[bi] = sa.mean() - sb.mean()
    return {
        "n_games": ng,
        "n_turns": int(aa.size),
        "mean": round(float(aa.mean()), 4),
        "base_mean": round(float(ab.mean()), 4),
        "delta": round(float(aa.mean() - ab.mean()), 4),
        "se": round(float(bm.std(ddof=1)), 4),
        "ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
        "cvar5": round(cvar_a, 4),
        "cvar5_base": round(cvar_b, 4),
        "min_bits": round(float(aa.min()), 4),
    }


def _fable_unit_diagnostics(fit_games: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Fable Diagnostic 1: MLE beta_hat(b) per bag bin in logit_wp, wp, and spread, plus local slope."""
    bins = [(1, 7), (8, 14), (15, 25), (26, 45), (46, 86)]
    out: dict[str, Any] = {}
    for fam in STRONG5:
        turns = [t for g in fit_games[fam] for t in g["turns"]]
        fam_d: dict[str, Any] = {}
        for lo, hi in bins:
            sub = [t for t in turns if lo <= int(t["bag_before"]) <= hi]
            if len(sub) < 10:
                continue
            # Continuous-grid MLE beta_hat (using EPS=0.05 floor for stability? No, pure raw MLE + 0.05-floored!)
            m_lgt = np.stack([t["r_lgt_f"] for t in sub], axis=0)
            m_wp = np.stack([t["r_wp_f"] for t in sub], axis=0)
            m_sp = np.stack([t["r_sp_f"] for t in sub], axis=0)
            # Compute MLE over 0.95*r + 0.05 (regularized against 1 single zero-prob miss) AND raw
            s_lgt = np.mean(np.log2(np.maximum(1e-12, 0.95 * m_lgt + 0.05)), axis=0)
            s_wp = np.mean(np.log2(np.maximum(1e-12, 0.95 * m_wp + 0.05)), axis=0)
            s_sp = np.mean(np.log2(np.maximum(1e-12, 0.95 * m_sp + 0.05)), axis=0)
            il, iw, isp = int(np.argmax(s_lgt)), int(np.argmax(s_wp)), int(np.argmax(s_sp))
            slopes = [t["slope"] for t in sub if math.isfinite(t["slope"]) and t["slope"] > 0]
            fam_d[f"{lo}..{hi}"] = {
                "n": len(sub),
                "beta_lgt": round(float(FINE_LGT[il]), 3),
                "bits_lgt": round(float(s_lgt[il]), 4),
                "beta_wp": round(float(FINE_WP[iw]), 3),
                "bits_wp": round(float(s_wp[iw]), 4),
                "beta_sp": round(float(FINE_SP[isp]), 4),
                "bits_sp": round(float(s_sp[isp]), 4),
                "med_slope": round(float(np.median(slopes)), 4) if slopes else None,
            }
        out[fam] = fam_d
    return out


def _astra_directional_deriv(
    val_games: dict[str, list[dict[str, Any]]],
    basis_inc: str,
    params_inc: dict[str, Any],
    cand_key: str,
) -> dict[str, Any]:
    """Astra's exact directional derivative E[L(R)/P(R) - 1] / ln(2) with game-clustered SE."""
    inv_ln2 = 1.0 / math.log(2.0)
    out: dict[str, Any] = {}
    for fam in STRONG5:
        for filt in ("all", "le14", "ge15"):
            g_vals: list[np.ndarray] = []
            for g in val_games[fam]:
                ts = g["turns"]
                if filt == "le14":
                    ts = [t for t in ts if int(t["bag_before"]) <= 14]
                elif filt == "ge15":
                    ts = [t for t in ts if int(t["bag_before"]) >= 15]
                if not ts:
                    continue
                R, x = _build_basis_matrix(ts, basis_inc)
                if params_inc["mode"] == "static":
                    P = np.maximum(1e-12, R @ np.asarray(params_inc["w"], dtype=np.float64))
                else:
                    P = np.maximum(1e-12, (1.0 - x) * (R @ np.asarray(params_inc["w0"])) + x * (R @ np.asarray(params_inc["w1"])))
                if cand_key == "lv_lgt_eq":
                    L = np.array([float(np.mean(t["r_lv_lgt"])) for t in ts], dtype=np.float64)
                elif cand_key == "lv_sp_eq":
                    L = np.array([float(np.mean(t["r_lv_sp"])) for t in ts], dtype=np.float64)
                else:
                    raise ValueError(cand_key)
                g_vals.append(inv_ln2 * (L / P - 1.0))
            if not g_vals:
                continue
            all_v = np.concatenate(g_vals)
            rng = np.random.default_rng(42)
            ng = len(g_vals)
            bm = np.empty((1000,), dtype=np.float64)
            for bi in range(1000):
                idx = rng.integers(0, ng, size=ng)
                bm[bi] = np.concatenate([g_vals[j] for j in idx]).mean()
            out.setdefault(fam, {})[filt] = {
                "deriv": round(float(all_v.mean()), 4),
                "se": round(float(bm.std(ddof=1)), 4),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--n-games-per-fam", type=int, default=96)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--cache-path", default="artifacts/tmp/r16_gate_b_zp_cache.json")
    ap.add_argument("--load-cache", action="store_true")
    ap.add_argument("--out-dir", default="runs/r16-gate-b-zeroprior")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if args.load_cache and cache_path.exists():
        print(f"Loading cached zero-prior Gate B data from {cache_path}...", flush=True)
        raw_c = json.loads(cache_path.read_text())
        pop_games: dict[str, list[dict[str, Any]]] = {}
        for fam, gs in raw_c.items():
            glist = []
            for g in gs:
                ts = []
                for t in g["turns"]:
                    t2 = dict(t)
                    for k in ("r_lgt", "r_wp", "r_sp", "r_lv_lgt", "r_lv_sp", "r_lgt_f", "r_wp_f", "r_sp_f"):
                        t2[k] = np.asarray(t2[k], dtype=np.float64)
                    ts.append(t2)
                glist.append({"seed": g["seed"], "turns": ts})
            pop_games[fam] = glist
    else:
        gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
        n_g = int(args.n_games_per_fam)
        # Fresh strictly disjoint seeds >= 8_500_000 (disjoint from Gate A 7_800_000 and Belief v5!)
        pdict_probs = np.linspace(0.35, 0.90, n_g)
        fam_items: dict[str, list[Any]] = {
            "sp_as10": [8_500_000 + i for i in range(n_g)],
            "sp_as4": [8_600_000 + i for i in range(n_g)],
            "sp_late_search": [8_700_000 + i for i in range(n_g)],
            "sp_vocab": [8_800_000 + i for i in range(n_g)],
            "sp_partial_dict": [{"seed": 8_900_000 + i, "p_dict": float(pdict_probs[i])} for i in range(n_g)],
        }
        bundles: list[list[tuple[str, list[Any]]]] = [[] for _ in gpus]
        for fam in STRONG5:
            its = fam_items[fam]
            for gi in range(len(gpus)):
                shard = its[gi::len(gpus)]
                if shard:
                    bundles[gi].append((fam, shard))

        print(f"Generating {n_g} fresh zero-prior games x 5 families = {5*n_g} games on {len(gpus)} GPUs (seed>=8.5M)...", flush=True)
        ctx_mp = mp.get_context("spawn")
        w_args = [(gpus[gi], args.weights_dir, int(args.n_prop), bundles[gi]) for gi in range(len(gpus)) if bundles[gi]]
        with ctx_mp.Pool(processes=len(w_args)) as pool:
            res_list = pool.map(_collect_worker_bundle, w_args)

        pop_games = {f: [] for f in STRONG5}
        for b_out in res_list:
            for fam, gs in b_out:
                pop_games[fam].extend(gs)
        for fam in STRONG5:
            pop_games[fam].sort(key=lambda g: int(g["seed"]))
            nt = sum(len(g["turns"]) for g in pop_games[fam])
            print(f"  {fam:18s}: {len(pop_games[fam]):3d} games, {nt:4d} turns", flush=True)

        # Save cache for instant (<2s) downstream checks
        ser = {}
        for fam in STRONG5:
            s_gs = []
            for g in pop_games[fam]:
                s_ts = []
                for t in g["turns"]:
                    t2 = dict(t)
                    for k in ("r_lgt", "r_wp", "r_sp", "r_lv_lgt", "r_lv_sp", "r_lgt_f", "r_wp_f", "r_sp_f"):
                        t2[k] = [round(float(v), 7) for v in t2[k].tolist()]
                    s_ts.append(t2)
                s_gs.append({"seed": g["seed"], "turns": s_ts})
            ser[fam] = s_gs
        cache_path.write_text(json.dumps(ser))
        print(f"Cached zero-prior data to {cache_path} ({time.time()-t0:.1f}s)", flush=True)

    # Strict 50/50 interleaved game split (even -> FIT, odd -> VAL) so p_dict is 100% identically stratified!
    fit_games = {f: pop_games[f][0::2] for f in STRONG5}
    val_games = {f: pop_games[f][1::2] for f in STRONG5}
    fit_turns = {f: [t for g in fit_games[f] for t in g["turns"]] for f in STRONG5}
    val_turns = {f: [t for g in val_games[f] for t in g["turns"]] for f in STRONG5}

    # -----------------------------------------------------------------------
    # PART 1: FABLE'S DIAGNOSTICS (FIT split only)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART 1: FABLE UNIT DIAGNOSTIC — MLE beta_hat(b) BY BAG BIN & UTILITY UNIT (FIT split)")
    print("=" * 92)
    unit_diag = _fable_unit_diagnostics(fit_games)
    for fam in STRONG5:
        print(f"\n  [{fam}]")
        print(f"    {'bag_bin':8s} {'n':>4s} | {'b_lgt':>6s} {'bits':>7s} | {'b_wp':>6s} {'bits':>7s} | {'b_sp':>6s} {'bits':>7s} | {'med_slope':>9s}")
        for bname, r in unit_diag[fam].items():
            sl = f"{r['med_slope']:.4f}" if r["med_slope"] is not None else "   n/a"
            print(f"    {bname:8s} {r['n']:4d} | {r['beta_lgt']:6.2f} {r['bits_lgt']:+7.4f} | {r['beta_wp']:6.2f} {r['bits_wp']:+7.4f} | {r['beta_sp']:6.4f} {r['bits_sp']:+7.4f} | {sl:>9s}")

    # -----------------------------------------------------------------------
    # PART 2: NESTED GATE B — MINIMAX REGRET (PRIMARY) & RAW MINIMAX (CONTROL)
    # -----------------------------------------------------------------------
    # Fixed per-family benchmark S_f^* on FIT (unconstrained static optimal on B0 `lgt`)
    bench_fit: dict[str, float] = {}
    bench_val: dict[str, float] = {}
    for fam in STRONG5:
        Rf, xf = _build_basis_matrix(fit_turns[fam], "lgt")
        pf, sf = _fit_single_family_max(Rf, xf, linear=False)
        bench_fit[fam] = sf
        Rv, xv = _build_basis_matrix(val_turns[fam], "lgt")
        bench_val[fam] = float(_eval_weights_on_basis(Rv, xv, pf).mean())
    print("\nPer-family unconstrained static-lgt ceiling S_f^* (FIT -> VAL):")
    for fam in STRONG5:
        print(f"  {fam:18s}: FIT={bench_fit[fam]:+.4f}b | VAL={bench_val[fam]:+.4f}b")

    candidates = [
        ("B0_static_lgt", "lgt", False),
        ("B0_static_sp", "sp", False),
        ("B0_static_wp", "wp", False),
        ("B1_linear_lgt", "lgt", True),
        ("B1_linear_sp", "sp", True),
        ("B2_static_lgt_lv", "lgt_lv", False),
        ("B2_static_sp_lv", "sp_lv", False),
        ("B3_linear_lgt_lv", "lgt_lv", True),
        ("B3_linear_sp_lv", "sp_lv", True),
        ("B2_static_lgt_lv8", "lgt_lv8", False),
        ("B2_static_sp_lv8", "sp_lv8", False),
    ]

    results: dict[str, Any] = {"unit_diag": unit_diag, "bench_fit": bench_fit, "bench_val": bench_val, "models": {}}
    for obj_mode in ("regret", "raw_mm", "mean5"):
        b_map = bench_fit if obj_mode == "regret" else {f: 0.0 for f in STRONG5}
        print("\n" + "=" * 92)
        print(f"PART 2 [{obj_mode.upper()}]: HELD-OUT ZERO-PRIOR VAL EVALUATION (48g/fam, 240g total)")
        print("=" * 92)
        fitted_params: dict[str, dict[str, Any]] = {}
        fitted_diags: dict[str, dict[str, Any]] = {}
        for cname, basis, is_lin in candidates:
            fd = {f: _build_basis_matrix(fit_turns[f], basis) for f in STRONG5}
            if obj_mode == "mean5":
                # Equal family-weight mean log-score (repeat/weight each family equally)
                R_cat = np.vstack([fd[f][0] for f in STRONG5])
                x_cat = np.concatenate([fd[f][1] for f in STRONG5])
                w_row = np.concatenate([np.full((fd[f][0].shape[0],), 1.0 / (len(STRONG5) * fd[f][0].shape[0])) for f in STRONG5])
                # Solve weighted convex mean directly via _fit_minimax_convex? Even cleaner: 1-line weighted SLSQP!
                M_c = R_cat.shape[1]
                inv_ln2 = 1.0 / math.log(2.0)
                if not is_lin:
                    def _om(w):
                        mx = np.maximum(1e-12, R_cat @ w)
                        return -float(np.sum(w_row * np.log2(mx))), -inv_ln2 * (R_cat.T @ (w_row / mx))
                    rr = minimize(_om, np.full((M_c,), 1.0 / M_c), jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * M_c,
                                  constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones((M_c,))}],
                                  options={"ftol": 1e-11, "maxiter": 400})
                    ww = np.maximum(0.0, rr.x); ww /= float(ww.sum())
                    p = {"mode": "static", "w": ww.tolist()}
                else:
                    def _oml(z):
                        w0, w1 = z[:M_c], z[M_c:]
                        mx = np.maximum(1e-12, (1.0 - x_cat) * (R_cat @ w0) + x_cat * (R_cat @ w1))
                        im = w_row / mx
                        return -float(np.sum(w_row * np.log2(mx))), np.concatenate([-inv_ln2 * (R_cat.T @ ((1.0 - x_cat) * im)), -inv_ln2 * (R_cat.T @ (x_cat * im))])
                    c0 = np.concatenate([np.ones((M_c,)), np.zeros((M_c,))]); c1 = np.concatenate([np.zeros((M_c,)), np.ones((M_c,))])
                    rr = minimize(_oml, np.full((2 * M_c,), 1.0 / M_c), jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * (2 * M_c),
                                  constraints=[{"type": "eq", "fun": lambda z: float(np.sum(z[:M_c]) - 1.0), "jac": lambda z: c0},
                                               {"type": "eq", "fun": lambda z: float(np.sum(z[M_c:]) - 1.0), "jac": lambda z: c1}],
                                  options={"ftol": 1e-11, "maxiter": 500})
                    w0 = np.maximum(0.0, rr.x[:M_c]); w0 /= float(w0.sum())
                    w1 = np.maximum(0.0, rr.x[M_c:]); w1 /= float(w1.sum())
                    p = {"mode": "linear", "w0": w0.tolist(), "w1": w1.tolist()}
                diag = {"dual_weights": {f: 0.2 for f in STRONG5}}
            else:
                p, diag = _fit_minimax_convex(fd, b_map, linear=is_lin)
            fitted_params[cname] = p
            fitted_diags[cname] = diag

        b0_p = fitted_params["B0_static_lgt"]
        # Astra directional derivatives on VAL relative to B0_static_lgt (only once, on regret)
        if obj_mode == "regret":
            dd_lgt = _astra_directional_deriv(val_games, "lgt", b0_p, "lv_lgt_eq")
            dd_sp = _astra_directional_deriv(val_games, "sp", fitted_params["B0_static_sp"], "lv_sp_eq")
            results["astra_directional_deriv"] = {"lv_lgt_eq_vs_B0_lgt": dd_lgt, "lv_sp_eq_vs_B0_sp": dd_sp}
            print("\nAstra Exact Directional Derivative E[L(R)/P(R) - 1] / ln(2) on VAL:")
            for fam in STRONG5:
                a_l = dd_lgt[fam]["all"]; le_l = dd_lgt[fam]["le14"]
                a_s = dd_sp[fam]["all"]; le_s = dd_sp[fam]["le14"]
                print(f"  {fam:16s} | lv_lgt: all={a_l['deriv']:+.4f}±{a_l['se']:.4f} le14={le_l['deriv']:+.4f}±{le_l['se']:.4f} | lv_sp: all={a_s['deriv']:+.4f}±{a_s['se']:.4f} le14={le_s['deriv']:+.4f}±{le_s['se']:.4f}")

        print(f"\n{'Model':18s} | {'WorstReg':>8s} {'MeanBits':>8s} | {'le14_Wst':>8s} {'le14_Mn':>8s} | {'ge15_Mn':>8s} | {'WstCVaR5':>8s} | {'Active (dual)'}")
        print("-" * 110)

        # v1.3 control row
        v13_reg = []; v13_all = []; v13_le14 = []; v13_ge15 = []; v13_cvar = []
        for fam in STRONG5:
            st_all = _paired_game_stats(val_games[fam], "lgt", b0_p, None, None, "all")
            st_le = _paired_game_stats(val_games[fam], "lgt", b0_p, None, None, "le14")
            st_ge = _paired_game_stats(val_games[fam], "lgt", b0_p, None, None, "ge15")
            v13_all.append(st_all["base_mean"])
            v13_reg.append(st_all["base_mean"] - bench_val[fam])
            v13_le14.append(st_le["base_mean"])
            v13_ge15.append(st_ge["base_mean"])
            v13_cvar.append(st_all["cvar5_base"])
        print(f"{'v13_ctrl':18s} | {min(v13_reg):+8.4f} {np.mean(v13_all):+8.4f} | {min(v13_le14):+8.4f} {np.mean(v13_le14):+8.4f} | {np.mean(v13_ge15):+8.4f} | {min(v13_cvar):+8.3f} | baseline")

        obj_res: dict[str, Any] = {}
        for cname, basis, is_lin in candidates:
            p = fitted_params[cname]
            d = fitted_diags[cname]
            fam_eval: dict[str, Any] = {}
            regs = []; alls = []; le14s = []; ge15s = []; cvars = []
            for fam in STRONG5:
                sa_v13 = _paired_game_stats(val_games[fam], basis, p, None, None, "all")
                sa_b0 = _paired_game_stats(val_games[fam], basis, p, "lgt", b0_p, "all")
                sle_b0 = _paired_game_stats(val_games[fam], basis, p, "lgt", b0_p, "le14")
                sge_b0 = _paired_game_stats(val_games[fam], basis, p, "lgt", b0_p, "ge15")
                fam_eval[fam] = {
                    "all_vs_v13": sa_v13,
                    "all_vs_b0": sa_b0,
                    "le14_vs_b0": sle_b0,
                    "ge15_vs_b0": sge_b0,
                    "regret_val": round(float(sa_v13["mean"] - bench_val[fam]), 4),
                }
                regs.append(sa_v13["mean"] - bench_val[fam])
                alls.append(sa_v13["mean"])
                le14s.append(sle_b0["mean"])
                ge15s.append(sge_b0["mean"])
                cvars.append(sa_v13["cvar5"])
            act_str = ", ".join(f"{k}:{v:.2f}" for k, v in d["dual_weights"].items() if v > 0.005)
            print(f"{cname:18s} | {min(regs):+8.4f} {np.mean(alls):+8.4f} | {min(le14s):+8.4f} {np.mean(le14s):+8.4f} | {np.mean(ge15s):+8.4f} | {min(cvars):+8.3f} | {act_str}")
            obj_res[cname] = {"params": p, "fit_diag": d, "val": fam_eval}
        results["models"][obj_mode] = obj_res

        # Detailed per-family table on VAL vs B0_static_lgt for top models
        print(f"\nPer-family VAL breakdown vs B0_static_lgt [{obj_mode}]:")
        for cname in ("B0_static_lgt", "B0_static_sp", "B1_linear_lgt", "B1_linear_sp", "B2_static_lgt_lv", "B3_linear_lgt_lv", "B3_linear_sp_lv"):
            print(f"  -- {cname} --")
            p = fitted_params[cname]
            if p["mode"] == "static":
                print(f"     w  = {[round(x, 3) for x in p['w']]}")
            else:
                print(f"     w0 = {[round(x, 3) for x in p['w0']]}")
                print(f"     w1 = {[round(x, 3) for x in p['w1']]}")
            for fam in STRONG5:
                fe = obj_res[cname]["val"][fam]
                a = fe["all_vs_b0"]; le = fe["le14_vs_b0"]; ge = fe["ge15_vs_b0"]; v = fe["all_vs_v13"]
                print(f"     {fam:16s}: all={a['mean']:+.4f} (vsB0 {a['delta']:+.4f}±{a['se']:.4f}, vs13 {v['delta']:+.4f}) | le14={le['mean']:+.4f} ({le['delta']:+.4f}±{le['se']:.4f}) | ge15={ge['mean']:+.4f} ({ge['delta']:+.4f}) | CVaR5={v['cvar5']:+.3f} (v13 {v['cvar5_base']:+.3f})")

    # -----------------------------------------------------------------------
    # PART 3: STRICT 5-FOLD LOFO CHECK (full 96g/fam, minimax regret on 4 -> eval on 5th)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("PART 3: STRICT 5-FOLD LOFO (minimax regret fit on 4 zero-prior families -> eval on held-out 5th)")
    print("=" * 92)
    all_turns = {f: [t for g in pop_games[f] for t in g["turns"]] for f in STRONG5}
    bench_full = {}
    for fam in STRONG5:
        Rf, xf = _build_basis_matrix(all_turns[fam], "lgt")
        _, sf = _fit_single_family_max(Rf, xf, linear=False)
        bench_full[fam] = sf

    lofo_res: dict[str, Any] = {}
    for cname, basis, is_lin in (
        ("B0_static_lgt", "lgt", False),
        ("B0_static_sp", "sp", False),
        ("B1_linear_lgt", "lgt", True),
        ("B1_linear_sp", "sp", True),
        ("B2_static_lgt_lv", "lgt_lv", False),
        ("B3_linear_lgt_lv", "lgt_lv", True),
        ("B3_linear_sp_lv", "sp_lv", True),
    ):
        lofo_c = {}
        regs_l = []; alls_l = []; le14_l = []; cvars_l = []
        for held in STRONG5:
            tr = {f: _build_basis_matrix(all_turns[f], basis) for f in STRONG5 if f != held}
            p_f, _ = _fit_minimax_convex(tr, {f: bench_full[f] for f in STRONG5 if f != held}, linear=is_lin)
            sa = _paired_game_stats(pop_games[held], basis, p_f, None, None, "all")
            sle = _paired_game_stats(pop_games[held], basis, p_f, None, None, "le14")
            lofo_c[held] = {"all": sa, "le14": sle, "regret": round(float(sa["mean"] - bench_full[held]), 4)}
            regs_l.append(sa["mean"] - bench_full[held])
            alls_l.append(sa["mean"])
            le14_l.append(sle["mean"])
            cvars_l.append(sa["cvar5"])
        lofo_res[cname] = lofo_c
        print(f"  {cname:18s}: LOFO_WorstReg={min(regs_l):+.4f} MeanBits={np.mean(alls_l):+.4f} le14_Wst={min(le14_l):+.4f} le14_Mn={np.mean(le14_l):+.4f} WstCVaR5={min(cvars_l):+.3f}")
    results["lofo"] = lofo_res
    results["elapsed_sec"] = round(time.time() - t0, 1)

    (out_dir / "report.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved Gate B zero-prior report to {out_dir / 'report.json'} ({results['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
