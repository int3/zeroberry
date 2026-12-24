#!/usr/bin/env python3
"""Rung 16 — Unified Zero-Training Strategy-vs-Tactics Rack Inference Gate.

Implements Fable + Astra 6.3's joint design directly addressing Jez's motivation:
  "we should not confuse tactical blunders with inability to play basic strategy."

Measures FOUR high-signal questions in ONE ~4-minute GPU pass (69 `human_sealed_test` UNTOUCHED!):
  1. Current-turn `Belief v5(t)` linear blend (Astra #1-2 + Fable catches):
       - Leak-free stacking: uses `r14-belief-v5-loo-f4` on `sp_as4` and `r14-belief-v5-loo-f5` on
         `sp_as10`/`sp_vocab`/`sp_late_search` (zero in-sample v5 leak!); production `v1.3` v5 on OOD.
       - Strictly convex zero-prior LOFO calibration (equal-family weighting + minimax + game-cluster
         bootstrap of fitted lambda/w) for:
           (a) `v13_base`        : 0.7415 * r_bma + 0.2585
           (b) `fallback_v5cal`  : 0.7415 * r_bma + 0.2585 * (lam * r_v5_cal + (1 - lam))
           (c) `fallback_v5raw`  : 0.7415 * r_bma + 0.2585 * (lam * r_v5_raw + (1 - lam))
           (d) `floor_kept_blend`: (0.7415 - w) * r_bma + w * r_v5_raw + 0.2585 (exact -1.95b floor!)
           (e) `simplex_free`    : (1 - w - eps0) * r_bma + w * r_v5_raw + eps0
       - Mechanism kill-check (Fable): evaluates `v5(t)` bits specifically on low-eff_beta and
         v1.3-miss turns of `human_dev_repaired`.
  2. Two-Temperature Hierarchical Nested-Logit Inverse Planning (Astra #3-4, ZERO training!):
       - Partitions exact all-legal `ZeroBerry-Q` move logits into strategic classes `c(a)`:
           (i)  `tp`: `(move_type, tiles_played)` (rack-turnover / fishing intent)
           (ii) `lv`: `(move_type, kept_leave)` (exact rack-management / leave choice)
       - Stage 1 (Strategic): `P_S(c | R; beta_S) = softmax_c(beta_S * max_{a in c} u(a))`
       - Stage 2 (Tactical):  `P_T(a | c, R; beta_T) = softmax_{a in c}(beta_T * u(a))`
       - Evaluates BOTH pure strategic coarsened likelihood `P_S(c_obs | R)` AND full normalized
         `P_S * P_T` over exact moves (standalone, `beta_S >= beta_T`, combined with `qfull`, and
         LOFO EM over `(beta_S, beta_T)` to test whether `beta_S > beta_T` emerges naturally!).
  3. Fable's Two Free Diagnostics:
       - `n_legal(R)` tilt test: pure `1 / n_legal(R)` (`beta = 0`) and `1 / |c_obs(R)|` leave bits
         overall and on low-`eff_beta` turns.
       - `human_dev_repaired` bit-loss decomposition by what `ZeroBerry-Q` preferred under the true rack:
         `matched`, `same_leave_diff_place`, `diff_word_same_tp`, `diff_word_diff_tp`, `q_wanted_exchange`.
  4. `ALLETEN` Ply 22 true-leave (`EIRSTU`) exact log-score diagnostic fixture (ZERO selection weight).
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
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    dp_multiset_log_prob,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    compute_lagged_neural_log_prior_ratios,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

BETA_S_GRID = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)  # (0.5, 1, 2, 4, 8, 16, 32, 64)
BETA_T_GRID = np.asarray((0.0,) + DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)  # includes 0.0
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)  # 0.2585


def _det_seed(name: str, salt: int = 0) -> int:
    return int((zlib.crc32(name.encode("utf-8")) + salt) & 0xFFFFFFFF)


def _score_v5_state_exact(
    v5_state: dict[str, Any] | None,
    unseen_after: np.ndarray,
    true_leave: np.ndarray,
    k_keep: int,
    log_comb_cpu: torch.Tensor,
) -> tuple[float, float]:
    """Return exact `(r_v5_raw, r_v5_cal)` ratios `P_v5(L_true)/P_0(L_true)`."""
    if v5_state is None or k_keep <= 0:
        return 1.0, 1.0
    with torch.inference_mode():
        u_t = torch.from_numpy(unseen_after.astype(np.int64)).unsqueeze(0)
        l_t = torch.from_numpy(true_leave.astype(np.int64)).unsqueeze(0)
        k_t = torch.tensor([int(k_keep)], dtype=torch.long)
        lp_m, lp_u = dp_multiset_log_prob(
            v5_state["pi_logits"],
            v5_state["f_logits"],
            u_t,
            l_t,
            k_t,
            log_comb_cpu,
        )
        log_r = float((lp_m[0] - lp_u[0]).item())
    r_raw = math.exp(max(-700.0, min(700.0, log_r)))
    eps_v5 = float(v5_state.get("eps", 0.1102))
    r_cal = (1.0 - eps_v5) * r_raw + eps_v5
    return r_raw, r_cal


def _bma_ev_lr(
    lp_grid: np.ndarray,  # [..., M_tot] where index U = true leave
    log_q_w: np.ndarray,  # [U]
    log_jac: np.ndarray,  # [U + 1]
    log_v5: np.ndarray,   # [U + 1]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-tier `(ev, lr)` in shape `lp_grid.shape[:-1]` inside `lagged_v5` prior."""
    orig_shape = lp_grid.shape[:-1]
    M = lp_grid.shape[-1]
    U = M - 1
    flat = lp_grid.reshape(-1, M)
    base_u = log_q_w + log_jac[:U] + log_v5[:U]
    base_t = float(log_jac[U] + log_v5[U])
    l_z_prior = float(_lse(base_u, axis=0))
    l_num = base_t + flat[:, U]
    l_den = _lse(base_u[None, :] + flat[:, :U], axis=1)
    lr = l_num - l_den
    ev = l_den - l_z_prior
    return ev.reshape(orig_shape), lr.reshape(orig_shape)


def _ratio_from_ev_lr(ev: np.ndarray, lr: np.ndarray, prior_w: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    ev_f = ev.reshape(-1).astype(np.float64)
    lr_f = lr.reshape(-1).astype(np.float64)
    if prior_w is not None:
        lw0 = np.log(np.clip(prior_w.reshape(-1).astype(np.float64), 1e-15, 1.0))
        a = ev_f + lw0
    else:
        a = ev_f
    post = a - float(_lse(a, axis=0))
    wk = np.exp(np.clip(post, -700.0, 0.0))
    wk /= float(wk.sum())
    r = float(np.dot(wk, np.exp(np.clip(lr_f, -700.0, 700.0))))
    return r, wk


def _eval_turn_rich(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    public_move: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_state: dict | None,
    curr_v5_state: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1 or int(public_move.move_type) != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(int(public_move.bag_before), int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = g2b._count_distinct_multiset_leaves(unseen, k_keep)
    exact_flag = 0 < n_dist <= n_prop
    if exact_flag:
        uniq_lvs = g2b._enumerate_multiset_leaves(unseen, k_keep)
        log_q_w = g2b._log_p0_leaves(uniq_lvs, unseen, k_keep)
    else:
        pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        n_pool = int(pool_tiles.size)
        if n_pool < k_keep:
            return None
        raw_lvs = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool_tiles[rng.choice(n_pool, size=k_keep, replace=False)]
            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, counts = np.unique(raw_lvs, axis=0, return_counts=True)
        log_q_w = np.log(counts.astype(np.float64)) - math.log(float(n_prop))

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    u_before_t = unseen.astype(np.int64) + placed.astype(np.int64)
    has_lag = prev_v5_state is not None
    log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5_state, u_before_t, all_racks, log_comb_cpu)
    r_v5_raw, r_v5_cal = _score_v5_state_exact(curr_v5_state, unseen, true_leave, k_keep, log_comb_cpu)

    B_w = int(work_vec.batch_size)
    KS = int(BETA_S_GRID.size)
    KT = int(BETA_T_GRID.size)

    lp_q = np.full((KS, M_tot), -1e9, dtype=np.float64)
    lp_inv_nlegal = np.full((1, M_tot), -1e9, dtype=np.float64)
    lp_inv_nc_tp = np.full((1, M_tot), -1e9, dtype=np.float64)
    lp_inv_nc_lv = np.full((1, M_tot), -1e9, dtype=np.float64)
    lp_tp_s = np.full((KS, M_tot), -1e9, dtype=np.float64)
    lp_tp_t = np.full((KT, M_tot), -1e9, dtype=np.float64)
    lp_lv_s = np.full((KS, M_tot), -1e9, dtype=np.float64)
    lp_lv_t = np.full((KT, M_tot), -1e9, dtype=np.float64)
    log_nlegal_arr = np.zeros((M_tot,), dtype=np.float64)

    true_diag: dict[str, Any] = {}
    obs_tp = int(public_move.tiles_played)

    for st in range(0, M_tot, B_w):
        en = min(st + B_w, M_tot)
        nu = en - st
        src_idx = np.full((B_w,), -1, dtype=np.int32)
        src_idx[:nu] = 0
        racks_pad = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
        racks_pad[:nu] = all_racks[st:en]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks_pad, sort_by_equity=False, sort_moves=False
        )
        with torch.inference_mode():
            _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32)
            )
        q_wp = q_wp_t.cpu().numpy().astype(np.float64)
        offs = csr_inf.move_offsets
        mtypes_all = csr_inf.move_type
        tplayed_all = csr_inf.tiles_played
        leaves_all = csr_inf.leave_counts

        for loc_i in range(nu):
            g_i = st + loc_i
            lo, hi = int(offs[loc_i]), int(offs[loc_i + 1])
            n_m = hi - lo
            if n_m <= 0:
                continue
            m_loc = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if m_loc < 0:
                continue

            seg_q = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
            lgt = np.log(seg_q / (1.0 - seg_q))
            best_loc = int(np.argmax(lgt))
            best_l = float(lgt[best_loc])
            diff_l = lgt - best_l
            act_l = float(lgt[m_loc])
            act_dl = act_l - best_l

            # 1. Standard qfull (flat 8-tier logit-WP softmax) & pure 1/n_legal control
            log_nlegal_arr[g_i] = math.log(float(n_m))
            lp_inv_nlegal[0, g_i] = -math.log(float(n_m))
            scaled = BETA_S_GRID[:, None] * diff_l[None, :]
            lse_q = np.log(np.sum(np.exp(np.clip(scaled, -700.0, 0.0)), axis=1))
            lp_q[:, g_i] = BETA_S_GRID * act_dl - lse_q

            # 2. Partition 1 (`tp`): c(a) = (move_type, tiles_played) in {0..15}
            mt_seg = mtypes_all[lo:hi].astype(np.int32)
            tp_seg = tplayed_all[lo:hi].astype(np.int32)
            cid_tp = np.where(mt_seg == 0, tp_seg, np.where(mt_seg == 1, 8 + tp_seg, 0))
            obs_c_tp = int(cid_tp[m_loc])
            vmax_tp = np.full((16,), -1e9, dtype=np.float64)
            np.maximum.at(vmax_tp, cid_tp, lgt)
            present_tp = vmax_tp > -1e8
            v_tp = vmax_tp[present_tp]
            v_tp_diff = v_tp - float(np.max(v_tp))
            obs_v_tp_diff = float(vmax_tp[obs_c_tp]) - float(np.max(v_tp))
            lse_tp_s = np.log(np.sum(np.exp(np.clip(BETA_S_GRID[:, None] * v_tp_diff[None, :], -700.0, 0.0)), axis=1))
            lp_tp_s[:, g_i] = BETA_S_GRID * obs_v_tp_diff - lse_tp_s

            in_tp = cid_tp == obs_c_tp
            lgt_in_tp = lgt[in_tp]
            n_in_tp = int(lgt_in_tp.size)
            lp_inv_nc_tp[0, g_i] = -math.log(float(n_in_tp))
            dtp = lgt_in_tp - float(np.max(lgt_in_tp))
            act_dtp = act_l - float(np.max(lgt_in_tp))
            lse_tp_t = np.log(np.sum(np.exp(np.clip(BETA_T_GRID[:, None] * dtp[None, :], -700.0, 0.0)), axis=1))
            lp_tp_t[:, g_i] = BETA_T_GRID * act_dtp - lse_tp_t

            # 3. Partition 2 (`lv`): c(a) = (move_type, kept_leave[27])
            row28 = np.empty((n_m, 28), dtype=np.uint8)
            row28[:, 0] = mt_seg.astype(np.uint8)
            row28[:, 1:] = leaves_all[lo:hi]
            v28 = np.ascontiguousarray(row28).view(np.dtype((np.void, 28))).ravel()
            _, inv_lv = np.unique(v28, return_inverse=True)
            n_clv = int(inv_lv.max()) + 1
            obs_c_lv = int(inv_lv[m_loc])
            vmax_lv = np.full((n_clv,), -1e9, dtype=np.float64)
            np.maximum.at(vmax_lv, inv_lv, lgt)
            v_lv_max = float(np.max(vmax_lv))
            v_lv_diff = vmax_lv - v_lv_max
            obs_v_lv_diff = float(vmax_lv[obs_c_lv]) - v_lv_max
            lse_lv_s = np.log(np.sum(np.exp(np.clip(BETA_S_GRID[:, None] * v_lv_diff[None, :], -700.0, 0.0)), axis=1))
            lp_lv_s[:, g_i] = BETA_S_GRID * obs_v_lv_diff - lse_lv_s

            in_lv = inv_lv == obs_c_lv
            lgt_in_lv = lgt[in_lv]
            n_in_lv = int(lgt_in_lv.size)
            lp_inv_nc_lv[0, g_i] = -math.log(float(n_in_lv))
            dlv = lgt_in_lv - float(np.max(lgt_in_lv))
            act_dlv = act_l - float(np.max(lgt_in_lv))
            lse_lv_t = np.log(np.sum(np.exp(np.clip(BETA_T_GRID[:, None] * dlv[None, :], -700.0, 0.0)), axis=1))
            lp_lv_t[:, g_i] = BETA_T_GRID * act_dlv - lse_lv_t

            # 4. True-rack diagnostic decomposition (Fable Diagnostic B)
            if g_i == U:
                b_mt = int(mt_seg[best_loc])
                b_tp = int(tp_seg[best_loc])
                t_rank = int(np.sum(lgt > act_l))
                same_lv = bool(b_mt == 0 and np.array_equal(leaves_all[lo + best_loc], true_leave))
                same_tp = bool(b_mt == 0 and b_tp == obs_tp)
                if t_rank == 0:
                    cat = "matched"
                elif b_mt == 1:
                    cat = "q_wanted_exchange"
                elif b_mt == 2:
                    cat = "q_wanted_pass"
                elif same_lv:
                    cat = "same_leave_diff_place"
                elif same_tp:
                    cat = "diff_word_same_tp"
                else:
                    cat = "diff_word_diff_tp"
                true_diag = {
                    "cat": cat,
                    "true_rank": t_rank,
                    "regret_lgt": round(float(best_l - act_l), 4),
                    "regret_wp": round(float(seg_q[best_loc] - seg_q[m_loc]), 4),
                    "best_mtype": b_mt,
                    "best_tp": b_tp,
                    "n_legal_true": n_m,
                    "n_in_tp_true": n_in_tp,
                    "n_in_lv_true": n_in_lv,
                }

    if lp_q[0, U] <= -1e8:
        return None
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)

    ev_q, lr_q = _bma_ev_lr(lp_q, log_q_w, log_jac, log_v5)
    r_bma, wk_q = _ratio_from_ev_lr(ev_q, lr_q)
    eff_beta = float(np.dot(wk_q, BETA_S_GRID))

    # Pure 1/n_legal & 1/|c| controls
    _, lr_inv_nl = _bma_ev_lr(lp_inv_nlegal, log_q_w, log_jac, log_v5)
    _, lr_inv_tp = _bma_ev_lr(lp_inv_nc_tp, log_q_w, log_jac, log_v5)
    _, lr_inv_lv = _bma_ev_lr(lp_inv_nc_lv, log_q_w, log_jac, log_v5)

    # Pure strategic coarsened likelihoods P_S(c_obs | R; beta_S)
    ev_tp_s, lr_tp_s = _bma_ev_lr(lp_tp_s, log_q_w, log_jac, log_v5)
    ev_lv_s, lr_lv_s = _bma_ev_lr(lp_lv_s, log_q_w, log_jac, log_v5)

    # Full 2D normalized likelihoods P_S(c_obs; beta_S) * P_T(a_obs | c_obs; beta_T)
    lp_tp_2d = lp_tp_s[:, None, :] + lp_tp_t[None, :, :]  # [KS, KT, M_tot]
    lp_lv_2d = lp_lv_s[:, None, :] + lp_lv_t[None, :, :]  # [KS, KT, M_tot]
    ev_tp_2d, lr_tp_2d = _bma_ev_lr(lp_tp_2d, log_q_w, log_jac, log_v5)
    ev_lv_2d, lr_lv_2d = _bma_ev_lr(lp_lv_2d, log_q_w, log_jac, log_v5)

    return {
        "bag": bag_after,
        "obs_tp": obs_tp,
        "has_lag": bool(has_lag),
        "r_bma": float(r_bma),
        "eff_beta": float(eff_beta),
        "r_v5_raw": float(r_v5_raw),
        "r_v5_cal": float(r_v5_cal),
        "r_inv_nlegal": float(math.exp(max(-700.0, min(700.0, float(lr_inv_nl[0]))))),
        "r_inv_nc_tp": float(math.exp(max(-700.0, min(700.0, float(lr_inv_tp[0]))))),
        "r_inv_nc_lv": float(math.exp(max(-700.0, min(700.0, float(lr_inv_lv[0]))))),
        "log_nlegal_diff": float(log_nlegal_arr[U] - np.mean(log_nlegal_arr[:U])),
        "ev_q": ev_q.astype(np.float32),
        "lr_q": lr_q.astype(np.float32),
        "ev_tp_s": ev_tp_s.astype(np.float32),
        "lr_tp_s": lr_tp_s.astype(np.float32),
        "ev_lv_s": ev_lv_s.astype(np.float32),
        "lr_lv_s": lr_lv_s.astype(np.float32),
        "ev_tp_2d": ev_tp_2d.astype(np.float32),
        "lr_tp_2d": lr_tp_2d.astype(np.float32),
        "ev_lv_2d": ev_lv_2d.astype(np.float32),
        "lr_lv_2d": lr_lv_2d.astype(np.float32),
        "diag": true_diag,
    }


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

    as10 = None
    as4 = None
    sp_late = None
    cached_vleaf = None
    if pop in ("sp_as10", "sp_vocab", "sp_late_search"):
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

                if pop in ("sp_as10", "sp_as4", "sp_vocab", "sp_late_search", "sp_greedy"):
                    seed = int(it)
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
                        if hi - lo <= 0:
                            break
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
                            if nc_i > 1 and float(rng_act.random()) < 0.25:
                                act = int(cl[0, int(rng_act.integers(1, nc_i))])
                            else:
                                act = int(cl[0, 0])
                        else:
                            if 1 <= bag_bef <= 14:
                                act = int(sp_late.choose_move(vec, obs, csr, det_seed=_det_seed(f"sl_{seed}_{ply}")))
                            else:
                                _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])

                        prev_vec.copy_slot_from(vec, 0, 0)
                        bt_b = obs.board_tiles[0].copy()
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            curr_v5 = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                            if int(pub.move_type) == 0:
                                rec = _eval_turn_rich(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], curr_v5_state=curr_v5,
                                    log_comb_cpu=log_comb_cpu, n_prop=n_prop, rng=rng,
                                )
                                if rec is not None:
                                    g_turns.append(rec)
                            prev_v5s[seat] = curr_v5
                    if g_turns:
                        games_out.append({"gid": f"{pop}_{seed}", "turns": g_turns})

                elif pop == "macondo_fresh_dev":
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(_det_seed(str(it["gid"]), 19))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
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
                                curr_v5 = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                                if int(pub.move_type) == 0:
                                    rec = _eval_turn_rich(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                        prev_v5_state=prev_v5_st, curr_v5_state=curr_v5,
                                        log_comb_cpu=log_comb_cpu, n_prop=n_prop, rng=rng,
                                    )
                                    if rec is not None:
                                        g_turns.append(rec)
                                prev_v5_st = curr_v5
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    if g_turns:
                        games_out.append({"gid": str(it["gid"]), "turns": g_turns})

                elif pop == "human_dev_repaired":
                    gcg_path = Path(str(it))
                    gcg_text = gcg_path.read_text(encoding="utf-8", errors="replace")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_text)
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
                                            curr_v5 = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                                            if int(pub.move_type) == 0:
                                                rec = _eval_turn_rich(
                                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                                    prev_v5_state=prev_v5s[seat], curr_v5_state=curr_v5,
                                                    log_comb_cpu=log_comb_cpu, n_prop=n_prop, rng=rng,
                                                )
                                                if rec is not None:
                                                    g_turns.append(rec)
                                            prev_v5s[seat] = curr_v5
                                    except Exception:
                                        prev_v5s[seat] = None
                                else:
                                    prev_v5s[seat] = None
                            else:
                                prev_v5s[seat] = None
                    if g_turns:
                        games_out.append({"gid": gcg_path.name, "turns": g_turns})
    finally:
        if sp_late is not None:
            sp_late.close()
        if as10 is not None:
            as10.close()
        if as4 is not None:
            as4.close()
        v5_pol.close()
        ctx.close()
    return pop, games_out


def _paired_summary(arm_g: list[np.ndarray], base_g: list[np.ndarray], hard_floor: float = -1.9518) -> dict[str, Any]:
    aa = np.concatenate(arm_g)
    ab = np.concatenate(base_g)
    miss_thr = hard_floor + 0.20
    miss_base_thr = math.log2(EPS_V13) + 0.20
    miss_a = float(np.mean(aa <= miss_thr))
    miss_b = float(np.mean(ab <= miss_base_thr))
    # Also fixed -1.75b miss rate (v1.3's miss threshold) for apples-to-apples severe-miss comparison!
    sev_a = float(np.mean(aa <= miss_base_thr))
    n5 = max(1, int(math.ceil(0.05 * aa.size)))
    cvar_a = float(np.sort(aa)[:n5].mean())
    cvar_b = float(np.sort(ab)[:n5].mean())
    rng = np.random.default_rng(42)
    ng = len(arm_g)
    bm = np.empty((2000,))
    bsev = np.empty((2000,))
    for i in range(2000):
        idx = rng.integers(0, ng, size=ng)
        sa = np.concatenate([arm_g[j] for j in idx])
        sb = np.concatenate([base_g[j] for j in idx])
        bm[i] = sa.mean() - sb.mean()
        bsev[i] = np.mean(sa <= miss_base_thr) - np.mean(sb <= miss_base_thr)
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
        "sev_miss_pct": round(100.0 * sev_a, 2),
        "sev_miss_base_pct": round(100.0 * miss_b, 2),
        "dsev_ci95_pct": [round(100.0 * float(np.percentile(bsev, 2.5)), 2), round(100.0 * float(np.percentile(bsev, 97.5)), 2)],
        "floor_miss_pct": round(100.0 * miss_a, 2),
    }


def _score_blend_games(games: list[dict[str, Any]], fn, bag_fn=lambda b: True) -> list[np.ndarray]:
    out = []
    for g in games:
        vals = [math.log2(max(1e-12, float(fn(t)))) for t in g["turns"] if bag_fn(int(t["bag"]))]
        if vals:
            out.append(np.asarray(vals, dtype=np.float64))
    return out


def _fit_blend_eq_fam(fam_games: dict[str, list[dict[str, Any]]], mode: str, minimax: bool = False) -> dict[str, float]:
    """Fit blend parameters maximizing equal-family mean (or minimax worst-family) bits."""
    fams = list(fam_games.keys())
    fam_arrs = []
    for f in fams:
        ts = [t for g in fam_games[f] for t in g["turns"]]
        rb = np.array([t["r_bma"] for t in ts], dtype=np.float64)
        rv_raw = np.array([t["r_v5_raw"] for t in ts], dtype=np.float64)
        rv_cal = np.array([t["r_v5_cal"] for t in ts], dtype=np.float64)
        fam_arrs.append((rb, rv_raw, rv_cal))

    def _agg(vals: list[float]) -> float:
        return min(vals) if minimax else (sum(vals) / len(vals))

    if mode == "fallback_v5cal":
        def _obj(lam: float) -> float:
            vals = []
            for rb, _, rvc in fam_arrs:
                r = (1.0 - EPS_V13) * rb + EPS_V13 * (lam * rvc + (1.0 - lam))
                vals.append(float(np.mean(np.log2(np.maximum(r, 1e-12)))))
            return -_agg(vals)
        res = minimize_scalar(_obj, bounds=(0.0, 1.0), method="bounded")
        return {"lam": float(res.x)}

    if mode == "fallback_v5raw":
        def _obj(lam: float) -> float:
            vals = []
            for rb, rvr, _ in fam_arrs:
                r = (1.0 - EPS_V13) * rb + EPS_V13 * (lam * rvr + (1.0 - lam))
                vals.append(float(np.mean(np.log2(np.maximum(r, 1e-12)))))
            return -_agg(vals)
        res = minimize_scalar(_obj, bounds=(0.0, 1.0), method="bounded")
        return {"lam": float(res.x)}

    if mode == "floor_kept_blend":
        max_w = 1.0 - EPS_V13
        def _obj(w: float) -> float:
            vals = []
            for rb, rvr, _ in fam_arrs:
                r = (max_w - w) * rb + w * rvr + EPS_V13
                vals.append(float(np.mean(np.log2(np.maximum(r, 1e-12)))))
            return -_agg(vals)
        res = minimize_scalar(_obj, bounds=(0.0, max_w), method="bounded")
        return {"w": float(res.x)}

    if mode == "simplex_free":
        def _obj(x):
            w, eps0 = float(x[0]), float(x[1])
            if w < 0.0 or eps0 < 0.05 or (w + eps0) > 1.0:
                return 1e6
            vals = []
            for rb, rvr, _ in fam_arrs:
                r = (1.0 - w - eps0) * rb + w * rvr + eps0
                vals.append(float(np.mean(np.log2(np.maximum(r, 1e-12)))))
            return -_agg(vals)
        res = minimize(
            _obj, x0=np.array([0.15, 0.20]), method="SLSQP",
            bounds=[(0.0, 0.95), (0.05, 0.95)],
            constraints=[{"type": "ineq", "fun": lambda x: 1.0 - x[0] - x[1]}],
        )
        return {"w": float(res.x[0]), "eps0": float(res.x[1])}

    raise ValueError(mode)


def _fit_em_grid(turns: list[dict[str, Any]], ev_key: str, max_iter: int = 200) -> np.ndarray:
    ev = np.stack([t[ev_key].reshape(-1).astype(np.float64) for t in turns], axis=0)  # [N, K]
    K = ev.shape[1]
    pi = np.full((K,), 1.0 / K, dtype=np.float64)
    ll = -1e9
    for _ in range(max_iter):
        a = ev + np.log(np.clip(pi, 1e-15, 1.0))[None, :]
        lse = _lse(a, axis=1)
        ll_new = float(np.mean(lse))
        resp = np.exp(np.clip(a - lse[:, None], -700.0, 0.0))
        pi_new = np.clip(np.mean(resp, axis=0), 1e-12, 1.0)
        pi_new /= float(pi_new.sum())
        pi = pi_new
        if abs(ll_new - ll) < 1e-9:
            break
        ll = ll_new
    return pi


def _eval_alleten_fixture(weights_dir: str, gpu_id: int, blend_params: dict[str, Any]) -> dict[str, Any]:
    """Part 4: Pure diagnostic fixture — ALLETEN Ply 22 true-leave (`EIRSTU`) exact log-score."""
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    gcg_path = "web/app/src/data/games/02_johnson_richards_55430.gcg"
    all_lines = Path(gcg_path).read_text().splitlines()

    # Ply 22: right AFTER Mike Johnson's `SEUTIER J11 ..E +6` (Nigel holds `ALLETEN`, Mike left `SEUTIR`)
    prefix_22 = []
    for ln in all_lines:
        if "ALLETEN -EELLT" in ln:
            break
        prefix_22.append(ln)
    payload_22 = redact_gcg_to_public_payload("\n".join(prefix_22), "ALLETEN")
    pub_22 = reconstruct_public_state(payload_22, hist_len=12)

    # Previous turn of Mike Johnson (`N10 .ONES +28`, Nigel held `FUNATEN`) for strictly zero-leak lag!
    prefix_20 = []
    for ln in all_lines:
        if "O11 FUN" in ln:
            break
        prefix_20.append(ln)
    payload_20 = redact_gcg_to_public_payload("\n".join(prefix_20), "FUNATEN")
    pub_20 = reconstruct_public_state(payload_20, hist_len=12)

    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(2026)

    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_p, \
             VecGameEnv(ctx, batch_size=512, num_threads=2) as work_vec:

            # Lagged v5(t-1) from Mike's turn t-1 (Ply 19, before Nigel's O11 FUN)
            vec_a.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number)
            obs_20, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            assert pub_20.prev_opp_cgp is not None and pub_20.prev_opp_board_tiles is not None and pub_20.last_public_opp_move is not None
            vec_p.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            v5_p20: dict[str, Any] = {}
            _ = v5_pol.infer(
                obs_20, vec_p, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move,
                int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20,
            )
            prev_v5 = None
            if v5_p20 and "pi_logits" in v5_p20 and int(v5_p20.get("k_keep", 0)) > 0:
                eff_sc = float(v5_p20.get("eff_scale", 1.0))
                prev_v5 = {
                    "pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0),
                    "f_logits": (v5_p20["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                    "k_keep": int(v5_p20["k_keep"]),
                    "u_after": obs_20.unseen_counts[0].copy(),
                    "eps": float(v5_pol.defensive_eps),
                }

            # Current turn (Ply 22, after Mike's J11 ..E +6)
            vec_a.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number)
            obs_22, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            assert pub_22.prev_opp_cgp is not None and pub_22.prev_opp_board_tiles is not None and pub_22.last_public_opp_move is not None
            vec_p.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            v5_p22: dict[str, Any] = {}
            _ = v5_pol.infer(
                obs_22, vec_p, pub_22.prev_opp_board_tiles, pub_22.last_public_opp_move,
                int(pub_22.last_opp_score), pub_22.opp_hist_array, rng, out_params=v5_p22,
            )
            curr_v5 = None
            if v5_p22 and "pi_logits" in v5_p22 and int(v5_p22.get("k_keep", 0)) > 0:
                eff_sc = float(v5_p22.get("eff_scale", 1.0))
                curr_v5 = {
                    "pi_logits": v5_p22["pi_logits"].detach().cpu().float().unsqueeze(0),
                    "f_logits": (v5_p22["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                    "k_keep": int(v5_p22["k_keep"]),
                    "u_after": obs_22.unseen_counts[0].copy(),
                    "eps": float(v5_pol.defensive_eps),
                }

            true_leave = rack_str_to_counts("EIRSTU")
            rec = _eval_turn_rich(
                work_vec=work_vec, prev_vec=vec_p, obs_after=obs_22,
                public_move=pub_22.last_public_opp_move, true_leave=true_leave, q_pol=q_pol,
                prev_v5_state=prev_v5, curr_v5_state=curr_v5,
                log_comb_cpu=log_comb_cpu, n_prop=4096, rng=rng,
            )
            rec_nolag = _eval_turn_rich(
                work_vec=work_vec, prev_vec=vec_p, obs_after=obs_22,
                public_move=pub_22.last_public_opp_move, true_leave=true_leave, q_pol=q_pol,
                prev_v5_state=None, curr_v5_state=curr_v5,
                log_comb_cpu=log_comb_cpu, n_prop=4096, rng=rng,
            )
            assert rec is not None and rec_nolag is not None
            lam_cal = float(blend_params["fallback_v5cal"]["lam"])
            w_fk = float(blend_params["floor_kept_blend"]["w"])
            KS, KT = BETA_S_GRID.size, BETA_T_GRID.size
            mask_sge = np.zeros((KS, KT), dtype=np.float64)
            for i, bs in enumerate(BETA_S_GRID):
                for j, bt in enumerate(BETA_T_GRID):
                    if bs >= bt:
                        mask_sge[i, j] = 1.0
            mask_sge /= float(mask_sge.sum())
            r_tp_s, _ = _ratio_from_ev_lr(rec["ev_tp_s"], rec["lr_tp_s"])
            r_lv_s, _ = _ratio_from_ev_lr(rec["ev_lv_s"], rec["lr_lv_s"])
            r_tp_2d, _ = _ratio_from_ev_lr(rec["ev_tp_2d"], rec["lr_tp_2d"], prior_w=mask_sge)
            r_lv_2d, _ = _ratio_from_ev_lr(rec["ev_lv_2d"], rec["lr_lv_2d"], prior_w=mask_sge)
            ev_qlv = np.concatenate([rec["ev_q"].reshape(-1), rec["ev_lv_2d"].reshape(-1)])
            lr_qlv = np.concatenate([rec["lr_q"].reshape(-1), rec["lr_lv_2d"].reshape(-1)])
            pw_qlv = np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_sge.reshape(-1)])
            r_qlv, _ = _ratio_from_ev_lr(ev_qlv, lr_qlv, prior_w=pw_qlv)
            return {
                "true_leave": "EIRSTU",
                "bag": int(rec["bag"]),
                "eff_beta_v13": round(float(rec["eff_beta"]), 3),
                "true_diag": rec["diag"],
                "bits": {
                    "uniform": 0.0,
                    "v5_raw_curr": round(math.log2(max(1e-12, rec["r_v5_raw"])), 4),
                    "v5_cal_curr": round(math.log2(max(1e-12, rec["r_v5_cal"])), 4),
                    "qfull_only_def": round(math.log2((1.0 - EPS_V13) * rec_nolag["r_bma"] + EPS_V13), 4),
                    "v13_lagged_x_qfull": round(math.log2((1.0 - EPS_V13) * rec["r_bma"] + EPS_V13), 4),
                    "fallback_v5cal": round(math.log2((1.0 - EPS_V13) * rec["r_bma"] + EPS_V13 * (lam_cal * rec["r_v5_cal"] + (1.0 - lam_cal))), 4),
                    "floor_kept_blend": round(math.log2((1.0 - EPS_V13 - w_fk) * rec["r_bma"] + w_fk * rec["r_v5_raw"] + EPS_V13), 4),
                    "nested_tp_S_only_def": round(math.log2((1.0 - EPS_V13) * r_tp_s + EPS_V13), 4),
                    "nested_lv_S_only_def": round(math.log2((1.0 - EPS_V13) * r_lv_s + EPS_V13), 4),
                    "nested_tp_sge_def": round(math.log2((1.0 - EPS_V13) * r_tp_2d + EPS_V13), 4),
                    "nested_lv_sge_def": round(math.log2((1.0 - EPS_V13) * r_lv_2d + EPS_V13), 4),
                    "qfull_plus_lv_sge_def": round(math.log2((1.0 - EPS_V13) * r_qlv + EPS_V13), 4),
                },
            }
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
    ap.add_argument("--n-human", type=int, default=0, help="0 = all human_dev_repaired")
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-strategy-tactics-gate/report.json")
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
    if args.n_human > 0:
        hum_dev_paths = hum_dev_paths[: args.n_human]
    assert len(hum_dev_paths) > 0

    all_tr = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_fresh_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(all_tr) >= 256 + args.n_macondo:
                break
    mac_fresh = all_tr[256 : 256 + args.n_macondo]

    # Strict leak-free LOO Belief v5 assignment for zero-prior self-play families!
    v5_loo_f0 = "artifacts/checkpoints/r14-belief-v5-loo-f0/ckpt_final.pt"
    v5_loo_f4 = "artifacts/checkpoints/r14-belief-v5-loo-f4/ckpt_final.pt"
    v5_loo_f5 = "artifacts/checkpoints/r14-belief-v5-loo-f5/ckpt_final.pt"
    v5_prod = str(rel["belief_checkpoint"])
    assert Path(v5_loo_f0).exists() and Path(v5_loo_f4).exists() and Path(v5_loo_f5).exists(), "Missing LOO v5 checkpoints!"

    pop_v5 = {
        "sp_as10": v5_loo_f5,
        "sp_as4": v5_loo_f4,
        "sp_vocab": v5_loo_f5,
        "sp_late_search": v5_loo_f5,
        "sp_greedy": v5_loo_f0,
        "macondo_fresh_dev": v5_prod,
        "human_dev_repaired": v5_prod,
    }
    train_fams = ("sp_as10", "sp_as4", "sp_vocab", "sp_late_search", "sp_greedy")
    pop_items: dict[str, list[Any]] = {
        "sp_as10": [7_800_000 + i for i in range(args.n_sp)],
        "sp_as4": [7_810_000 + i for i in range(args.n_sp)],
        "sp_vocab": [7_820_000 + i for i in range(args.n_sp)],
        "sp_late_search": [7_830_000 + i for i in range(args.n_sp)],
        "sp_greedy": [7_840_000 + i for i in range(args.n_sp)],
        "macondo_fresh_dev": mac_fresh,
        "human_dev_repaired": hum_dev_paths,
    }

    # Put slowest family (`sp_late_search`) first and shard across 2 workers per GPU (16 total on 8xH100)!
    worker_gpus = gpus + gpus
    n_workers = len(worker_gpus)
    pop_order = ("sp_late_search", "macondo_fresh_dev", "human_dev_repaired", "sp_as10", "sp_as4", "sp_vocab", "sp_greedy")
    jobs = []
    for pop in pop_order:
        items = pop_items[pop]
        for ci, gpu_id in enumerate(worker_gpus):
            sub = items[ci :: n_workers]
            if sub:
                jobs.append({
                    "gpu_id": gpu_id, "pop": pop, "items": sub,
                    "weights_dir": args.weights_dir, "v5_ckpt": pop_v5[pop], "n_prop": args.n_prop,
                })

    print(
        f"[R16 Strategy-vs-Tactics Gate] Collecting 5 leak-free LOO train families ({args.n_sp}g each, incl. sp_greedy) + "
        f"{len(mac_fresh)} fresh Macondo + {len(hum_dev_paths)} human_dev (SEALED=69 untouched) on {n_workers} workers across GPUs {gpus} ({len(jobs)} jobs)...",
        flush=True,
    )
    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_workers) as pool:
        done_j = 0
        for pop, ch in pool.imap_unordered(_collect_worker, jobs):
            pop_games[pop].extend(ch)
            done_j += 1
            print(f"  [chunk {done_j:2d}/{len(jobs)}] {pop:18s} +{len(ch):2d}g ({time.perf_counter()-t0:5.1f}s)", flush=True)
    for k in pop_games:
        pop_games[k].sort(key=lambda g: str(g["gid"]))

    for k, gs in pop_games.items():
        nt = sum(len(g["turns"]) for g in gs)
        print(f"  {k:20s}: {len(gs):3d} games, {nt:4d} turns (v5={Path(pop_v5[k]).parent.name})", flush=True)

    # ==========================================================================
    # PART 1: Current-Turn `Belief v5(t)` Linear Blend (Leak-Free Zero-Prior LOFO)
    # ==========================================================================
    print("\n=== PART 1: CURRENT-TURN BELIEF v5(t) LINEAR BLEND (ZERO-PRIOR LOO-v5 LOFO) ===", flush=True)
    blend_modes = ("fallback_v5cal", "fallback_v5cal_mm", "fallback_v5raw", "floor_kept_blend", "simplex_free")
    blend_lofo: dict[str, Any] = {}
    blend_full: dict[str, dict[str, float]] = {}

    def _base_mode(m: str) -> tuple[str, bool]:
        return ("fallback_v5cal", True) if m == "fallback_v5cal_mm" else (m, False)

    def _make_blend_fn(mode: str, p: dict[str, float]):
        bm, _ = _base_mode(mode)
        if bm == "v13_base":
            return lambda t: (1.0 - EPS_V13) * t["r_bma"] + EPS_V13
        if bm == "v5_cal_only":
            return lambda t: t["r_v5_cal"]
        if bm == "fallback_v5cal":
            lam = p["lam"]
            return lambda t, _l=lam: (1.0 - EPS_V13) * t["r_bma"] + EPS_V13 * (_l * t["r_v5_cal"] + (1.0 - _l))
        if bm == "fallback_v5raw":
            lam = p["lam"]
            return lambda t, _l=lam: (1.0 - EPS_V13) * t["r_bma"] + EPS_V13 * (_l * t["r_v5_raw"] + (1.0 - _l))
        if bm == "floor_kept_blend":
            w = p["w"]
            return lambda t, _w=w: (1.0 - EPS_V13 - _w) * t["r_bma"] + _w * t["r_v5_raw"] + EPS_V13
        if bm == "simplex_free":
            w, e0 = p["w"], p["eps0"]
            return lambda t, _w=w, _e=e0: (1.0 - _w - _e) * t["r_bma"] + _w * t["r_v5_raw"] + _e
        raise ValueError(mode)

    def _hard_floor(mode: str, p: dict[str, float]) -> float:
        bm, _ = _base_mode(mode)
        if bm in ("v13_base", "floor_kept_blend"):
            return math.log2(EPS_V13)
        if bm == "v5_cal_only":
            return math.log2(0.1102)
        if bm == "fallback_v5cal":
            return math.log2(EPS_V13 * (1.0 - p["lam"] + p["lam"] * 0.1102))
        if bm == "fallback_v5raw":
            return math.log2(max(1e-6, EPS_V13 * (1.0 - p["lam"])))
        if bm == "simplex_free":
            return math.log2(max(1e-6, p["eps0"]))
        return -10.0

    # Baseline LOFO
    base_lofo_fams = {}
    for fam in train_fams:
        vals = np.concatenate(_score_blend_games(pop_games[fam], _make_blend_fn("v13_base", {})))
        base_lofo_fams[fam] = round(float(vals.mean()), 4)
    print(f"  {'v13_base':18s} | LOFO eq_mean={np.mean(list(base_lofo_fams.values())):+.4f} min={min(base_lofo_fams.values()):+.4f} {base_lofo_fams}", flush=True)

    train_dict_all = {f: pop_games[f] for f in train_fams}
    for mode in blend_modes:
        bm, use_mm = _base_mode(mode)
        fam_scores = {}
        fold_params = {}
        for fam in train_fams:
            tr_sub = {f2: pop_games[f2] for f2 in train_fams if f2 != fam}
            p_f = _fit_blend_eq_fam(tr_sub, bm, minimax=use_mm)
            fold_params[fam] = {k: round(v, 4) for k, v in p_f.items()}
            vals = np.concatenate(_score_blend_games(pop_games[fam], _make_blend_fn(mode, p_f)))
            fam_scores[fam] = round(float(vals.mean()), 4)
        p_full = _fit_blend_eq_fam(train_dict_all, bm, minimax=use_mm)
        blend_full[mode] = p_full
        # Game-cluster bootstrap of full-league fitted parameter (200 resamples)
        rng_b = np.random.default_rng(123)
        boot_vals = []
        for _ in range(200):
            sub_b = {}
            for f in train_fams:
                gs = pop_games[f]
                idx = rng_b.integers(0, len(gs), size=len(gs))
                sub_b[f] = [gs[i] for i in idx]
            pb = _fit_blend_eq_fam(sub_b, bm, minimax=use_mm)
            boot_vals.append(pb[list(pb.keys())[0]])
        ci_p = [round(float(np.percentile(boot_vals, 2.5)), 4), round(float(np.percentile(boot_vals, 97.5)), 4)]
        blend_lofo[mode] = {
            "lofo_eq_mean": round(float(np.mean(list(fam_scores.values()))), 4),
            "lofo_min": round(float(min(fam_scores.values())), 4),
            "lofo_fams": fam_scores,
            "fold_params": fold_params,
            "full_params": {k: round(v, 4) for k, v in p_full.items()},
            "param0_boot_ci95": ci_p,
        }
        print(
            f"  {mode:18s} | LOFO eq_mean={blend_lofo[mode]['lofo_eq_mean']:+.4f} min={blend_lofo[mode]['lofo_min']:+.4f} "
            f"{fam_scores} | full={blend_lofo[mode]['full_params']} bootCI={ci_p}",
            flush=True,
        )

    blend_ood: dict[str, Any] = {}
    for pop in ("macondo_fresh_dev", "human_dev_repaired"):
        blend_ood[pop] = {}
        print(f"\n--- PART 1 OOD: {pop} (paired vs shipped v1.3) ---", flush=True)
        for sl_name, sl_fn in (("ALL", lambda b: True), ("bag_ge15", lambda b: b >= 15), ("bag_le14", lambda b: b <= 14)):
            blend_ood[pop][sl_name] = {}
            base_g = _score_blend_games(pop_games[pop], _make_blend_fn("v13_base", {}), bag_fn=sl_fn)
            for mode in ("v5_cal_only",) + blend_modes:
                p = blend_full.get(mode, {})
                arm_g = _score_blend_games(pop_games[pop], _make_blend_fn(mode, p), bag_fn=sl_fn)
                st = _paired_summary(arm_g, base_g, hard_floor=_hard_floor(mode, p))
                blend_ood[pop][sl_name][mode] = st
                if sl_name == "ALL" or mode in ("fallback_v5cal", "floor_kept_blend", "simplex_free"):
                    print(
                        f"  {sl_name:8s} | {mode:17s} | bits={st['mean_bits']:+.4f} d={st['delta_bits']:+.4f} {st['delta_ci95']} | "
                        f"CVaR5={st['cvar5']:+.3f} (vs {st['cvar5_base']:+.3f}) min={st['min_bits']:+.2f} | "
                        f"sev_miss={st['sev_miss_pct']:.2f}% (vs {st['sev_miss_base_pct']:.2f}%, d={st['dsev_ci95_pct']})",
                        flush=True,
                    )

    # Fable's Mechanism Kill-Check: v5(t) performance on low-eff_beta and v1.3-miss turns of human_dev!
    print("\n--- PART 1 MECHANISM KILL-CHECK (Fable): v5(t) on human_dev low-beta & miss turns ---", flush=True)
    hum_turns = [t for g in pop_games["human_dev_repaired"] for t in g["turns"]]
    miss_thr_v13 = math.log2(EPS_V13) + 0.20
    mech_kill: dict[str, Any] = {}
    strata = {
        "all_turns": hum_turns,
        "eff_beta_le_2": [t for t in hum_turns if t["eff_beta"] <= 2.0],
        "eff_beta_2_to_8": [t for t in hum_turns if 2.0 < t["eff_beta"] <= 8.0],
        "eff_beta_gt_8": [t for t in hum_turns if t["eff_beta"] > 8.0],
        "v13_miss_turns": [t for t in hum_turns if math.log2((1.0 - EPS_V13) * t["r_bma"] + EPS_V13) <= miss_thr_v13],
        "fish_1_2_tiles": [t for t in hum_turns if t["obs_tp"] <= 2],
        "late_fish_1_2_le14": [t for t in hum_turns if t["obs_tp"] <= 2 and t["bag"] <= 14],
    }
    for sname, ts in strata.items():
        if not ts:
            continue
        v13_b = np.array([math.log2((1.0 - EPS_V13) * t["r_bma"] + EPS_V13) for t in ts])
        v5c_b = np.array([math.log2(max(1e-12, t["r_v5_cal"])) for t in ts])
        v5r_b = np.array([math.log2(max(1e-12, t["r_v5_raw"])) for t in ts])
        fb_fn = _make_blend_fn("fallback_v5cal", blend_full["fallback_v5cal"])
        fk_fn = _make_blend_fn("floor_kept_blend", blend_full["floor_kept_blend"])
        fb_b = np.array([math.log2(max(1e-12, fb_fn(t))) for t in ts])
        fk_b = np.array([math.log2(max(1e-12, fk_fn(t))) for t in ts])
        mech_kill[sname] = {
            "n": len(ts),
            "v13_bits": round(float(v13_b.mean()), 4),
            "v5_cal_bits": round(float(v5c_b.mean()), 4),
            "v5_raw_bits": round(float(v5r_b.mean()), 4),
            "fallback_v5cal_bits": round(float(fb_b.mean()), 4),
            "floor_kept_bits": round(float(fk_b.mean()), 4),
        }
        print(
            f"  {sname:20s} (n={len(ts):3d}): v13={v13_b.mean():+.4f} | v5_cal={v5c_b.mean():+.4f} v5_raw={v5r_b.mean():+.4f} | "
            f"fb_v5cal={fb_b.mean():+.4f} ({fb_b.mean()-v13_b.mean():+.4f}) | floor_kept={fk_b.mean():+.4f} ({fk_b.mean()-v13_b.mean():+.4f})",
            flush=True,
        )

    # ==========================================================================
    # PART 2: Two-Temperature Hierarchical Nested-Logit Inverse Planning
    # ==========================================================================
    print("\n=== PART 2: TWO-TEMPERATURE HIERARCHICAL NESTED-LOGIT (ZERO TRAINING!) ===", flush=True)
    KS, KT = BETA_S_GRID.size, BETA_T_GRID.size
    mask_s_ge_t = np.zeros((KS, KT), dtype=np.float64)
    for i, bs in enumerate(BETA_S_GRID):
        for j, bt in enumerate(BETA_T_GRID):
            if bs >= bt:
                mask_s_ge_t[i, j] = 1.0
    mask_s_ge_t /= float(mask_s_ge_t.sum())

    # Fit zero-ridge EM over 2D (beta_S, beta_T) strictly on the 4 zero-prior self-play families!
    all_tr_turns = [t for f in train_fams for g in pop_games[f] for t in g["turns"]]
    pi_tp_2d_all = _fit_em_grid(all_tr_turns, "ev_tp_2d")
    pi_lv_2d_all = _fit_em_grid(all_tr_turns, "ev_lv_2d")
    pi_tp_2d_voc = _fit_em_grid([t for g in pop_games["sp_vocab"] for t in g["turns"]], "ev_tp_2d")
    pi_lv_2d_voc = _fit_em_grid([t for g in pop_games["sp_vocab"] for t in g["turns"]], "ev_lv_2d")

    def _summarize_2d_mass(pi_flat: np.ndarray) -> dict[str, float]:
        mat = pi_flat.reshape(KS, KT)
        p_s_gt_t = sum(float(mat[i, j]) for i, bs in enumerate(BETA_S_GRID) for j, bt in enumerate(BETA_T_GRID) if bs > bt)
        p_s_eq_t = sum(float(mat[i, j]) for i, bs in enumerate(BETA_S_GRID) for j, bt in enumerate(BETA_T_GRID) if bs == bt)
        p_s_lt_t = sum(float(mat[i, j]) for i, bs in enumerate(BETA_S_GRID) for j, bt in enumerate(BETA_T_GRID) if bs < bt)
        e_bs = float(np.sum(mat.sum(axis=1) * BETA_S_GRID))
        e_bt = float(np.sum(mat.sum(axis=0) * BETA_T_GRID))
        return {
            "P(bS>bT)": round(p_s_gt_t, 3), "P(bS==bT)": round(p_s_eq_t, 3), "P(bS<bT)": round(p_s_lt_t, 3),
            "E[bS]": round(e_bs, 2), "E[bT]": round(e_bt, 2),
        }

    nested_mass = {
        "tp_all_sp": _summarize_2d_mass(pi_tp_2d_all),
        "tp_sp_vocab": _summarize_2d_mass(pi_tp_2d_voc),
        "lv_all_sp": _summarize_2d_mass(pi_lv_2d_all),
        "lv_sp_vocab": _summarize_2d_mass(pi_lv_2d_voc),
    }
    print("  Zero-prior EM mass on (beta_S, beta_T):", flush=True)
    for k, v in nested_mass.items():
        print(f"    {k:14s}: {v}", flush=True)

    # Evaluate Nested-Logit variants (at fixed eps = 0.2585 for clean apples-to-apples comparison!)
    def _nested_ratio(t: dict[str, Any], variant: str) -> float:
        if variant == "tp_S_only":
            r, _ = _ratio_from_ev_lr(t["ev_tp_s"], t["lr_tp_s"])
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "lv_S_only":
            r, _ = _ratio_from_ev_lr(t["ev_lv_s"], t["lr_lv_s"])
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "tp_2d_unif":
            r, _ = _ratio_from_ev_lr(t["ev_tp_2d"], t["lr_tp_2d"])
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "tp_2d_s_ge_t":
            r, _ = _ratio_from_ev_lr(t["ev_tp_2d"], t["lr_tp_2d"], prior_w=mask_s_ge_t)
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "tp_2d_em":
            r, _ = _ratio_from_ev_lr(t["ev_tp_2d"], t["lr_tp_2d"], prior_w=pi_tp_2d_all)
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "lv_2d_unif":
            r, _ = _ratio_from_ev_lr(t["ev_lv_2d"], t["lr_lv_2d"])
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "lv_2d_s_ge_t":
            r, _ = _ratio_from_ev_lr(t["ev_lv_2d"], t["lr_lv_2d"], prior_w=mask_s_ge_t)
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "lv_2d_em":
            r, _ = _ratio_from_ev_lr(t["ev_lv_2d"], t["lr_lv_2d"], prior_w=pi_lv_2d_all)
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "qfull_plus_tp_sge":
            # Exact joint BMA over normalized move distributions: 50% flat qfull (8 tiers) + 50% nested tp (s>=t)
            ev_c = np.concatenate([t["ev_q"].reshape(-1), t["ev_tp_2d"].reshape(-1)])
            lr_c = np.concatenate([t["lr_q"].reshape(-1), t["lr_tp_2d"].reshape(-1)])
            pw_c = np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_s_ge_t.reshape(-1)])
            r, _ = _ratio_from_ev_lr(ev_c, lr_c, prior_w=pw_c)
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "qfull_plus_lv_sge":
            ev_c = np.concatenate([t["ev_q"].reshape(-1), t["ev_lv_2d"].reshape(-1)])
            lr_c = np.concatenate([t["lr_q"].reshape(-1), t["lr_lv_2d"].reshape(-1)])
            pw_c = np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_s_ge_t.reshape(-1)])
            r, _ = _ratio_from_ev_lr(ev_c, lr_c, prior_w=pw_c)
            return (1.0 - EPS_V13) * r + EPS_V13
        if variant == "qfull_plus_both_sge":
            ev_c = np.concatenate([t["ev_q"].reshape(-1), t["ev_tp_2d"].reshape(-1), t["ev_lv_2d"].reshape(-1)])
            lr_c = np.concatenate([t["lr_q"].reshape(-1), t["lr_tp_2d"].reshape(-1), t["lr_lv_2d"].reshape(-1)])
            pw_c = np.concatenate([np.full((KS,), 1.0 / (3 * KS)), (1.0 / 3.0) * mask_s_ge_t.reshape(-1), (1.0 / 3.0) * mask_s_ge_t.reshape(-1)])
            r, _ = _ratio_from_ev_lr(ev_c, lr_c, prior_w=pw_c)
            return (1.0 - EPS_V13) * r + EPS_V13
        raise ValueError(variant)

    nested_variants = (
        "tp_S_only", "lv_S_only",
        "tp_2d_unif", "tp_2d_s_ge_t", "tp_2d_em",
        "lv_2d_unif", "lv_2d_s_ge_t", "lv_2d_em",
        "qfull_plus_tp_sge", "qfull_plus_lv_sge", "qfull_plus_both_sge",
    )
    nested_res: dict[str, Any] = {}
    for pop in ("sp_vocab", "sp_greedy", "sp_as10", "macondo_fresh_dev", "human_dev_repaired"):
        nested_res[pop] = {}
        print(f"\n--- PART 2 ({pop}, paired vs shipped v1.3 @ eps=0.2585) ---", flush=True)
        base_g = _score_blend_games(pop_games[pop], _make_blend_fn("v13_base", {}))
        for var in nested_variants:
            arm_g = _score_blend_games(pop_games[pop], lambda t, _v=var: _nested_ratio(t, _v))
            st = _paired_summary(arm_g, base_g)
            nested_res[pop][var] = st
            print(
                f"  {var:20s} | bits={st['mean_bits']:+.4f} d={st['delta_bits']:+.4f} {st['delta_ci95']} | "
                f"CVaR5={st['cvar5']:+.3f} (vs {st['cvar5_base']:+.3f}) | miss={st['sev_miss_pct']:.2f}% (vs {st['sev_miss_base_pct']:.2f}%)",
                flush=True,
            )

    # ==========================================================================
    # PART 3: Fable's Two Free Diagnostics (`n_legal` tilt + human_dev loss decomposition)
    # ==========================================================================
    print("\n=== PART 3A: FABLE `n_legal(R)` TILT DIAGNOSTIC ===", flush=True)
    nlegal_diag: dict[str, Any] = {}
    for pop in ("sp_as10", "sp_vocab", "macondo_fresh_dev", "human_dev_repaired"):
        ts = [t for g in pop_games[pop] for t in g["turns"]]
        lo_ts = [t for t in ts if t["eff_beta"] <= 2.0]
        def _nl_stats(sub: list[dict[str, Any]]) -> dict[str, float]:
            if not sub:
                return {}
            b_nl = [math.log2((1.0 - EPS_V13) * t["r_inv_nlegal"] + EPS_V13) for t in sub]
            b_nl_raw = [math.log2(max(1e-12, t["r_inv_nlegal"])) for t in sub]
            b_tp = [math.log2((1.0 - EPS_V13) * t["r_inv_nc_tp"] + EPS_V13) for t in sub]
            b_lv = [math.log2((1.0 - EPS_V13) * t["r_inv_nc_lv"] + EPS_V13) for t in sub]
            d_ln = [t["log_nlegal_diff"] for t in sub]
            return {
                "n": len(sub),
                "inv_nlegal_def_bits": round(float(np.mean(b_nl)), 4),
                "inv_nlegal_raw_bits": round(float(np.mean(b_nl_raw)), 4),
                "inv_nc_tp_def_bits": round(float(np.mean(b_tp)), 4),
                "inv_nc_lv_def_bits": round(float(np.mean(b_lv)), 4),
                "mean_log_nlegal_true_minus_prop": round(float(np.mean(d_ln)), 4),
            }
        nlegal_diag[pop] = {"all": _nl_stats(ts), "eff_beta_le_2": _nl_stats(lo_ts)}
        print(f"  {pop:20s} ALL         : {nlegal_diag[pop]['all']}", flush=True)
        print(f"  {pop:20s} eff_beta<=2 : {nlegal_diag[pop]['eff_beta_le_2']}", flush=True)

    print("\n=== PART 3B: FABLE `human_dev_repaired` LOSS DECOMPOSITION (WHAT Q PREFERRED ON TRUE RACK) ===", flush=True)
    cats = ("matched", "same_leave_diff_place", "diff_word_same_tp", "diff_word_diff_tp", "q_wanted_exchange", "q_wanted_pass")
    loss_decomp: dict[str, Any] = {}
    for pop in ("human_dev_repaired", "macondo_fresh_dev"):
        loss_decomp[pop] = {}
        ts = [t for g in pop_games[pop] for t in g["turns"]]
        print(f"  --- {pop} (N={len(ts)}) ---", flush=True)
        for cat in cats:
            sub = [t for t in ts if t["diag"].get("cat") == cat]
            if not sub:
                continue
            v13_b = np.array([math.log2((1.0 - EPS_V13) * t["r_bma"] + EPS_V13) for t in sub])
            v5c_b = np.array([math.log2(max(1e-12, t["r_v5_cal"])) for t in sub])
            tp_s_b = np.array([math.log2(_nested_ratio(t, "tp_S_only")) for t in sub])
            lv_s_b = np.array([math.log2(_nested_ratio(t, "lv_S_only")) for t in sub])
            q_tp_b = np.array([math.log2(_nested_ratio(t, "qfull_plus_tp_sge")) for t in sub])
            q_lv_b = np.array([math.log2(_nested_ratio(t, "qfull_plus_lv_sge")) for t in sub])
            miss = float(np.mean(v13_b <= miss_thr_v13))
            reg_wp = float(np.mean([t["diag"]["regret_wp"] for t in sub]))
            loss_decomp[pop][cat] = {
                "n": len(sub),
                "pct": round(100.0 * len(sub) / len(ts), 1),
                "mean_regret_wp": round(reg_wp, 4),
                "v13_bits": round(float(v13_b.mean()), 4),
                "v13_miss_pct": round(100.0 * miss, 2),
                "v5_cal_bits": round(float(v5c_b.mean()), 4),
                "tp_S_only_bits": round(float(tp_s_b.mean()), 4),
                "lv_S_only_bits": round(float(lv_s_b.mean()), 4),
                "qfull_plus_tp_bits": round(float(q_tp_b.mean()), 4),
                "qfull_plus_lv_bits": round(float(q_lv_b.mean()), 4),
            }
            print(
                f"    {cat:22s} n={len(sub):4d} ({100.0*len(sub)/len(ts):4.1f}%) regWP={reg_wp:.3f} | "
                f"v13={v13_b.mean():+.3f} (miss={100*miss:4.1f}%) | v5={v5c_b.mean():+.3f} | "
                f"tpS={tp_s_b.mean():+.3f} lvS={lv_s_b.mean():+.3f} | q+tp={q_tp_b.mean():+.3f} q+lv={q_lv_b.mean():+.3f}",
                flush=True,
            )

    # ==========================================================================
    # PART 4: ALLETEN Ply 22 True-Leave (`EIRSTU`) Exact Log-Score Fixture
    # ==========================================================================
    print("\n=== PART 4: ALLETEN PLY 22 TRUE-LEAVE (`EIRSTU`) DIAGNOSTIC FIXTURE (ZERO SELECTION WEIGHT) ===", flush=True)
    alleten_fix = _eval_alleten_fixture(args.weights_dir, gpus[0], blend_full)
    print(f"  ALLETEN Ply 22 (bag={alleten_fix['bag']}, eff_beta={alleten_fix['eff_beta_v13']}, diag={alleten_fix['true_diag']}):", flush=True)
    for k, v in alleten_fix["bits"].items():
        print(f"    {k:24s}: {v:+.4f} bits", flush=True)

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "part1_blend_lofo": blend_lofo,
        "part1_blend_ood": blend_ood,
        "part1_mech_kill": mech_kill,
        "part2_nested_mass": nested_mass,
        "part2_nested_eval": nested_res,
        "part3a_nlegal_diag": nlegal_diag,
        "part3b_loss_decomp": loss_decomp,
        "part4_alleten_fixture": alleten_fix,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} in {out_d['elapsed_sec']}s cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
