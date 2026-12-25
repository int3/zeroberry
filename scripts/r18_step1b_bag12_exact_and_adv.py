#!/usr/bin/env python3
"""Rung 18 Step 1b — Exact Bag 1-2 Gift Calibration, 10-Arm Safe-LP, True Pre-Move Adversary, & Read-Only Human Bag=1 WP.

Panel A (Self-Play VAL `bag_before == 2 -> bag_after == 1`, zero TEST peeking):
  - Harvests up to N=48 natural `bag_before == 2 -> bag_after == 1` (1-tile play) positions
    from disjoint VAL_SEED (`offset=210_000`) AS-10L self-play.
  - Computes certified exact info-set gift `g_exact(L)` via `fork_bag2_exact_csr` over all <=36
    (our_rack H', bag) worlds, and benchmarks `g_qnet`, `g_as`, `g_split_q_as`, `g_split_as_ens`
    against `g_exact` (bias, MAE, r, unsafe overestimation rate).
  - Evaluates all 10 Safe-LP arms on exact `M_bar[m, L]` (Safe Exploitation Capacity, flip rate,
    mixed rate, pure-vs-mixed gap, exact local violation vs `g_exact`, realized true-leave WP).

Panel B (Zero-Prior True Pre-Move Local Best-Response Adversary on `bag_before == 2`):
  - Takes N=24 unconditioned `bag_before == 2` pre-move positions `(s_prev, theta_true)`.
  - Adversary sees ONLY `theta_true` (NOT our rack H), integrates over all <=36 consistent
    `(H, bag)` worlds, and chooses the worst-case move across top `>=2`-tile bag-emptying plays
    AND 8 candidate `1`-tile plays (top-4 AS + 4 low-scoring 1-tile fishes/bluffs).
  - Reports exact Relative Exploitability `Delta_BR(pi; x0)` and worst-case `D_max`.

Panel C (Read-Only Expert Human True-Rack `bag == 1` WP, ZERO tuning!):
  - Evaluates all `bag_after == 1` (`k_keep >= 1`) turns across the 138 expert human NWL games
    against the human's actual true rack `L_true`.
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
from r16_crab2_prior_lik_diag import _lse  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    dp_multiset_log_prob,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    PublicOppMove,
    compute_lagged_neural_log_prior_ratios,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.safe_subgame import (  # noqa: E402
    bag1_worlds_to_leave_matrix,
    local_safety_violation,
    log_rack_leave_jacobian,
    solve_maxmargin_lp,
    solve_safe_best_response_lp,
)


def _solve_exact_bag1_matrix(
    ctx: GameContext,
    pvec: VecGameEnv,
    sim_vec: VecGameEnv,
    as_ro: AfterStateRerankerPolicy,
    obs0: Any,
    cand_locals: np.ndarray,
    eg_budget: int = 32000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(u_letters [U_b], M_bag1 [M, U_b])` exact WP for every `(candidate, bag_tile)`."""
    unseen = obs0.unseen_counts[0].astype(np.uint8)
    u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
    M = int(cand_locals.size)
    Ub = int(u_letters.size)
    root_mover = int(obs0.player_on_turn[0])
    S = int(sim_vec.batch_size)
    M_bag1 = np.zeros((M, Ub), dtype=np.float64)

    all_m = np.repeat(np.arange(M, dtype=np.int32), Ub)
    all_u = np.tile(np.arange(Ub, dtype=np.int32), M)
    src_buf = np.full((S,), -1, dtype=np.int32)
    c_buf = np.zeros((S,), dtype=np.int32)
    t_buf = np.zeros((S,), dtype=np.uint8)

    for st in range(0, all_m.size, S):
        en = min(st + S, all_m.size)
        nu = en - st
        bm, bu = all_m[st:en], all_u[st:en]
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        c_buf[:nu] = cand_locals[bm]
        t_buf[:nu] = u_letters[bu]
        obs_s, csr_s = sim_vec.fork_bag1_exact_csr(
            pvec, src_buf, c_buf, t_buf, sort_by_equity=False, sort_moves=False
        )
        wp_c = np.zeros((nu,), dtype=np.float64)
        active = np.zeros((S,), dtype=bool); active[:nu] = True
        term = active & (obs_s.game_over != 0)
        if np.any(term):
            s0, s1 = sim_vec.get_scores()
            ti = np.flatnonzero(term)
            sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
            wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
        live = active & (obs_s.game_over == 0)

        for _step in range(24):
            if not np.any(live):
                break
            b0_mask = live & (obs_s.bag_size == 0)
            if np.any(b0_mask):
                _, eg_sp, _, eg_st = sim_vec.solve_endgame(
                    env_mask=b0_mask, plies=15, movegen_budget=eg_budget, first_win=True, return_stats=True,
                )
                b0_i = np.flatnonzero(b0_mask)
                untr = (eg_st["is_exact"][b0_i] != 0)
                if np.any(untr):
                    ui = b0_i[untr]
                    lead_m = obs_s.my_score[ui].astype(np.float64) - obs_s.opp_score[ui].astype(np.float64)
                    fin_m = lead_m + eg_sp[ui].astype(np.float64)
                    sp_r = np.where(obs_s.player_on_turn[ui] == root_mover, fin_m, -fin_m)
                    wp_c[ui] = (sp_r > 0).astype(np.float64) + 0.5 * (sp_r == 0).astype(np.float64)
                    live[ui] = False
            if not np.any(live):
                break
            acts = np.zeros((S,), dtype=np.int32)
            le_r, cl_r, _, _, _ = as_ro.score_top_k(obs_s, csr_s, live, top_k=4)
            for ri, si in enumerate(le_r):
                acts[int(si)] = int(cl_r[ri, 0])
            obs_s, csr_s = sim_vec.step_obs_gen_csr(acts, Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
            nt = live & (obs_s.game_over != 0)
            if np.any(nt):
                s0, s1 = sim_vec.get_scores()
                ti = np.flatnonzero(nt)
                sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
                live[ti] = False

        if np.any(live):
            s0, s1 = sim_vec.get_scores()
            ti = np.flatnonzero(live)
            sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
            wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
        M_bag1[bm, bu] = wp_c
    return u_letters, M_bag1


def _solve_exact_bag2_mover_moves(
    pvec_single: VecGameEnv,
    sim_vec: VecGameEnv,
    as_ro: AfterStateRerankerPolicy,
    obs_prev: Any,
    csr_prev: Any,
    cand_locals: np.ndarray,
    eg_budget: int = 24000,
) -> np.ndarray:
    """Exact bag==2 WP for `cand_locals` from mover's info set (integrating over all <=36 (H', bag) worlds).

    Uses unordered pairs for >=2-tile bag-emptying plays and ordered pairs for 0/1-tile plays.
    """
    unseen = obs_prev.unseen_counts[0].astype(np.uint8)
    nz = np.flatnonzero(unseen > 0)
    unord_t0, unord_t1, unord_p = [], [], []
    ord_t0, ord_t1, ord_p = [], [], []
    tot = int(unseen.sum())
    denom_ord = float(tot * (tot - 1))
    denom_unord = denom_ord / 2.0
    for i, a in enumerate(nz):
        ca = int(unseen[a])
        if ca >= 2:
            unord_t0.append(int(a)); unord_t1.append(int(a)); unord_p.append(ca * (ca - 1) / (2.0 * denom_unord))
            ord_t0.append(int(a)); ord_t1.append(int(a)); ord_p.append(ca * (ca - 1) / denom_ord)
        for b in nz[i + 1 :]:
            cb = int(unseen[b])
            unord_t0.append(int(a)); unord_t1.append(int(b)); unord_p.append(ca * cb / denom_unord)
            ord_t0.append(int(a)); ord_t1.append(int(b)); ord_p.append(ca * cb / denom_ord)
            ord_t0.append(int(b)); ord_t1.append(int(a)); ord_p.append(ca * cb / denom_ord)

    lo0 = int(csr_prev.move_offsets[0])
    M = int(cand_locals.size)
    root_mover = int(obs_prev.player_on_turn[0])

    flat_m, flat_t0, flat_t1, flat_w = [], [], [], []
    for mi in range(M):
        g_idx = lo0 + int(cand_locals[mi])
        is_empty = (int(csr_prev.move_type[g_idx]) == 0) and (int(csr_prev.tiles_played[g_idx]) >= 2)
        if is_empty:
            for t0, t1, w in zip(unord_t0, unord_t1, unord_p):
                flat_m.append(mi); flat_t0.append(t0); flat_t1.append(t1); flat_w.append(w)
        else:
            for t0, t1, w in zip(ord_t0, ord_t1, ord_p):
                flat_m.append(mi); flat_t0.append(t0); flat_t1.append(t1); flat_w.append(w)

    fm = np.asarray(flat_m, dtype=np.int32)
    ft0 = np.asarray(flat_t0, dtype=np.uint8)
    ft1 = np.asarray(flat_t1, dtype=np.uint8)
    fw = np.asarray(flat_w, dtype=np.float64)
    out_wp = np.zeros((M,), dtype=np.float64)
    S = int(sim_vec.batch_size)
    src_buf = np.full((S,), -1, dtype=np.int32)
    c_buf = np.zeros((S,), dtype=np.int32)
    t0_buf = np.zeros((S,), dtype=np.uint8)
    t1_buf = np.zeros((S,), dtype=np.uint8)

    for st in range(0, fm.size, S):
        en = min(st + S, fm.size)
        nu = en - st
        bm = fm[st:en]
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        c_buf[:nu] = cand_locals[bm]
        t0_buf[:nu] = ft0[st:en]
        t1_buf[:nu] = ft1[st:en]

        obs_s, csr_s = sim_vec.fork_bag2_exact_csr(
            pvec_single, src_buf, c_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
        )
        wp_c = np.zeros((nu,), dtype=np.float64)
        active = np.zeros((S,), dtype=bool); active[:nu] = True
        term = active & (obs_s.game_over != 0)
        if np.any(term):
            s0, s1 = sim_vec.get_scores()
            ti = np.flatnonzero(term)
            sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
            wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
        live = active & (obs_s.game_over == 0)

        for _step in range(24):
            if not np.any(live):
                break
            b0_mask = live & (obs_s.bag_size == 0)
            if np.any(b0_mask):
                _, eg_sp, _, eg_st = sim_vec.solve_endgame(
                    env_mask=b0_mask, plies=15, movegen_budget=eg_budget, first_win=True, return_stats=True,
                )
                b0_i = np.flatnonzero(b0_mask)
                untr = (eg_st["is_exact"][b0_i] != 0)
                if np.any(untr):
                    ui = b0_i[untr]
                    lead_m = obs_s.my_score[ui].astype(np.float64) - obs_s.opp_score[ui].astype(np.float64)
                    fin_m = lead_m + eg_sp[ui].astype(np.float64)
                    sp_r = np.where(obs_s.player_on_turn[ui] == root_mover, fin_m, -fin_m)
                    wp_c[ui] = (sp_r > 0).astype(np.float64) + 0.5 * (sp_r == 0).astype(np.float64)
                    live[ui] = False
            if not np.any(live):
                break
            acts = np.zeros((S,), dtype=np.int32)
            le_r, cl_r, _, _, _ = as_ro.score_top_k(obs_s, csr_s, live, top_k=4)
            for ri, si in enumerate(le_r):
                acts[int(si)] = int(cl_r[ri, 0])
            obs_s, csr_s = sim_vec.step_obs_gen_csr(acts, Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
            nt = live & (obs_s.game_over != 0)
            if np.any(nt):
                s0, s1 = sim_vec.get_scores()
                ti = np.flatnonzero(nt)
                sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
                live[ti] = False

        if np.any(live):
            s0, s1 = sim_vec.get_scores()
            ti = np.flatnonzero(live)
            sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
            wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

        np.add.at(out_wp, bm, fw[st:en] * wp_c)
    return out_wp


def _eval_racks_gifts_and_v14(
    *,
    ctx: GameContext,
    vp: VecGameEnv,
    wv: VecGameEnv,
    sim_vec: VecGameEnv,
    q_pol: NeuralQPolicy,
    as_ens: AfterStateRerankerPolicy,
    as_ro: AfterStateRerankerPolicy,
    pm: PublicOppMove,
    uniq_lvs: np.ndarray,
    unseen: np.ndarray,
    log_p0: np.ndarray,
    prev_v5: dict[str, Any] | None,
    log_comb_cpu: torch.Tensor,
    compute_exact_bag2: bool,
    exact_gift_cache: dict[bytes, float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute gifts (`g_exact`, `g_qnet`, `g_as`, `g_split_q_as`, `g_split_as_ens`) + `p_v14`, `p_qfull`."""
    U = int(uniq_lvs.shape[0])
    placed = pm.placed_counts.astype(np.uint8)
    racks = uniq_lvs + placed[None, :]
    log_jac = log_rack_leave_jacobian(uniq_lvs, placed)
    if prev_v5 is not None:
        log_v5_lag = compute_lagged_neural_log_prior_ratios(
            prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb_cpu
        )
    else:
        log_v5_lag = np.zeros((U,), dtype=np.float64)

    g_qnet = np.zeros((U,), dtype=np.float64)
    g_as = np.zeros((U,), dtype=np.float64)
    g_split_q_as = np.zeros((U,), dtype=np.float64)
    g_split_as_ens = np.zeros((U,), dtype=np.float64)
    g_exact = np.zeros((U,), dtype=np.float64)
    lp_qwp16 = np.full((U,), -1e9, dtype=np.float64)
    lp_sp = np.full((8, U), -1e9, dtype=np.float64)

    B_w = int(wv.batch_size)
    with VecGameEnv(ctx, batch_size=1, num_threads=2) as single_v:
        for s0 in range(0, U, B_w):
            s1 = min(s0 + B_w, U); nu = s1 - s0
            src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
            rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
            oi, ci = wv.fork_set_mover_rack_csr(vp, src, rp, sort_by_equity=False, sort_moves=False)
            with torch.inference_mode():
                _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                    oi, ci, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
                )
            wp_np = np.clip(q_wp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
            sp_np = q_sp_t.cpu().numpy().astype(np.float64)

            act_ml = np.full((nu,), -1, dtype=np.int32)
            qstar_ml = np.full((nu,), -1, dtype=np.int32)
            for i in range(nu):
                lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
                if hi_i <= lo_i:
                    continue
                ml = _match_placement_in_csr(ci, lo_i, hi_i, pm)
                if ml < 0:
                    continue
                act_ml[i] = ml
                w_sl = wp_np[lo_i:hi_i]
                qstar_ml[i] = int(np.argmax(w_sl))
                g_qnet[s0 + i] = max(0.0, float(w_sl[qstar_ml[i]] - w_sl[ml]))
                dw = w_sl - float(w_sl.max())
                lp_qwp16[s0 + i] = 16.0 * float(w_sl[ml] - w_sl.max()) - float(np.log(np.sum(np.exp(np.clip(16.0 * dw, -700.0, 0.0)))))
                ss = sp_np[lo_i:hi_i]; ms = float(ss.max()); ds = ss - ms; as_ = float(ss[ml]) - ms
                for bi, b in enumerate(DEFAULT_SPREAD_Q_BETA_GRID):
                    lp_sp[bi, s0 + i] = b * as_ - float(np.log(np.sum(np.exp(np.clip(b * ds, -700.0, 0.0)))))

            active_m = np.zeros((B_w,), dtype=bool); active_m[:nu] = (act_ml >= 0)
            if np.any(active_m):
                act_full = np.zeros((B_w,), dtype=np.int32); act_full[:nu] = np.maximum(act_ml, 0)
                qs_full = np.zeros((B_w,), dtype=np.int32); qs_full[:nu] = np.maximum(qstar_ml, 0)
                # Split 1: QNet selects qstar_ml, AS-10L scores both act_ml & qstar_ml
                le1, wdl_act, _ = as_ens.score_selected_moves(oi, ci, active_m, act_full)
                le2, wdl_qs, _ = as_ens.score_selected_moves(oi, ci, active_m, qs_full)
                as_act_map = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le1, wdl_act)}
                as_qs_map = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le2, wdl_qs)}

                # Split 2: AS model 0 selects top-1, AS models {1,2} score both act_ml & astar_m0!
                le_tk, cl_as, cw_as, _, nc_as = as_ens.score_top_k(oi, ci, active_m, top_k=12)
                tk_row = {int(e): ri for ri, e in enumerate(le_tk)}
                le_m0, cl_m0, _, _, _ = as_ens.score_top_k(oi, ci, active_m, top_k=12, fast_single=True)
                p_m0_full = np.zeros((B_w,), dtype=np.int32)
                for ri, si in enumerate(le_m0):
                    p_m0_full[int(si)] = int(cl_m0[ri, 0])
                le3, wdl_act_oo, _ = as_ens.score_selected_moves(oi, ci, active_m, act_full, exclude_model_idx=0)
                le4, wdl_m0_oo, _ = as_ens.score_selected_moves(oi, ci, active_m, p_m0_full, exclude_model_idx=0)
                oo_act_map = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le3, wdl_act_oo)}
                oo_m0_map = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le4, wdl_m0_oo)}

                for i in range(nu):
                    if i not in as_act_map:
                        continue
                    va_i = as_act_map[i]
                    g_split_q_as[s0 + i] = max(0.0, as_qs_map[i] - va_i)
                    g_split_as_ens[s0 + i] = max(0.0, oo_m0_map[i] - oo_act_map[i])
                    ri = tk_row.get(i, -1)
                    nc = int(nc_as[ri]) if ri >= 0 else 0
                    vmax_i = max(va_i, float(np.max(cw_as[ri, :nc])) if nc > 0 else va_i)
                    g_as[s0 + i] = max(0.0, vmax_i - va_i)

                    if compute_exact_bag2:
                        rk_key = racks[s0 + i].tobytes()
                        if exact_gift_cache is not None and rk_key in exact_gift_cache:
                            g_exact[s0 + i] = exact_gift_cache[rk_key]
                        else:
                            # Certified exact bag_before==2 gift over top-10 AS alternatives + observed move a
                            cands_set = [int(act_ml[i])]
                            if ri >= 0:
                                for k in range(min(10, nc)):
                                    m_k = int(cl_as[ri, k])
                                    if m_k not in cands_set:
                                        cands_set.append(m_k)
                            if int(qstar_ml[i]) >= 0 and int(qstar_ml[i]) not in cands_set:
                                cands_set.append(int(qstar_ml[i]))
                            cands_arr = np.asarray(cands_set, dtype=np.int32)
                            o_s, c_s = single_v.fork_set_mover_rack_csr(
                                vp, np.array([0], dtype=np.int32), racks[s0 + i : s0 + i + 1],
                                sort_by_equity=False, sort_moves=False,
                            )
                            q_ex = _solve_exact_bag2_mover_moves(single_v, sim_vec, as_ro, o_s, c_s, cands_arr, eg_budget=12000)
                            g_val = max(0.0, float(np.max(q_ex) - q_ex[0]))
                            g_exact[s0 + i] = g_val
                            if exact_gift_cache is not None:
                                exact_gift_cache[rk_key] = g_val

    p_hg = np.exp(log_p0 - log_p0.max()); p_hg /= p_hg.sum()
    log_pr_v14 = log_p0 + log_jac + log_v5_lag
    wt_s = np.empty((8, U), dtype=np.float64)
    for bi in range(8):
        lj = log_pr_v14 + lp_sp[bi]; lz = _lse(lj, axis=0)
        wt_s[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt_s[bi] /= wt_s[bi].sum()
    xb = float(pm.bag_before) / 86.0
    w0_np = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64); w0_np /= w0_np.sum()
    w1_np = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64); w1_np /= w1_np.sum()
    wb = (1.0 - xb) * w0_np + xb * w1_np
    p_v14 = float(wb[0]) * p_hg + (wb[1:, None] * wt_s).sum(axis=0); p_v14 /= p_v14.sum()

    lj_q = log_p0 + log_jac + lp_qwp16
    p_qfull = np.exp(np.clip(lj_q - _lse(lj_q, axis=0), -700.0, 0.0)); p_qfull /= p_qfull.sum()

    return {
        "g_exact": g_exact,
        "g_qnet": g_qnet,
        "g_as": g_as,
        "g_split_q_as": g_split_q_as,
        "g_split_as_ens": g_split_as_ens,
        "p_v14": p_v14,
        "p_qfull": p_qfull,
    }


def _score_v5_exact(
    v5_pol: NeuralRackBeliefPolicy,
    obs_c: Any,
    vp: VecGameEnv,
    prev_bt: np.ndarray,
    pm: PublicOppMove,
    last_score: int,
    hist_arr: np.ndarray,
    uniq_lvs: np.ndarray,
    k_keep: int,
    rng: np.random.Generator,
) -> np.ndarray:
    unseen = obs_c.unseen_counts[0].astype(np.uint8)
    U = int(uniq_lvs.shape[0])
    out_p: dict[str, Any] = {}
    v5_pol.infer(obs_c, vp, prev_bt, pm, int(last_score), hist_arr, rng, out_params=out_p, skip_sampling=True)
    if not out_p or "pi_logits" not in out_p:
        lp = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
        p = np.exp(lp - lp.max()); p /= p.sum()
        return p
    dev = v5_pol.device
    with torch.inference_mode():
        pi_t = out_p["pi_logits"].to(dev).unsqueeze(0).expand(U, -1)
        fk_t = (out_p["f_keep"] * float(out_p["eff_scale"])).to(dev).unsqueeze(0).expand(U, -1, -1, -1)
        u_t = torch.from_numpy(unseen).to(dev).unsqueeze(0).expand(U, -1)
        lk_t = torch.from_numpy(uniq_lvs).to(dev)
        k_t = torch.full((U,), int(k_keep), dtype=torch.long, device=dev)
        lp_v5_t, _ = dp_multiset_log_prob(pi_t, fk_t, u_t, lk_t, k_t, v5_pol.model.log_comb_table)
        lp = lp_v5_t.cpu().numpy().astype(np.float64)
    p = np.exp(lp - lp.max()); p /= p.sum()
    return p


def _replay_to_state(env: VecGameEnv, seed: int, move_history: list[int]) -> tuple[Any, Any]:
    """Deterministically replay `(seed, move_history)` in slot 0 of `env`."""
    env.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
    obs, csr = env.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    live = np.array([1], dtype=np.uint8)
    for ml in move_history:
        obs, csr = env.step_obs_gen_csr(np.array([int(ml)], dtype=np.int32), Policy.NONE, env_mask=live, sort_by_equity=False, sort_moves=False)
    return obs, csr


def _harvest_val_selfplay_positions(
    weights_dir: str,
    n_games: int = 512,
    seed_offset: int = 210000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Play fast batched AS-10L self-play games on VAL_SEED to harvest:
      1. Natural `bag_before == 2 -> bag_after == 1` (1-tile play) positions (Panel A)
      2. Unconditioned `bag_before == 2` pre-move positions (Panel B adversary)
    """
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    device = "cuda:0"
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=8,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    bag2_to_1: list[dict[str, Any]] = []
    pre_bag2: list[dict[str, Any]] = []
    B = 32
    try:
        with VecGameEnv(ctx, batch_size=B, num_threads=4) as env:
            for g0 in range(0, n_games, B):
                nb = min(B, n_games - g0)
                seeds = np.array([VAL_SEED + seed_offset + g0 + i for i in range(B)], dtype=np.uint64)
                env.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                obs, csr = env.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                hists = [{0: PublicHistoryTracker(hist_len=12), 1: PublicHistoryTracker(hist_len=12)} for _ in range(B)]
                move_hists: list[list[int]] = [[] for _ in range(B)]
                prev_bts = [None] * B
                prev_racks = [None] * B
                prev_bags = [86] * B
                prev_scores = [0] * B
                prev_spreads = [0] * B
                captured_pre = [False] * B

                for _ply in range(60):
                    live = np.zeros((B,), dtype=bool); live[:nb] = (obs.game_over[:nb] == 0)
                    if not np.any(live):
                        break
                    for i in range(nb):
                        if not live[i]:
                            continue
                        b_sz = int(obs.bag_size[i])
                        seat = int(obs.player_on_turn[i])
                        prev_bts[i] = obs.board_tiles[i].copy()
                        prev_racks[i] = obs.my_rack[i].copy()
                        prev_bags[i] = b_sz
                        prev_scores[i] = int(obs.my_score[i])
                        prev_spreads[i] = int(obs.my_score[i]) - int(obs.opp_score[i])
                        if b_sz == 2 and not captured_pre[i] and len(pre_bag2) < 32:
                            captured_pre[i] = True
                            pre_bag2.append({
                                "seed": int(seeds[i]),
                                "moves_prev": list(move_hists[i]),
                                "opp_rack_true": obs.my_rack[i].copy(),
                                "board_prev": obs.board_tiles[i].copy(),
                                "hist_arr": hists[i][seat].hist.copy(),
                                "opp_spread_before": prev_spreads[i],
                            })

                    le_p, cl_p, _, _, _ = as_ens.score_top_k(obs, csr, live, top_k=8)
                    acts = np.zeros((B,), dtype=np.int32)
                    pms: list[PublicOppMove | None] = [None] * B
                    mover_before = obs.player_on_turn.copy()
                    for ri, si in enumerate(le_p):
                        i = int(si)
                        ml = int(cl_p[ri, 0])
                        acts[i] = ml
                        lo = int(csr.move_offsets[i])
                        pms[i] = extract_public_opp_move(obs.board_tiles[i], int(obs.bag_size[i]), csr, lo + ml)
                    obs, csr = env.step_obs_gen_csr(acts, Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)

                    for i in range(nb):
                        if not live[i] or pms[i] is None:
                            continue
                        pm = pms[i]
                        moves_before = list(move_hists[i])
                        move_hists[i].append(int(acts[i]))
                        seat_m = int(mover_before[i])
                        sc_after = int(obs.opp_score[i])
                        move_sc = sc_after - prev_scores[i]
                        drawn = min(int(pm.bag_before), int(pm.tiles_played))
                        k_k = max(0, int(obs.opp_rack_size[i]) - drawn) if pm.move_type == 0 else (max(0, 7 - int(pm.tiles_played)) if pm.move_type == 1 else int(obs.opp_rack_size[i]))
                        hists[i][seat_m].push(pm, move_sc, prev_spreads[i], k_k)
                        if obs.game_over[i] == 0 and prev_bags[i] == 2 and int(obs.bag_size[i]) == 1 and pm.move_type == 0 and pm.tiles_played == 1:
                            true_leave = prev_racks[i].astype(np.int32) - pm.placed_counts.astype(np.int32)
                            if int(true_leave.sum()) == 6 and np.all(true_leave >= 0):
                                bag2_to_1.append({
                                    "seed": int(seeds[i]),
                                    "moves_prev": moves_before,
                                    "moves_cur": list(move_hists[i]),
                                    "prev_bt": prev_bts[i].copy(),
                                    "pm": pm,
                                    "last_score": move_sc,
                                    "hist_arr": hists[i][seat_m].hist.copy(),
                                    "true_leave": true_leave.astype(np.uint8),
                                })
                if len(bag2_to_1) >= 48 and len(pre_bag2) >= 24:
                    break
    finally:
        as_ens.close(); ctx.close()
    return bag2_to_1[:48], pre_bag2[:24]


def _panel_a_worker(args_t: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, items = args_t
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    as_ro = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=4,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(18100 + gpu_id)
    out_rows = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=64, num_threads=8) as wv, VecGameEnv(ctx, batch_size=256, num_threads=24) as sim_vec:
            for idx_it, it in enumerate(items):
                obs_c, csr_c = _replay_to_state(va, it["seed"], it["moves_cur"])
                _replay_to_state(vp, it["seed"], it["moves_prev"])
                pm = it["pm"]
                unseen = obs_c.unseen_counts[0].astype(np.uint8)
                k_keep = int(it["true_leave"].sum())

                # Select top-24 candidates via AS-10L
                _, cl_c, _, _, nc_c = as_ens.score_top_k(obs_c, csr_c, np.array([True]), top_k=24)
                n_cand = min(24, int(nc_c[0]))
                if n_cand <= 1:
                    continue
                cand_locals = cl_c[0, :n_cand].astype(np.int32)

                u_letters, M_bag1 = _solve_exact_bag1_matrix(ctx, va, sim_vec, as_ro, obs_c, cand_locals, eg_budget=16000)
                uniq_lvs, M_bar, p_hg, _ = bag1_worlds_to_leave_matrix(M_bag1, u_letters, unseen, k_keep)
                U = int(uniq_lvs.shape[0])
                log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)

                matches = np.flatnonzero(np.all(uniq_lvs == it["true_leave"][None, :], axis=1))
                if matches.size == 0:
                    continue
                idx_true = int(matches[0])

                p_v5 = _score_v5_exact(v5_pol, obs_c, vp, it["prev_bt"], pm, it["last_score"], it["hist_arr"], uniq_lvs, k_keep, rng)
                gv = _eval_racks_gifts_and_v14(
                    ctx=ctx, vp=vp, wv=wv, sim_vec=sim_vec,
                    q_pol=q_pol, as_ens=as_ens, as_ro=as_ro,
                    pm=pm, uniq_lvs=uniq_lvs, unseen=unseen, log_p0=log_p0,
                    prev_v5=None, log_comb_cpu=log_comb_cpu, compute_exact_bag2=True,
                )

                b0 = int(np.argmax(M_bar @ p_hg))
                x0 = np.zeros((n_cand,), dtype=np.float64); x0[b0] = 1.0
                x_v5 = np.zeros_like(x0); x_v5[int(np.argmax(M_bar @ p_v5))] = 1.0
                x_v14 = np.zeros_like(x0); x_v14[int(np.argmax(M_bar @ gv["p_v14"]))] = 1.0
                r_g0 = solve_safe_best_response_lp(M_bar, p_v5, x0, np.zeros(U))
                r_ex = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_exact"])
                r_exp = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_exact"], pure_only=True)
                r_sp = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_split_q_as"])
                r_sp2 = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_split_as_ens"])
                r_qn = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_qnet"])
                r_qf = solve_safe_best_response_lp(M_bar, gv["p_qfull"], x0, gv["g_exact"])
                x_mm, _ = solve_maxmargin_lp(M_bar, x0, gv["g_exact"])

                arms = {
                    "A_unif": x0,
                    "B_v5_uncon": x_v5,
                    "C_v5_safe_g0": r_g0.x,
                    "D_v5_safe_exact_g": r_ex.x,
                    "E_v5_safe_exact_pure": r_exp.x,
                    "F_v5_safe_split_q_as": r_sp.x,
                    "F2_v5_safe_split_as_ens": r_sp2.x,
                    "G_v5_safe_qnet_g": r_qn.x,
                    "H_qfull_safe_exact_g": r_qf.x,
                    "I_v14_uncon": x_v14,
                    "J_maxmargin": x_mm,
                }
                arm_metrics = {}
                for nm, xv in arms.items():
                    w_v, m_v = local_safety_violation(M_bar, xv, x0, gv["g_exact"], p_hg)
                    arm_metrics[nm] = {
                        "wp_true": float(xv @ M_bar[:, idx_true]),
                        "wp_v5": float(xv @ (M_bar @ p_v5)),
                        "wp_unif": float(xv @ (M_bar @ p_hg)),
                        "viol_mean": w_v,
                        "viol_max": m_v,
                        "flipped": bool(np.linalg.norm(xv - x0, ord=1) > 1e-4),
                        "mixed": bool(np.max(xv) < 1.0 - 1e-6),
                    }
                out_rows.append({
                    "seed": it["seed"],
                    "U": U,
                    "safe_cap_exact": r_ex.safe_exploit_capacity,
                    "safe_cap_pure": r_exp.safe_exploit_capacity,
                    "gifts": {
                        "g_exact": gv["g_exact"].tolist(),
                        "g_qnet": gv["g_qnet"].tolist(),
                        "g_as": gv["g_as"].tolist(),
                        "g_split_q_as": gv["g_split_q_as"].tolist(),
                        "g_split_as_ens": gv["g_split_as_ens"].tolist(),
                        "p_hg": p_hg.tolist(),
                    },
                    "arms": arm_metrics,
                })
                if gpu_id == 0:
                    print(f"  [Panel A gpu0] {idx_it+1}/{len(items)} done (U={U})", flush=True)
    finally:
        v5_pol.close(); as_ro.close(); as_ens.close(); ctx.close()
    return out_rows


def _panel_b_adv_worker(args_t: tuple) -> list[dict[str, Any]]:
    """True Pre-Move Zero-Prior Local Best-Response Adversary on `bag_before == 2`."""
    gpu_id, weights_dir, items = args_t
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=16, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    as_ro = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=4,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(18200 + gpu_id)
    pol_names = ("A_unif", "B_v5_uncon", "D_v5_safe_exact_g", "E_v5_safe_exact_pure", "F_v5_safe_split_q_as", "I_v14_uncon")
    out_rows = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=64, num_threads=8) as wv, VecGameEnv(ctx, batch_size=256, num_threads=24) as sim_vec:
            for idx_it, it in enumerate(items):
                obs_p, csr_p = _replay_to_state(vp, it["seed"], it["moves_prev"])
                lo0, hi0 = int(csr_p.move_offsets[0]), int(csr_p.move_offsets[1])
                n_leg = hi0 - lo0
                if n_leg <= 1:
                    continue
                opp_unseen = obs_p.unseen_counts[0].astype(np.uint8)
                if int(opp_unseen.sum()) != 9:
                    continue

                # Score all legal moves for adversary theta_true with QNet + top-16 AS-10L
                _, cl_p, _, _, nc_p = as_ens.score_top_k(obs_p, csr_p, np.array([True]), top_k=16)
                ge2_cands = [int(cl_p[0, k]) for k in range(int(nc_p[0])) if int(csr_p.move_type[lo0 + int(cl_p[0, k])]) == 0 and int(csr_p.tiles_played[lo0 + int(cl_p[0, k])]) >= 2][:10]
                if not ge2_cands:
                    continue
                q_ge2_arr = _solve_exact_bag2_mover_moves(vp, sim_vec, as_ro, obs_p, csr_p, np.asarray(ge2_cands, dtype=np.int32), eg_budget=12000)
                v_opp_ge2 = float(np.max(q_ge2_arr))  # Opponent's exact WP from best >=2-tile move (bag==0, identical for all policies!)

                # Gather 1-tile legal moves (top-3 by score + 3 low-scoring 1-tile fishes/bluffs)
                one_tile_mls = [ml for ml in range(n_leg) if int(csr_p.move_type[lo0 + ml]) == 0 and int(csr_p.tiles_played[lo0 + ml]) == 1]
                if not one_tile_mls:
                    continue
                ot_scores = np.array([int(csr_p.score[lo0 + ml]) for ml in one_tile_mls], dtype=np.int32)
                ord_hi = [one_tile_mls[i] for i in np.argsort(-ot_scores)]
                ord_lo = [one_tile_mls[i] for i in np.argsort(ot_scores)]
                cand_a1 = []
                for ml in ord_hi[:3] + ord_lo[:3]:
                    if ml not in cand_a1:
                        cand_a1.append(ml)

                # Enumerate all unordered bag pairs {t0, t1} from opp_unseen (each defines our rack H!)
                nz = np.flatnonzero(opp_unseen > 0)
                pairs_h = []
                for i_a, a_t in enumerate(nz):
                    ca = int(opp_unseen[a_t])
                    if ca >= 2:
                        pairs_h.append((int(a_t), int(a_t), ca * (ca - 1) / 72.0))
                    for b_t in nz[i_a + 1 :]:
                        cb = int(opp_unseen[b_t])
                        pairs_h.append((int(a_t), int(b_t), ca * cb / 36.0))

                # Evaluate opponent's expected WP against EACH policy for every 1-tile action a1
                opp_wp_by_pol_a: dict[str, list[float]] = {pn: [] for pn in pol_names}
                for a_ml in cand_a1:
                    pm = extract_public_opp_move(obs_p.board_tiles[0], 2, csr_p, lo0 + a_ml)
                    a_score = int(csr_p.score[lo0 + a_ml])
                    true_leave = obs_p.my_rack[0].astype(np.int32) - pm.placed_counts.astype(np.int32)
                    if int(true_leave.sum()) != 6 or np.any(true_leave < 0):
                        continue
                    true_leave_u8 = true_leave.astype(np.uint8)
                    # Exact gift cache shared across all H for this (s_prev, a_ml)!
                    h_tr = PublicHistoryTracker(hist_len=12)
                    h_tr.hist[:] = it["hist_arr"]
                    h_tr.push(pm, a_score, it["opp_spread_before"], 6)
                    hist_after_a = h_tr.hist.copy()
                    gift_cache: dict[bytes, float] = {}
                    our_wp_sum = {pn: 0.0 for pn in pol_names}
                    w_tot = 0.0

                    for t0, t1, w_pair in pairs_h:
                        # Fork vp with bag=(t0, t1) and play a_ml -> lands in our turn with rack H = opp_unseen - {t0, t1} and bag==1 (t1)!
                        # Note: our information set (s_prev, a_ml, H) is IDENTICAL for (t0, t1) and (t1, t0)!
                        # We evaluate our policy ONCE on H, then average exact bag==1 outcomes over {t1 in bag, t0 in bag}.
                        obs_h, csr_h = va.fork_bag2_exact_csr(
                            vp, np.array([0], dtype=np.int32), np.array([a_ml], dtype=np.int32),
                            np.array([t0], dtype=np.uint8), np.array([t1], dtype=np.uint8),
                            sort_by_equity=False, sort_moves=False,
                        )
                        if obs_h.game_over[0] != 0:
                            s0, s1 = va.get_scores()
                            rm = int(obs_p.player_on_turn[0])
                            opp_sp = (s0[0] - s1[0]) if rm == 0 else (s1[0] - s0[0])
                            ow = 1.0 - ((1.0 if opp_sp > 0 else (0.5 if opp_sp == 0 else 0.0)))
                            for pn in pol_names:
                                our_wp_sum[pn] += w_pair * ow
                            w_tot += w_pair
                            continue

                        unseen_h = obs_h.unseen_counts[0].astype(np.uint8)
                        _, cl_h, _, _, nc_h = as_ens.score_top_k(obs_h, csr_h, np.array([True]), top_k=16)
                        n_c = min(16, int(nc_h[0]))
                        if n_c <= 0:
                            continue
                        cand_h = cl_h[0, :n_c].astype(np.int32)
                        u_let, M_bag1 = _solve_exact_bag1_matrix(ctx, va, sim_vec, as_ro, obs_h, cand_h, eg_budget=12000)
                        uniq_lvs, M_bar, p_hg, _ = bag1_worlds_to_leave_matrix(M_bag1, u_let, unseen_h, 6)
                        log_p0 = log_hypergeom_leaves(uniq_lvs, unseen_h, 6)

                        # True leave index for our realized payoff (averaging 50/50 over t0 vs t1 drawn!)
                        # Notice M_bar[:, idx_true] ALREADY averages 50/50 over {t0, t1} because unseen_h - true_leave == {t0, t1}!
                        mt = np.flatnonzero(np.all(uniq_lvs == true_leave_u8[None, :], axis=1))
                        if mt.size == 0:
                            continue
                        idx_t = int(mt[0])

                        p_v5 = _score_v5_exact(v5_pol, obs_h, vp, it["board_prev"], pm, a_score, hist_after_a, uniq_lvs, 6, rng)
                        gv = _eval_racks_gifts_and_v14(
                            ctx=ctx, vp=vp, wv=wv, sim_vec=sim_vec,
                            q_pol=q_pol, as_ens=as_ens, as_ro=as_ro,
                            pm=pm, uniq_lvs=uniq_lvs, unseen=unseen_h, log_p0=log_p0,
                            prev_v5=None, log_comb_cpu=log_comb_cpu, compute_exact_bag2=True,
                            exact_gift_cache=gift_cache,
                        )
                        b0 = int(np.argmax(M_bar @ p_hg))
                        x0 = np.zeros((n_c,), dtype=np.float64); x0[b0] = 1.0
                        xv5 = np.zeros_like(x0); xv5[int(np.argmax(M_bar @ p_v5))] = 1.0
                        xv14 = np.zeros_like(x0); xv14[int(np.argmax(M_bar @ gv["p_v14"]))] = 1.0
                        r_ex = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_exact"])
                        r_exp = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_exact"], pure_only=True)
                        r_sp = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_split_q_as"])

                        xs = {
                            "A_unif": x0,
                            "B_v5_uncon": xv5,
                            "D_v5_safe_exact_g": r_ex.x,
                            "E_v5_safe_exact_pure": r_exp.x,
                            "F_v5_safe_split_q_as": r_sp.x,
                            "I_v14_uncon": xv14,
                        }
                        for pn, xv in xs.items():
                            our_wp_sum[pn] += w_pair * float(xv @ M_bar[:, idx_t])
                        w_tot += w_pair

                    if w_tot > 0.5:
                        for pn in pol_names:
                            opp_wp_by_pol_a[pn].append(1.0 - (our_wp_sum[pn] / w_tot))

                if not opp_wp_by_pol_a["A_unif"]:
                    continue
                v_br = {pn: max(v_opp_ge2, max(opp_wp_by_pol_a[pn])) for pn in pol_names}
                out_rows.append({
                    "seed": it["seed"],
                    "v_opp_ge2": v_opp_ge2,
                    "n_a1": len(opp_wp_by_pol_a["A_unif"]),
                    "v_br": v_br,
                    "max_a1_gain_over_unif": {
                        pn: float(max(a - b for a, b in zip(opp_wp_by_pol_a[pn], opp_wp_by_pol_a["A_unif"])))
                        for pn in pol_names
                    },
                })
                if gpu_id == 0:
                    print(f"  [Panel B gpu0] {idx_it+1}/{len(items)} done (n_a1={len(opp_wp_by_pol_a['A_unif'])})", flush=True)
    finally:
        v5_pol.close(); as_ro.close(); as_ens.close(); ctx.close()
    return out_rows


def _panel_c_human_worker(args_t: tuple) -> list[dict[str, Any]]:
    """Read-only true-rack exact `bag == 1` WP across expert human NWL games (ZERO tuning!)."""
    gpu_id, weights_dir, gcg_paths = args_t
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    as_ro = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=4,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(18300 + gpu_id)
    out_rows = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=64, num_threads=8) as wv, VecGameEnv(ctx, batch_size=256, num_threads=24) as sim_vec:
            for gp in gcg_paths:
                p_gcg = Path(gp)
                lines = p_gcg.read_text(errors="ignore").splitlines()
                move_lines = [i for i, l in enumerate(lines) if l.startswith(">")]
                prev_v5_by_seat: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                for m_idx in range(1, len(move_lines)):
                    ln_cur = lines[move_lines[m_idx]]
                    parts = ln_cur.split()
                    if len(parts) < 4:
                        continue
                    my_rack_str = parts[1]
                    prefix = "\n".join(lines[: move_lines[m_idx]])
                    try:
                        payload = redact_gcg_to_public_payload(prefix, my_rack_str)
                        pub = reconstruct_public_state(payload, hist_len=12)
                    except Exception:
                        continue
                    if pub.last_public_opp_move is None or pub.prev_opp_cgp is None:
                        continue
                    pm = pub.last_public_opp_move
                    va.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
                    obs_c, csr_c = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    vp.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)
                    vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    seat_opp = 1 - int(obs_c.player_on_turn[0])
                    bag_a = int(obs_c.bag_size[0])
                    if bag_a == 1 and pm.move_type == 0 and pm.placed_counts is not None:
                        # True opponent rack before their move is on line move_lines[m_idx - 1]
                        prev_parts = lines[move_lines[m_idx - 1]].split()
                        if len(prev_parts) >= 2:
                            opp_prev_rk = rack_str_to_counts(prev_parts[1])
                            true_lv = opp_prev_rk.astype(np.int32) - pm.placed_counts.astype(np.int32)
                            k_keep = int(true_lv.sum())
                            unseen = obs_c.unseen_counts[0].astype(np.uint8)
                            if k_keep >= 1 and np.all(true_lv >= 0) and np.all(true_lv <= unseen) and int(unseen.sum()) == 8:
                                _, cl_c, _, _, nc_c = as_ens.score_top_k(obs_c, csr_c, np.array([True]), top_k=24)
                                n_c = min(24, int(nc_c[0]))
                                if n_c >= 2:
                                    cand_l = cl_c[0, :n_c].astype(np.int32)
                                    u_let, M_bag1 = _solve_exact_bag1_matrix(ctx, va, sim_vec, as_ro, obs_c, cand_l, eg_budget=16000)
                                    uniq_lvs, M_bar, p_hg, _ = bag1_worlds_to_leave_matrix(M_bag1, u_let, unseen, k_keep)
                                    mt = np.flatnonzero(np.all(uniq_lvs == true_lv.astype(np.uint8)[None, :], axis=1))
                                    if mt.size > 0:
                                        idx_t = int(mt[0])
                                        log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
                                        p_v5 = _score_v5_exact(v5_pol, obs_c, vp, pub.prev_opp_board_tiles, pm, int(pub.last_opp_score), pub.opp_hist_array, uniq_lvs, k_keep, rng)
                                        gv = _eval_racks_gifts_and_v14(
                                            ctx=ctx, vp=vp, wv=wv, sim_vec=sim_vec,
                                            q_pol=q_pol, as_ens=as_ens, as_ro=as_ro,
                                            pm=pm, uniq_lvs=uniq_lvs, unseen=unseen, log_p0=log_p0,
                                            prev_v5=prev_v5_by_seat[seat_opp], log_comb_cpu=log_comb_cpu,
                                            compute_exact_bag2=(int(pm.bag_before) == 2),
                                        )
                                        b0 = int(np.argmax(M_bar @ p_hg))
                                        x0 = np.zeros((n_c,), dtype=np.float64); x0[b0] = 1.0
                                        xv5 = np.zeros_like(x0); xv5[int(np.argmax(M_bar @ p_v5))] = 1.0
                                        xv14 = np.zeros_like(x0); xv14[int(np.argmax(M_bar @ gv["p_v14"]))] = 1.0
                                        r_sp = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_split_q_as"])
                                        r_spp = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_split_q_as"], pure_only=True)
                                        r_qn = solve_safe_best_response_lp(M_bar, p_v5, x0, gv["g_qnet"])
                                        r_qf = solve_safe_best_response_lp(M_bar, gv["p_qfull"], x0, gv["g_split_q_as"])
                                        out_rows.append({
                                            "game": p_gcg.name,
                                            "bag_before": int(pm.bag_before),
                                            "k_keep": k_keep,
                                            "wp_unif": float(x0 @ M_bar[:, idx_t]),
                                            "wp_v5_uncon": float(xv5 @ M_bar[:, idx_t]),
                                            "wp_v5_safe_split": float(r_sp.x @ M_bar[:, idx_t]),
                                            "wp_v5_safe_split_pure": float(r_spp.x @ M_bar[:, idx_t]),
                                            "wp_v5_safe_qnet": float(r_qn.x @ M_bar[:, idx_t]),
                                            "wp_qfull_safe_split": float(r_qf.x @ M_bar[:, idx_t]),
                                            "wp_v14_uncon": float(xv14 @ M_bar[:, idx_t]),
                                        })
                    # Track lagged v5 for v1.4 parity
                    if bag_a >= 1:
                        v5_p: dict[str, Any] = {}
                        v5_pol.infer(obs_c, vp, pub.prev_opp_board_tiles, pm, int(pub.last_opp_score), pub.opp_hist_array, rng, out_params=v5_p, skip_sampling=True)
                        if pm.move_type == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                            prev_v5_by_seat[seat_opp] = {
                                "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                "f_logits": (v5_p["f_keep"].detach().cpu().float() * float(v5_p["eff_scale"])).unsqueeze(0),
                                "k_keep": int(v5_p["k_keep"]),
                                "eps": 0.1102,
                                "u_after": obs_c.unseen_counts[0].copy(),
                            }
                        else:
                            prev_v5_by_seat[seat_opp] = None
    finally:
        v5_pol.close(); as_ro.close(); as_ens.close(); ctx.close()
    return out_rows


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    n_gpus = min(8, torch.cuda.device_count())
    ctx_mp = mp.get_context("spawn")

    print("[R18 Step 1b] Harvesting VAL self-play bag_before==2 positions...", flush=True)
    bag2_to_1, pre_bag2 = _harvest_val_selfplay_positions(weights_dir, n_games=768, seed_offset=210000)
    print(f"  Harvested {len(bag2_to_1)} natural bag2->bag1 turns and {len(pre_bag2)} unconditioned bag2 pre-move positions in {time.time()-t0:.1f}s.", flush=True)

    # Panel A
    t_a = time.time()
    with ctx_mp.Pool(n_gpus) as pool:
        res_a = pool.map(_panel_a_worker, [(g, weights_dir, bag2_to_1[g::n_gpus]) for g in range(n_gpus)])
    rows_a = [r for sub in res_a for r in sub]
    print(f"\n=== PANEL A: Exact bag2->bag1 Gift Calibration & 10-Arm Safe-LP (n={len(rows_a)}, {time.time()-t_a:.1f}s) ===", flush=True)

    # Gift calibration across all (position, leave) pairs
    g_ex_all = np.concatenate([np.asarray(r["gifts"]["g_exact"]) for r in rows_a])
    w_all = np.concatenate([np.asarray(r["gifts"]["p_hg"]) for r in rows_a])
    w_all /= w_all.sum()
    gift_cal = {}
    for gname in ("g_qnet", "g_as", "g_split_q_as", "g_split_as_ens"):
        gh = np.concatenate([np.asarray(r["gifts"][gname]) for r in rows_a])
        diff = gh - g_ex_all
        corr = float(np.corrcoef(gh, g_ex_all)[0, 1]) if g_ex_all.std() > 1e-9 else 0.0
        gift_cal[gname] = {
            "mean_est_pct": round(100.0 * float(w_all @ gh), 2),
            "mean_exact_pct": round(100.0 * float(w_all @ g_ex_all), 2),
            "bias_pct": round(100.0 * float(w_all @ diff), 2),
            "mae_pct": round(100.0 * float(w_all @ np.abs(diff)), 2),
            "pearson_r": round(corr, 4),
            "unsafe_over_2pct": round(100.0 * float(w_all @ (diff > 0.02)), 2),
            "unsafe_over_5pct": round(100.0 * float(w_all @ (diff > 0.05)), 2),
            "max_over_pct": round(100.0 * float(np.max(diff)), 2),
        }
        print(f"  {gname:16s}: mean={gift_cal[gname]['mean_est_pct']:5.2f}% vs exact={gift_cal[gname]['mean_exact_pct']:5.2f}% | bias={gift_cal[gname]['bias_pct']:+5.2f}% MAE={gift_cal[gname]['mae_pct']:4.2f}% r={corr:.3f} | over>2%={gift_cal[gname]['unsafe_over_2pct']:4.1f}% over>5%={gift_cal[gname]['unsafe_over_5pct']:4.1f}%", flush=True)

    arm_summary_a = {}
    arm_names = list(rows_a[0]["arms"].keys())
    print("\n  10-Arm Exact bag2->bag1 Results:", flush=True)
    for nm in arm_names:
        wt = np.array([r["arms"][nm]["wp_true"] for r in rows_a])
        wu = np.array([r["arms"]["A_unif"]["wp_true"] for r in rows_a])
        dw = (wt - wu) * 1e4
        vm = np.array([r["arms"][nm]["viol_mean"] for r in rows_a]) * 1e4
        vx = np.array([r["arms"][nm]["viol_max"] for r in rows_a]) * 1e4
        fl = 100.0 * float(np.mean([r["arms"][nm]["flipped"] for r in rows_a]))
        mx = 100.0 * float(np.mean([r["arms"][nm]["mixed"] for r in rows_a]))
        se = float(dw.std(ddof=1) / math.sqrt(len(dw))) if len(dw) > 1 else 0.0
        arm_summary_a[nm] = {
            "delta_true_bps": round(float(dw.mean()), 2),
            "delta_ci95_bps": round(1.96 * se, 2),
            "viol_mean_bps": round(float(vm.mean()), 2),
            "viol_Dmax_bps": round(float(vx.max()), 2),
            "flip_pct": round(fl, 1),
            "mixed_pct": round(mx, 1),
        }
        print(f"  {nm:24s}: dWP_true={dw.mean():+6.1f}±{1.96*se:5.1f}bp | viol_mean={vm.mean():5.2f}bp D_max={vx.max():6.1f}bp | flip={fl:4.1f}% mix={mx:4.1f}%", flush=True)

    cap_ex = 1e4 * float(np.mean([r["safe_cap_exact"] for r in rows_a]))
    cap_pu = 1e4 * float(np.mean([r["safe_cap_pure"] for r in rows_a]))
    print(f"  Safe Exploitation Capacity (v5 objective): mixed={cap_ex:.1f} bps/turn | pure={cap_pu:.1f} bps/turn", flush=True)

    # Panel B: True Pre-Move Local Best-Response Adversary
    t_b = time.time()
    print(f"\n[R18 Step 1b] Running Panel B: Pre-Move Local Best-Response Adversary ({len(pre_bag2)} positions)...", flush=True)
    with ctx_mp.Pool(n_gpus) as pool:
        res_b = pool.map(_panel_b_adv_worker, [(g, weights_dir, pre_bag2[g::n_gpus]) for g in range(n_gpus)])
    rows_b = [r for sub in res_b for r in sub]
    print(f"=== PANEL B: Zero-Prior Pre-Move Local Best-Response Adversary (n={len(rows_b)}, {time.time()-t_b:.1f}s) ===", flush=True)
    adv_summary = {}
    if rows_b:
        for pn in rows_b[0]["v_br"]:
            d_br = np.array([(r["v_br"][pn] - r["v_br"]["A_unif"]) * 1e4 for r in rows_b])
            d_max = float(np.max(np.maximum(d_br, 0.0)))
            a1_max = float(np.max([r["max_a1_gain_over_unif"][pn] * 1e4 for r in rows_b]))
            adv_summary[pn] = {
                "delta_BR_bps": round(float(d_br.mean()), 2),
                "D_max_bps": round(d_max, 2),
                "max_single_a1_gain_bps": round(a1_max, 2),
                "n_exploited_gt1bp": int(np.sum(d_br > 1.0)),
            }
            print(f"  {pn:24s}: Delta_BR={d_br.mean():+6.2f}bp | D_max={d_max:6.2f}bp | max_a1_gain={a1_max:+6.1f}bp | n_expl(>1bp)={adv_summary[pn]['n_exploited_gt1bp']}/{len(rows_b)}", flush=True)

    # Panel C: Read-Only Expert Human bag == 1 True-Rack WP
    t_c = time.time()
    human_dir = Path("artifacts/tmp/elbbarcs/rawdata/gcg")
    # Collect the 138 NWL/OTCWL games used in R14-R16 (read-only evaluation!)
    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    sealed_set = set(g2b_rep["human_sealed_test_files"])
    all_nwl_gcgs = sorted([str(p) for p in human_dir.glob("*.gcg") if p.name.startswith(("OTCWL", "TWL", "NWL")) or p.name in sealed_set])[:160]
    print(f"\n[R18 Step 1b] Running Panel C: Read-Only Human bag==1 True-Rack WP ({len(all_nwl_gcgs)} GCG files)...", flush=True)
    with ctx_mp.Pool(n_gpus) as pool:
        res_c = pool.map(_panel_c_human_worker, [(g, weights_dir, all_nwl_gcgs[g::n_gpus]) for g in range(n_gpus)])
    rows_c = [r for sub in res_c for r in sub]
    print(f"=== PANEL C: Read-Only Expert Human bag==1 True-Rack WP (n={len(rows_c)} turns, {time.time()-t_c:.1f}s) ===", flush=True)
    hum_summary = {}
    if rows_c:
        wu = np.array([r["wp_unif"] for r in rows_c])
        for k in ("wp_v5_uncon", "wp_v5_safe_split", "wp_v5_safe_split_pure", "wp_v5_safe_qnet", "wp_qfull_safe_split", "wp_v14_uncon"):
            wk = np.array([r[k] for r in rows_c])
            dw = (wk - wu) * 1e4
            se = float(dw.std(ddof=1) / math.sqrt(len(dw))) if len(dw) > 1 else 0.0
            hum_summary[k] = {
                "delta_vs_unif_bps": round(float(dw.mean()), 2),
                "ci95_bps": round(1.96 * se, 2),
                "worst_loss_bps": round(float(dw.min()), 1),
                "n_blunders_lt_m500bp": int(np.sum(dw < -500.0)),
            }
            print(f"  {k:24s}: dWP={dw.mean():+6.1f}±{1.96*se:5.1f}bp | worst={dw.min():+7.1f}bp | blunders(<-5%)={hum_summary[k]['n_blunders_lt_m500bp']}", flush=True)

    out_p = Path("runs/r18-step1-exact-diag/bag12_exact_and_adv.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "n_panel_a": len(rows_a),
        "n_panel_b": len(rows_b),
        "n_panel_c": len(rows_c),
        "gift_calibration": gift_cal,
        "panel_a_arms": arm_summary_a,
        "safe_cap_exact_bps": round(cap_ex, 2),
        "safe_cap_pure_bps": round(cap_pu, 2),
        "panel_b_adversary": adv_summary,
        "panel_c_human_readonly": hum_summary,
    }, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
