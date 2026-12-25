#!/usr/bin/env python3
"""Rung 18 Step 2c — Astra 6.3's Exact Joint Hidden-Rack (H | T) Test & True Pre-Move Local Best-Response Adversary.

Tests Astra 6.3's central game-theoretic hypothesis on exact `bag_before == 2`:
  - Opponent holds pre-move rack `T` (7 tiles), does NOT know our rack `H` (7 of 9 remaining tiles -> <=36 pairs).
  - Evaluates BOTH:
      1. True non-clairvoyant Local Best-Response Adversary across `N = 24` unconditioned `bag_before == 2` positions:
         Adversary integrates over ALL <=36 consistent `(H, bag)` worlds and compares its best >=2-tile bag-emptying
         move vs 6 candidate 1-tile plays (3 high-score + 3 low-score fishes/bluffs) against:
           - `A_unif` (blueprint x0)
           - `B_v5_uncon` (clean Belief v5 at H_t, eps=0)
           - `B_sp_bma9` (0-param 9-comp Spread BMA, beta=0 included)
           - `B_th_bma` (0-param Trembling-Hand Spread BMA)
           - `I_v14_uncon` (frozen v1.4 C1_proper)
      2. Exact Joint-H Information-Set Safe LP on every `(s_prev, T, a_1)` where inference changes >=1 of the <=36 racks H:
         Compares per-H worst-case loss vs H-averaged information-set loss `E_{H|T}[d_H(T)]` vs exact `g_exact(T, a)`,
         and solves the exact Joint-H LP across ALL <=36 hidden racks `H | T` simultaneously:
           max_{x_H}  sum_H P(H|T) EV_inf(x_H)   s.t.   sum_H P(H|T) M_bar_H[x_H, L_true] >= sum_H P(H|T) M_bar_H[x0(H), L_true] - g_exact(T, a)
         measuring EXACTLY how much Safe Exploitation Capacity returns when our hidden rack H is integrated out!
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
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r16_crab2_prior_lik_diag import _lse  # noqa: E402
from r18_step1b_bag12_exact_and_adv import (  # noqa: E402
    _harvest_val_selfplay_positions,
    _replay_to_state,
    _score_v5_exact,
    _solve_exact_bag1_matrix,
    _solve_exact_bag2_mover_moves,
)

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import _board_to_cgp_rows  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.safe_subgame import bag1_worlds_to_leave_matrix, log_rack_leave_jacobian  # noqa: E402

_ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BETAS_SP8 = tuple(DEFAULT_SPREAD_Q_BETA_GRID)
LAMS_TH = (0.0, 0.0625, 0.25, 0.5)


def _counts_to_rack_str(cnt: np.ndarray) -> str:
    return "".join(_ALPHA[i] * int(cnt[i]) for i in range(ALPHABET_SIZE) if int(cnt[i]) > 0)


def _build_two_rack_cgp(obs_p: Any, mover_rk: np.ndarray, other_rk: np.ndarray) -> str:
    bt = obs_p.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
    bb = obs_p.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
    bstr = _board_to_cgp_rows(bt, bb)
    r_m = _counts_to_rack_str(mover_rk)
    r_o = _counts_to_rack_str(other_rk)
    sm = int(obs_p.my_score[0])
    so = int(obs_p.opp_score[0])
    cs = int(obs_p.consecutive_scoreless[0])
    return f"{bstr} {r_m}/{r_o} {sm}/{so} {cs} lex NWL23;"


def _score_posteriors_on_leaves(
    *,
    vp_h: VecGameEnv,
    wv: VecGameEnv,
    q_pol: NeuralQPolicy,
    pm: Any,
    uniq_lvs: np.ndarray,
    log_p0: np.ndarray,
    p_hg: np.ndarray,
) -> dict[str, np.ndarray]:
    U = int(uniq_lvs.shape[0])
    placed = pm.placed_counts.astype(np.uint8)
    racks = uniq_lvs + placed[None, :]
    log_jac = log_rack_leave_jacobian(uniq_lvs, placed)
    lp_sp8 = np.full((8, U), -1e9, dtype=np.float64)
    lp_b0 = np.full((U,), -1e9, dtype=np.float64)

    B_w = int(wv.batch_size)
    for s0 in range(0, U, B_w):
        s1 = min(s0 + B_w, U); nu = s1 - s0
        src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
        oi, ci = wv.fork_set_mover_rack_csr(vp_h, src, rp, sort_by_equity=False, sort_moves=False)
        with torch.inference_mode():
            _, _, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(B_w, dtype=np.int32), use_coarse_filter=False)
        sp_np = q_sp_t.cpu().numpy().astype(np.float64)
        for i in range(nu):
            lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
            if hi_i <= lo_i:
                continue
            ml = _match_placement_in_csr(ci, lo_i, hi_i, pm)
            if ml < 0:
                continue
            lp_b0[s0 + i] = -math.log(float(hi_i - lo_i))
            ss = sp_np[lo_i:hi_i]; ms = float(ss.max()); ds = ss - ms; as_ = float(ss[ml]) - ms
            for bi, b in enumerate(BETAS_SP8):
                lp_sp8[bi, s0 + i] = b * as_ - float(np.log(np.sum(np.exp(np.clip(b * ds, -700.0, 0.0)))))

    log_pr = log_p0 + log_jac
    log_zp = _lse(log_pr, axis=0)

    # 1. sp_bma9 (beta=0 + 8 spread betas)
    lp9 = np.vstack([lp_b0[None, :], lp_sp8])
    ev9 = np.empty(9); wt9 = np.empty((9, U))
    for k in range(9):
        lj = log_pr + lp9[k]; lz = _lse(lj, axis=0); ev9[k] = lz - log_zp
        wt9[k] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt9[k] /= wt9[k].sum()
    wm9 = np.exp(ev9 - _lse(ev9, axis=0)); wm9 /= wm9.sum()
    p_sp9 = (wm9[:, None] * wt9).sum(axis=0); p_sp9 /= p_sp9.sum()

    # 2. th_bma (trembling-hand BMA)
    th_rows = [lp_b0[None, :]]
    for lam in LAMS_TH:
        if lam <= 0.0:
            th_rows.append(lp_sp8)
        else:
            th_rows.append(np.logaddexp(math.log(1.0 - lam) + lp_sp8, math.log(lam) + lp_b0[None, :]))
    lp_th = np.vstack(th_rows)
    Kth = lp_th.shape[0]
    evt = np.empty(Kth); wtt = np.empty((Kth, U))
    for k in range(Kth):
        lj = log_pr + lp_th[k]; lz = _lse(lj, axis=0); evt[k] = lz - log_zp
        wtt[k] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wtt[k] /= wtt[k].sum()
    wmt = np.exp(evt - _lse(evt, axis=0)); wmt /= wmt.sum()
    p_th = (wmt[:, None] * wtt).sum(axis=0); p_th /= p_th.sum()

    # 3. v1.4 C1_proper
    xb = float(pm.bag_before) / 86.0
    w0 = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64); w0 /= w0.sum()
    w1 = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64); w1 /= w1.sum()
    wb = (1.0 - xb) * w0 + xb * w1
    p_v14 = float(wb[0]) * p_hg + (wb[1:, None] * wt9[1:]).sum(axis=0); p_v14 /= p_v14.sum()

    return {"p_sp9": p_sp9, "p_th": p_th, "p_v14": p_v14}


def _solve_joint_h_lp(
    weights_h: list[float],
    ev_inf_list: list[np.ndarray],
    m_true_list: list[np.ndarray],
    x0_idx_list: list[int],
    g_exact_t: float,
) -> tuple[float, float, float]:
    """Solve Astra's exact Joint-H Information-Set Safe LP across all <=36 racks H | T!

    Returns `(uncon_gain_bps, joint_h_safe_gain_bps, per_h_safe_gain_bps)`.
    """
    wh = np.asarray(weights_h, dtype=np.float64)
    wh /= wh.sum()
    n_h = len(weights_h)
    uncon_gain = 0.0
    per_h_gain = 0.0

    # Variables: concatenation of x_H for each H = 0..n_h-1
    offsets = []
    tot_vars = 0
    for ev in ev_inf_list:
        offsets.append(tot_vars)
        tot_vars += int(ev.size)

    c = np.zeros(tot_vars, dtype=np.float64)
    a_ub_row = np.zeros(tot_vars, dtype=np.float64)
    bp_m_sum = 0.0
    bp_ev_sum = 0.0

    for h_i in range(n_h):
        w = float(wh[h_i])
        ev = ev_inf_list[h_i]
        mt = m_true_list[h_i]
        b0 = int(x0_idx_list[h_i])
        m0 = float(mt[b0])
        ev0 = float(ev[b0])
        bp_m_sum += w * m0
        bp_ev_sum += w * ev0
        uncon_gain += w * max(0.0, float(np.max(ev) - ev0))

        # Per-H LP for single constraint mt[x] >= m0 - g_exact_t
        st = offsets[h_i]; nm = ev.size
        c[st : st + nm] = -w * ev
        a_ub_row[st : st + nm] = -w * mt
        res_1 = linprog(
            c=-ev,
            A_ub=-mt[None, :],
            b_ub=np.array([-(m0 - g_exact_t)]),
            A_eq=np.ones((1, nm)),
            b_eq=np.array([1.0]),
            bounds=(0.0, 1.0),
            method="highs",
        )
        if res_1.success and res_1.x is not None:
            per_h_gain += w * max(0.0, float(res_1.x @ ev - ev0))

    # Joint-H LP: max sum_H w_H (ev_H . x_H)  s.t.  sum_H w_H (mt_H . x_H) >= bp_m_sum - g_exact_t,  sum x_H = 1
    from scipy import sparse
    rows_eq = []
    cols_eq = []
    for h_i in range(n_h):
        st = offsets[h_i]; nm = ev_inf_list[h_i].size
        rows_eq.extend([h_i] * nm)
        cols_eq.extend(range(st, st + nm))
    A_eq = sparse.csc_matrix((np.ones(len(rows_eq)), (rows_eq, cols_eq)), shape=(n_h, tot_vars))
    b_eq = np.ones(n_h, dtype=np.float64)
    res_j = linprog(
        c=c,
        A_ub=a_ub_row[None, :],
        b_ub=np.array([-(bp_m_sum - g_exact_t)]),
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if res_j.success and res_j.x is not None:
        joint_gain = max(0.0, float(-res_j.fun - bp_ev_sum))
    else:
        joint_gain = per_h_gain
    return 1e4 * uncon_gain, 1e4 * joint_gain, 1e4 * per_h_gain


def _worker(args_t: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, items = args_t
    os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"; torch.cuda.set_device(gpu_id)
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
    rng = np.random.default_rng(18950 + gpu_id)
    pol_names = ("A_unif", "B_v5_uncon", "B_sp_bma9", "B_th_bma", "I_v14_uncon")
    out_rows = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp_h, VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=64, num_threads=8) as wv, VecGameEnv(ctx, batch_size=256, num_threads=24) as sim_vec:
            for idx_it, it in enumerate(items):
                obs_p, csr_p = _replay_to_state(vp, it["seed"], it["moves_prev"])
                lo0, hi0 = int(csr_p.move_offsets[0]), int(csr_p.move_offsets[1])
                n_leg = hi0 - lo0
                opp_unseen = obs_p.unseen_counts[0].astype(np.uint8)
                theta_rk = obs_p.my_rack[0].astype(np.uint8)
                if n_leg <= 1 or int(opp_unseen.sum()) != 9:
                    continue

                # Opponent's best >=2-tile move (bag==0 exact, identical across all policies!)
                _, cl_p, _, _, nc_p = as_ens.score_top_k(obs_p, csr_p, np.array([True]), top_k=16)
                ge2_cands = [int(cl_p[0, k]) for k in range(int(nc_p[0])) if int(csr_p.move_type[lo0 + int(cl_p[0, k])]) == 0 and int(csr_p.tiles_played[lo0 + int(cl_p[0, k])]) >= 2][:10]
                if not ge2_cands:
                    continue
                q_ge2 = _solve_exact_bag2_mover_moves(vp, sim_vec, as_ro, obs_p, csr_p, np.asarray(ge2_cands, dtype=np.int32), eg_budget=12000)
                v_opp_ge2 = float(np.max(q_ge2))

                # Candidate 1-tile plays (3 highest-score + 3 lowest-score fishes/bluffs)
                one_mls = [ml for ml in range(n_leg) if int(csr_p.move_type[lo0 + ml]) == 0 and int(csr_p.tiles_played[lo0 + ml]) == 1]
                if not one_mls:
                    continue
                sc1 = np.array([int(csr_p.score[lo0 + ml]) for ml in one_mls], dtype=np.int32)
                cand_a1 = []
                for ml in [one_mls[i] for i in np.argsort(-sc1)][:3] + [one_mls[i] for i in np.argsort(sc1)][:3]:
                    if ml not in cand_a1:
                        cand_a1.append(ml)

                # All unordered bag pairs {t0, t1} from opp_unseen (each uniquely determines our rack H!)
                nz = np.flatnonzero(opp_unseen > 0)
                pairs_h = []
                for i_a, a_t in enumerate(nz):
                    ca = int(opp_unseen[a_t])
                    if ca >= 2:
                        pairs_h.append((int(a_t), int(a_t), ca * (ca - 1) / 72.0))
                    for b_t in nz[i_a + 1 :]:
                        cb = int(opp_unseen[b_t])
                        pairs_h.append((int(a_t), int(b_t), ca * cb / 36.0))

                opp_wp_by_pol: dict[str, list[float]] = {pn: [] for pn in pol_names}
                joint_h_records = []

                for a_ml in cand_a1:
                    pm = extract_public_opp_move(obs_p.board_tiles[0], 2, csr_p, lo0 + a_ml)
                    a_score = int(csr_p.score[lo0 + a_ml])
                    true_lv = theta_rk.astype(np.int32) - pm.placed_counts.astype(np.int32)
                    if int(true_lv.sum()) != 6 or np.any(true_lv < 0):
                        continue
                    true_lv_u8 = true_lv.astype(np.uint8)
                    h_tr = PublicHistoryTracker(hist_len=12)
                    h_tr.hist[:] = it["hist_arr"]
                    h_tr.push(pm, a_score, it["opp_spread_before"], 6)
                    hist_after_a = h_tr.hist.copy()

                    our_wp_sum = {pn: 0.0 for pn in pol_names}
                    per_h_max_loss = {pn: 0.0 for pn in pol_names}
                    w_tot = 0.0
                    # For Joint-H LP
                    jh_w, jh_ev_sp9, jh_mt, jh_b0 = [], [], [], []

                    for t0, t1, w_pair in pairs_h:
                        # Construct exact our rack H = opp_unseen - {t0, t1}
                        h_rk = opp_unseen.astype(np.int32).copy()
                        h_rk[t0] -= 1; h_rk[t1] -= 1
                        if np.any(h_rk < 0):
                            continue
                        # Load vp_h with EXACT two-rack CGP (mover=theta_rk, other=h_rk) so fork_set_mover_rack_csr has exact pool!
                        cgp_h = _build_two_rack_cgp(obs_p, theta_rk, h_rk.astype(np.uint8))
                        vp_h.load_cgp(cgp_h, slot=0, turn_number=int(obs_p.turn_number[0]))
                        vp_h.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

                        obs_h, csr_h = va.fork_bag2_exact_csr(
                            vp, np.array([0], dtype=np.int32), np.array([a_ml], dtype=np.int32),
                            np.array([t0], dtype=np.uint8), np.array([t1], dtype=np.uint8),
                            sort_by_equity=False, sort_moves=False,
                        )
                        if obs_h.game_over[0] != 0:
                            s0, s1 = va.get_scores()
                            rm = int(obs_p.player_on_turn[0])
                            opp_sp = (s0[0] - s1[0]) if rm == 0 else (s1[0] - s0[0])
                            ow = 1.0 - (1.0 if opp_sp > 0 else (0.5 if opp_sp == 0 else 0.0))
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
                        mt = np.flatnonzero(np.all(uniq_lvs == true_lv_u8[None, :], axis=1))
                        if mt.size == 0:
                            continue
                        idx_t = int(mt[0])
                        log_p0 = log_hypergeom_leaves(uniq_lvs, unseen_h, 6)

                        p_v5 = _score_v5_exact(v5_pol, obs_h, vp_h, it["board_prev"], pm, a_score, hist_after_a, uniq_lvs, 6, rng)
                        posts = _score_posteriors_on_leaves(vp_h=vp_h, wv=wv, q_pol=q_pol, pm=pm, uniq_lvs=uniq_lvs, log_p0=log_p0, p_hg=p_hg)

                        b0 = int(np.argmax(M_bar @ p_hg))
                        def _pick(pw: np.ndarray) -> int:
                            ev = M_bar @ pw; bm = int(np.argmax(ev))
                            return bm if float(ev[bm] - ev[b0]) > 1e-6 else b0

                        picks = {
                            "A_unif": b0,
                            "B_v5_uncon": _pick(p_v5),
                            "B_sp_bma9": _pick(posts["p_sp9"]),
                            "B_th_bma": _pick(posts["p_th"]),
                            "I_v14_uncon": _pick(posts["p_v14"]),
                        }
                        m0_t = float(M_bar[b0, idx_t])
                        for pn, mi in picks.items():
                            m_i = float(M_bar[mi, idx_t])
                            our_wp_sum[pn] += w_pair * m_i
                            per_h_max_loss[pn] = max(per_h_max_loss[pn], m0_t - m_i)
                        w_tot += w_pair
                        jh_w.append(w_pair)
                        jh_ev_sp9.append(M_bar @ posts["p_sp9"])
                        jh_mt.append(M_bar[:, idx_t])
                        jh_b0.append(b0)

                    if w_tot > 0.5:
                        opp_u0 = 1.0 - (our_wp_sum["A_unif"] / w_tot)
                        g_ex_a = max(0.0, v_opp_ge2 - opp_u0)
                        for pn in pol_names:
                            opp_wp_by_pol[pn].append(1.0 - (our_wp_sum[pn] / w_tot))
                        if jh_w:
                            ug, jg, pg = _solve_joint_h_lp(jh_w, jh_ev_sp9, jh_mt, jh_b0, g_ex_a)
                            if ug > 1e-3:
                                joint_h_records.append({
                                    "g_exact_bps": round(1e4 * g_ex_a, 1),
                                    "uncon_gain_bps": round(ug, 2),
                                    "joint_h_safe_bps": round(jg, 2),
                                    "per_h_safe_bps": round(pg, 2),
                                    "sp9_h_avg_loss_bps": round(1e4 * ((1.0 - our_wp_sum["B_sp_bma9"] / w_tot) - opp_u0), 2),
                                    "sp9_per_h_max_loss_bps": round(1e4 * per_h_max_loss["B_sp_bma9"], 1),
                                    "v14_h_avg_loss_bps": round(1e4 * ((1.0 - our_wp_sum["I_v14_uncon"] / w_tot) - opp_u0), 2),
                                    "v14_per_h_max_loss_bps": round(1e4 * per_h_max_loss["I_v14_uncon"], 1),
                                })

                if opp_wp_by_pol["A_unif"]:
                    v_br = {pn: max(v_opp_ge2, max(opp_wp_by_pol[pn])) for pn in pol_names}
                    out_rows.append({"seed": it["seed"], "v_opp_ge2": v_opp_ge2, "v_br": v_br, "joint_h": joint_h_records})
                if gpu_id == 0:
                    print(f"  [Step 2c gpu0] {idx_it+1}/{len(items)} positions done", flush=True)
    finally:
        v5_pol.close(); as_ro.close(); as_ens.close(); ctx.close()
    return out_rows


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    n_gpus = min(8, torch.cuda.device_count())
    ctx_mp = mp.get_context("spawn")

    print("[R18 Step 2c] Harvesting 24 unconditioned VAL bag_before==2 pre-move positions...", flush=True)
    _, pre_bag2 = _harvest_val_selfplay_positions(weights_dir, n_games=384, seed_offset=250000)
    pre_bag2 = pre_bag2[:24]
    print(f"  Harvested {len(pre_bag2)} positions in {time.time()-t0:.1f}s. Running Joint-H & Pre-Move Adversary across 8 GPUs...", flush=True)

    with ctx_mp.Pool(n_gpus) as pool:
        res = pool.map(_worker, [(g, weights_dir, pre_bag2[g::n_gpus]) for g in range(n_gpus)])
    rows = [r for sub in res for r in sub]

    print(f"\n=== TRUE NON-CLAIRVOYANT PRE-MOVE LOCAL BEST-RESPONSE ADVERSARY (n={len(rows)} bag_before==2 positions, {time.time()-t0:.1f}s) ===", flush=True)
    adv_sum = {}
    if rows:
        for pn in rows[0]["v_br"]:
            d_br = np.array([(r["v_br"][pn] - r["v_br"]["A_unif"]) * 1e4 for r in rows])
            d_max = float(np.max(np.maximum(d_br, 0.0)))
            adv_sum[pn] = {
                "delta_BR_bps": round(float(d_br.mean()), 2),
                "D_max_bps": round(d_max, 2),
                "n_exploited_gt1bp": int(np.sum(d_br > 1.0)),
                "n_improved_lt_m1bp": int(np.sum(d_br < -1.0)),
            }
            print(f"  {pn:16s}: Delta_BR={d_br.mean():+6.2f}bp | D_max={d_max:6.2f}bp | n_expl(>1bp)={adv_sum[pn]['n_exploited_gt1bp']}/{len(rows)} | n_safer(<-1bp)={adv_sum[pn]['n_improved_lt_m1bp']}/{len(rows)}", flush=True)

    all_jh = [rec for r in rows for rec in r["joint_h"]]
    jh_sum = {}
    if all_jh:
        ug = np.array([x["uncon_gain_bps"] for x in all_jh])
        jg = np.array([x["joint_h_safe_bps"] for x in all_jh])
        pg = np.array([x["per_h_safe_bps"] for x in all_jh])
        hl_sp9 = np.array([x["sp9_h_avg_loss_bps"] for x in all_jh])
        pl_sp9 = np.array([x["sp9_per_h_max_loss_bps"] for x in all_jh])
        hl_v14 = np.array([x["v14_h_avg_loss_bps"] for x in all_jh])
        pl_v14 = np.array([x["v14_per_h_max_loss_bps"] for x in all_jh])
        jh_sum = {
            "n_contested_subgames": len(all_jh),
            "uncon_gain_bps": round(float(ug.mean()), 2),
            "per_h_safe_gain_bps": round(float(pg.mean()), 2),
            "per_h_retained_pct": round(100.0 * float(pg.mean()) / max(1e-9, float(ug.mean())), 1),
            "joint_h_safe_gain_bps": round(float(jg.mean()), 2),
            "joint_h_retained_pct": round(100.0 * float(jg.mean()) / max(1e-9, float(ug.mean())), 1),
            "sp9_mean_H_avg_loss_bps": round(float(hl_sp9.mean()), 2),
            "sp9_max_H_avg_loss_bps": round(float(hl_sp9.max()), 2),
            "sp9_mean_perH_max_loss_bps": round(float(pl_sp9.mean()), 1),
            "v14_mean_H_avg_loss_bps": round(float(hl_v14.mean()), 2),
            "v14_max_H_avg_loss_bps": round(float(hl_v14.max()), 2),
            "v14_mean_perH_max_loss_bps": round(float(pl_v14.mean()), 1),
        }
        print(f"\n=== ASTRA JOINT-H HIDDEN-RACK CAPACITY DIAGNOSTIC (n={len(all_jh)} contested (s_prev, T, a_1) subgames) ===", flush=True)
        print(f"  Unconstrained sp_bma9 gain: {ug.mean():.2f} bp", flush=True)
        print(f"  Step-1 Per-H Safe LP gain : {pg.mean():.2f} bp ({jh_sum['per_h_retained_pct']:.1f}% retained)", flush=True)
        print(f"  Astra Joint-H Safe LP gain: {jg.mean():.2f} bp ({jh_sum['joint_h_retained_pct']:.1f}% retained!!)", flush=True)
        print(f"  Per-H max loss vs True H-averaged loss: sp_bma9 {pl_sp9.mean():.1f}bp -> {hl_sp9.mean():+.2f}bp (max {hl_sp9.max():+.2f}bp) | v1.4 {pl_v14.mean():.1f}bp -> {hl_v14.mean():+.2f}bp (max {hl_v14.max():+.2f}bp)", flush=True)

    out_p = Path("runs/r18-step2c-joint-h-adv/report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "adversary": adv_sum, "joint_h": jh_sum}, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
