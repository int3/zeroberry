#!/usr/bin/env python3
"""Rung 18 Step 2 — Signed-Margin Resolve Gadget (`Policy A` Pure Maximin & `Policy B` Safe Exploit)
plus Zero-Parameter Exact Spread BMA (`sp_bma_0param`) Across ALL Game Phases (`bag 1`, `3..7`, `8..14`, `15..45`).

Tests Fable's exact Signed-Margin Resolve Gadget theorem:
  s(L) = Q_opp(L, a) - max_{a' != a} Q_opp(L, a')   (unclipped signed margin!)
  S(x) = sum_L p_hg(L) * [ min(D(x, L), s(L)) - min(0, s(L)) ]
  - Policy (A) Pure Maximin (ZERO belief net, ZERO constants):  argmax_x S(x)
  - Policy (B) Safe Exploit (ZERO constants):                   argmax_x E_{p_inf}[M[x]]  s.t.  S(x) >= 0

Evaluates across 4 strata harvested from disjoint VAL_SEED (`offset=230_000`) AS-10L self-play:
  1. `bag == 1`  (exact `fork_bag1_exact_csr`, zero MC noise!)
  2. `bag 3..7`  (U=64 leaves, split-half 8+8 CRN smooth AS-10L M_bar + R_eval=128 independent true-leave EG eval)
  3. `bag 8..14` (U=64 leaves, split-half 8+8 CRN smooth AS-10L M_bar + R_eval=128 independent true-leave EG eval)
  4. `bag 15..45`(U=64 leaves, split-half 4+4 CRN smooth AS-10L M_bar + R_eval=128 independent true-leave 2-ply AS eval)

Reports per stratum:
  - Rational-rack mass P(s > 0), mean positive margin, mean gift
  - Safe Exploitation Capacity retained (mixed & pure)
  - Best-responder exposure (-S(x), split-half validated!) of unconstrained v5 / sp_bma_0param / v1.3 / v1.4 vs SG_A / SG_B
  - Realized True-Leave WP gain vs A_unif (zero winner's curse!).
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
from r18_step1b_bag12_exact_and_adv import (  # noqa: E402
    _replay_to_state,
    _score_v5_exact,
    _solve_exact_bag1_matrix,
)

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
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
    PublicOppMove,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.safe_subgame import (  # noqa: E402
    bag1_worlds_to_leave_matrix,
    eval_signed_gadget_score,
    log_rack_leave_jacobian,
    solve_signed_gadget_lp,
)


def _harvest_multiphase_val(
    weights_dir: str,
    n_games: int = 320,
    seed_offset: int = 230000,
) -> dict[str, list[dict[str, Any]]]:
    """Harvest balanced VAL self-play turns across `bag1`, `bag3_7`, `bag8_14`, `bag15_45`."""
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    device = "cuda:0"
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=8,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    rng = np.random.default_rng(seed_offset)
    buckets: dict[str, list[dict[str, Any]]] = {"bag1": [], "bag3_7": [], "bag8_14": [], "bag15_45": []}
    caps = {"bag1": 96, "bag3_7": 64, "bag8_14": 64, "bag15_45": 64}
    B = 32
    try:
        with VecGameEnv(ctx, batch_size=B, num_threads=4) as env:
            for g0 in range(0, n_games, B):
                if all(len(buckets[k]) >= caps[k] for k in caps):
                    break
                nb = min(B, n_games - g0)
                seeds = np.array([VAL_SEED + seed_offset + g0 + i for i in range(B)], dtype=np.uint64)
                env.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                obs, csr = env.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                hists = [{0: PublicHistoryTracker(hist_len=12), 1: PublicHistoryTracker(hist_len=12)} for _ in range(B)]
                move_hists: list[list[int]] = [[] for _ in range(B)]
                prev_bts = [None] * B
                prev_racks = [None] * B
                prev_scores = [0] * B
                prev_spreads = [0] * B
                got_bucket_in_game = [{k: False for k in caps} for _ in range(B)]

                for _ply in range(60):
                    live = np.zeros((B,), dtype=bool); live[:nb] = (obs.game_over[:nb] == 0)
                    if not np.any(live):
                        break
                    for i in range(nb):
                        if not live[i]:
                            continue
                        prev_bts[i] = obs.board_tiles[i].copy()
                        prev_racks[i] = obs.my_rack[i].copy()
                        prev_scores[i] = int(obs.my_score[i])
                        prev_spreads[i] = int(obs.my_score[i]) - int(obs.opp_score[i])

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
                        move_sc = int(obs.opp_score[i]) - prev_scores[i]
                        drawn = min(int(pm.bag_before), int(pm.tiles_played))
                        k_k = max(0, int(obs.opp_rack_size[i]) - drawn) if pm.move_type == 0 else (max(0, 7 - int(pm.tiles_played)) if pm.move_type == 1 else int(obs.opp_rack_size[i]))
                        hists[i][seat_m].push(pm, move_sc, prev_spreads[i], k_k)
                        if obs.game_over[i] != 0 or pm.move_type != 0 or pm.placed_counts is None or k_k <= 0:
                            continue
                        bag_a = int(obs.bag_size[i])
                        bkey = None
                        if bag_a == 1:
                            bkey = "bag1"
                        elif 3 <= bag_a <= 7:
                            bkey = "bag3_7"
                        elif 8 <= bag_a <= 14:
                            bkey = "bag8_14"
                        elif 15 <= bag_a <= 45:
                            bkey = "bag15_45"
                        if bkey is None or len(buckets[bkey]) >= caps[bkey] or got_bucket_in_game[i][bkey]:
                            continue
                        true_leave = prev_racks[i].astype(np.int32) - pm.placed_counts.astype(np.int32)
                        if int(true_leave.sum()) == k_k and np.all(true_leave >= 0) and np.all(true_leave <= obs.unseen_counts[i]):
                            got_bucket_in_game[i][bkey] = True
                            buckets[bkey].append({
                                "stratum": bkey,
                                "seed": int(seeds[i]),
                                "bag_after": bag_a,
                                "bag_before": int(pm.bag_before),
                                "k_keep": int(k_k),
                                "moves_prev": moves_before,
                                "moves_cur": list(move_hists[i]),
                                "prev_bt": prev_bts[i].copy(),
                                "pm": pm,
                                "last_score": move_sc,
                                "hist_arr": hists[i][seat_m].hist.copy(),
                                "true_leave": true_leave.astype(np.uint8),
                            })
    finally:
        v5_pol.close(); as_ens.close(); ctx.close()
    return buckets


def _eval_signed_margins_and_posteriors(
    *,
    vp: VecGameEnv,
    wv: VecGameEnv,
    q_pol: NeuralQPolicy,
    as_ens: AfterStateRerankerPolicy,
    pm: PublicOppMove,
    uniq_lvs: np.ndarray,
    log_p0: np.ndarray,
    p_hg: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute unbiased unclipped signed margins `s_split(L)` & `s_qnet(L)` plus zero-prior `sp_bma_0param`, `v13`, `v14`."""
    U = int(uniq_lvs.shape[0])
    placed = pm.placed_counts.astype(np.uint8)
    racks = uniq_lvs + placed[None, :]
    log_jac = log_rack_leave_jacobian(uniq_lvs, placed)

    s_split = np.zeros((U,), dtype=np.float64)
    s_qnet = np.zeros((U,), dtype=np.float64)
    lp_l = np.full((8, U), -1e9, dtype=np.float64)
    lp_s = np.full((8, U), -1e9, dtype=np.float64)

    B_w = int(wv.batch_size)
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
        lgt_np = np.log(wp_np / (1.0 - wp_np))
        sp_np = q_sp_t.cpu().numpy().astype(np.float64)

        act_ml = np.full((nu,), -1, dtype=np.int32)
        alt_ml = np.full((nu,), -1, dtype=np.int32)
        for i in range(nu):
            lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
            n_m = hi_i - lo_i
            if n_m <= 1:
                continue
            ml = _match_placement_in_csr(ci, lo_i, hi_i, pm)
            if ml < 0:
                continue
            act_ml[i] = ml
            w_sl = wp_np[lo_i:hi_i].copy()
            w_act = float(w_sl[ml])
            # Best alternative move STRICTLY DIFFERENT from `ml`!
            w_sl[ml] = -1e9
            best_alt = int(np.argmax(w_sl))
            alt_ml[i] = best_alt
            s_qnet[s0 + i] = w_act - float(w_sl[best_alt])

            # Logit-WP BMA likelihoods (v1.3)
            sl = lgt_np[lo_i:hi_i]; mx = float(sl.max()); dl = sl - mx; al = float(sl[ml]) - mx
            for bi, b in enumerate(DEFAULT_LOGIT_Q_BETA_GRID):
                lp_l[bi, s0 + i] = b * al - float(np.log(np.sum(np.exp(np.clip(b * dl, -700.0, 0.0)))))
            # Spread BMA likelihoods (sp_bma_0param & v1.4)
            ss = sp_np[lo_i:hi_i]; ms = float(ss.max()); ds = ss - ms; as_ = float(ss[ml]) - ms
            for bi, b in enumerate(DEFAULT_SPREAD_Q_BETA_GRID):
                lp_s[bi, s0 + i] = b * as_ - float(np.log(np.sum(np.exp(np.clip(b * ds, -700.0, 0.0)))))

        active_m = np.zeros((B_w,), dtype=bool); active_m[:nu] = (act_ml >= 0) & (alt_ml >= 0)
        if np.any(active_m):
            af = np.zeros((B_w,), dtype=np.int32); af[:nu] = np.maximum(act_ml, 0)
            bf = np.zeros((B_w,), dtype=np.int32); bf[:nu] = np.maximum(alt_ml, 0)
            le1, wdl_a, _ = as_ens.score_selected_moves(oi, ci, active_m, af)
            le2, wdl_b, _ = as_ens.score_selected_moves(oi, ci, active_m, bf)
            ma = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le1, wdl_a)}
            mb = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le2, wdl_b)}
            for i in range(nu):
                if i in ma and i in mb:
                    s_split[s0 + i] = ma[i] - mb[i]

    log_pr = log_p0 + log_jac
    log_zp = _lse(log_pr, axis=0)

    # 1. Pure 0-parameter exact spread BMA (exact Bayesian marginal likelihood over 8 spread betas + uniform beta=0!)
    # ZERO stacking weights, ZERO lapse simulators, ZERO eps!
    ev_s = np.empty(9, dtype=np.float64)
    wt_s = np.empty((9, U), dtype=np.float64)
    # Component 0: beta = 0 (uniform likelihood = 1 / n_moves, wait: exact constant likelihood -> log_ev = 0? No!
    # For exact BMA over beta in {0, 1/128, ..., 1}, beta=0 gives log p(a|R) = -log(|A(R)|)!
    # Here we match r16's exact 8-component sp_bma_0param (marginal likelihood over DEFAULT_SPREAD_Q_BETA_GRID)!
    ev_s8 = np.empty(8, dtype=np.float64)
    wt_s8 = np.empty((8, U), dtype=np.float64)
    for bi in range(8):
        lj = log_pr + lp_s[bi]; lz = _lse(lj, axis=0)
        ev_s8[bi] = lz - log_zp
        wt_s8[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt_s8[bi] /= wt_s8[bi].sum()
    lw_s = ev_s8 - _lse(ev_s8, axis=0)
    wm_s = np.exp(np.clip(lw_s, -700.0, 0.0)); wm_s /= wm_s.sum()
    p_sp_bma_0 = (wm_s[:, None] * wt_s8).sum(axis=0); p_sp_bma_0 /= p_sp_bma_0.sum()

    # 2. v1.3 logit BMA + defensive_eps
    ev_l = np.empty(8, dtype=np.float64)
    wt_l = np.empty((8, U), dtype=np.float64)
    for bi in range(8):
        lj = log_pr + lp_l[bi]; lz = _lse(lj, axis=0)
        ev_l[bi] = lz - log_zp
        wt_l[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt_l[bi] /= wt_l[bi].sum()
    lw_l = ev_l - _lse(ev_l, axis=0)
    wm_l = np.exp(np.clip(lw_l, -700.0, 0.0)); wm_l /= wm_l.sum()
    eps_v13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
    p_v13 = (1.0 - eps_v13) * (wm_l[:, None] * wt_l).sum(axis=0) + eps_v13 * p_hg; p_v13 /= p_v13.sum()

    # 3. v1.4 C1_proper stacker (reference bar)
    xb = float(pm.bag_before) / 86.0
    w0_np = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64); w0_np /= w0_np.sum()
    w1_np = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64); w1_np /= w1_np.sum()
    wb = (1.0 - xb) * w0_np + xb * w1_np
    p_v14 = float(wb[0]) * p_hg + (wb[1:, None] * wt_s8).sum(axis=0); p_v14 /= p_v14.sum()

    return {
        "s_split": s_split,
        "s_qnet": s_qnet,
        "p_sp_bma_0": p_sp_bma_0,
        "p_v13": p_v13,
        "p_v14": p_v14,
    }


def _eval_smooth_crn_matrix(
    *,
    pvec: VecGameEnv,
    sim_vec: VecGameEnv,
    obs0: Any,
    cand_locals: np.ndarray,
    leaves: np.ndarray,
    as_ro: AfterStateRerankerPolicy,
    as_ens: AfterStateRerankerPolicy,
    r_per_leaf: int,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `[M, U]` smooth 2-ply CRN + AS-10L WP matrices `(M_halfA, M_halfB)` for split-half bracket!"""
    M = int(cand_locals.size)
    U = int(leaves.shape[0])
    assert r_per_leaf % 2 == 0 and r_per_leaf >= 2
    half = r_per_leaf // 2
    root_mover = int(obs0.player_on_turn[0])
    S = int(sim_vec.batch_size)
    wp_a = np.zeros((M, U), dtype=np.float64)
    wp_b = np.zeros((M, U), dtype=np.float64)

    total = M * U * r_per_leaf
    m_flat = np.repeat(np.arange(M, dtype=np.int32), U * r_per_leaf)
    u_flat = np.tile(np.repeat(np.arange(U, dtype=np.int32), r_per_leaf), M)
    r_flat = np.tile(np.arange(r_per_leaf, dtype=np.int32), M * U)

    src_buf = np.full((S,), -1, dtype=np.int32)
    c_buf = np.zeros((S,), dtype=np.int32)
    s_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)

    for st in range(0, total, S):
        en = min(st + S, total); nu = en - st
        bm, bu, br = m_flat[st:en], u_flat[st:en], r_flat[st:en]
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        c_buf[:nu] = cand_locals[bm]
        s_buf[:nu] = (seed_base + bu.astype(np.uint64) * 997 + br.astype(np.uint64)).astype(np.uint64)
        lv_buf[:nu] = leaves[bu]
        if nu < S:
            lv_buf[nu:] = 0

        obs_s, csr_s = sim_vec.fork_crn_opp_leave_csr(
            pvec, src_buf, c_buf, s_buf, lv_buf, None, sort_by_equity=False, sort_moves=False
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

        # 2-ply fast rollout (opp reply + our reply via as_ro) then smooth AS-10L leaf!
        for _ply in range(2):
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
            # Smooth continuous AS-10L leaf value (far lower variance than 0/1!)
            le_v, _, cw_v, _, nc_v = as_ens.score_top_k(obs_s, csr_s, live, top_k=4, fast_single=True)
            for ri, si in enumerate(le_v):
                s_i = int(si)
                v_mover = float(cw_v[ri, 0]) if int(nc_v[ri]) > 0 else 0.5
                wp_c[s_i] = v_mover if int(obs_s.player_on_turn[s_i]) == root_mover else (1.0 - v_mover)

        is_a = br < half
        if np.any(is_a):
            np.add.at(wp_a, (bm[is_a], bu[is_a]), wp_c[is_a])
        is_b = ~is_a
        if np.any(is_b):
            np.add.at(wp_b, (bm[is_b], bu[is_b]), wp_c[is_b])

    return wp_a / float(half), wp_b / float(half)


def _eval_true_leave_independent(
    *,
    pvec: VecGameEnv,
    sim_vec: VecGameEnv,
    obs0: Any,
    cand_locals: np.ndarray,
    true_leave: np.ndarray,
    as_ro: AfterStateRerankerPolicy,
    as_ens: AfterStateRerankerPolicy,
    r_eval: int,
    seed_base: int,
    use_eg: bool,
) -> np.ndarray:
    """Independent `R_eval` CRN true-leave evaluation for `[M]` candidates (zero winner's curse!)."""
    M = int(cand_locals.size)
    root_mover = int(obs0.player_on_turn[0])
    S = int(sim_vec.batch_size)
    wp_sum = np.zeros((M,), dtype=np.float64)
    total = M * r_eval
    m_flat = np.repeat(np.arange(M, dtype=np.int32), r_eval)
    r_flat = np.tile(np.arange(r_eval, dtype=np.int32), M)
    src_buf = np.full((S,), -1, dtype=np.int32)
    c_buf = np.zeros((S,), dtype=np.int32)
    s_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)

    for st in range(0, total, S):
        en = min(st + S, total); nu = en - st
        bm, br = m_flat[st:en], r_flat[st:en]
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        c_buf[:nu] = cand_locals[bm]
        s_buf[:nu] = (seed_base + br.astype(np.uint64)).astype(np.uint64)
        lv_buf[:nu] = true_leave[None, :]
        if nu < S:
            lv_buf[nu:] = 0

        obs_s, csr_s = sim_vec.fork_crn_opp_leave_csr(
            pvec, src_buf, c_buf, s_buf, lv_buf, None, sort_by_equity=False, sort_moves=False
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

        max_steps = 24 if use_eg else 2
        for _ply in range(max_steps):
            if not np.any(live):
                break
            if use_eg:
                b0_m = live & (obs_s.bag_size == 0)
                if np.any(b0_m):
                    _, eg_sp, _, eg_st = sim_vec.solve_endgame(
                        env_mask=b0_m, plies=15, movegen_budget=16000, first_win=True, return_stats=True,
                    )
                    b0_i = np.flatnonzero(b0_m)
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
            if use_eg:
                s0, s1 = sim_vec.get_scores()
                ti = np.flatnonzero(live)
                sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
            else:
                le_v, _, cw_v, _, nc_v = as_ens.score_top_k(obs_s, csr_s, live, top_k=6)
                for ri, si in enumerate(le_v):
                    s_i = int(si)
                    v_mover = float(cw_v[ri, 0]) if int(nc_v[ri]) > 0 else 0.5
                    wp_c[s_i] = v_mover if int(obs_s.player_on_turn[s_i]) == root_mover else (1.0 - v_mover)
        np.add.at(wp_sum, bm, wp_c)

    return wp_sum / float(r_eval)


def _worker(args_t: tuple) -> list[dict[str, Any]]:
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
        top_k=12, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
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
    rng = np.random.default_rng(18500 + gpu_id)
    out_rows = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=128, num_threads=8) as wv, VecGameEnv(ctx, batch_size=256, num_threads=24) as sim_vec:
            for idx_it, it in enumerate(items):
                stratum = it["stratum"]
                obs_c, csr_c = _replay_to_state(va, it["seed"], it["moves_cur"])
                _replay_to_state(vp, it["seed"], it["moves_prev"])
                pm = it["pm"]
                unseen = obs_c.unseen_counts[0].astype(np.uint8)
                k_keep = int(it["k_keep"])

                n_top = 16 if stratum == "bag1" else 10
                _, cl_c, _, _, nc_c = as_ens.score_top_k(obs_c, csr_c, np.array([True]), top_k=n_top)
                n_cand = min(n_top, int(nc_c[0]))
                if n_cand <= 1:
                    continue
                cand_locals = cl_c[0, :n_cand].astype(np.int32)

                if stratum == "bag1":
                    u_letters, M_bag1 = _solve_exact_bag1_matrix(ctx, va, sim_vec, as_ro, obs_c, cand_locals, eg_budget=16000)
                    uniq_lvs, M_a, p_hg, _ = bag1_worlds_to_leave_matrix(M_bag1, u_letters, unseen, k_keep)
                    if float(np.max(M_a) - np.min(M_a)) < 1e-9:
                        continue
                    M_b = M_a  # noise-free exact!
                    log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
                    mt = np.flatnonzero(np.all(uniq_lvs == it["true_leave"][None, :], axis=1))
                    if mt.size == 0:
                        continue
                    wp_true_vec = M_a[:, int(mt[0])]
                else:
                    # Sample U <= 64 leaves from exact hypergeometric prior (or enumerate if <= 64)
                    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=64)
                    if 0 < n_dist <= 64:
                        uniq_lvs = enumerate_multiset_leaves(unseen, k_keep)
                        log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
                        p_hg = np.exp(log_p0 - log_p0.max()); p_hg /= p_hg.sum()
                    else:
                        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
                        raw = np.zeros((64, ALPHABET_SIZE), dtype=np.uint8)
                        for s_i in range(64):
                            pick = pool[rng.choice(pool.size, size=k_keep, replace=False)]
                            raw[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
                        uniq_lvs, inv = np.unique(raw, axis=0, return_inverse=True)
                        cnts = np.bincount(inv, minlength=uniq_lvs.shape[0]).astype(np.float64)
                        p_hg = cnts / float(cnts.sum())
                        log_p0 = np.log(np.maximum(p_hg, 1e-300))

                    r_pl = 8 if stratum in ("bag3_7", "bag8_14") else 4
                    M_a, M_b = _eval_smooth_crn_matrix(
                        pvec=va, sim_vec=sim_vec, obs0=obs_c, cand_locals=cand_locals,
                        leaves=uniq_lvs, as_ro=as_ro, as_ens=as_ens,
                        r_per_leaf=r_pl, seed_base=int(it["seed"]) * 131 + 17,
                    )
                    wp_true_vec = _eval_true_leave_independent(
                        pvec=va, sim_vec=sim_vec, obs0=obs_c, cand_locals=cand_locals,
                        true_leave=it["true_leave"], as_ro=as_ro, as_ens=as_ens,
                        r_eval=128, seed_base=int(it["seed"]) * 911 + 500003,
                        use_eg=(stratum in ("bag3_7", "bag8_14")),
                    )

                p_v5 = _score_v5_exact(v5_pol, obs_c, vp, it["prev_bt"], pm, it["last_score"], it["hist_arr"], uniq_lvs, k_keep, rng)
                gv = _eval_signed_margins_and_posteriors(
                    vp=vp, wv=wv, q_pol=q_pol, as_ens=as_ens,
                    pm=pm, uniq_lvs=uniq_lvs, log_p0=log_p0, p_hg=p_hg,
                )
                s_sp = gv["s_split"]
                p_sp0 = gv["p_sp_bma_0"]
                p_v13 = gv["p_v13"]
                p_v14 = gv["p_v14"]

                # Solve all arms on Half A (`M_a`), evaluate gadget score S(x) on BOTH Half A (plug-in) and Half B (out-of-sample)!
                ev_u = M_a @ p_hg
                b0 = int(np.argmax(ev_u))
                x0 = np.zeros((n_cand,), dtype=np.float64); x0[b0] = 1.0

                def _onehot(p_w: np.ndarray) -> np.ndarray:
                    ev = M_a @ p_w
                    bm = int(np.argmax(ev))
                    x = np.zeros((n_cand,), dtype=np.float64)
                    x[bm if float(ev[bm] - ev[b0]) > 1e-6 else b0] = 1.0
                    return x

                r_a_mix = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, mode="maximin", pure_only=False)
                r_a_pur = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, mode="maximin", pure_only=True)
                r_b_v5 = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, p_inf=p_v5, mode="safe_exploit", pure_only=False)
                r_b_v5p = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, p_inf=p_v5, mode="safe_exploit", pure_only=True)
                r_b_sp0 = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, p_inf=p_sp0, mode="safe_exploit", pure_only=False)
                r_b_sp0p = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, p_inf=p_sp0, mode="safe_exploit", pure_only=True)
                r_b_v14 = solve_signed_gadget_lp(M_a, x0, s_sp, p_hg, p_inf=p_v14, mode="safe_exploit", pure_only=False)

                arms = {
                    "A_unif": x0,
                    "B_v5_uncon": _onehot(p_v5),
                    "B_sp_bma_0param": _onehot(p_sp0),
                    "B_v13_bma": _onehot(p_v13),
                    "I_v14_uncon": _onehot(p_v14),
                    "SG_A_maximin_mix": r_a_mix.x,
                    "SG_A_maximin_pure": r_a_pur.x,
                    "SG_B_v5_mix": r_b_v5.x,
                    "SG_B_v5_pure": r_b_v5p.x,
                    "SG_B_spbma0_mix": r_b_sp0.x,
                    "SG_B_spbma0_pure": r_b_sp0p.x,
                    "SG_B_v14_mix": r_b_v14.x,
                }
                am = {}
                for nm, xv in arms.items():
                    sc_a, cr_a, db_a = eval_signed_gadget_score(M_a, xv, x0, s_sp, p_hg)
                    sc_b, cr_b, db_b = eval_signed_gadget_score(M_b, xv, x0, s_sp, p_hg)
                    am[nm] = {
                        "wp_true": float(xv @ wp_true_vec),
                        "S_in": sc_a,
                        "S_oos": sc_b,
                        "credit_oos": cr_b,
                        "debit_oos": db_b,
                        "changed": bool(np.linalg.norm(xv - x0, ord=1) > 1e-4),
                        "mixed": bool(np.max(xv) < 1.0 - 1e-6),
                    }

                ev_sp0 = M_a @ p_sp0
                ev_v14 = M_a @ p_v14
                ev_v5 = M_a @ p_v5
                rat_mask = s_sp > 0.0
                out_rows.append({
                    "stratum": stratum,
                    "seed": it["seed"],
                    "bag_after": it["bag_after"],
                    "rat_mass": float(p_hg[rat_mask].sum()),
                    "pos_margin_mean": float((p_hg[rat_mask] @ s_sp[rat_mask]) / max(1e-12, float(p_hg[rat_mask].sum()))) if np.any(rat_mask) else 0.0,
                    "gift_mean": float((p_hg[~rat_mask] @ (-s_sp[~rat_mask])) / max(1e-12, float(p_hg[~rat_mask].sum()))) if np.any(~rat_mask) else 0.0,
                    "cap_v5_uncon": max(0.0, float(np.max(ev_v5) - ev_v5[b0])),
                    "cap_v5_sg_mix": r_b_v5.safe_exploit_capacity,
                    "cap_v5_sg_pure": r_b_v5p.safe_exploit_capacity,
                    "cap_sp0_uncon": max(0.0, float(np.max(ev_sp0) - ev_sp0[b0])),
                    "cap_sp0_sg_mix": r_b_sp0.safe_exploit_capacity,
                    "cap_sp0_sg_pure": r_b_sp0p.safe_exploit_capacity,
                    "cap_v14_uncon": max(0.0, float(np.max(ev_v14) - ev_v14[b0])),
                    "cap_v14_sg_mix": r_b_v14.safe_exploit_capacity,
                    "arms": am,
                })
                if gpu_id == 0 and (idx_it + 1) % 8 == 0:
                    print(f"  [Step 2 gpu0] {idx_it+1}/{len(items)} turns done (last={stratum})", flush=True)
    finally:
        v5_pol.close(); as_ro.close(); as_ens.close(); ctx.close()
    return out_rows


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    n_gpus = min(8, torch.cuda.device_count())
    ctx_mp = mp.get_context("spawn")

    print("[R18 Step 2] Harvesting multi-phase VAL self-play turns (bag1, bag3_7, bag8_14, bag15_45)...", flush=True)
    buckets = _harvest_multiphase_val(weights_dir, n_games=384, seed_offset=230000)
    all_items = []
    for k in ("bag1", "bag3_7", "bag8_14", "bag15_45"):
        print(f"  {k:10s}: {len(buckets[k])} turns", flush=True)
        all_items.extend(buckets[k])

    t1 = time.time()
    with ctx_mp.Pool(n_gpus) as pool:
        res = pool.map(_worker, [(g, weights_dir, all_items[g::n_gpus]) for g in range(n_gpus)])
    rows = [r for sub in res for r in sub]
    print(f"\n[R18 Step 2] Evaluated {len(rows)} multi-phase turns in {time.time()-t1:.1f}s.", flush=True)

    summary = {}
    for st_name in ("bag1", "bag3_7", "bag8_14", "bag15_45", "ALL"):
        sub = rows if st_name == "ALL" else [r for r in rows if r["stratum"] == st_name]
        if not sub:
            continue
        rat_m = 100.0 * float(np.mean([r["rat_mass"] for r in sub]))
        pm_m = 100.0 * float(np.mean([r["pos_margin_mean"] for r in sub]))
        gf_m = 100.0 * float(np.mean([r["gift_mean"] for r in sub]))
        c_sp0_u = 1e4 * float(np.mean([r["cap_sp0_uncon"] for r in sub]))
        c_sp0_m = 1e4 * float(np.mean([r["cap_sp0_sg_mix"] for r in sub]))
        c_sp0_p = 1e4 * float(np.mean([r["cap_sp0_sg_pure"] for r in sub]))
        c_v14_u = 1e4 * float(np.mean([r["cap_v14_uncon"] for r in sub]))
        c_v14_m = 1e4 * float(np.mean([r["cap_v14_sg_mix"] for r in sub]))
        print(f"\n=== STRATUM: {st_name} (n={len(sub)}) ===", flush=True)
        print(f"  Signed-margin stats: P(s>0)={rat_m:4.1f}% | E[s|s>0]=+{pm_m:4.2f}% | E[-s|s<=0]={gf_m:4.2f}%", flush=True)
        print(f"  Retained Cap (sp_bma_0): uncon={c_sp0_u:5.1f}bp -> SG_mix={c_sp0_m:5.1f}bp ({100*c_sp0_m/max(1e-9,c_sp0_u):4.1f}%), SG_pure={c_sp0_p:5.1f}bp ({100*c_sp0_p/max(1e-9,c_sp0_u):4.1f}%) | v14 uncon={c_v14_u:5.1f} -> SG_mix={c_v14_m:5.1f} ({100*c_v14_m/max(1e-9,c_v14_u):4.1f}%)", flush=True)

        arm_names = list(sub[0]["arms"].keys())
        wu = np.array([r["arms"]["A_unif"]["wp_true"] for r in sub])
        st_arms = {}
        for nm in arm_names:
            wt = np.array([r["arms"][nm]["wp_true"] for r in sub])
            dw = (wt - wu) * 1e4
            se = float(dw.std(ddof=1) / math.sqrt(len(dw))) if len(dw) > 1 else 0.0
            s_in = 1e4 * float(np.mean([r["arms"][nm]["S_in"] for r in sub]))
            s_oos = 1e4 * float(np.mean([r["arms"][nm]["S_oos"] for r in sub]))
            cr_oos = 1e4 * float(np.mean([r["arms"][nm]["credit_oos"] for r in sub]))
            db_oos = 1e4 * float(np.mean([r["arms"][nm]["debit_oos"] for r in sub]))
            chg = 100.0 * float(np.mean([r["arms"][nm]["changed"] for r in sub]))
            mix = 100.0 * float(np.mean([r["arms"][nm]["mixed"] for r in sub]))
            st_arms[nm] = {
                "dWP_true_bps": round(float(dw.mean()), 2),
                "ci95_bps": round(1.96 * se, 2),
                "S_in_bps": round(s_in, 2),
                "S_oos_bps": round(s_oos, 2),
                "credit_oos_bps": round(cr_oos, 2),
                "debit_oos_bps": round(db_oos, 2),
                "changed_pct": round(chg, 1),
                "mixed_pct": round(mix, 1),
            }
            print(f"  {nm:20s}: dWP={dw.mean():+6.1f}±{1.96*se:5.1f}bp | S_in={s_in:+6.1f} S_oos={s_oos:+6.1f}bp (cr=+{cr_oos:4.1f} db=-{db_oos:4.1f}) | chg={chg:4.1f}% mix={mix:4.1f}%", flush=True)
        summary[st_name] = {
            "n": len(sub),
            "rat_mass_pct": round(rat_m, 2),
            "pos_margin_pct": round(pm_m, 2),
            "gift_pct": round(gf_m, 2),
            "cap_sp0_uncon_bps": round(c_sp0_u, 2),
            "cap_sp0_sg_mix_bps": round(c_sp0_m, 2),
            "cap_sp0_sg_pure_bps": round(c_sp0_p, 2),
            "cap_v14_uncon_bps": round(c_v14_u, 2),
            "cap_v14_sg_mix_bps": round(c_v14_m, 2),
            "arms": st_arms,
        }

    out_p = Path("runs/r18-step2-signed-gadget/report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "summary": summary}, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
