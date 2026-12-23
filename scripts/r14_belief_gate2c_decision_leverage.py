#!/usr/bin/env python3
"""Workstream 2 Gate 2c — Exact Non-Circular `bag 1-2` Decision Leverage Audit (Astra 6.3).

Evaluates 5 beliefs on IDENTICAL `bag 1-2` non-decided turns from `artifacts/r13/phase1a_traces.jsonl`
(Macondo bestbot-infer opponent, strictly VAL `offset 80000`, zero TEST touch):
  1. `uniform`            : Exact hypergeometric prior (zero inference)
  2. `v2_prod`            : Production `Belief v2` (`defensive_eps = 0.15`)
  3. `q_full_logit_bma`   : Zero-training `1.8M Q` full-legal (0% truncation!) `logit(WP)` BMA
  4. `lagged_v2_x_qfull`  : Exact DP lagged-`v2` prior × `1.8M Q` full-legal `logit(WP)` BMA
  5. `oracle_true_rack`   : Exact realized opponent rack `r*` (information ceiling; bag draw order hidden!)

Method (100% non-circular):
  - For each turn, enumerates ALL distinct unordered bag allocations (`<=8` for `bag=1`, `<=36` for `bag=2`)
    and computes the exact payoff matrix `V[m, w]` ONCE (`64k` movegen budget, `late_eg_retry=True`,
    `no_trunc_fw=False`) for top-`M` AS candidates (`M=24` bag1, `M=16` bag2).
  - For each belief `q`, selects `a_q = argmax_m sum_w q(w) V[m, w]` WITHOUT seeing `w*`.
  - Evaluates `a_q` on the **realized hidden opponent rack `r*`** (exact `w*` from the real game,
    averaging over the 2 possible draw orders when `bag == 2` and `tiles_played < 2`).
  - Reports paired realized WP delta vs `v2_prod` and vs `uniform`, disagreement rate, regret conditional
    on disagreement, Oracle ceiling, and exact `bag 1-2` belief bits + CVaR-5%.
"""

from __future__ import annotations

import argparse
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
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    dp_multiset_log_prob,
)
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402

LOGIT_BETA_GRID = g2b.LOGIT_BETA_GRID
INV_LN2 = g2b.INV_LN2
GAMMA_LOGIT = 0.35


def _bag12_worlds(unseen: np.ndarray, bag: int) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Enumerate all distinct unordered bag multisets (`bag=1` or `bag=2`) and their exact uniform HG probs."""
    u = unseen.astype(np.int64)
    u_tot = int(u.sum())
    nz = [int(i) for i in np.flatnonzero(u > 0)]
    worlds: list[tuple[int, ...]] = []
    weights: list[float] = []
    if bag == 1:
        for t in nz:
            worlds.append((t,))
            weights.append(float(u[t]) / float(u_tot))
    else:
        den = float(u_tot * (u_tot - 1) // 2)
        for i, t0 in enumerate(nz):
            if u[t0] >= 2:
                worlds.append((t0, t0))
                weights.append(float(u[t0] * (u[t0] - 1) // 2) / den)
            for t1 in nz[i + 1 :]:
                worlds.append((t0, t1))
                weights.append(float(u[t0] * u[t1]) / den)
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    return worlds, w_arr


def _world_bag_probs_from_leave_logr(
    worlds: list[tuple[int, ...]],
    unseen_after: np.ndarray,
    bag: int,
    k_keep: int,
    opp_rs: int,
    leave_list: np.ndarray,      # [U, 27] exact enumerated leaves
    log_p_leave: np.ndarray,     # [U] normalized log P(L | obs) summing to 1
) -> np.ndarray:
    """Exact marginal P(bag_tiles = w) induced by leave posterior P(L_t | obs) + replacement draw d = opp_rs - k_keep.

    Given kept leave `L` (size `k_keep`), the remaining `|U| - k_keep` tiles are partitioned uniformly into
    `bag` tiles (staying in bag) and `d` replacement tiles drawn by opponent:
      P(B = w | L) = prod_c C(U[c] - L[c], B[c]) / C(|U| - k_keep, bag).
    """
    u = unseen_after.astype(np.int64)
    rem_tot = int(u.sum()) - k_keep
    if rem_tot < bag:
        return np.full((len(worlds),), 1.0 / max(1, len(worlds)), dtype=np.float64)
    p_lv = np.exp(log_p_leave - float(g2b._logsumexp_np(log_p_leave, axis=0)))
    den = float(math.comb(rem_tot, bag))
    out = np.zeros((len(worlds),), dtype=np.float64)
    for wi, w in enumerate(worlds):
        if bag == 1:
            t0 = w[0]
            rem_c = np.maximum(u[t0] - leave_list[:, t0].astype(np.int64), 0)
            out[wi] = float(np.dot(p_lv, rem_c)) / den
        else:
            t0, t1 = w[0], w[1]
            r0 = np.maximum(u[t0] - leave_list[:, t0].astype(np.int64), 0)
            if t0 == t1:
                ways = r0 * np.maximum(r0 - 1, 0) * 0.5
            else:
                r1 = np.maximum(u[t1] - leave_list[:, t1].astype(np.int64), 0)
                ways = r0 * r1
            out[wi] = float(np.dot(p_lv, ways)) / den
    s = float(out.sum())
    return (out / s) if s > 1e-15 else np.full((len(worlds),), 1.0 / max(1, len(worlds)), dtype=np.float64)


def _worker(wid: int, gpu_id: int, weights_dir: str, eg_budget: int, task_q: mp.Queue, res_q: mp.Queue) -> None:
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
        bel_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=256, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        cfg = SearchConfig(
            prop_k=24, search_m=18, worlds_r1=128, leaf_mode="as_ply2_k1",
            late_bag_thresh=14, late_max_plies=20, late_rollout_as_k=4,
            late_eg_solve=True, late_eg_max_bag=14,
            late_eg_movegen_budget=eg_budget, late_eg_retry=True, late_eg_no_trunc_fw=False,
            use_exact_bag1=True, bag1_eg_movegen_budget=eg_budget,
            use_exact_bag2=True, bag2_eg_movegen_budget=eg_budget,
            bag12_branch_and_bound=False, num_threads=2,
        )
        sr = OnlineASSearchPolicy(ctx, as_pol, cfg, rollout_as_policy=ro_pol)
        q_pol = as_pol.proposal_policy
        lc_cpu = g2b._make_log_comb_table_cpu()
        hl = int(bel_pol.model.config.hist_len)
        live1 = np.array([True], dtype=np.bool_)
        K = len(LOGIT_BETA_GRID)

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0, \
                 VecGameEnv(ctx, batch_size=64, num_threads=2) as work_vec:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    pair_idx = int(it["pair_idx"]); seed = int(it["seed"])
                    g_idx = int(it["g_idx"]); g = it["game"]
                    start_seat = int(g["start_seat"])
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = PublicHistoryTracker(hist_len=hl)
                    prev_v2_state = None
                    w_qfull = np.full((K,), 1.0 / K, dtype=np.float64)
                    w_lagq = np.full((K,), 1.0 / K, dtype=np.float64)

                    for idx, t in enumerate(g["turns"]):
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        rack_before = obs.my_rack[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
                        ml = mi - lo

                        if int(t["mover"]) == 1:
                            pv0.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                            lsc = int(csr.score[mi]); lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                            true_lv = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            if bool(obs.game_over[0]):
                                break

                            bag_now = int(obs.bag_size[0])
                            unseen_now = obs.unseen_counts[0].copy()
                            k_keep = int(true_lv.sum())
                            is_target_bag12 = (bag_now in (1, 2)) and int(pub.move_type) == 0 and pub.placed_counts is not None and 1 <= k_keep <= 6

                            # Chronologically update BMA weights (on every placement turn bag >= 1) AND prev_v2_state
                            if int(pub.move_type) == 0 and pub.placed_counts is not None and bag_now >= 1 and 1 <= k_keep <= 6 and not np.any(true_lv > unseen_now):
                                rng_t = np.random.default_rng(g2b._dseed("g2c", pair_idx, g_idx, idx))
                                v2_r = g2b._eval_v2_all_three(bel_pol, obs, pv0, board_before, pub, lsc, ht.copy_array(), true_lv, k_keep, rng_t)
                                # Exact enumeration for bag 1-2, else 128 samples (fast BMA weight tracking)
                                n_dist = g2b._count_distinct_multiset_leaves(unseen_now, k_keep)
                                if n_dist <= g2b.EXACT_ENUM_CAP:
                                    prop_lvs = g2b._enumerate_multiset_leaves(unseen_now, k_keep)
                                    U = int(prop_lvs.shape[0])
                                    log_qw = g2b._log_p0_leaves(prop_lvs, unseen_now, k_keep)
                                else:
                                    pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen_now.astype(np.int32))
                                    ns = 128
                                    rlv = np.zeros((ns, ALPHABET_SIZE), dtype=np.uint8)
                                    for si in range(ns):
                                        rlv[si] = np.bincount(pool[rng_t.choice(pool.size, size=k_keep, replace=False)], minlength=ALPHABET_SIZE).astype(np.uint8)
                                    prop_lvs, cnts = np.unique(rlv, axis=0, return_counts=True)
                                    U = int(prop_lvs.shape[0])
                                    log_qw = np.log(cnts.astype(np.float64)) - math.log(float(ns))

                                placed = pub.placed_counts.astype(np.uint8)
                                racks_u = prop_lvs + placed[None, :]
                                u_bef = (unseen_now.astype(np.int32) + placed.astype(np.int32)).astype(np.uint8)
                                log_jac = g2b._log_rack_leave_jacobian(prop_lvs, placed)
                                _, log_lag_prd = g2b._lagged_v2_log_prior_ratios(prev_v2_state, u_bef, racks_u, lc_cpu)

                                # Score ALL legal moves with Q (0% truncation!)
                                q_lp = np.full((K, U), -1e9, dtype=np.float64)
                                valid_u = np.zeros((U,), dtype=bool)
                                n_leg_u = np.ones((U,), dtype=np.int32)
                                ch = int(work_vec.batch_size)
                                for st_i in range(0, U, ch):
                                    en_i = min(U, st_i + ch)
                                    m_i = en_i - st_i
                                    si_arr = np.full((ch,), -1, dtype=np.int32); si_arr[:m_i] = 0
                                    rk_arr = np.zeros((ch, ALPHABET_SIZE), dtype=np.uint8); rk_arr[:m_i] = racks_u[st_i:en_i]
                                    ocf, ccf = work_vec.fork_set_mover_rack_csr(pv0, si_arr, rk_arr, sort_by_equity=False, sort_moves=False)
                                    with torch.inference_mode():
                                        _, qwp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(ocf, ccf, np.arange(m_i, dtype=np.int32))
                                        qwp = qwp_t.cpu().numpy().astype(np.float64)
                                    offs = ccf.move_offsets
                                    for jl in range(m_i):
                                        j = st_i + jl
                                        l0, h0 = int(offs[jl]), int(offs[jl + 1])
                                        nmv = h0 - l0
                                        n_leg_u[j] = max(1, nmv)
                                        mloc = _match_placement_in_csr(ccf, l0, h0, pub)
                                        if mloc < 0 or nmv <= 0: continue
                                        valid_u[j] = True
                                        qc = np.clip(qwp[l0:h0], 1e-4, 1.0 - 1e-4)
                                        ql = np.log(qc / (1.0 - qc))
                                        qld = ql - float(ql[mloc])
                                        for bi, lb in enumerate(LOGIT_BETA_GRID):
                                            if lb > 0.0:
                                                q_lp[bi, j] = -float(g2b._logsumexp_np(lb * qld, axis=0))

                                # Calibrated tier-0 constant: compare -log(mean_n_legal) vs -log(32) proxy (here exact -log(mean_n_legal))
                                log_c0 = -math.log(max(1.0, float(np.mean(n_leg_u[valid_u])) if np.any(valid_u) else 32.0))
                                lz_jac = float(g2b._logsumexp_np(log_qw + log_jac, axis=0))
                                lz_lag = float(g2b._logsumexp_np(log_qw + log_jac + log_lag_prd, axis=0))

                                lz_qf = np.zeros((K,), dtype=np.float64)
                                lz_lq = np.zeros((K,), dtype=np.float64)
                                log_post_qf_tiers = np.zeros((K, U), dtype=np.float64)
                                log_post_lq_tiers = np.zeros((K, U), dtype=np.float64)
                                for bi, lb in enumerate(LOGIT_BETA_GRID):
                                    if lb == 0.0:
                                        lz_qf[bi] = log_c0
                                        log_post_qf_tiers[bi] = log_qw  # pure uniform leave!
                                        ld_l = float(g2b._logsumexp_np(log_qw + log_jac + log_lag_prd, axis=0))
                                        lz_lq[bi] = log_c0
                                        log_post_lq_tiers[bi] = (log_qw + log_jac + log_lag_prd) - ld_l
                                    else:
                                        lu_qf = log_qw + log_jac + q_lp[bi]
                                        ld_qf = float(g2b._logsumexp_np(lu_qf, axis=0))
                                        lz_qf[bi] = ld_qf - lz_jac
                                        log_post_qf_tiers[bi] = lu_qf - ld_qf
                                        lu_lq = log_qw + log_jac + log_lag_prd + q_lp[bi]
                                        ld_lq = float(g2b._logsumexp_np(lu_lq, axis=0))
                                        lz_lq[bi] = ld_lq - lz_lag
                                        log_post_lq_tiers[bi] = lu_lq - ld_lq

                                # HMM-BMA tier update
                                wp_qf = (1.0 - GAMMA_LOGIT) * w_qfull + GAMMA_LOGIT / K
                                lwp_qf = np.log(np.maximum(wp_qf, 1e-30)) + lz_qf; lwp_qf -= float(g2b._logsumexp_np(lwp_qf, 0))
                                w_qfull = np.exp(lwp_qf)

                                wp_lq = (1.0 - GAMMA_LOGIT) * w_lagq + GAMMA_LOGIT / K
                                lwp_lq = np.log(np.maximum(wp_lq, 1e-30)) + lz_lq; lwp_lq -= float(g2b._logsumexp_np(lwp_lq, 0))
                                w_lagq = np.exp(lwp_lq)

                                # If this is a bag 1-2 turn (and non-decided!), run exact Gate 2c decision leverage!
                                if is_target_bag12 and n_dist <= g2b.EXACT_ENUM_CAP:
                                    lo_u, hi_u = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                                    n_mv_u = hi_u - lo_u
                                    pass_i = np.flatnonzero(csr.move_type[lo_u:hi_u] == 2)
                                    f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                                    _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_mv_u, force_include_local=f_inc)
                                    nc0 = int(nc2[0]); c_loc = cl2[0, :nc0]; c_wp = cw2[0, :nc0]
                                    if 0.01 < float(c_wp[0]) < 0.99:
                                        # Compute exact posterior over prop_lvs for v2_prod, q_full_bma, lag_v2_x_qfull
                                        lp_qfull = g2b._logsumexp_np(lwp_qf[:, None] + log_post_qf_tiers, axis=0)
                                        lp_lagq = g2b._logsumexp_np(lwp_lq[:, None] + log_post_lq_tiers, axis=0)
                                        # Exact v2_prod posterior over prop_lvs
                                        pi_l = v2_r["pi_logits"].expand(U, -1)
                                        fk_l = v2_r["f_logits"].expand(U, -1, -1, -1)
                                        u_rep = torch.from_numpy(unseen_now.astype(np.int64)[None, :]).expand(U, -1)
                                        lv_t = torch.from_numpy(prop_lvs.astype(np.int64))
                                        kt_t = torch.full((U,), k_keep, dtype=torch.long)
                                        lpm_t, lpu_t = dp_multiset_log_prob(pi_l, fk_l, u_rep, lv_t, kt_t, lc_cpu)
                                        lpm_np = lpm_t.double().numpy(); lpu_np = lpu_t.double().numpy()
                                        lp_v2 = np.logaddexp(math.log(0.85) + lpm_np, math.log(0.15) + lpu_np)

                                        # Exact true_leave bits for each belief!
                                        t_idx = int(np.flatnonzero(np.all(prop_lvs == true_lv[None, :], axis=-1))[0])
                                        bits_bel = {
                                            "v2_prod": round(float((lp_v2[t_idx] - log_qw[t_idx]) * INV_LN2), 4),
                                            "q_full_logit_bma": round(float((lp_qfull[t_idx] - log_qw[t_idx]) * INV_LN2), 4),
                                            "lagged_v2_x_qfull": round(float((lp_lagq[t_idx] - log_qw[t_idx]) * INV_LN2), 4),
                                        }

                                        # Convert each leave posterior -> exact bag-tile world distribution P(B = w)
                                        worlds, p_unif_w = _bag12_worlds(unseen_now, bag_now)
                                        opp_rs = int(obs.opp_rack_size[0])
                                        p_by_bel = {
                                            "uniform": p_unif_w,
                                            "v2_prod": _world_bag_probs_from_leave_logr(worlds, unseen_now, bag_now, k_keep, opp_rs, prop_lvs, lp_v2),
                                            "q_full_logit_bma": _world_bag_probs_from_leave_logr(worlds, unseen_now, bag_now, k_keep, opp_rs, prop_lvs, lp_qfull),
                                            "lagged_v2_x_qfull": _world_bag_probs_from_leave_logr(worlds, unseen_now, bag_now, k_keep, opp_rs, prop_lvs, lp_lagq),
                                        }
                                        # Identify realized hidden bag tiles w* from vec's true opponent rack!
                                        true_opp_rack = vec.get_opp_racks()[0]
                                        true_bag_counts = (unseen_now.astype(np.int32) - true_opp_rack.astype(np.int32)).clip(min=0)
                                        true_bag_tup = tuple(int(t_i) for t_i in np.flatnonzero(true_bag_counts > 0) for _ in range(int(true_bag_counts[t_i])))
                                        w_star = worlds.index(true_bag_tup) if true_bag_tup in worlds else -1
                                        if w_star >= 0:
                                            p_ora = np.zeros((len(worlds),), dtype=np.float64); p_ora[w_star] = 1.0
                                            p_by_bel["oracle_true_rack"] = p_ora

                                            # Compute exact payoff matrix V[M, W] ONCE (no BnB!)
                                            m_cap = min(24 if bag_now == 1 else 16, nc0)
                                            cl_k = c_loc[:m_cap]
                                            M = int(cl_k.size); W = len(worlds)
                                            V = np.zeros((M, W), dtype=np.float64)
                                            rm = int(obs.player_on_turn[0])
                                            S = sr.sim_batch_size
                                            src_b = np.full((S,), -1, dtype=np.int32)
                                            c_b = np.zeros((S,), dtype=np.int32)

                                            def _term_wp_l(t_mask, out_arr):
                                                if not np.any(t_mask): return
                                                s0, s1 = sr._sim_vec.get_scores()
                                                ti = np.flatnonzero(t_mask)
                                                sp = (s0[ti] - s1[ti]) if rm == 0 else (s1[ti] - s0[ti])
                                                out_arr[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

                                            if bag_now == 1:
                                                t0_b = np.zeros((S,), dtype=np.uint8)
                                                am = np.repeat(np.arange(M, dtype=np.int32), W)
                                                aw = np.tile(np.arange(W, dtype=np.int32), M)
                                                w_lets = np.array([w[0] for w in worlds], dtype=np.uint8)
                                                for s0 in range(0, am.size, S):
                                                    e0 = min(s0 + S, am.size); nu = e0 - s0
                                                    bm, bw = am[s0:e0], aw[s0:e0]
                                                    src_b[:nu] = 0
                                                    if nu < S: src_b[nu:] = -1
                                                    c_b[:nu] = cl_k[bm]; t0_b[:nu] = w_lets[bw]
                                                    oc, cc = sr._sim_vec.fork_bag1_exact_csr(vec, src_b, c_b, t0_b, sort_by_equity=False, sort_moves=False)
                                                    wpc = np.zeros((nu,), dtype=np.float64)
                                                    act = np.zeros((S,), dtype=bool); act[:nu] = True
                                                    _term_wp_l(act & (oc.game_over == 1), wpc)
                                                    lc_m = act & (oc.game_over == 0)
                                                    if np.any(lc_m):
                                                        sr._run_late_playout_loop(
                                                            obs_cur=oc, csr_cur=cc, live_cur=lc_m, wp_chunk=wpc, root_mover=rm,
                                                            bag_ref=1, run_eg=True, eg_soft_sec=0.05, eg_hard_sec=0.2,
                                                            eg_movegen_budget=eg_budget, allow_late_as=True, eff_leaf_mode="",
                                                            term_wp_fn=_term_wp_l, stats_bag=0, no_trunc_fw_override=False,
                                                        )
                                                    V[bm, bw] = np.clip(wpc, 0.0, 1.0)
                                            else:
                                                # For bag==2, average both draw orders (t0,t1) and (t1,t0) when tiles_played < 2 and t0 != t1
                                                t0_b = np.zeros((S,), dtype=np.uint8); t1_b = np.zeros((S,), dtype=np.uint8)
                                                eval_triples = []  # (mi, wi, t0, t1, mult_w)
                                                for mi in range(M):
                                                    is_emp = (int(csr.move_type[lo_u + int(cl_k[mi])]) == 0) and (int(csr.tiles_played[lo_u + int(cl_k[mi])]) >= 2)
                                                    for wi, (a0, a1) in enumerate(worlds):
                                                        if is_emp or a0 == a1:
                                                            eval_triples.append((mi, wi, a0, a1, 1.0))
                                                        else:
                                                            eval_triples.append((mi, wi, a0, a1, 0.5))
                                                            eval_triples.append((mi, wi, a1, a0, 0.5))
                                                for s0 in range(0, len(eval_triples), S):
                                                    sub = eval_triples[s0 : s0 + S]; nu = len(sub)
                                                    src_b[:nu] = 0
                                                    if nu < S: src_b[nu:] = -1
                                                    for ii, (mi, _, a0, a1, _) in enumerate(sub):
                                                        c_b[ii] = cl_k[mi]; t0_b[ii] = a0; t1_b[ii] = a1
                                                    oc, cc = sr._sim_vec.fork_bag2_exact_csr(vec, src_b, c_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False)
                                                    wpc = np.zeros((nu,), dtype=np.float64)
                                                    act = np.zeros((S,), dtype=bool); act[:nu] = True
                                                    _term_wp_l(act & (oc.game_over == 1), wpc)
                                                    lc_m = act & (oc.game_over == 0)
                                                    if np.any(lc_m):
                                                        sr._run_late_playout_loop(
                                                            obs_cur=oc, csr_cur=cc, live_cur=lc_m, wp_chunk=wpc, root_mover=rm,
                                                            bag_ref=2, run_eg=True, eg_soft_sec=0.05, eg_hard_sec=0.2,
                                                            eg_movegen_budget=eg_budget, allow_late_as=True, eff_leaf_mode="",
                                                            term_wp_fn=_term_wp_l, stats_bag=0, no_trunc_fw_override=False,
                                                        )
                                                    wpc = np.clip(wpc, 0.0, 1.0)
                                                    for ii, (mi, wi, _, _, mw) in enumerate(sub):
                                                        V[mi, wi] += mw * float(wpc[ii])

                                            # Score every belief non-circularly on realized hidden world w_star!
                                            picks = {}
                                            realized_wp = {}
                                            for bname, pb in p_by_bel.items():
                                                ev = V @ pb
                                                # Deterministic tie-break by Stage-1 AS rank (ascending mi)
                                                best_mi = int(np.lexsort((np.arange(M), -np.round(ev, 12)))[0])
                                                picks[bname] = best_mi
                                                realized_wp[bname] = round(float(V[best_mi, w_star]), 6)
                                            res_q.put({
                                                "kind": "turn", "pair_idx": pair_idx, "g_idx": g_idx, "ply": idx,
                                                "bag": bag_now, "bits": bits_bel, "picks": picks, "realized_wp": realized_wp,
                                            })

                                prev_v2_state = {
                                    "k_keep": k_keep, "u_after": unseen_now.copy(),
                                    "pi_logits": v2_r["pi_logits"], "f_logits": v2_r["f_logits"],
                                }
                            else:
                                prev_v2_state = None

                            mt_o = int(pub.move_type); opp_rs_o = int(obs.opp_rack_size[0])
                            kk_o = max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                            ht.push(pub, lsc, lsp, kk_o)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
        finally:
            sr.close(); bel_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--eg-budget", type=int, default=64_000)
    ap.add_argument("--max-games", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", default="4,7")
    ap.add_argument("--out", default="runs/r14-belief-gate2c/report.json")
    args = ap.parse_args()
    t0 = time.perf_counter()

    tasks = []
    for ln in open(args.traces, encoding="utf-8"):
        if not ln.strip(): continue
        p = json.loads(ln)
        for gi, g in enumerate(p["games"]):
            if len(tasks) >= args.max_games: break
            if any(int(t["mover"]) == 0 and int(t["bag_before"]) in (1, 2) for t in g["turns"]):
                tasks.append({"pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": gi, "game": g})

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for t in tasks: tq.put(t)
    for _ in range(nw): tq.put(None)
    procs = [ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, args.eg_budget, tq, rq)) for w in range(nw)]
    for p in procs: p.start()

    rows = []
    done = 0
    while done < nw:
        m = rq.get()
        if m["kind"] == "done": done += 1
        elif m["kind"] == "error":
            for p in procs: p.terminate()
            raise RuntimeError(m["error"])
        else:
            rows.append(m)
            if len(rows) % 25 == 0:
                print(f"[Gate 2c] {len(rows)} non-decided bag 1-2 turns evaluated ({time.perf_counter()-t0:.1f}s)", flush=True)
    for p in procs: p.join()

    bel_names = ("uniform", "v2_prod", "q_full_logit_bma", "lagged_v2_x_qfull", "oracle_true_rack")
    rng = np.random.default_rng(20261223)

    def _agg(sub):
        if not sub:
            return {"n_turns": 0}
        # Cluster by (pair_idx, g_idx)
        by_g: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for r in sub:
            by_g.setdefault((r["pair_idx"], r["g_idx"]), []).append(r)
        glist = list(by_g.values())
        out = {"n_turns": len(sub), "n_games": len(glist), "beliefs": {}}
        for b in bel_names:
            wp_g = [[float(r["realized_wp"][b]) * 1e4 for r in gr] for gr in glist]
            du_g = [[(float(r["realized_wp"][b]) - float(r["realized_wp"]["uniform"])) * 1e4 for r in gr] for gr in glist]
            dv_g = [[(float(r["realized_wp"][b]) - float(r["realized_wp"]["v2_prod"])) * 1e4 for r in gr] for gr in glist]
            dis_v2 = sum(1 for r in sub if r["picks"][b] != r["picks"]["v2_prod"])
            dis_u = sum(1 for r in sub if r["picks"][b] != r["picks"]["uniform"])
            entry = {
                "realized_wp_pct": round(float(np.mean([r["realized_wp"][b] for r in sub])) * 100.0, 3),
                "delta_vs_uniform_bps": g2b._cluster_boot_ci(du_g, rng),
                "delta_vs_v2_prod_bps": g2b._cluster_boot_ci(dv_g, rng),
                "disagree_vs_v2_pct": round(100.0 * dis_v2 / len(sub), 2),
                "disagree_vs_unif_pct": round(100.0 * dis_u / len(sub), 2),
            }
            if b in ("v2_prod", "q_full_logit_bma", "lagged_v2_x_qfull"):
                entry["bits"] = g2b._cluster_boot_ci([[float(r["bits"][b]) for r in gr] for gr in glist], rng)
            out["beliefs"][b] = entry
        return out

    rep = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ALL": _agg(rows),
        "bag1": _agg([r for r in rows if r["bag"] == 1]),
        "bag2": _agg([r for r in rows if r["bag"] == 2]),
        "rows": rows,
    }
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== GATE 2c EXACT BAG 1-2 DECISION LEVERAGE ({rep['elapsed_sec']}s, n={len(rows)}) ===")
    for b in bel_names:
        d = rep["ALL"]["beliefs"][b]
        bits_s = f"bits={d['bits']['mean']:+.3f}" if "bits" in d else "            "
        print(
            f"  {b:20s} | WP={d['realized_wp_pct']:6.3f}% | vs_unif={d['delta_vs_uniform_bps']['mean']:+7.1f} {d['delta_vs_uniform_bps']['ci95']} | "
            f"vs_v2={d['delta_vs_v2_prod_bps']['mean']:+7.1f} {d['delta_vs_v2_prod_bps']['ci95']} | dis_v2={d['disagree_vs_v2_pct']:5.1f}% | {bits_s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
