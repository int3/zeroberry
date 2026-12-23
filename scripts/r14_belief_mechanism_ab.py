#!/usr/bin/env python3
"""Workstream 2 — Fable's 10-Min Mechanism Split (a)/(b) + Astra's Exact Truncation Audit.

Directly decomposes WHY `as4_logit_bma` beat `v2_prod` by `+0.52` bits on Macondo MID and `+0.73` bits
on Human MID (`runs/r14-belief-gate2b/report.json`):
  - **(a) Scorer quality (`Q` vs `AS-4L`, ZERO truncation):**
    Computes `q_full_logit_bma` using `q_wp_np` across **100% of ALL legal moves** (zero top-K truncation!)
    on identical proposal leaves as `as4_logit_bma`.
  - **(b) Single-tile additive ceiling vs multi-tile full-rack synergy:**
    For each turn & tier `beta`, fits the optimal additive per-tile model
    `log pi_beta(a_obs | placed + L) ~ c + sum_t theta_t * L_t` on the `512` proposal leaves (excluding
    `true_leave`!) via exact least-squares, normalizes over the proposal leaves, and evaluates on the
    held-out `true_leave`. This upper-bounds what ANY single-tile `M=1` product model (like `V2` 27-tile
    `AS-4L` counterfactuals) can extract from `AS-4L`!
  - **(c) Exact `AS-4L` truncation audit (Astra):**
    On a stratified subset of turns, scores **100% of ALL legal moves** with `AS-4L` and compares
    exact `AS-4L` omitted mass & log-likelihood against `Q` top-`K` in `{8, 16, 32, 64}`.
"""

from __future__ import annotations

import argparse
import hashlib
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
import eval_nigel_elbbarcs as elb  # noqa: E402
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
)
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

INV_LN2 = g2b.INV_LN2
LOGIT_BETA_GRID = g2b.LOGIT_BETA_GRID
GAMMA_LOGIT = 0.35  # dev-fitted interior optimum from Gate 2b


def _fit_additive_surrogate_and_score(
    prop_leaves: np.ndarray,      # [U, 27] uint8
    prop_weights: np.ndarray,     # [U] probability weights summing to 1
    lp_u: np.ndarray,             # [U] log pi_beta(a_obs | R)
    valid_u: np.ndarray,          # [U] bool
    true_leave: np.ndarray,       # [27] uint8
    log_q_weights: np.ndarray,    # [U] log weights
    log_jac_u: np.ndarray,        # [U]
    log_jac_t: float,
) -> tuple[float, float]:
    """Fit weighted ridge-stabilized linear surrogate `c + theta @ L` on valid proposal leaves ONLY,
    then score held-out `true_leave` normalized over the proposal leaves.
    Returns `(log_ratio_true_over_p0, log_Z_surrogate)`."""
    vm = valid_u & np.isfinite(lp_u) & (lp_u > -1e8)
    n_v = int(np.sum(vm))
    if n_v < 8:
        return 0.0, float(g2b._logsumexp_np(log_q_weights + log_jac_u + lp_u, 0))
    X = prop_leaves[vm].astype(np.float64)
    y = lp_u[vm].astype(np.float64)
    w = np.maximum(prop_weights[vm], 1e-12)
    w = w / w.sum()
    # Active tile columns with variance > 0
    nz_cols = np.flatnonzero(X.max(axis=0) > X.min(axis=0))
    if nz_cols.size == 0:
        pred_u = np.full((prop_leaves.shape[0],), float(np.dot(w, y)), dtype=np.float64)
        pred_t = float(np.dot(w, y))
    else:
        Xs = X[:, nz_cols]
        # Design matrix [1, Xs] with tiny 1e-4 ridge on slopes (not intercept) for rank-deficient collinearity
        # (since sum_c L_c = k_keep is constant!)
        A = np.concatenate([np.ones((n_v, 1), dtype=np.float64), Xs], axis=1)
        sw = np.sqrt(w)[:, None]
        Aw = A * sw
        yw = y * sw[:, 0]
        reg = np.eye(A.shape[1], dtype=np.float64) * 1e-4
        reg[0, 0] = 0.0
        coef = np.linalg.solve(Aw.T @ Aw + reg, Aw.T @ yw)
        pred_u = coef[0] + prop_leaves[:, nz_cols].astype(np.float64) @ coef[1:]
        pred_t = float(coef[0] + true_leave[nz_cols].astype(np.float64) @ coef[1:])
        # Clip extreme extrapolations on unseen combinations to observed range
        y_lo, y_hi = float(y.min()), float(y.max())
        pred_u = np.clip(pred_u, y_lo - 2.0, y_hi + 2.0)
        pred_t = float(np.clip(pred_t, y_lo - 2.0, y_hi + 2.0))
    log_num = log_jac_t + pred_t
    log_den = float(g2b._logsumexp_np(log_q_weights + log_jac_u + pred_u, axis=0))
    log_z_jac = float(g2b._logsumexp_np(log_q_weights + log_jac_u, axis=0))
    return log_num - log_den, log_den - log_z_jac


def _eval_turn_mech(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after,
    prev_board_tiles: np.ndarray,
    public_move,
    last_score: int,
    hist_arr: np.ndarray,
    true_leave: np.ndarray,
    belief_pol: NeuralRackBeliefPolicy,
    as12_pol: AfterStateRerankerPolicy,
    ro4_pol: AfterStateRerankerPolicy,
    n_prop: int,
    do_trunc_audit: bool,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    if int(public_move.move_type) != 0 or public_move.placed_counts is None:
        return None
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1:
        return None
    unseen_after = obs_after.unseen_counts[0].copy()
    k_keep = int(true_leave.sum())
    if k_keep <= 0 or k_keep > 6 or int(unseen_after.sum()) < k_keep or np.any(true_leave > unseen_after):
        return None

    # Belief v2 prod baseline
    v2_res = g2b._eval_v2_all_three(
        belief_pol, obs_after, prev_vec, prev_board_tiles, public_move, last_score, hist_arr, true_leave, k_keep, rng
    )

    n_distinct = g2b._count_distinct_multiset_leaves(unseen_after, k_keep)
    is_exact = n_distinct <= g2b.EXACT_ENUM_CAP
    if is_exact:
        prop_leaves = g2b._enumerate_multiset_leaves(unseen_after, k_keep)
        U = int(prop_leaves.shape[0])
        log_q_weights = g2b._log_p0_leaves(prop_leaves, unseen_after, k_keep)
        t_m = np.flatnonzero(np.all(prop_leaves == true_leave[None, :], axis=-1))
        if t_m.size == 0:
            return None
        true_idx = int(t_m[0])
        eval_leaves = prop_leaves
        U_eval = U
    else:
        pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen_after.astype(np.int32))
        n_pool = int(pool_tiles.size)
        raw_lvs = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool_tiles[rng.choice(n_pool, size=k_keep, replace=False)]
            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        prop_leaves, counts = np.unique(raw_lvs, axis=0, return_counts=True)
        U = int(prop_leaves.shape[0])
        eval_leaves = np.concatenate([prop_leaves, true_leave[None, :]], axis=0)
        U_eval = U + 1
        true_idx = U
        log_q_weights = np.log(counts.astype(np.float64)) - math.log(float(n_prop))

    placed = public_move.placed_counts.astype(np.uint8)
    racks_eval = eval_leaves + placed[None, :]
    log_jac = g2b._log_rack_leave_jacobian(eval_leaves, placed)

    q_pol = as12_pol.proposal_policy
    max_k = g2b.TOP_K_AS + 2
    as4_logit_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as_k_cnt = np.zeros((U_eval,), dtype=np.int32)
    obs_matched = np.zeros((U_eval,), dtype=bool)
    # Full-legal (ZERO truncation!) Q log-likelihoods for every beta in LOGIT_BETA_GRID!
    q_full_lp = np.full((len(LOGIT_BETA_GRID), U_eval), -1e9, dtype=np.float64)
    n_legal_vec = np.ones((U_eval,), dtype=np.int32)

    # Optional exact AS-4L full-legal truncation audit on true_leave rack only
    trunc_audit: dict[str, float] | None = None

    chunk = int(work_vec.batch_size)
    device = ro4_pol.device
    for start in range(0, U_eval, chunk):
        end = min(U_eval, start + chunk)
        m = end - start
        src_idx = np.full((chunk,), -1, dtype=np.int32); src_idx[:m] = 0
        racks = np.zeros((chunk, ALPHABET_SIZE), dtype=np.uint8)
        racks[:m] = racks_eval[start:end]
        obs_cf, csr_cf = work_vec.fork_set_mover_rack_csr(prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False)
        live_envs = np.arange(m, dtype=np.int32)
        with torch.inference_mode():
            _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(obs_cf, csr_cf, live_envs)
            q_wp_np = q_wp_t.cpu().numpy().astype(np.float64)
        offsets = csr_cf.move_offsets
        scores = csr_cf.score

        cand_flat_list: list[np.ndarray] = []
        cand_par_list: list[np.ndarray] = []
        cand_obs_pos: list[int] = []
        cand_counts_m: list[int] = []

        for j_loc in range(m):
            j = start + j_loc
            lo, hi = int(offsets[j_loc]), int(offsets[j_loc + 1])
            n_mv = hi - lo
            n_legal_vec[j] = max(1, n_mv)
            m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
            if m_loc < 0 or n_mv <= 0:
                cand_counts_m.append(0); cand_obs_pos.append(-1); continue
            obs_matched[j] = True
            wps = q_wp_np[lo:hi]
            # Exact ZERO-truncation Q log-odds likelihood over ALL n_mv legal moves!
            qc = np.clip(wps, 1e-4, 1.0 - 1e-4)
            ql = np.log(qc / (1.0 - qc))
            qld = ql - float(ql[m_loc])
            for bi, lb in enumerate(LOGIT_BETA_GRID):
                if lb > 0.0:
                    q_full_lp[bi, j] = -float(g2b._logsumexp_np(lb * qld, axis=0))

            k_q = min(g2b.TOP_K_AS - 1, n_mv)
            top_q = np.argpartition(-wps, k_q - 1)[:k_q] if n_mv > k_q else np.arange(n_mv, dtype=np.int64)
            best_sc = int(np.argmax(scores[lo:hi]))
            cset = sorted({int(x) for x in top_q} | {best_sc, int(m_loc)})
            c_arr = np.asarray(cset, dtype=np.int64)
            cand_flat_list.append(lo + c_arr)
            cand_par_list.append(np.full((c_arr.size,), j_loc, dtype=np.int32))
            cand_counts_m.append(int(c_arr.size))
            cand_obs_pos.append(cset.index(int(m_loc)))

            # Exact AS-4L full-legal truncation audit on true_leave rack (comparing K=8,16,32,64 vs ALL legal!)
            if do_trunc_audit and j == true_idx and n_mv > 8 and n_mv <= 1500:
                all_idx = np.arange(n_mv, dtype=np.int64)
                pre_bt1 = obs_cf.board_tiles[j_loc : j_loc + 1].reshape(1, 225)
                pre_bb1 = obs_cf.board_is_blank[j_loc : j_loc + 1].reshape(1, 225)
                cf_all = lo + all_idx
                par_all = np.zeros((n_mv,), dtype=np.int32)
                as_v = ro4_pol._pool.compute(
                    pre_board_tiles=pre_bt1, pre_board_is_blank=pre_bb1, parent_idx=par_all,
                    move_type=csr_cf.move_type[cf_all], row=csr_cf.row[cf_all], col=csr_cf.col[cf_all],
                    direction=csr_cf.dir[cf_all], tiles_length=csr_cf.tiles_length[cf_all],
                    tiles=csr_cf.tiles[cf_all], tile_is_blank=csr_cf.tile_is_blank[cf_all], copy_output=False,
                )
                mt_a = csr_cf.move_type[cf_all]; ms_a = csr_cf.score[cf_all]
                tp_a = csr_cf.tiles_played[cf_all]; bg_a = csr_cf.is_bingo[cf_all]; lv_a = csr_cf.leave_counts[cf_all]
                u_a = np.repeat(obs_cf.unseen_counts[j_loc : j_loc + 1], n_mv, axis=0)
                ex_m = mt_a == 1
                if np.any(ex_m):
                    ret = obs_cf.my_rack[j_loc].astype(np.int16)[None, :] - lv_a[ex_m].astype(np.int16)
                    u_a[ex_m] = np.clip(u_a[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)
                sc_a = np.repeat(obs_cf.scalars[j_loc : j_loc + 1, :6], n_mv, axis=0)
                awp_all = np.empty((n_mv,), dtype=np.float64)
                bs = ro4_pol.as_batch_size
                with torch.inference_mode():
                    for s0 in range(0, n_mv, bs):
                        e0 = min(s0 + bs, n_mv)
                        pr, _ = ro4_pol._eval_as_batch(
                            torch.from_numpy(np.ascontiguousarray(as_v.board_tiles[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(as_v.board_is_blank[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(as_v.cross_sets[s0:e0].astype(np.int32, copy=False))).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(as_v.cross_scores[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(as_v.anchors[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(as_v.newly_placed[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(lv_a[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(u_a[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(sc_a[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(mt_a[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(ms_a[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(tp_a[s0:e0])).to(device, non_blocking=True),
                            torch.from_numpy(np.ascontiguousarray(bg_a[s0:e0])).to(device, non_blocking=True),
                            fast_single=True,
                        )
                        awp_all[s0:e0] = (pr[:, 2] + 0.5 * pr[:, 1]).cpu().numpy().astype(np.float64)
                ac = np.clip(awp_all, 1e-4, 1.0 - 1e-4)
                al = np.log(ac / (1.0 - ac))
                # Softmax mass at beta_logit=16 (mid-tier) and best-action recall across Q top-K!
                ad16 = (al - float(al.max())) * 16.0
                ap16 = np.exp(ad16 - float(g2b._logsumexp_np(ad16, axis=0)))
                best_as_i = int(np.argmax(al))
                q_ord = np.argsort(-wps)
                trunc_audit = {"n_legal": n_mv}
                for K_t in (8, 16, 32, 64):
                    tk = set(q_ord[: min(K_t, n_mv)].tolist()) | {int(m_loc)}
                    idx_t = np.asarray(sorted(tk), dtype=np.int64)
                    trunc_audit[f"omit_as16_K{K_t}"] = round(max(0.0, 1.0 - float(ap16[idx_t].sum())), 5)
                    trunc_audit[f"best_recall_K{K_t}"] = 1.0 if best_as_i in tk else 0.0

        if cand_flat_list:
            cand_flat = np.concatenate(cand_flat_list)
            cand_par = np.concatenate(cand_par_list)
            n_items = int(cand_flat.size)
            pre_bt = obs_cf.board_tiles[:m].reshape(m, 225)
            pre_bb = obs_cf.board_is_blank[:m].reshape(m, 225)
            as_view = ro4_pol._pool.compute(
                pre_board_tiles=pre_bt, pre_board_is_blank=pre_bb, parent_idx=cand_par,
                move_type=csr_cf.move_type[cand_flat], row=csr_cf.row[cand_flat], col=csr_cf.col[cand_flat],
                direction=csr_cf.dir[cand_flat], tiles_length=csr_cf.tiles_length[cand_flat],
                tiles=csr_cf.tiles[cand_flat], tile_is_blank=csr_cf.tile_is_blank[cand_flat], copy_output=False,
            )
            pre_unseen = obs_cf.unseen_counts[:m]; pre_rack = obs_cf.my_rack[:m]; pre_sc = obs_cf.scalars[:m, :6]
            mt_arr = csr_cf.move_type[cand_flat]; ms_arr = csr_cf.score[cand_flat]
            tp_arr = csr_cf.tiles_played[cand_flat]; bg_arr = csr_cf.is_bingo[cand_flat]; lv_arr = csr_cf.leave_counts[cand_flat]
            unseen_after_arr = pre_unseen[cand_par].copy()
            exch_mask = mt_arr == 1
            if np.any(exch_mask):
                returned = pre_rack[cand_par[exch_mask]].astype(np.int16) - lv_arr[exch_mask].astype(np.int16)
                unseen_after_arr[exch_mask] = np.clip(unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255).astype(np.uint8)
            as4_wp = np.empty((n_items,), dtype=np.float64)
            bs = ro4_pol.as_batch_size
            with torch.inference_mode():
                for s in range(0, n_items, bs):
                    e = min(s + bs, n_items)
                    p_sub = cand_par[s:e]
                    probs, _ = ro4_pol._eval_as_batch(
                        torch.from_numpy(np.ascontiguousarray(as_view.board_tiles[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(as_view.board_is_blank[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(as_view.cross_sets[s:e].astype(np.int32, copy=False))).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(as_view.cross_scores[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(as_view.anchors[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(as_view.newly_placed[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(lv_arr[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(unseen_after_arr[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(pre_sc[p_sub])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(mt_arr[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(ms_arr[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(tp_arr[s:e])).to(device, non_blocking=True),
                        torch.from_numpy(np.ascontiguousarray(bg_arr[s:e])).to(device, non_blocking=True),
                        fast_single=True,
                    )
                    as4_wp[s:e] = (probs[:, 2] + 0.5 * probs[:, 1]).cpu().numpy().astype(np.float64)
            pos = 0
            for j_loc in range(m):
                j = start + j_loc
                cnt = cand_counts_m[j_loc]
                if cnt <= 0:
                    continue
                vals = as4_wp[pos : pos + cnt]
                pos += cnt
                opos = cand_obs_pos[j_loc]
                vc = np.clip(vals, 1e-4, 1.0 - 1e-4)
                lvals = np.log(vc / (1.0 - vc))
                ld = lvals - float(lvals[opos])
                ld[opos] = ld[0]; ld[0] = 0.0
                as4_logit_deltas[j, :cnt] = ld.astype(np.float32)
                as_k_cnt[j] = cnt

    if not bool(obs_matched[true_idx]):
        return None

    valid_u = obs_matched[:U]
    prop_w = np.exp(log_q_weights - float(g2b._logsumexp_np(log_q_weights, axis=0)))
    log_jac_u = log_jac[:U]
    log_jac_t = float(log_jac[true_idx])
    log_z_jac = float(g2b._logsumexp_np(log_q_weights + log_jac_u, axis=0))
    mean_k_as = float(np.mean(as_k_cnt[:U][valid_u])) if np.any(valid_u) else float(g2b.TOP_K_AS)
    mean_k_q = float(np.mean(n_legal_vec[:U][valid_u])) if np.any(valid_u) else 100.0
    log_c0_as = -math.log(max(1.0, mean_k_as))
    log_c0_q = -math.log(max(1.0, mean_k_q))

    tiers: dict[str, dict[str, list[float]]] = {
        "q_full": {"log_r_true": [], "log_Z": []},
        "q_add": {"log_r_true": [], "log_Z": []},
        "as4_full": {"log_r_true": [], "log_Z": []},
        "as4_add": {"log_r_true": [], "log_Z": []},
    }
    for bi, lb in enumerate(LOGIT_BETA_GRID):
        if lb == 0.0:
            tiers["q_full"]["log_r_true"].append(0.0); tiers["q_full"]["log_Z"].append(log_c0_q)
            tiers["q_add"]["log_r_true"].append(0.0); tiers["q_add"]["log_Z"].append(log_c0_q)
            tiers["as4_full"]["log_r_true"].append(0.0); tiers["as4_full"]["log_Z"].append(log_c0_as)
            tiers["as4_add"]["log_r_true"].append(0.0); tiers["as4_add"]["log_Z"].append(log_c0_as)
            continue

        # 1. Q full-legal (zero truncation!) & Q additive surrogate
        qlp_u = q_full_lp[bi, :U]
        qlp_t = float(q_full_lp[bi, true_idx])
        q_den = float(g2b._logsumexp_np(log_q_weights + log_jac_u + qlp_u, axis=0))
        tiers["q_full"]["log_r_true"].append((log_jac_t + qlp_t) - q_den)
        tiers["q_full"]["log_Z"].append(q_den - log_z_jac)
        q_ar, q_az = _fit_additive_surrogate_and_score(
            prop_leaves, prop_w, qlp_u, valid_u, true_leave, log_q_weights, log_jac_u, log_jac_t
        )
        tiers["q_add"]["log_r_true"].append(q_ar); tiers["q_add"]["log_Z"].append(q_az)

        # 2. AS-4L full-leave & AS-4L additive surrogate (exact upper bound for single-tile V2!)
        alp_u = np.full((U,), -1e9, dtype=np.float64)
        for j in range(U):
            if valid_u[j]:
                cnt = int(as_k_cnt[j])
                alp_u[j] = -float(g2b._logsumexp_np(lb * as4_logit_deltas[j, :cnt].astype(np.float64), axis=0))
        cnt_t = int(as_k_cnt[true_idx])
        alp_t = -float(g2b._logsumexp_np(lb * as4_logit_deltas[true_idx, :cnt_t].astype(np.float64), axis=0))
        a_den = float(g2b._logsumexp_np(log_q_weights + log_jac_u + alp_u, axis=0))
        tiers["as4_full"]["log_r_true"].append((log_jac_t + alp_t) - a_den)
        tiers["as4_full"]["log_Z"].append(a_den - log_z_jac)
        a_ar, a_az = _fit_additive_surrogate_and_score(
            prop_leaves, prop_w, alp_u, valid_u, true_leave, log_q_weights, log_jac_u, log_jac_t
        )
        tiers["as4_add"]["log_r_true"].append(a_ar); tiers["as4_add"]["log_Z"].append(a_az)

    return {
        "bag": bag_after,
        "k_keep": k_keep,
        "v2_prod_bits": round(float(v2_res["bits_prod"]), 5),
        "tiers": tiers,
        "trunc_audit": trunc_audit,
    }


def _worker(wid: int, gpu_id: int, weights_dir: str, n_prop: int, task_q: mp.Queue, res_q: mp.Queue) -> None:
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
        hl = int(bel_pol.model.config.hist_len)
        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0, \
                 VecGameEnv(ctx, batch_size=64, num_threads=2) as work_vec:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    pop = str(it["pop"]); gkind = str(it["kind"]); gid = str(it["gid"])
                    recs: list[dict[str, Any]] = []
                    if gkind == "selfplay":
                        vec.reset_paired(np.array([int(it["seed"])], dtype=np.uint64), np.array([int(it["start_seat"])], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = PublicHistoryTracker(hist_len=hl)
                        ply = 0
                        while not bool(obs.game_over[0]) and ply < 80:
                            seat = int(obs.player_on_turn[0])
                            lo = int(csr.move_offsets[0])
                            board_before = obs.board_tiles[0].copy(); rack_before = obs.my_rack[0].copy()
                            _, cl, _, _, _ = as_pol.score_top_k(obs, csr, live1, top_k=12)
                            ml = int(cl[0, 0])
                            if seat == 1:
                                pv0.copy_slot_from(vec, 0, 0)
                                mi = lo + ml
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi]); lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                true_lv = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]):
                                    r = _eval_turn_mech(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_lv,
                                        belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol, n_prop=n_prop,
                                        do_trunc_audit=(ply % 4 == 0), rng=np.random.default_rng(g2b._dseed("mab", pop, gid, ply)),
                                    )
                                    if r is not None: recs.append(r)
                                    mt_o = int(pub.move_type); opp_rs_o = int(obs.opp_rack_size[0])
                                    kk_o = max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    ht.push(pub, lsc, lsp, kk_o)
                            else:
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            ply += 1
                    elif gkind == "macondo_trace":
                        g = it["game"]
                        vec.reset_paired(np.array([int(it["seed"])], dtype=np.uint64), np.array([int(g["start_seat"])], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = PublicHistoryTracker(hist_len=hl)
                        for idx, t in enumerate(g["turns"]):
                            if bool(obs.game_over[0]): break
                            lo = int(csr.move_offsets[0]); board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy(); rack_before = obs.my_rack[0].copy()
                            mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
                            ml = mi - lo
                            if int(t["mover"]) == 1:
                                pv0.copy_slot_from(vec, 0, 0)
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi]); lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                true_lv = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]):
                                    r = _eval_turn_mech(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_lv,
                                        belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol, n_prop=n_prop,
                                        do_trunc_audit=(idx % 6 == 0), rng=np.random.default_rng(g2b._dseed("mab", pop, gid, idx)),
                                    )
                                    if r is not None: recs.append(r)
                                    mt_o = int(pub.move_type); opp_rs_o = int(obs.opp_rack_size[0])
                                    kk_o = max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    ht.push(pub, lsc, lsp, kk_o)
                            else:
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    elif gkind == "human_gcg":
                        gcg_text = Path(it["path"]).read_text(encoding="utf-8", errors="replace")
                        headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                        ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                        if not ok_rep or len(states) < 4:
                            res_q.put({"kind": "game", "pop": pop, "gid": gid, "turns": []}); continue
                        ht = PublicHistoryTracker(hist_len=hl)
                        bt_cur = np.zeros((15, 15), dtype=np.uint8); bb_cur = np.zeros((15, 15), dtype=np.uint8)
                        for idx, st_tr in enumerate(states):
                            seat = int(st_tr["seat"])
                            nxt_opp = str(states[idx + 1]["my_rack"]) if (idx + 1 < len(states) and int(states[idx + 1]["seat"]) == 1 - seat) else ""
                            if not nxt_opp: break
                            cgp = elb._cgp_from_board_racks(bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp, int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]))
                            try: vec.load_cgp(cgp, slot=0, turn_number=idx)
                            except Exception: break
                            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            ml = int(st_tr["played_ml"]); lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if ml < 0 or ml >= (hi - lo): break
                            mi = lo + ml; board_before = obs.board_tiles[0].copy(); rack_before = obs.my_rack[0].copy()
                            if seat == 1:
                                pv0.copy_slot_from(vec, 0, 0)
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi]); lsp = int(st_tr["my_score"]) - int(st_tr["opp_score"])
                                true_lv = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy(); bb_cur = obs_a.board_is_blank[0].copy()
                                if idx + 1 < len(states) and int(states[idx + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                    st_us = states[idx + 1]
                                    opp_rn = str(states[idx + 2]["my_rack"]) if (idx + 2 < len(states) and int(states[idx + 2]["seat"]) == 1) else ""
                                    if not opp_rn: break
                                    cgp_us = elb._cgp_from_board_racks(bt_cur, bb_cur, str(st_us["my_rack"]), opp_rn, int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]))
                                    try:
                                        vec.load_cgp(cgp_us, slot=0, turn_number=idx + 1)
                                        obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                    except Exception: break
                                    r = _eval_turn_mech(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs_us, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_lv,
                                        belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol, n_prop=n_prop,
                                        do_trunc_audit=(idx % 4 == 0), rng=np.random.default_rng(g2b._dseed("mab", pop, gid, idx)),
                                    )
                                    if r is not None: recs.append(r)
                                    mt_o = int(pub.move_type); opp_rs_o = int(obs_us.opp_rack_size[0])
                                    kk_o = max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    ht.push(pub, lsc, lsp, kk_o)
                            else:
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy(); bb_cur = obs_a.board_is_blank[0].copy()
                    res_q.put({"kind": "game", "pop": pop, "gid": gid, "turns": recs})
        finally:
            bel_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--human-dir", default="artifacts/tmp/elbbarcs/rawdata/gcg")
    ap.add_argument("--n-prop", type=int, default=512)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gpus", default="4,7")
    ap.add_argument("--out", default="runs/r14-belief-mechanism-ab/report.json")
    args = ap.parse_args()
    t0 = time.perf_counter()

    tasks = []
    for i in range(64):
        tasks.append({"pop": "sp_as10_eval", "kind": "selfplay", "gid": f"as10_{i}", "seed": 1_960_000 + i // 2, "start_seat": i % 2})
    m_cnt = 0
    for ln in open(args.traces, encoding="utf-8"):
        if not ln.strip() or m_cnt >= 128: break
        p = json.loads(ln)
        for gi, g in enumerate(p["games"]):
            if m_cnt >= 128: break
            tasks.append({"pop": "macondo_eval", "kind": "macondo_trace", "gid": f"mac_{p['pair_idx']}_{gi}", "seed": int(p["seed"]), "game": g})
            m_cnt += 1
    for fp in sorted(Path(args.human_dir).glob("*.gcg")):
        bn = fp.name
        if not (bn.startswith("TWL") or bn.startswith("OTCWL") or bn.startswith("NWL")): continue
        if (hashlib.blake2b(bn.encode("utf-8"), digest_size=4).digest()[0] & 1) == 0:
            tasks.append({"pop": "human_dev", "kind": "human_gcg", "gid": bn, "path": str(fp)})

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for t in tasks: tq.put(t)
    for _ in range(nw): tq.put(None)
    procs = [ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, args.n_prop, tq, rq)) for w in range(nw)]
    for p in procs: p.start()

    by_pop: dict[str, list[dict[str, Any]]] = {}
    done = 0
    while done < nw:
        m = rq.get()
        if m["kind"] == "done": done += 1
        elif m["kind"] == "error":
            for p in procs: p.terminate()
            raise RuntimeError(m["error"])
        elif m["turns"]:
            by_pop.setdefault(m["pop"], []).append(m)
    for p in procs: p.join()

    boot_rng = np.random.default_rng(20261223)
    arm_keys = ("v2_prod", "q_full_bma", "q_add_surrogate", "as4_full_bma", "as4_add_surrogate")
    summary: dict[str, Any] = {}
    trunc_summary: dict[str, Any] = {}
    for pop in ("sp_as10_eval", "macondo_eval", "human_dev"):
        gms = by_pop.get(pop, [])
        scores: dict[str, list[list[float]]] = {a: [] for a in arm_keys}
        bags: list[list[int]] = []
        tr_rows: list[dict[str, float]] = []
        for gm in gms:
            ts = gm["turns"]
            scores["v2_prod"].append([float(t["v2_prod_bits"]) for t in ts])
            scores["q_full_bma"].append(g2b._score_bma_game(ts, "q_full", GAMMA_LOGIT))
            scores["q_add_surrogate"].append(g2b._score_bma_game(ts, "q_add", GAMMA_LOGIT))
            scores["as4_full_bma"].append(g2b._score_bma_game(ts, "as4_full", GAMMA_LOGIT))
            scores["as4_add_surrogate"].append(g2b._score_bma_game(ts, "as4_add", GAMMA_LOGIT))
            bags.append([int(t["bag"]) for t in ts])
            for t in ts:
                if t["trunc_audit"] is not None:
                    tr_rows.append(t["trunc_audit"])

        pop_d: dict[str, Any] = {}
        for sname, sfn in (("ALL", lambda b: True), ("MID_ge15", lambda b: b >= 15), ("LATE_le14", lambda b: b <= 14)):
            pop_d[sname] = {}
            for a in arm_keys:
                ag = [[v for v, b in zip(sg, bg) if sfn(b)] for sg, bg in zip(scores[a], bags)]
                pop_d[sname][a] = g2b._cluster_boot_ci(ag, boot_rng)
        summary[pop] = pop_d
        if tr_rows:
            trunc_summary[pop] = {
                "n_audited": len(tr_rows),
                **{
                    k: round(float(np.mean([r[k] for r in tr_rows])), 4)
                    for k in ("omit_as16_K8", "omit_as16_K16", "omit_as16_K32", "omit_as16_K64",
                              "best_recall_K8", "best_recall_K16", "best_recall_K32", "best_recall_K64")
                },
            }

    rep = {"elapsed_sec": round(time.perf_counter() - t0, 2), "summary": summary, "exact_as4_truncation_audit": trunc_summary}
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== MECHANISM SPLIT (a)/(b) + EXACT TRUNCATION AUDIT ({rep['elapsed_sec']}s) ===")
    for pop in ("sp_as10_eval", "macondo_eval", "human_dev"):
        print(f"\n--- {pop} ---")
        for a in arm_keys:
            al = summary[pop]["ALL"][a]; md = summary[pop]["MID_ge15"][a]; lt = summary[pop]["LATE_le14"][a]
            print(f"  {a:18s} | ALL {al['mean']:+.3f} {al['ci95']} (CVaR5={al['cvar5']:+.2f}) | MID {md['mean']:+.3f} | LATE {lt['mean']:+.3f}")
    print("\n--- Exact AS-4L Truncation Audit (vs 100% ALL legal moves!) ---")
    print(json.dumps(trunc_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
