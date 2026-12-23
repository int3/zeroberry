#!/usr/bin/env python3
"""Workstream 2 — Gate 2a: Zero-Training Chronological Belief Offline Replay Audit (Fable + Astra 6.3).

Evaluates 5 zero-training belief mechanisms strictly chronologically across 4 held-out opponent
populations (ALL hyperparams fitted ONLY on self-play dev split; ZERO fitting on Macondo or humans):
  - `B0`: Current `Belief v2` (`defensive_eps = 0.15` in posterior space, `alpha = 1.0`).
  - `B1`: Static recalibrated `Belief v2` (`(eps, alpha)` fitted via MLE on self-play dev split).
  - `B2`: Fable's **per-move likelihood-space fallback** using `AS-4L` observer:
          `pi_eps(a | L) = (1 - eps) * pi_beta(a | L) + eps / N_legal(L)`
          -> automatic data-adaptive posterior fallback weight `w_fb = eps*Z_fb / ((1-eps)*Z_sharp + eps*Z_fb)`.
          Evaluated both over uniform prior `p_0` AND combined with `Belief v2` history prior (`bag <= 14` & all).
  - `B3`: Astra's **exact exogenous own-draw online BMA** over tempered `Belief v2` tiers
          `alpha in {0.0, 0.5, 1.0, 1.5}` updated via `p_alpha(X_our | H^-) = E_R[Hypergeom(X_our | U - R)]`.
  - `B4`: Fable's **normalized one-step move-likelihood online BMA** over `AS-4L` temperature tiers
          `beta in {0.0, 20.0, 60.0, 120.0}` updated via `Z_{k,t} = E_R[pi_k(a_obs | R)]`.

Populations (strictly disjoint):
  1. `sp_as10_dev` / `sp_as10_eval`: ZeroBerry `AS-10L` self-play (`VAL` seeds `210000+`).
  2. `sp_greedy_dev` / `sp_greedy_eval`: Weak `Greedy` opponent (`VAL` seeds `211000+`).
  3. `macondo_eval`: `64` games of `Macondo bestbot-infer` from `artifacts/r13/phase1a_traces.jsonl`.
  4. `human_eval`: Up to `60` NWL23-legal Nigel Richards & Top-10 human games from `artifacts/tmp/elbbarcs/`.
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
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.macondo_bridge import siu_move_to_csr_idx
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import (
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    build_belief_scalars,
    compute_counterfactual_27,
    dp_multiset_log_prob,
    sample_multiset_dp_numpy,
)
from zeroberry.rack_infer import extract_public_opp_move

ALPHAS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5)
B3_TIERS = (0.0, 0.5, 1.0, 1.5)
B4_BETAS = (0.0, 20.0, 60.0, 120.0)
AS4_BETAS = (10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 140.0)
LIKE_EPS_GRID = (1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 3e-2, 1e-1, 0.25)
POST_EPS_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40)
EPS_Q = 0.15
TOP_K_AS = 16

_LGAMMA = np.array([math.lgamma(n + 1) for n in range(128)], dtype=np.float64)


def _dseed(*parts: object) -> int:
    h = hashlib.blake2b(":".join(str(p) for p in parts).encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _log_hypergeom_draw_vec(bag_rem: np.ndarray, draw_x: np.ndarray) -> np.ndarray:
    """Compute exact log P(draw_x | bag_rem) for batch `bag_rem` [N, 27] and `draw_x` [27]."""
    # bag_rem[i] = U_before_draw - R_opp[i], draw_x = our drawn tiles (sum = d)
    valid = np.all(bag_rem >= draw_x[None, :], axis=1)
    n_bag = bag_rem.sum(axis=1)
    d = int(draw_x.sum())
    valid &= (n_bag >= d)
    out = np.full((bag_rem.shape[0],), -1e9, dtype=np.float64)
    if not np.any(valid):
        return out
    bv = bag_rem[valid].astype(np.int64)
    dx = draw_x.astype(np.int64)
    # sum_c log C(bv_c, dx_c) - log C(sum bv, d)
    num = (_LGAMMA[bv] - _LGAMMA[dx[None, :]] - _LGAMMA[bv - dx[None, :]]).sum(axis=1)
    nv = n_bag[valid].astype(np.int64)
    den = _LGAMMA[nv] - _LGAMMA[d] - _LGAMMA[nv - d]
    out[valid] = num - den
    return out


def _logsumexp_np(a: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = np.max(a, axis=axis, keepdims=True)
    ok = mx > -1e8
    safe_mx = np.where(ok, mx, 0.0)
    s = np.sum(np.where(a > -1e8, np.exp(np.clip(a - safe_mx, -700.0, 0.0)), 0.0), axis=axis, keepdims=True)
    res = safe_mx + np.log(np.maximum(s, 1e-300))
    return np.where(ok & (s > 0.0), res, -1e9).squeeze(axis=axis)


def _eval_turn_record(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    prev_board_tiles: np.ndarray,
    public_move: Any,
    last_score: int,
    hist_arr: np.ndarray,
    true_leave: np.ndarray,
    our_next_draw: np.ndarray | None,
    unseen_before_our_draw: np.ndarray | None,
    belief_pol: NeuralRackBeliefPolicy,
    as12_pol: AfterStateRerankerPolicy,
    ro4_pol: AfterStateRerankerPolicy,
    n_prop: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Compute exact per-turn log-likelihoods & sufficient stats for B0..B4."""
    bag_sz = int(obs_after.bag_size[0])
    opp_rs = int(obs_after.opp_rack_size[0])
    drawn = min(int(public_move.bag_before), int(public_move.tiles_played))
    k_keep = max(0, opp_rs - drawn)
    if bag_sz < 1 or k_keep <= 0 or int(public_move.move_type) != 0 or public_move.placed_counts is None:
        return None
    if int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].astype(np.uint8)
    if int(unseen.sum()) < k_keep or np.any(true_leave > unseen):
        return None

    # 1. Belief v2 forward pass
    bt = obs_after.board_tiles[0].reshape(-1)
    bb = obs_after.board_is_blank[0].reshape(-1)
    lpm = ((bt != 0) & (prev_board_tiles.reshape(-1) == 0)).astype(np.uint8)
    opp_sp = int(obs_after.opp_score[0]) - int(obs_after.my_score[0])
    sc = build_belief_scalars(
        bag_size=bag_sz, opp_rack_size=opp_rs, k_keep=k_keep, k_exch=0,
        opp_spread=opp_sp, turn_number=int(obs_after.turn_number[0]),
        scoreless_turns=int(obs_after.consecutive_scoreless[0]),
        last_mtype=0, last_score=last_score,
    )
    cf_dim = int(belief_pol.model.config.cf_dim)
    cf = (
        compute_counterfactual_27(belief_pol._cf_vec, prev_vec, public_move, last_score, unseen, q_policy=belief_pol.q_policy, cf_dim=cf_dim)
        if belief_pol._cf_vec is not None
        else np.zeros((ALPHABET_SIZE, cf_dim), dtype=np.float32)
    )
    device = belief_pol.device
    with torch.inference_mode():
        t_u = torch.from_numpy(unseen[None, :]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=belief_pol.amp_dtype, enabled=belief_pol.use_amp):
            out = belief_pol.model(
                torch.from_numpy(bt[None, :]).to(device),
                torch.from_numpy(bb[None, :]).to(device),
                torch.from_numpy(lpm[None, :]).to(device),
                t_u,
                torch.from_numpy(obs_after.my_rack[0][None, :]).to(device),
                torch.from_numpy(sc[None, :]).to(device),
                torch.from_numpy(hist_arr[None, :, :]).to(device),
                torch.from_numpy(cf[None, :, :]).to(device),
            )
        pi_logits_t = out["pi_logits"][0].float()
        f_keep_t = out["f_keep"][0].float()
        pi_probs = F.softmax(pi_logits_t, dim=-1).cpu().numpy().astype(np.float64)
        f_keep = f_keep_t.cpu().numpy().astype(np.float64)

    # 2. Defensive proposal draw (n_prop) + exact DP log-ratios for all tempered alphas
    prop_leaves = sample_multiset_dp_numpy(pi_probs, f_keep, unseen, k_keep, n_prop, EPS_Q, rng, logit_scale=1.0, shuffle=True)
    uniq_leaves, inv_idx = np.unique(prop_leaves, axis=0, return_inverse=True)
    U = int(uniq_leaves.shape[0])
    counts = np.bincount(inv_idx, minlength=U).astype(np.float64)
    eval_leaves = np.concatenate([uniq_leaves, true_leave[None, :].astype(np.uint8)], axis=0)
    U_eval = U + 1

    v2_logr_by_alpha: dict[float, np.ndarray] = {}
    with torch.inference_mode():
        u_rep = t_u.expand(U_eval, ALPHABET_SIZE)
        lk_t = torch.from_numpy(eval_leaves).to(device)
        k_t = torch.full((U_eval,), int(k_keep), dtype=torch.long, device=device)
        for alpha in ALPHAS:
            if alpha == 0.0:
                v2_logr_by_alpha[alpha] = np.zeros((U_eval,), dtype=np.float64)
            else:
                lp_m, lp_u = dp_multiset_log_prob(
                    pi_logits_t.unsqueeze(0).expand(U_eval, -1),
                    (f_keep_t * float(alpha)).unsqueeze(0).expand(U_eval, -1, -1, -1),
                    u_rep, lk_t, k_t, belief_pol.model.log_comb_table,
                )
                v2_logr_by_alpha[alpha] = (lp_m - lp_u).cpu().numpy().astype(np.float64)

    log_r_v2 = v2_logr_by_alpha[1.0]
    log_q_over_p0 = np.logaddexp(math.log(1.0 - EPS_Q) + log_r_v2, math.log(EPS_Q))
    log_p0_over_q = -log_q_over_q if False else -log_q_over_p0  # [U_eval]

    # 3. Astra's exact own-draw marginal log-likelihood under each B3 tier (alpha in B3_TIERS)
    # Using exact importance weighting over the n_prop proposal draws (excluding true_leave U)!
    # Wait: opponent's current full rack R_opp = L_keep + D_opp, where D_opp is drawn uniformly from (U - L_keep).
    # By exchangeability, drawing our X_our from the bag (after opp drew D_opp) has IDENTICAL distribution
    # to drawing X_our directly from (U_after_opp_play - L_keep) = (unseen - L_keep), because D_opp is
    # unobserved and exchangeable with the remaining bag! (Exact when opp didn't exchange!)
    own_draw_loglik: dict[str, float] = {}
    if our_next_draw is not None and int(our_next_draw.sum()) > 0 and unseen_before_our_draw is not None:
        bag_rem_u = unseen_before_our_draw[None, :].astype(np.int64) - uniq_leaves.astype(np.int64)
        log_hg_u = _log_hypergeom_draw_vec(bag_rem_u, our_next_draw)  # [U]
        log_cnt = np.log(np.maximum(counts, 1e-30)) - math.log(float(n_prop))
        for alpha in B3_TIERS:
            # Importance weight for q_alpha under proposal q: w_i = (q_alpha / p_0) * (p_0 / q) * (count_i / n_prop)
            lw = log_cnt + v2_logr_by_alpha[alpha][:U] + log_p0_over_q[:U]
            lw -= float(_logsumexp_np(lw, axis=0))
            own_draw_loglik[str(alpha)] = float(_logsumexp_np(lw + log_hg_u, axis=0))

    # 4. AS-4L counterfactual evaluation on prev_vec for all U_eval leaves (0..U-1 proposal, U=true)
    placed = public_move.placed_counts.astype(np.uint8)
    q_pol = as12_pol.proposal_policy
    n_legal_arr = np.ones((U_eval,), dtype=np.int32)
    max_k = TOP_K_AS + 2
    as4_wp_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as_k_cnt = np.zeros((U_eval,), dtype=np.int32)
    obs_matched = np.zeros((U_eval,), dtype=bool)

    chunk = int(work_vec.batch_size)
    for start in range(0, U_eval, chunk):
        end = min(U_eval, start + chunk)
        m = end - start
        src_idx = np.full((chunk,), -1, dtype=np.int32); src_idx[:m] = 0
        racks = np.zeros((chunk, ALPHABET_SIZE), dtype=np.uint8)
        racks[:m] = placed[None, :] + eval_leaves[start:end]
        obs_cf, csr_cf = work_vec.fork_set_mover_rack_csr(prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False)
        live_envs = np.arange(m, dtype=np.int32)
        with torch.inference_mode():
            _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(obs_cf, csr_cf, live_envs)
            q_wp_np = q_wp_t.cpu().numpy().astype(np.float64)
        offsets = csr_cf.move_offsets
        scores = csr_cf.score

        cand_flat_list: list[np.ndarray] = []
        cand_parent_list: list[np.ndarray] = []
        cand_obs_pos: list[int] = []
        cand_counts_m: list[int] = []
        for j_loc in range(m):
            j = start + j_loc
            lo, hi = int(offsets[j_loc]), int(offsets[j_loc + 1])
            n_mv = hi - lo
            n_legal_arr[j] = max(1, n_mv)
            m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
            if m_loc < 0 or n_mv <= 0:
                cand_counts_m.append(0); cand_obs_pos.append(-1); continue
            obs_matched[j] = True
            wps = q_wp_np[lo:hi]
            k_q = min(TOP_K_AS - 1, n_mv)
            top_q = np.argpartition(-wps, k_q - 1)[:k_q] if n_mv > k_q else np.arange(n_mv, dtype=np.int64)
            best_sc = int(np.argmax(scores[lo:hi]))
            cset = sorted({int(x) for x in top_q} | {best_sc, int(m_loc)})
            c_arr = np.asarray(cset, dtype=np.int64)
            cand_flat_list.append(lo + c_arr)
            cand_parent_list.append(np.full((c_arr.size,), j_loc, dtype=np.int32))
            cand_counts_m.append(int(c_arr.size))
            cand_obs_pos.append(cset.index(int(m_loc)))

        if cand_flat_list:
            cand_flat = np.concatenate(cand_flat_list)
            cand_par = np.concatenate(cand_parent_list)
            n_items = int(cand_flat.size)
            pre_bt = obs_cf.board_tiles[:m].reshape(m, 225)
            pre_bb = obs_cf.board_is_blank[:m].reshape(m, 225)
            as_view = ro4_pol._pool.compute(
                pre_board_tiles=pre_bt, pre_board_is_blank=pre_bb, parent_idx=cand_par,
                move_type=csr_cf.move_type[cand_flat], row=csr_cf.row[cand_flat], col=csr_cf.col[cand_flat],
                direction=csr_cf.dir[cand_flat], tiles_length=csr_cf.tiles_length[cand_flat],
                tiles=csr_cf.tiles[cand_flat], tile_is_blank=csr_cf.tile_is_blank[cand_flat],
                copy_output=False,
            )
            pre_unseen = obs_cf.unseen_counts[:m]; pre_rack = obs_cf.my_rack[:m]; pre_sc = obs_cf.scalars[:m, :6]
            mt_arr = csr_cf.move_type[cand_flat]; ms_arr = csr_cf.score[cand_flat]
            tp_arr = csr_cf.tiles_played[cand_flat]; bg_arr = csr_cf.is_bingo[cand_flat]
            lv_arr = csr_cf.leave_counts[cand_flat]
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
                cnt = cand_counts_m[j_loc]
                if cnt <= 0:
                    continue
                j = start + j_loc
                op = cand_obs_pos[j_loc]
                w4 = as4_wp[pos : pos + cnt]
                as4_wp_deltas[j, :cnt] = (w4 - w4[op]).astype(np.float32)
                as_k_cnt[j] = cnt
                pos += cnt

    if not bool(obs_matched[U]):
        return None

    # Compute exact log pi_beta(a_obs | L_j) for every beta in AS4_BETAS + B4_BETAS
    all_betas = sorted(set(AS4_BETAS) | set(B4_BETAS))
    log_pi_as4: dict[str, list[float]] = {}
    # Precompute sufficient per-beta log_Z_sharp (under p0 AND under v2), log_Z_fb, and true-leave log_pi!
    # Wait: storing 128 floats per turn is tiny, OR compute exact per-(beta, eps) log-ratios directly here!
    log_cnt = np.log(np.maximum(counts, 1e-30)) - math.log(float(n_prop))
    lw_p0 = log_cnt + log_p0_over_q[:U]  # importance weight for E_{p0}[.]
    lw_v2 = log_cnt + log_r_v2[:U] + log_p0_over_q[:U]  # importance weight for E_{q_v2}[.]
    # Normalize importance weights strictly (self-normalized IS check + raw IS)
    # Note: E_q[p0/q] == 1 exactly in expectation, using raw log_cnt + log_p0_over_q is unbiased for Z!
    log_inv_nleg = -np.log(n_legal_arr.astype(np.float64))  # [U_eval]
    log_Z_fb_p0 = float(_logsumexp_np(lw_p0 + log_inv_nleg[:U], axis=0))

    b2_p0_logr: dict[str, dict[str, float]] = {}
    b4_logZ_p0: dict[str, float] = {}
    b4_logr_true: dict[str, float] = {}
    b4_lf_logZ_p0: dict[str, float] = {}
    b4_lf_logr_true: dict[str, float] = {}

    for beta in all_betas:
        # log pi_beta(a_obs | L_j) = -logsumexp(beta * deltas_j)
        lp_j = np.full((U_eval,), -30.0, dtype=np.float64)
        for j in range(U_eval):
            cnt = int(as_k_cnt[j])
            if cnt <= 0 or beta == 0.0:
                lp_j[j] = log_inv_nleg[j]
            else:
                d_j = as4_wp_deltas[j, :cnt].astype(np.float64)
                lp_j[j] = -float(_logsumexp_np(beta * d_j, axis=0))

        log_Z_sh_p0 = float(_logsumexp_np(lw_p0 + lp_j[:U], axis=0))
        bk = str(beta)
        if beta in B4_BETAS:
            b4_logZ_p0[bk] = log_Z_sh_p0
            b4_logr_true[bk] = float(lp_j[U] - log_Z_sh_p0)
            # Also store likelihood-space fallback version (eps_lf = 2e-3) for tail protection inside BMA!
            le1, le2 = math.log(1.0 - 2e-3), math.log(2e-3)
            lp_lf_true = float(np.logaddexp(le1 + lp_j[U], le2 + log_inv_nleg[U]))
            lZ_lf = float(np.logaddexp(le1 + log_Z_sh_p0, le2 + log_Z_fb_p0))
            b4_lf_logZ_p0[bk] = lZ_lf
            b4_lf_logr_true[bk] = float(lp_lf_true - lZ_lf)
        if beta in AS4_BETAS:
            b2_p0_logr[bk] = {}
            for eps in LIKE_EPS_GRID:
                le1 = math.log(1.0 - eps)
                le2 = math.log(eps)
                lp_mix_true = float(np.logaddexp(le1 + lp_j[U], le2 + log_inv_nleg[U]))
                lZ_p0 = float(np.logaddexp(le1 + log_Z_sh_p0, le2 + log_Z_fb_p0))
                b2_p0_logr[bk][str(eps)] = lp_mix_true - lZ_p0

    return {
        "bag": bag_sz,
        "k_keep": k_keep,
        "v2_alpha_true_logr": {str(a): float(v2_logr_by_alpha[a][U]) for a in ALPHAS},
        "own_draw_loglik": own_draw_loglik,
        "b2_p0_logr": b2_p0_logr,
        "b4_logZ_p0": b4_logZ_p0,
        "b4_logr_true": b4_logr_true,
        "b4_lf_logZ_p0": b4_lf_logZ_p0,
        "b4_lf_logr_true": b4_lf_logr_true,
    }


def _build_selfplay_game(ctx: GameContext, seed: int, start_seat: int, as_pol: AfterStateRerankerPolicy, opp_kind: str) -> dict[str, Any]:
    """Generate one full self-play game (`as10` or `greedy` opponent) as a chronological turn trace."""
    turns = []
    with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        live1 = np.array([True], dtype=np.bool_)
        ply = 0
        while not bool(obs.game_over[0]):
            mover = int(obs.player_on_turn[0])
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            if mover == 0 or opp_kind == "as10":
                _, cl, _, _, _ = as_pol.score_top_k(obs, csr, live1, top_k=24, fast_single=True)
                pick = int(cl[0, 0])
            else:
                pick = int(np.argmax(csr.score[lo:hi]))
            turns.append({"ply": ply, "mover": mover, "local_idx": pick})
            obs, csr = vec.step_obs_gen_csr(np.array([pick], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
            ply += 1
    return {"kind": "paired_local", "seed": seed, "start_seat": start_seat, "turns": turns}


def _worker(wid: int, gpu_id: int, weights_dir: str, n_prop: int, task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    sys.path.insert(0, "scripts")
    import eval_nigel_elbbarcs as elb
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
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
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0, \
                 VecGameEnv(ctx, batch_size=64, num_threads=2) as work_vec:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    pop = it["pop"]; gid = it["gid"]; gkind = it["gkind"]
                    game_records: list[dict[str, Any]] = []

                    if gkind in ("macondo_trace", "selfplay"):
                        if gkind == "selfplay":
                            g = _build_selfplay_game(ctx, int(it["seed"]), int(it["start_seat"]), as_pol, str(it["opp_kind"]))
                            seed = int(it["seed"]); start_seat = int(it["start_seat"]); turns = g["turns"]
                        else:
                            seed = int(it["seed"]); start_seat = int(it["start_seat"]); turns = it["turns"]

                        # Pre-replay once to collect our rack before/after each turn (for exact our_next_draw!)
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        snapshots = []
                        for t in turns:
                            lo = int(csr.move_offsets[0])
                            mover = int(obs.player_on_turn[0])
                            if gkind == "selfplay":
                                ml = int(t["local_idx"]); mi = lo + ml
                            else:
                                mi = siu_move_to_csr_idx(str(t["siu_move"]), obs.board_tiles[0], obs.board_is_blank[0], csr, env_idx=0)
                                ml = mi - lo
                            snapshots.append({
                                "mover": mover, "ml": ml,
                                "rack0": obs.my_rack[0].copy() if mover == 0 else None,
                                "rack_mover": obs.my_rack[0].copy(),
                                "placed": None,
                            })
                            if mover == 1:
                                pub = extract_public_opp_move(obs.board_tiles[0], int(obs.bag_size[0]), csr, mi)
                                snapshots[-1]["placed"] = pub.placed_counts.copy() if pub.placed_counts is not None else None
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)

                        # Now chronological evaluation
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = PublicHistoryTracker(hist_len=hl)
                        for idx, sn in enumerate(snapshots):
                            mover = sn["mover"]; ml = sn["ml"]
                            lo = int(csr.move_offsets[0]); mi = lo + ml
                            board_before = obs.board_tiles[0].copy()
                            if mover == 1:
                                pv0.copy_slot_from(vec, 0, 0)
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi])
                                lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                true_leave = (sn["rack_mover"].astype(np.int32) - (sn["placed"].astype(np.int32) if sn["placed"] is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                # Find our next draw (if our turn idx+1 plays tiles and idx+2/idx+3 shows our new rack!)
                                our_draw = None; u_bef_draw = None
                                if idx + 1 < len(snapshots) and not bool(obs.game_over[0]) and int(obs.player_on_turn[0]) == 0:
                                    u_bef_draw = obs.unseen_counts[0].copy()
                                    # Check rack after our play at idx+1 by peeking next time mover==0 (idx+3)
                                    # Easier: extract our placed tiles at idx+1 and compare to our rack at idx+3
                                    # Wait: even cleaner — exact draw on our move idx+1 is rack_after_step(idx+1) - (rack_at(idx+1) - placed_at(idx+1))!
                                    if idx + 2 < len(snapshots) and snapshots[idx + 1]["mover"] == 0:
                                        lo1 = int(csr.move_offsets[0]); mi1 = lo1 + snapshots[idx + 1]["ml"]
                                        pub_us = extract_public_opp_move(obs.board_tiles[0], int(obs.bag_size[0]), csr, mi1)
                                        if int(pub_us.move_type) == 0 and pub_us.placed_counts is not None:
                                            kept_us = (obs.my_rack[0].astype(np.int32) - pub_us.placed_counts.astype(np.int32)).clip(min=0)
                                            # Find next mover==0 snapshot
                                            nxt_r0 = None
                                            for jj in range(idx + 2, len(snapshots)):
                                                if snapshots[jj]["mover"] == 0:
                                                    nxt_r0 = snapshots[jj]["rack0"]; break
                                            if nxt_r0 is not None:
                                                d_us = nxt_r0.astype(np.int32) - kept_us
                                                if np.all(d_us >= 0) and int(d_us.sum()) > 0:
                                                    our_draw = d_us.astype(np.uint8)

                                rec = _eval_turn_record(
                                    work_vec=work_vec, prev_vec=pv0, obs_after=obs, prev_board_tiles=board_before,
                                    public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_leave,
                                    our_next_draw=our_draw, unseen_before_our_draw=u_bef_draw,
                                    belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol, n_prop=n_prop,
                                    rng=np.random.default_rng(_dseed("g2a", pop, gid, idx)),
                                )
                                if rec is not None:
                                    rec["turn_idx"] = idx
                                    game_records.append(rec)
                                if not bool(obs.game_over[0]):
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
                            res_q.put({"kind": "game", "pop": pop, "gid": gid, "turns": []})
                            continue
                        ht = PublicHistoryTracker(hist_len=hl)
                        bt_cur = np.zeros((15, 15), dtype=np.uint8)
                        bb_cur = np.zeros((15, 15), dtype=np.uint8)
                        # Step through states with exact human racks via load_cgp (0% leakage into obs_us!)
                        for idx, st_tr in enumerate(states):
                            seat = int(st_tr["seat"])
                            nxt_opp_rack = str(states[idx + 1]["my_rack"]) if (idx + 1 < len(states) and int(states[idx + 1]["seat"]) == 1 - seat) else ""
                            # Build valid CGP for current mover
                            if not nxt_opp_rack:
                                break
                            cgp = elb._cgp_from_board_racks(
                                bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp_rack,
                                int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]),
                            )
                            try:
                                vec.load_cgp(cgp, slot=0, turn_number=idx)
                            except Exception:
                                break
                            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            ml = int(st_tr["played_ml"])
                            lo = int(csr.move_offsets[0]); hi = int(csr.move_offsets[1])
                            if ml < 0 or ml >= (hi - lo):
                                break
                            mi = lo + ml
                            board_before = obs.board_tiles[0].copy()
                            rack_before = obs.my_rack[0].copy()
                            if seat == 1:
                                pv0.copy_slot_from(vec, 0, 0)
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi])
                                lsp = int(st_tr["my_score"]) - int(st_tr["opp_score"])
                                true_leave = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy(); bb_cur = obs_a.board_is_blank[0].copy()
                                if idx + 1 < len(states) and int(states[idx + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                    st_us = states[idx + 1]
                                    opp_r_next = str(states[idx + 2]["my_rack"]) if (idx + 2 < len(states) and int(states[idx + 2]["seat"]) == 1) else ""
                                    if not opp_r_next:
                                        break
                                    cgp_us = elb._cgp_from_board_racks(
                                        bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next,
                                        int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                    )
                                    try:
                                        vec.load_cgp(cgp_us, slot=0, turn_number=idx + 1)
                                        obs_us, csr_us = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                    except Exception:
                                        break
                                    # Compute exact our_next_draw on turn idx+1 -> idx+3!
                                    our_draw = None; u_bef_draw = obs_us.unseen_counts[0].copy()
                                    if idx + 3 < len(states) and int(states[idx + 3]["seat"]) == 0:
                                        ml_u = int(st_us["played_ml"])
                                        lo_u, hi_u = int(csr_us.move_offsets[0]), int(csr_us.move_offsets[1])
                                        if 0 <= ml_u < (hi_u - lo_u):
                                            pub_us = extract_public_opp_move(obs_us.board_tiles[0], int(obs_us.bag_size[0]), csr_us, lo_u + ml_u)
                                            if int(pub_us.move_type) == 0 and pub_us.placed_counts is not None:
                                                kept_u = (obs_us.my_rack[0].astype(np.int32) - pub_us.placed_counts.astype(np.int32)).clip(min=0)
                                                nxt_u = elb.rack_str_to_counts(str(states[idx + 3]["my_rack"])).astype(np.int32)
                                                d_u = nxt_u - kept_u
                                                if np.all(d_u >= 0) and int(d_u.sum()) > 0:
                                                    our_draw = d_u.astype(np.uint8)
                                    rec = _eval_turn_record(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs_us, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_leave,
                                        our_next_draw=our_draw, unseen_before_our_draw=u_bef_draw,
                                        belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol, n_prop=n_prop,
                                        rng=np.random.default_rng(_dseed("g2a", pop, gid, idx)),
                                    )
                                    if rec is not None:
                                        rec["turn_idx"] = idx
                                        game_records.append(rec)
                                    mt_o = int(pub.move_type); opp_rs_o = int(obs_us.opp_rack_size[0])
                                    kk_o = max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    ht.push(pub, lsc, lsp, kk_o)
                            else:
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy(); bb_cur = obs_a.board_is_blank[0].copy()

                    res_q.put({"kind": "game", "pop": pop, "gid": gid, "turns": game_records})
        finally:
            bel_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _summarize_logrs(logrs: list[float]) -> dict[str, Any]:
    if not logrs:
        return {"n": 0}
    a = np.asarray(logrs, dtype=np.float64)
    bits = a / math.log(2.0)
    m = float(bits.mean())
    se = float(bits.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0
    return {
        "n": int(a.size),
        "mean_bits": round(m, 4),
        "se_bits": round(se, 4),
        "tail_lt_m3_pct": round(100.0 * float(np.mean(a < -3.0)), 2),
        "tail_lt_m5_pct": round(100.0 * float(np.mean(a < -5.0)), 2),
    }


def _eval_methods_on_games(games: list[list[dict[str, Any]]], b1_cfg: tuple[float, float], b2_p0_cfg: tuple[float, float], b2_mix_lam: float) -> dict[str, Any]:
    """Evaluate B0..B4 chronologically across a list of games (all, mid bag>=15, late bag<=14)."""
    b1_a, b1_e = b1_cfg
    b2p_b, b2p_e = b2_p0_cfg

    buckets: dict[str, dict[str, list[float]]] = {
        m: {"all": [], "mid": [], "late": []}
        for m in ("B0_v2_eps15", "B1_static_cal", "B2_as4_p0_likefb", "B2_convex_v2_as4", "B3_owndraw_bma", "B4_move_bma", "B4_move_bma_likefb", "B4_bma_v2_blend")
    }

    for gturns in games:
        lw_b3 = np.zeros((len(B3_TIERS),), dtype=np.float64)
        lw_b4 = np.zeros((len(B4_BETAS),), dtype=np.float64)
        lw_b4_lf = np.zeros((len(B4_BETAS),), dtype=np.float64)
        for t in gturns:
            ph = "mid" if int(t["bag"]) >= 15 else "late"

            # B0: current Belief v2 (alpha=1.0, eps=0.15 posterior space)
            r1 = float(t["v2_alpha_true_logr"]["1.0"])
            l_b0 = float(np.logaddexp(math.log(0.85) + r1, math.log(0.15)))

            # B1: calibrated static (alpha, eps) in posterior space
            ra = float(t["v2_alpha_true_logr"][str(b1_a)])
            l_b1 = ra if b1_e <= 0.0 else float(np.logaddexp(math.log(1.0 - b1_e) + ra, math.log(b1_e)))

            # B2: Fable's per-move likelihood-space fallback (zero double-counting!)
            l_b2p = float(t["b2_p0_logr"][str(b2p_b)][str(b2p_e)])
            l_b2m = float(np.logaddexp(math.log(1.0 - b2_mix_lam) + l_b2p, math.log(b2_mix_lam) + l_b1))

            # B3: Astra's own-draw online BMA
            w3 = lw_b3 - float(_logsumexp_np(lw_b3, axis=0))
            r3_tiers = np.array([float(t["v2_alpha_true_logr"][str(a)]) for a in B3_TIERS], dtype=np.float64)
            l_b3 = float(_logsumexp_np(w3 + r3_tiers, axis=0))
            od = t["own_draw_loglik"]
            if od and len(od) == len(B3_TIERS):
                for k, a in enumerate(B3_TIERS):
                    lw_b3[k] += float(od[str(a)])

            # B4: Fable's one-step move-likelihood online BMA (exact conditional p(L_t | a_1..a_t))
            for k, b in enumerate(B4_BETAS):
                lw_b4[k] += float(t["b4_logZ_p0"][str(b)])
                lw_b4_lf[k] += float(t["b4_lf_logZ_p0"][str(b)])
            w4 = lw_b4 - float(_logsumexp_np(lw_b4, axis=0))
            r4_tiers = np.array([float(t["b4_logr_true"][str(b)]) for b in B4_BETAS], dtype=np.float64)
            l_b4 = float(_logsumexp_np(w4 + r4_tiers, axis=0))
            w4_lf = lw_b4_lf - float(_logsumexp_np(lw_b4_lf, axis=0))
            r4_lf_tiers = np.array([float(t["b4_lf_logr_true"][str(b)]) for b in B4_BETAS], dtype=np.float64)
            l_b4_lf = float(_logsumexp_np(w4_lf + r4_lf_tiers, axis=0))
            l_b4_mix = float(np.logaddexp(math.log(1.0 - b2_mix_lam) + l_b4_lf, math.log(b2_mix_lam) + l_b0))

            for name, val in [
                ("B0_v2_eps15", l_b0), ("B1_static_cal", l_b1),
                ("B2_as4_p0_likefb", l_b2p), ("B2_convex_v2_as4", l_b2m),
                ("B3_owndraw_bma", l_b3), ("B4_move_bma", l_b4),
                ("B4_move_bma_likefb", l_b4_lf), ("B4_bma_v2_blend", l_b4_mix),
            ]:
                buckets[name]["all"].append(val)
                buckets[name][ph].append(val)

    return {m: {ph: _summarize_logrs(v) for ph, v in phs.items()} for m, phs in buckets.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--elbbarcs-dir", default="artifacts/tmp/elbbarcs/na_gcgs")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r14-belief-gate2a/report.json")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    t0 = time.perf_counter()

    tasks = []
    # 1. Self-play dev (16 AS10 + 16 Greedy) and eval (24 AS10 + 24 Greedy) on disjoint VAL seeds
    for i in range(40):
        pop = "sp_as10_dev" if i < 16 else "sp_as10_eval"
        tasks.append({"pop": pop, "gid": f"as10_{i}", "gkind": "selfplay", "seed": VAL_SEED + 210000 + i, "start_seat": i % 2, "opp_kind": "as10"})
    for i in range(40):
        pop = "sp_greedy_dev" if i < 16 else "sp_greedy_eval"
        tasks.append({"pop": pop, "gid": f"gr_{i}", "gkind": "selfplay", "seed": VAL_SEED + 211000 + i, "start_seat": i % 2, "opp_kind": "greedy"})

    # 2. Held-out Macondo bestbot-infer (64 games from phase1a_traces.jsonl)
    pairs = [json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()]
    for i, p in enumerate(pairs[:64]):
        g = p["games"][0]
        tasks.append({"pop": "macondo_eval", "gid": f"mac_{p['pair_idx']}", "gkind": "macondo_trace", "seed": int(p["seed"]), "start_seat": int(g["start_seat"]), "turns": g["turns"]})

    # 3. Held-out Human Experts (ALL North American TWL/OTCWL/NWL Nigel Richards & Top-10 games!)
    raw_dir = Path("artifacts/tmp/elbbarcs/rawdata/gcg")
    gcgs = sorted(
        p for p in raw_dir.glob("*.gcg")
        if p.name.startswith(("TWL", "OTCWL", "NWL"))
    )
    for i, gp in enumerate(gcgs):
        tasks.append({"pop": "human_eval", "gid": gp.name, "gkind": "human_gcg", "path": str(gp)})

    print(f"[R14 Belief Gate 2a] Launching {len(tasks)} full games (n_prop={args.n_prop}, humans={len(gcgs)})", flush=True)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for it in tasks:
        tq.put(it)
    for _ in range(nw):
        tq.put(None)
    procs = [ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, int(args.n_prop), tq, rq)) for w in range(nw)]
    for pr in procs:
        pr.start()

    by_pop: dict[str, list[list[dict[str, Any]]]] = {}
    dw = 0
    while dw < nw:
        m = rq.get()
        if m["kind"] == "error":
            tq.cancel_join_thread(); rq.cancel_join_thread()
            for pr in procs:
                if pr.is_alive(): pr.kill()
            print(f"FATAL worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
        if m["kind"] == "done":
            dw += 1
        else:
            if m["turns"]:
                by_pop.setdefault(m["pop"], []).append(m["turns"])
    for pr in procs:
        pr.join()

    # Fit B1, B2_p0, B2_v2 hyperparams strictly on self-play DEV (sp_as10_dev + sp_greedy_dev)!
    dev_turns = [t for pop in ("sp_as10_dev", "sp_greedy_dev") for g in by_pop.get(pop, []) for t in g]
    best_b1 = (1.0, 0.15); best_b1_ll = -1e18
    for a in ALPHAS:
        for e in POST_EPS_GRID:
            ll = float(np.mean([float(t["v2_alpha_true_logr"][str(a)]) if e <= 0.0 else float(np.logaddexp(math.log(1.0 - e) + float(t["v2_alpha_true_logr"][str(a)]), math.log(e))) for t in dev_turns]))
            if ll > best_b1_ll:
                best_b1_ll = ll; best_b1 = (a, e)

    best_b2p = (50.0, 1e-3); best_b2p_ll = -1e18
    for b in AS4_BETAS:
        for e in LIKE_EPS_GRID:
            llp = float(np.mean([float(t["b2_p0_logr"][str(b)][str(e)]) for t in dev_turns]))
            if llp > best_b2p_ll:
                best_b2p_ll = llp; best_b2p = (b, e)

    # Fit convex blend weight lam in {0.1..0.9} between B2_p0_likefb and B1 strictly on dev!
    def _b1_lr(t, cfg):
        a, e = cfg
        ra = float(t["v2_alpha_true_logr"][str(a)])
        return ra if e <= 0.0 else float(np.logaddexp(math.log(1.0 - e) + ra, math.log(e)))

    best_lam = 0.5; best_lam_ll = -1e18
    for lam in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        ll = float(np.mean([float(np.logaddexp(math.log(1.0 - lam) + float(t["b2_p0_logr"][str(best_b2p[0])][str(best_b2p[1])]), math.log(lam) + _b1_lr(t, best_b1))) for t in dev_turns]))
        if ll > best_lam_ll:
            best_lam_ll = ll; best_lam = lam

    dev_as10 = [t for g in by_pop.get("sp_as10_dev", []) for t in g]
    best_b2p_as10 = max(((b, e) for b in AS4_BETAS for e in LIKE_EPS_GRID), key=lambda be: float(np.mean([float(t["b2_p0_logr"][str(be[0])][str(be[1])]) for t in dev_as10])))
    best_lam_as10 = max((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), key=lambda lam: float(np.mean([float(np.logaddexp(math.log(1.0 - lam) + float(t["b2_p0_logr"][str(best_b2p_as10[0])][str(best_b2p_as10[1])]), math.log(lam) + _b1_lr(t, best_b1))) for t in dev_as10])))

    eval_pops = ("sp_as10_eval", "sp_greedy_eval", "macondo_eval", "human_eval")
    results_mixed_fit = {pop: _eval_methods_on_games(by_pop.get(pop, []), best_b1, best_b2p, best_lam) for pop in eval_pops}
    results_as10_fit = {pop: _eval_methods_on_games(by_pop.get(pop, []), best_b1, best_b2p_as10, best_lam_as10) for pop in eval_pops}

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_prop": int(args.n_prop),
        "games_per_pop": {k: len(v) for k, v in by_pop.items()},
        "turns_per_pop": {k: sum(len(g) for g in v) for k, v in by_pop.items()},
        "fitted_on_mixed_dev": {"B1_alpha_eps": best_b1, "B2_p0_beta_eps": best_b2p, "B2_mix_lam": best_lam},
        "fitted_on_as10_dev": {"B2_p0_beta_eps": best_b2p_as10, "B2_mix_lam": best_lam_as10},
        "eval_mixed_fit": results_mixed_fit,
        "eval_as10_fit": results_as10_fit,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE | {report['elapsed_sec']}s] Wrote {out_p}", flush=True)
    print("Fitted (mixed dev):", report["fitted_on_mixed_dev"], "| (as10 dev):", report["fitted_on_as10_dev"], flush=True)
    for pop in eval_pops:
        print(f"\n=== {pop} (mixed fit) ===", flush=True)
        for m, st in results_mixed_fit[pop].items():
            a = st["all"]; md = st["mid"]; lt = st["late"]
            print(f"  {m:20s}: ALL={a.get('mean_bits',0):+.4f}b (<-3:{a.get('tail_lt_m3_pct',0):4.1f}%) | MID={md.get('mean_bits',0):+.4f}b | LATE={lt.get('mean_bits',0):+.4f}b", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
