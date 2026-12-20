#!/usr/bin/env python3
"""Rung 9 Bank v3: Stage 1+2 (`search_hybrid_bag=0`, using `V001-opp1` in Stage 1, without Stage 3) Mechanism & Calibration Bank.

Fixes audit items from Fable + Astra 6.3:
  1. Asserted-disjoint fresh VAL seeds (`VAL_SEED + 200_000 + wid * 10_000 + g_local`).
  2. Reservoir-sampled 1 qualifying turn per independent game (`512` distinct games, ZERO
     within-game clustering, natural visitation across `bag 15..86` including `51..86`).
  3. Pure WP throughout Stage 0, Stage 1, and Stage 2 (`search_hybrid_bag=0`; note Stage 1 uses
     the supplied `--vleaf-ckpt` (`V001-opp1`) for every arm and Stage 3 `as_sym_de_ply2` is omitted).
  4. Stage-1 + Stage-2 evaluation for:
       - A0_Z4a:           Belief v2 + Blind AS12-a (`as_ply2_k1`) [Stage 1+2 baseline with V001-opp1]
       - A1_VLeaf:         Belief v2 + Ply-2 `CachedVLeaf-10L` (`as_ply2_vleaf`)
       - A2_CF4L_Blind:    Pure WP-unit 4L160 (`beta=200, lam=0.0, alpha_post=0.0` RAW from extended
                           follow-up zero-prior sweep on `sp_z4a`) + Blind AS12-a
       - A3_CF4L_VLeaf:    Pure WP-unit 4L160 + Ply-2 `CachedVLeaf-10L`
       - A4_Exact1M_Blind: 1-move importance-sampled AS11 proxy (`N_prop=256`, top-15 WP shortlist, memoryless) + Blind
       - A4_Exact1M_VLeaf: 1-move importance-sampled AS11 proxy + Ply-2 VLeaf
       - A5_Oracle_VLeaf:  True retained-leave oracle + Ply-2 VLeaf
  5. Evaluates split-half Stage-2 worlds (`192 + 192 = 384`) AND split-half non-circular true-rack
     play-to-terminal + `bag==0` EG referees (`ref_4L` 48+48, `ref_6L` 48+48 = 192w, 10ms soft limit)
     over the UNION of Stage-1 survivors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy, compute_rank_score_from_wp
from zeroberry.models.belief import (
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    build_belief_scalars,
    compute_counterfactual_27,
    dp_multiset_log_prob,
    sample_multiset_dp_numpy,
)
from zeroberry.models.belief_rerank import systematic_resample_indices
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import PublicOppMove, RackPosterior, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

EPS_Q = 0.15
TOP_K_CF = 16


def _derived_seed(*parts: object) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def _sample_post(
    post: RackPosterior, rng: np.random.Generator, n_w: int
) -> np.ndarray:
    n_p = int(post.weights.size)
    idx = rng.choice(n_p, size=n_w, replace=(n_w > n_p))
    return post.opp_leaves[idx].copy()


def _build_wp_cf_and_exact1m_posteriors(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    prev_board_tiles: np.ndarray,
    public_move: PublicOppMove,
    last_score: int,
    hist_arr: np.ndarray,
    true_leave: np.ndarray,
    belief_pol: NeuralRackBeliefPolicy,
    ro4_pol: AfterStateRerankerPolicy,
    as11_pol: AfterStateRerankerPolicy,
    n_prop: int,
    n_out_s1: int,
    n_out_s2: int,
    beta_wp: float,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Compute pure WP-unit CF4L (beta_wp, lam=0, alpha_post=0 RAW) AND a memoryless 1-move
    importance-sampled AS11 proxy (resampling S1 and S2 from the same `n_prop` proposal pool)."""
    bag_sz = int(obs_after.bag_size[0])
    opp_rs = int(obs_after.opp_rack_size[0])
    drawn = min(int(public_move.bag_before), int(public_move.tiles_played))
    k_keep = max(0, opp_rs - drawn)
    if k_keep <= 0 or public_move.move_type != 0 or public_move.placed_counts is None:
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
        compute_counterfactual_27(
            belief_pol._cf_vec, prev_vec, public_move, last_score, unseen,
            q_policy=belief_pol.q_policy, cf_dim=cf_dim,
        )
        if belief_pol._cf_vec is not None
        else np.zeros((ALPHABET_SIZE, cf_dim), dtype=np.float32)
    )
    device = belief_pol.device
    with torch.inference_mode():
        t_bt = torch.from_numpy(bt[None, :]).to(device)
        t_bb = torch.from_numpy(bb[None, :]).to(device)
        t_lpm = torch.from_numpy(lpm[None, :]).to(device)
        t_u = torch.from_numpy(unseen[None, :]).to(device)
        t_mr = torch.from_numpy(obs_after.my_rack[0][None, :]).to(device)
        t_sc = torch.from_numpy(sc[None, :]).to(device)
        t_h = torch.from_numpy(hist_arr[None, :, :]).to(device)
        t_cf = torch.from_numpy(cf[None, :, :]).to(device)
        with torch.amp.autocast(
            device_type=device.type, dtype=belief_pol.amp_dtype, enabled=belief_pol.use_amp
        ):
            out = belief_pol.model(t_bt, t_bb, t_lpm, t_u, t_mr, t_sc, t_h, t_cf)
        pi_logits_t = out["pi_logits"][0].float()
        f_keep_t = out["f_keep"][0].float()
        pi_probs = F.softmax(pi_logits_t, dim=-1).cpu().numpy().astype(np.float64)
        f_keep = f_keep_t.cpu().numpy().astype(np.float64)

    # 2. Defensive proposal q(L) = 0.85 * q_v2 + 0.15 * p_unif
    prop_leaves = sample_multiset_dp_numpy(
        pi_probs, f_keep, unseen, k_keep, n_prop, EPS_Q, rng, logit_scale=1.0, shuffle=True,
    )
    uniq_leaves, inv_idx = np.unique(prop_leaves, axis=0, return_inverse=True)
    U = int(uniq_leaves.shape[0])
    counts = np.bincount(inv_idx, minlength=U).astype(np.float64)
    eval_leaves = np.concatenate([uniq_leaves, true_leave[None, :].astype(np.uint8)], axis=0)
    U_eval = U + 1

    with torch.inference_mode():
        u_rep = t_u.expand(U_eval, ALPHABET_SIZE)
        lk_t = torch.from_numpy(eval_leaves).to(device)
        k_t = torch.full((U_eval,), int(k_keep), dtype=torch.long, device=device)
        lp_m, lp_u = dp_multiset_log_prob(
            pi_logits_t.unsqueeze(0).expand(U_eval, -1),
            f_keep_t.unsqueeze(0).expand(U_eval, -1, -1, -1),
            u_rep, lk_t, k_t, belief_pol.model.log_comb_table,
        )
        log_r_v2 = (lp_m - lp_u).cpu().numpy().astype(np.float64)

    log_q_over_p0 = np.logaddexp(math.log(1.0 - EPS_Q) + log_r_v2, math.log(EPS_Q))
    log_p0_over_q = -log_q_over_p0

    # 3. Evaluate PURE WP-unit 4L160 likelihood AND exact AS11 1-move likelihood (matching AS11's actual rank_mode!)
    placed = public_move.placed_counts.astype(np.uint8)
    q_pol = ro4_pol.proposal_policy
    as11_use_sp = int(public_move.bag_before) > 21  # AS11 actor uses hybrid_bag_threshold=21
    log_pi_4l = np.full(U_eval, -30.0, dtype=np.float64)
    log_pi_as11 = np.full(U_eval, -30.0, dtype=np.float64)

    chunk = int(work_vec.batch_size)
    for start in range(0, U_eval, chunk):
        end = min(U_eval, start + chunk)
        m = end - start
        src_idx = np.full((chunk,), -1, dtype=np.int32)
        src_idx[:m] = 0
        racks = np.zeros((chunk, ALPHABET_SIZE), dtype=np.uint8)
        racks[:m] = placed[None, :] + eval_leaves[start:end]

        obs_cf, csr_cf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False,
        )
        live_envs = np.arange(m, dtype=np.int32)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, valid_mask = q_pol._score_csr_tensors_with_probs(
                obs_cf, csr_cf, live_envs
            )
            if valid_mask is not None:
                raise RuntimeError("Unexpected partial valid_mask")
            q_wp_np = q_wp_t.cpu().numpy().astype(np.float64)
            q_sp_np = q_sp_t.cpu().numpy().astype(np.float64)

        offsets = csr_cf.move_offsets
        scores = csr_cf.score
        cand_flat_list: list[np.ndarray] = []
        cand_parent_list: list[np.ndarray] = []
        cand_obs_pos: list[int] = []
        cand_counts_m: list[int] = []

        for j_loc in range(m):
            lo = int(offsets[j_loc])
            hi = int(offsets[j_loc + 1])
            n_mv = hi - lo
            m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
            if m_loc < 0 or n_mv <= 0:
                cand_counts_m.append(0)
                cand_obs_pos.append(-1)
                continue
            wps = q_wp_np[lo:hi]
            # Union of top-15 WP + top-1 score + m_loc (pure WP proposal for 4L160)
            sel_set: list[np.ndarray] = []
            k_q = min(TOP_K_CF - 1, n_mv)
            if n_mv <= k_q:
                sel_set.append(np.arange(n_mv, dtype=np.int32))
            else:
                sel_set.append(np.argpartition(wps, n_mv - k_q)[n_mv - k_q :].astype(np.int32))
                sel_set.append(np.array([int(np.argmax(scores[lo:hi]))], dtype=np.int32))
            sel_set.append(np.array([m_loc], dtype=np.int32))
            locs = np.unique(np.concatenate(sel_set))
            obs_pos = int(np.searchsorted(locs, m_loc))
            cand_flat_list.append(lo + locs)
            cand_parent_list.append(np.full((locs.size,), j_loc, dtype=np.int32))
            cand_counts_m.append(int(locs.size))
            cand_obs_pos.append(obs_pos)

        if not cand_flat_list:
            continue
        flat_idx = np.concatenate(cand_flat_list)
        parent_ci = np.concatenate(cand_parent_list)
        n_items = int(flat_idx.size)

        pre_bt = obs_cf.board_tiles[:m].reshape(m, 225)
        pre_bb = obs_cf.board_is_blank[:m].reshape(m, 225)
        as_view = ro4_pol._pool.compute(
            pre_board_tiles=pre_bt, pre_board_is_blank=pre_bb, parent_idx=parent_ci,
            move_type=csr_cf.move_type[flat_idx], row=csr_cf.row[flat_idx], col=csr_cf.col[flat_idx],
            direction=csr_cf.dir[flat_idx], tiles_length=csr_cf.tiles_length[flat_idx],
            tiles=csr_cf.tiles[flat_idx], tile_is_blank=csr_cf.tile_is_blank[flat_idx],
            copy_output=False,
        )
        pre_unseen = obs_cf.unseen_counts[:m]
        pre_rack = obs_cf.my_rack[:m]
        pre_sc = obs_cf.scalars[:m, :6]
        mt_arr = csr_cf.move_type[flat_idx]
        ms_arr = csr_cf.score[flat_idx]
        tp_arr = csr_cf.tiles_played[flat_idx]
        bg_arr = csr_cf.is_bingo[flat_idx]
        lv_arr = csr_cf.leave_counts[flat_idx]
        exch_mask = mt_arr == 1
        unseen_after_arr = pre_unseen[parent_ci].copy()
        if np.any(exch_mask):
            ret = pre_rack[parent_ci[exch_mask]].astype(np.int16) - lv_arr[exch_mask].astype(np.int16)
            unseen_after_arr[exch_mask] = np.clip(unseen_after_arr[exch_mask].astype(np.int16) + ret, 0, 255).astype(np.uint8)

        def _eval_pol(pol: AfterStateRerankerPolicy, want_sp: bool) -> np.ndarray:
            out_v = np.empty((n_items,), dtype=np.float64)
            bs = pol.as_batch_size
            with torch.inference_mode():
                for s in range(0, n_items, bs):
                    e = min(s + bs, n_items)
                    p_sub = parent_ci[s:e]
                    probs, sp_f = pol._eval_as_batch(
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
                    if want_sp:
                        out_v[s:e] = sp_f.cpu().numpy()
                    else:
                        pr = probs.cpu().numpy()
                        out_v[s:e] = pr[:, 2] + 0.5 * pr[:, 1]
            return out_v

        vals_4l_wp = _eval_pol(ro4_pol, want_sp=False)
        vals_11 = _eval_pol(as11_pol, want_sp=as11_use_sp)

        pos = 0
        for j_loc in range(m):
            j = start + j_loc
            cnt = cand_counts_m[j_loc]
            if cnt <= 0:
                continue
            obs_pos = cand_obs_pos[j_loc]
            seg4 = vals_4l_wp[pos : pos + cnt]
            seg11 = vals_11[pos : pos + cnt]
            pos += cnt
            # 1) Pure WP-unit 4L160 Boltzmann likelihood (exact zero-prior LOPO beta_wp!)
            x4 = beta_wp * (seg4 - seg4[obs_pos])
            mx4 = float(x4.max())
            log_pi_4l[j] = -(mx4 + math.log(float(np.exp(x4 - mx4).sum())))
            # 2) Fable exact 1-move AS11-argmax Bayesian ceiling:
            #    indicator 1{a_obs is within 1e-4 of AS11 max}, smoothed at 1e-6 only for numerical safety
            reg11 = float(seg11.max() - seg11[obs_pos])
            log_pi_as11[j] = 0.0 if reg11 <= 1e-4 else (-1000.0 * reg11)

    log2 = math.log(2.0)

    def _make_worlds(log_lik: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        log_iw = log_p0_over_q[:U] + log_lik[:U]
        mx = float(log_iw.max())
        iw_s = np.exp(log_iw - mx)
        z_hat = float(np.dot(counts, iw_s)) / float(n_prop)
        log_z = mx + math.log(max(z_hat, 1e-300))
        sw = float(np.dot(counts, iw_s))
        sw2 = float(np.dot(counts, iw_s * iw_s))
        ess = (sw * sw) / max(sw2, 1e-300)
        bits = (float(log_lik[U]) - log_z) / log2

        p_u = counts * iw_s
        p_u /= max(float(p_u.sum()), 1e-300)
        i_s1 = systematic_resample_indices(p_u, n_out_s1, rng)
        i_s2 = systematic_resample_indices(p_u, n_out_s2, rng)
        lv_s1 = uniq_leaves[i_s1][rng.permutation(n_out_s1)]
        lv_s2 = uniq_leaves[i_s2][rng.permutation(n_out_s2)]
        return lv_s1, lv_s2, bits, ess

    cf_s1, cf_s2, bits_cf, ess_cf = _make_worlds(log_pi_4l)
    ex_s1, ex_s2, bits_ex, ess_ex = _make_worlds(log_pi_as11)

    return {
        "cf_s1": cf_s1, "cf_s2": cf_s2, "bits_cf": bits_cf, "ess_cf": ess_cf,
        "ex_s1": ex_s1, "ex_s2": ex_s2, "bits_ex": bits_ex, "ess_ex": ess_ex,
        "bits_v2_eps15": float(log_q_over_p0[U] / log2),
        "bits_v2_raw": float(log_r_v2[U] / log2),
    }


def _eval_ply2_blind_and_vleaf_paired(
    srch: OnlineASSearchPolicy,
    cv_eval: CachedVLeafEvaluator,
    parent_vec: VecGameEnv,
    root_mover: int,
    cand_locals: np.ndarray,
    world_seeds: np.ndarray,
    world_opp_leaves: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Paired WP evaluation of Blind AS12-a vs Ply-2 CachedVLeaf-10L on exact same CRN worlds (`[M, R]`)."""
    M = int(cand_locals.size)
    R = int(world_seeds.size)
    blind_wp = np.zeros((M, R), dtype=np.float64)
    vleaf_wp = np.zeros((M, R), dtype=np.float64)
    S = srch.sim_batch_size
    total = M * R

    src_buf = np.full((S,), -1, dtype=np.int32)
    cand_buf = np.zeros((S,), dtype=np.int32)
    seed_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)
    q_pol = srch.as_policy.proposal_policy

    def _term_wp(t_mask: np.ndarray, ob: np.ndarray, ov: np.ndarray) -> None:
        if not np.any(t_mask):
            return
        s0, s1 = srch._sim_vec.get_scores()
        ti = np.flatnonzero(t_mask)
        my_s = s0[ti] if root_mover == 0 else s1[ti]
        op_s = s1[ti] if root_mover == 0 else s0[ti]
        sp = my_s - op_s
        w = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
        ob[ti] = w
        ov[ti] = w

    for start in range(0, total, S):
        end = min(start + S, total)
        n_used = end - start
        src_buf[:n_used] = 0
        if n_used < S:
            src_buf[n_used:] = -1
        flat_idx = np.arange(start, end, dtype=np.int32)
        w_ids = flat_idx // M
        m_ids = flat_idx % M
        cand_buf[:n_used] = cand_locals[m_ids]
        seed_buf[:n_used] = world_seeds[w_ids]
        lv_buf[:n_used] = world_opp_leaves[w_ids]

        obs1, csr1 = srch._sim_vec.fork_crn_opp_leave_csr(
            parent_vec, src_buf, cand_buf, seed_buf, lv_buf, None,
            sort_by_equity=False, sort_moves=False,
        )
        wb_c = np.zeros((n_used,), dtype=np.float64)
        wv_c = np.zeros((n_used,), dtype=np.float64)
        active = np.zeros((S,), dtype=bool)
        active[:n_used] = True
        term1 = active & (obs1.game_over == 1)
        live1 = active & (obs1.game_over == 0)
        _term_wp(term1, wb_c, wv_c)

        if np.any(live1):
            opp_acts = q_pol(obs1, csr1, live1)
            obs2, csr2 = srch._sim_vec.step_obs_gen_csr(
                move_indices=opp_acts, auto_reply_policy=Policy.NONE,
                env_mask=live1.astype(np.uint8), sort_by_equity=False, sort_moves=False,
            )
            term2 = live1 & (obs2.game_over == 1)
            live2 = live1 & (obs2.game_over == 0)
            _term_wp(term2, wb_c, wv_c)

            if np.any(live2):
                q_acts2 = q_pol(obs2, csr2, live2)
                l2_envs = np.flatnonzero(live2).astype(np.int32)
                L = int(l2_envs.size)
                opp_rack_ply2 = srch._sim_vec.get_opp_racks()[l2_envs].copy()
                chosen_loc = q_acts2[l2_envs]
                flat_m = csr2.move_offsets[l2_envs] + chosen_loc
                pre_bt = obs2.board_tiles[l2_envs].reshape(L, BOARD_SQUARES)
                pre_bb = obs2.board_is_blank[l2_envs].reshape(L, BOARD_SQUARES)
                as_v = cv_eval._pool.compute(
                    pre_board_tiles=pre_bt, pre_board_is_blank=pre_bb,
                    parent_idx=np.arange(L, dtype=np.int32),
                    move_type=csr2.move_type[flat_m], row=csr2.row[flat_m], col=csr2.col[flat_m],
                    direction=csr2.dir[flat_m], tiles_length=csr2.tiles_length[flat_m],
                    tiles=csr2.tiles[flat_m], tile_is_blank=csr2.tile_is_blank[flat_m],
                    copy_output=True,
                )
                pre_unseen = obs2.unseen_counts[l2_envs].copy()
                pre_rack = obs2.my_rack[l2_envs].copy()
                pre_sc = obs2.scalars[l2_envs, :6].copy()
                mt_arr = csr2.move_type[flat_m].copy()
                ms_arr = csr2.score[flat_m].copy()
                tp_arr = csr2.tiles_played[flat_m].copy()
                bg_arr = csr2.is_bingo[flat_m].copy()
                lv_arr = csr2.leave_counts[flat_m].copy()
                ex_m = mt_arr == 1
                if np.any(ex_m):
                    ret = pre_rack[ex_m].astype(np.int16) - lv_arr[ex_m].astype(np.int16)
                    pre_unseen[ex_m] = np.clip(pre_unseen[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

                obs3, _ = srch._sim_vec.step_obs_gen_csr(
                    move_indices=q_acts2, auto_reply_policy=Policy.NONE,
                    env_mask=live2.astype(np.uint8), sort_by_equity=False, sort_moves=False,
                )
                my_rack_after_ply2 = srch._sim_vec.get_opp_racks()[l2_envs].copy()

                def _t(a: np.ndarray) -> torch.Tensor:
                    if not a.flags["C_CONTIGUOUS"]:
                        a = np.ascontiguousarray(a)
                    return torch.from_numpy(a).to(cv_eval.device, non_blocking=True)

                with torch.inference_mode(), torch.amp.autocast(
                    device_type=cv_eval.device.type, dtype=cv_eval.amp_dtype, enabled=cv_eval.use_amp
                ):
                    tout = cv_eval.as_model.forward_with_tokens(
                        board_tiles=_t(as_v.board_tiles), board_is_blank=_t(as_v.board_is_blank),
                        cross_sets=_t(as_v.cross_sets.astype(np.int32, copy=False)),
                        cross_scores=_t(as_v.cross_scores), anchors=_t(as_v.anchors),
                        newly_placed=_t(as_v.newly_placed), leave_counts=_t(lv_arr),
                        unseen_counts=_t(pre_unseen), pre_scalars=_t(pre_sc),
                        move_type=_t(mt_arr), move_score=_t(ms_arr),
                        tiles_played=_t(tp_arr), is_bingo=_t(bg_arr),
                    )
                    pb = torch.softmax(tout["base_wdl_logits"].float(), dim=-1)
                    wb_l = (pb[:, 2] + 0.5 * pb[:, 1]).cpu().numpy().astype(np.float64)

                    cache = cv_eval.vleaf_model.encode_cache(tout)
                    w_log, _, _ = cv_eval.vleaf_model.score_worlds(
                        cache, _t(opp_rack_ply2[:, None, :]), _t(my_rack_after_ply2[:, None, :])
                    )
                    pv = torch.softmax(w_log[:, 0, :].float(), dim=-1)
                    wv_l = (pv[:, 2] + 0.5 * pv[:, 1]).cpu().numpy().astype(np.float64)

                wb_c[l2_envs] = wb_l
                wv_c[l2_envs] = wv_l
                term3 = live2 & (obs3.game_over == 1)
                _term_wp(term3, wb_c, wv_c)

        blind_wp[m_ids, w_ids] = wb_c
        vleaf_wp[m_ids, w_ids] = wv_c

    return blind_wp, vleaf_wp


def _worker_main(args: tuple[Any, ...]) -> None:
    wid, n_target, seed_offset, r_ref, n_prop, beta_wp, vleaf_ckpt, out_shard = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    device = f"cuda:{wid}"
    torch.cuda.set_device(wid)
    rng = np.random.default_rng(_derived_seed("r9_bank_v3", wid, seed_offset))

    q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt"
    as_a = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
    as_b = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt"
    as_c = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-c.pt"
    as11_ckpt = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"
    ro4_ckpt = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
    ro6_ckpt = "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_final.pt"
    belief_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-3.8m.pt"
    obs_q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"

    recs: list[dict[str, Any]] = []
    total_games_played = 0
    total_qual_turns_seen = 0

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, as_ckpt=as_a, extra_as_ckpts=[as_b, as_c],
            top_k=24, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=0,
            tta_transpose=True, compile_models=False, num_threads=2,
        )
        as11_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=as11_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        ro4_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=ro4_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=0,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        ro6_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=ro6_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=0,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        cv_eval = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt, ctx=ctx, device=device, use_bf16=True, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            belief_ckpt, ctx=ctx, device=device, observer_q_ckpt=obs_q_ckpt,
            compile_observer=False, use_bf16=True, num_samples=1024,
            defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1, num_threads=2,
        )

        def _make_ref(ro_p: AfterStateRerankerPolicy, seed_s: int) -> OnlineASSearchPolicy:
            cfg_s = SearchConfig(
                prop_k=24, search_m=18, worlds_r1=160, halve_m2=6, worlds_r2=160,
                leaf_mode="late_terminal", stage1_leaf_mode="late_terminal",
                leaf_fast_single=True, rollout_as_min_bag=3,
                opp_as_k=4, late_bag_thresh=86, hybrid_bag_thresh=0,
                late_rollout_as_k=6, late_max_plies=32,
                late_eg_solve=True, late_eg_max_bag=86,
                late_eg_soft_sec=0.010, late_eg_hard_sec=0.030,
                num_threads=2, seed=seed_s,
            )
            return OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=cfg_s, rollout_as_policy=ro_p)

        ref_4L = _make_ref(ro4_pol, 20261701 + wid * 43)
        ref_6L = _make_ref(ro6_pol, 20261702 + wid * 47)
        mid_cfg = SearchConfig(
            prop_k=24, search_m=18, worlds_r1=256, halve_m2=6, worlds_r2=384,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1",
            leaf_fast_single=True, late_bag_thresh=14, hybrid_bag_thresh=0,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            num_threads=2, seed=20261703 + wid * 59,
        )
        srch_mid = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=mid_cfg, cached_vleaf=cv_eval)
        live1 = np.array([True], dtype=np.bool_)
        hist_len = int(belief_pol.model.config.hist_len)

        try:
            with (
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as res_vec,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as res_pvec,
                VecGameEnv(ctx, batch_size=128, num_threads=2, include_diagnostics=False) as work_vec,
            ):
                pvecs = [pv0, pv1]
                g_local = 0
                while len(recs) < n_target:
                    game_seed = VAL_SEED + seed_offset + wid * 10_000 + g_local
                    g_local += 1
                    total_games_played += 1
                    vec.reset_paired(
                        np.array([game_seed], dtype=np.uint64),
                        np.array([g_local & 1], dtype=np.int32),
                    )
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    has_prev = [False, False]
                    last_pub: list[Any] = [None, None]
                    last_board: list[np.ndarray | None] = [None, None]
                    last_score = [0, 0]
                    last_true_leave: list[np.ndarray | None] = [None, None]
                    last_was_exch = [False, False]
                    hist_trackers = [PublicHistoryTracker(hist_len=hist_len), PublicHistoryTracker(hist_len=hist_len)]

                    # Exact reservoir sampling: 1 natural qualifying bag 15..86 turn per independent game!
                    qual_in_game = 0
                    res_meta: dict[str, Any] | None = None
                    ply = 0

                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                        board_before = obs.board_tiles[0].copy()

                        if (
                            15 <= bag <= 86
                            and has_prev[mover]
                            and last_pub[mover] is not None
                            and last_board[mover] is not None
                            and last_true_leave[mover] is not None
                            and not last_was_exch[mover]
                            and int(last_pub[mover].move_type) == 0
                            and 1 <= int(last_pub[mover].tiles_played) <= 6
                            and int(last_true_leave[mover].sum()) > 0
                        ):
                            _, cl2, cw2, cs2, cnc = as_pol.score_top_k(obs, csr, live1, top_k=24)
                            nc = int(cnc[0])
                            if nc >= 2:
                                cl = cl2[0, :nc].astype(np.int32)
                                cw = cw2[0, :nc].astype(np.float64)
                                cs = cs2[0, :nc].astype(np.float64)
                                # 100% PRODUCTION-EXACT R8-Champ-Z4a pure WP ordering (search_hybrid_bag=0!)
                                rk = compute_rank_score_from_wp(torch.from_numpy(cw), torch.from_numpy(cs / 100.0)).numpy()
                                o0 = np.argsort(-rk)
                                cl, cw, cs = cl[o0], cw[o0], cs[o0]
                                if 0.02 < float(cw[0]) < 0.98 and float(cw[0] - cw[1]) < 0.08:
                                    keep = np.flatnonzero((cw[0] - cw) <= 0.07)[:18]
                                    if keep.size >= 2:
                                        qual_in_game += 1
                                        total_qual_turns_seen += 1
                                        if rng.random() < (1.0 / float(qual_in_game)):
                                            res_vec.copy_slot_from(vec, 0, 0)
                                            res_pvec.copy_slot_from(pvecs[mover], 0, 0)
                                            res_meta = {
                                                "game_seed": int(game_seed),
                                                "ply": int(ply),
                                                "bag": int(bag),
                                                "mover": int(mover),
                                                "lead": int(lead_now),
                                                "s1_locs": cl[keep].copy(),
                                                "s1_as": cw[keep].copy(),
                                                "last_board": last_board[mover].copy(),
                                                "last_pub": last_pub[mover],
                                                "last_score": int(last_score[mover]),
                                                "true_leave": last_true_leave[mover].copy(),
                                                "hist_arr": hist_trackers[mover].copy_array(),
                                            }

                        # Step game with independent Gen-11 AS11 actor
                        act = int(as11_pol.score_top_k(obs, csr, live1, top_k=24, fast_single=True)[1][0, 0])
                        has_prev[mover] = False
                        last_pub[mover] = None
                        lo_s = int(csr.move_offsets[0])
                        move_idx = lo_s + act
                        pub_m = extract_public_opp_move(board_before, bag, csr, move_idx)
                        pvecs[opp].copy_slot_from(vec, 0, 0)
                        last_board[opp] = board_before.copy()
                        last_pub[opp] = pub_m
                        last_score[opp] = int(csr.score[move_idx])
                        last_true_leave[opp] = csr.leave_counts[move_idx].copy()
                        last_was_exch[opp] = int(csr.move_type[move_idx]) == 1
                        has_prev[opp] = True

                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32),
                            auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False,
                        )
                        mt_o = int(pub_m.move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        if mt_o == 0:
                            dr_o = min(int(pub_m.bag_before), int(pub_m.tiles_played))
                            kk_o = max(0, opp_rs_o - dr_o)
                        elif mt_o == 1:
                            kk_o = max(0, 7 - int(pub_m.tiles_played))
                        else:
                            kk_o = opp_rs_o
                        hist_trackers[opp].push(pub_m, last_score[opp], lead_now, kk_o)
                        ply += 1

                    # Evaluate the reservoir-selected natural position from this independent game!
                    if res_meta is None:
                        continue
                    r_obs, r_csr = res_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    bag = int(res_meta["bag"])
                    mover = int(res_meta["mover"])
                    g_seed = int(res_meta["game_seed"])
                    r_ply = int(res_meta["ply"])
                    s1_locs = res_meta["s1_locs"]
                    s1_as = res_meta["s1_as"]
                    tau_b = srch_mid._tau_for_bag(bag)

                    post_v2_s1 = belief_pol.infer(
                        r_obs, res_pvec, res_meta["last_board"], res_meta["last_pub"],
                        res_meta["last_score"], res_meta["hist_arr"],
                        np.random.default_rng(_derived_seed("b3_v2s1", g_seed, r_ply)),
                    )
                    post_v2_s2 = belief_pol.infer(
                        r_obs, res_pvec, res_meta["last_board"], res_meta["last_pub"],
                        res_meta["last_score"], res_meta["hist_arr"],
                        np.random.default_rng(_derived_seed("b3_v2s2", g_seed, r_ply)),
                    )
                    cf_out = _build_wp_cf_and_exact1m_posteriors(
                        work_vec=work_vec, prev_vec=res_pvec, obs_after=r_obs,
                        prev_board_tiles=res_meta["last_board"], public_move=res_meta["last_pub"],
                        last_score=res_meta["last_score"], hist_arr=res_meta["hist_arr"],
                        true_leave=res_meta["true_leave"], belief_pol=belief_pol,
                        ro4_pol=ro4_pol, as11_pol=as11_pol,
                        n_prop=n_prop, n_out_s1=256, n_out_s2=384, beta_wp=beta_wp,
                        rng=np.random.default_rng(_derived_seed("b3_cf", g_seed, r_ply)),
                    )
                    if post_v2_s1 is None or post_v2_s2 is None or cf_out is None:
                        continue

                    # Full Stage-1 (256w CachedVLeaf, pure WP!) separately for EACH belief arm!
                    s_s1 = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                    lv_v2_s1 = _sample_post(post_v2_s1, rng, 256)
                    lv_or_s1 = np.repeat(res_meta["true_leave"][None, :], 256, axis=0)
                    s1_lvs = {
                        "v2": lv_v2_s1,
                        "cf": cf_out["cf_s1"],
                        "ex": cf_out["ex_s1"],
                        "or": lv_or_s1,
                    }
                    M2 = min(6, int(s1_locs.size))
                    arm_sub: dict[str, np.ndarray] = {}
                    for bk, lv1 in s1_lvs.items():
                        w1 = cv_eval.eval_worlds_for_cands(
                            r_obs, r_csr, s1_locs, s_s1, use_spread=False, world_opp_leaves=lv1,
                        )
                        p1 = srch_mid._shrinkage_posterior_deltas(s1_as, w1, tau_override=tau_b)
                        sub = np.argsort(-p1)[:M2].astype(np.int32)
                        if 0 not in sub:
                            sub[-1] = 0
                        # Put candidate 0 first so shrinkage delta vs cand 0 matches production!
                        sub = np.concatenate([[0], sub[sub != 0]])[:M2]
                        arm_sub[bk] = sub

                    # Union of Stage-1 survivors across all belief arms (deduplicated, preserving cand 0 at idx 0)
                    union_idx = np.unique(np.concatenate(list(arm_sub.values()))).astype(np.int32)
                    union_idx = np.concatenate([[0], union_idx[union_idx != 0]])
                    u_locs = s1_locs[union_idx]
                    u_as = s1_as[union_idx]
                    # Map each arm's Stage-1 survivors into indices of `u_locs`
                    idx_map = {int(orig_i): pos_u for pos_u, orig_i in enumerate(union_idx.tolist())}
                    arm_u_sub = {bk: np.array([idx_map[int(x)] for x in sub], dtype=np.int32) for bk, sub in arm_sub.items()}

                    # Stage-2 (384w matched CRN seeds!) evaluated on `u_locs` for each belief arm!
                    seeds_384 = rng.integers(1, (1 << 63) - 1, size=384, dtype=np.uint64)
                    lv_v2_s2 = _sample_post(post_v2_s2, rng, 384)
                    lv_or_s2 = np.repeat(res_meta["true_leave"][None, :], 384, axis=0)
                    s2_lvs = {
                        "v2": lv_v2_s2,
                        "cf": cf_out["cf_s2"],
                        "ex": cf_out["ex_s2"],
                        "or": lv_or_s2,
                    }

                    rec: dict[str, Any] = {
                        "game_seed": g_seed, "ply": r_ply, "bag": bag, "lead": int(res_meta["lead"]),
                        "k_keep": int(res_meta["true_leave"].sum()),
                        "qual_in_game": int(qual_in_game),
                        "u_as": u_as.astype(np.float32),
                        "arm_u_sub": arm_u_sub,
                        "bits_v2_eps15": float(cf_out["bits_v2_eps15"]),
                        "bits_v2_raw": float(cf_out["bits_v2_raw"]),
                        "bits_cf": float(cf_out["bits_cf"]),
                        "ess_cf": float(cf_out["ess_cf"]),
                        "bits_ex": float(cf_out["bits_ex"]),
                        "ess_ex": float(cf_out["ess_ex"]),
                    }
                    for bk, lv2 in s2_lvs.items():
                        bw, vw = _eval_ply2_blind_and_vleaf_paired(
                            srch_mid, cv_eval, res_vec, mover, u_locs, seeds_384, lv2,
                        )
                        rec[f"{bk}_blind_wp"] = bw.astype(np.float32)
                        rec[f"{bk}_vleaf_wp"] = vw.astype(np.float32)

                    # Non-circular split-half (r_ref//2 + r_ref//2) true-rack terminal+EG referees
                    true_opp = res_vec.get_opp_racks()[0].copy()
                    h_ref = r_ref // 2
                    lv_tr = np.repeat(true_opp[None, :], r_ref, axis=0)
                    s_r4 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                    s_r6 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                    r4_w = ref_4L._eval_worlds_for_cands(
                        res_vec, mover, bag, u_locs, s_r4, leaf_mode_override="late_terminal",
                        world_opp_leaves=lv_tr, parent_obs=r_obs, parent_csr=r_csr,
                    )
                    r6_w = ref_6L._eval_worlds_for_cands(
                        res_vec, mover, bag, u_locs, s_r6, leaf_mode_override="late_terminal",
                        world_opp_leaves=lv_tr, parent_obs=r_obs, parent_csr=r_csr,
                    )
                    rec["ref_4L_a"] = r4_w[:, :h_ref].mean(axis=1).astype(np.float32)
                    rec["ref_4L_b"] = r4_w[:, h_ref:].mean(axis=1).astype(np.float32)
                    rec["ref_6L_a"] = r6_w[:, :h_ref].mean(axis=1).astype(np.float32)
                    rec["ref_6L_b"] = r6_w[:, h_ref:].mean(axis=1).astype(np.float32)
                    recs.append(rec)
                    if len(recs) % 16 == 0:
                        print(f"[w{wid}] {len(recs)}/{n_target} games (mean_qual={total_qual_turns_seen/max(total_games_played,1):.2f}/g)", flush=True)
        finally:
            belief_pol.close()
            ref_4L.close()
            ref_6L.close()
            srch_mid.close()

    torch.save(
        {
            "records": recs,
            "total_games_played": total_games_played,
            "total_qual_turns_seen": total_qual_turns_seen,
        },
        out_shard,
    )


def _tau_for_bag(bag: int) -> float:
    if bag >= 35:
        return 0.0098
    if bag >= 15:
        return 0.0176
    if bag >= 8:
        return 0.0341
    return 0.0861


def _shrinkage_pick(
    prior: np.ndarray, wmat: np.ndarray, tau: float, *, se_floor: float = 0.005, use_var_floor: bool = True
) -> int:
    M, R = wmat.shape
    tau2 = tau * tau
    means = wmat.mean(axis=1)
    d = wmat - wmat[0:1, :]
    var_s = d.var(axis=1, ddof=1) / max(R, 1)
    if use_var_floor:
        s2 = np.maximum(np.maximum(var_s, 0.01 / max(R, 1)), se_floor * se_floor)
    else:
        s2 = np.maximum(var_s, se_floor * se_floor)
    w_emp = tau2 / (tau2 + s2)
    post = w_emp * (means - means[0]) + (1.0 - w_emp) * (prior - prior[0])
    post[0] = 0.0
    return int(np.argmax(post))


def _paired_boot_pp(diff_pp: np.ndarray, weights: np.ndarray | None = None, seed: int = 20260921) -> dict[str, float]:
    n = int(diff_pp.size)
    if weights is None:
        w = np.ones(n, dtype=np.float64) / max(n, 1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(w.sum()), 1e-12)
    mu = float(np.sum(w * diff_pp))
    # Weighted SE (exact Horvitz-Thompson / ratio estimator across independent games!)
    if weights is None:
        se = float(diff_pp.std(ddof=1) / math.sqrt(max(n, 1)))
    else:
        # Bootstrap games directly (resampling both diff and weight jointly!)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(4000, n))
        bw = weights[idx]
        bd = diff_pp[idx]
        bm = (bw * bd).sum(axis=1) / np.maximum(bw.sum(axis=1), 1e-12)
        se = float(bm.std(ddof=1))
        lo, hi = np.percentile(bm, [2.5, 97.5])
        z = mu / max(se, 1e-12)
        p = float(math.erfc(abs(z) / math.sqrt(2.0)))
        return {"mean_pp": mu, "se_pp": se, "ci_lo": float(lo), "ci_hi": float(hi), "z": z, "p": p}
    z = mu / max(se, 1e-12)
    p = float(math.erfc(abs(z) / math.sqrt(2.0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(4000, n))
    bm = diff_pp[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"mean_pp": mu, "se_pp": se, "ci_lo": float(lo), "ci_hi": float(hi), "z": z, "p": p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-positions", type=int, default=512)
    ap.add_argument("--seed-offset", type=int, default=200_000)
    ap.add_argument("--r-ref", type=int, default=96)
    ap.add_argument("--n-prop", type=int, default=256)
    ap.add_argument("--beta-wp", type=float, default=200.0)
    ap.add_argument("--vleaf-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="runs/r9-bank-v3-prod")
    ap.add_argument("--skip-collect", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("artifacts/r9_bank/bank_v3_prod_512.pt")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.skip_collect:
        mp.set_start_method("spawn", force=True)
        shards = [Path(f"artifacts/tmp/r9_bank_v3_w{w}.pt") for w in range(args.workers)]
        for s in shards:
            s.parent.mkdir(parents=True, exist_ok=True)
            if s.exists():
                s.unlink()
        procs = []
        for w in range(args.workers):
            nw = args.n_positions // args.workers + (1 if w < args.n_positions % args.workers else 0)
            p = mp.Process(
                target=_worker_main,
                args=((w, nw, args.seed_offset, args.r_ref, args.n_prop, args.beta_wp, args.vleaf_ckpt, str(shards[w])),),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")
        recs: list[dict[str, Any]] = []
        tot_g = 0
        tot_q = 0
        for s in shards:
            sh = torch.load(s, map_location="cpu", weights_only=False)
            recs.extend(sh["records"])
            tot_g += int(sh["total_games_played"])
            tot_q += int(sh["total_qual_turns_seen"])
            s.unlink()
        # Strict asserted-disjoint seed verification!
        seeds = [int(r["game_seed"]) for r in recs]
        assert len(seeds) == len(set(seeds)), "Duplicate game seeds detected!"
        assert min(seeds) >= VAL_SEED + args.seed_offset, "Seed range violation!"
        payload = {"records": recs, "total_games_played": tot_g, "total_qual_turns_seen": tot_q, "vleaf_ckpt": args.vleaf_ckpt}
        torch.save(payload, cache_path)
    else:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        recs = payload["records"]
        tot_g = int(payload["total_games_played"])
        tot_q = int(payload["total_qual_turns_seen"])

    n = len(recs)
    mean_qual_per_game = float(tot_q) / max(tot_g, 1)
    q_weights = np.array([float(r["qual_in_game"]) for r in recs], dtype=np.float64)
    bags = np.array([int(r["bag"]) for r in recs], dtype=np.int32)
    print(
        f"Bank v3 collected {n} strictly independent games (seeds {min(r['game_seed'] for r in recs)}..{max(r['game_seed'] for r in recs)}), "
        f"mean qualifying bag 15..86 turns/game = {mean_qual_per_game:.2f} (per player ~ {mean_qual_per_game/2:.2f}), elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 1. Realised bits summary
    bv2 = np.array([r["bits_v2_eps15"] for r in recs])
    bv2r = np.array([r["bits_v2_raw"] for r in recs])
    bcf = np.array([r["bits_cf"] for r in recs])
    bex = np.array([r["bits_ex"] for r in recs])
    ecf = np.array([r["ess_cf"] for r in recs])
    eex = np.array([r["ess_ex"] for r in recs])
    print(
        f"\n=== Realised Bits (n={n} natural bag 15..86, AS11 opp, pure WP beta={args.beta_wp:.0f} RAW) ===\n"
        f"  BelV2 (eps15): {bv2.mean():+.3f} (raw={bv2r.mean():+.3f}, raw_p01={np.percentile(bv2r,1):+.2f})\n"
        f"  CF4L_WP (RAW): {bcf.mean():+.3f} (d={float((bcf-bv2).mean()):+.3f}, p01={np.percentile(bcf,1):+.2f}, ESS_med={np.median(ecf):.0f})\n"
        f"  Exact1M (RAW): {bex.mean():+.3f} (d={float((bex-bv2).mean()):+.3f}, p01={np.percentile(bex,1):+.2f}, ESS_med={np.median(eex):.0f})"
    )

    # 2. Full-funnel Stage-1 + Stage-2 decision value vs A0_Z4a (both unweighted and exact natural-turn-weighted!)
    arm_defs = [
        ("A0_Z4a", "v2", "blind"),
        ("A1_VLeaf", "v2", "vleaf"),
        ("A2_CF4L_Blind", "cf", "blind"),
        ("A3_CF4L_VLeaf", "cf", "vleaf"),
        ("A4_Exact1M_Blind", "ex", "blind"),
        ("A4_Exact1M_VLeaf", "ex", "vleaf"),
        ("A5_Oracle_VLeaf", "or", "vleaf"),
    ]
    picks_u: dict[str, np.ndarray] = {}
    ref_vals: dict[str, np.ndarray] = {}
    ref4_vals: dict[str, np.ndarray] = {}
    ref6_vals: dict[str, np.ndarray] = {}
    for aname, bk, lf in arm_defs:
        pk = np.empty(n, dtype=np.int32)
        v4, v6 = np.empty(n), np.empty(n)
        for i, r in enumerate(recs):
            sub = r["arm_u_sub"][bk]
            pr = r["u_as"][sub].astype(np.float64)
            wm = r[f"{bk}_{lf}_wp"][sub].astype(np.float64)
            loc_p = _shrinkage_pick(pr, wm, _tau_for_bag(int(r["bag"])))
            u_p = int(sub[loc_p])
            pk[i] = u_p
            v4[i] = 0.5 * (float(r["ref_4L_a"][u_p]) + float(r["ref_4L_b"][u_p]))
            v6[i] = 0.5 * (float(r["ref_6L_a"][u_p]) + float(r["ref_6L_b"][u_p]))
        picks_u[aname] = pk
        ref4_vals[aname] = v4
        ref6_vals[aname] = v6
        ref_vals[aname] = 0.5 * (v4 + v6)

    print(f"\n=== Full-Funnel Decision Value vs A0_Z4a (n={n} independent games, production-exact WP) ===")
    arms_rep: dict[str, Any] = {}
    for aname, _, _ in arm_defs:
        diff_pp = 100.0 * (ref_vals[aname] - ref_vals["A0_Z4a"])
        st_u = _paired_boot_pp(diff_pp)
        st_w = _paired_boot_pp(diff_pp, weights=q_weights)
        st_4 = _paired_boot_pp(100.0 * (ref4_vals[aname] - ref4_vals["A0_Z4a"]))
        st_6 = _paired_boot_pp(100.0 * (ref6_vals[aname] - ref6_vals["A0_Z4a"]))
        sw = picks_u[aname] != picks_u["A0_Z4a"]
        ns = int(sw.sum())
        cond = float(diff_pp[sw].mean()) if ns > 0 else 0.0
        est_game_pp = st_w["mean_pp"] * (mean_qual_per_game / 2.0)
        arms_rep[aname] = {
            "unweighted": st_u, "natural_weighted": st_w, "ref4": st_4, "ref6": st_6,
            "flips": ns, "flip_pct": 100.0 * ns / n, "cond_gain_pp": cond, "est_per_game_pp": est_game_pp,
        }
        print(
            f"  {aname:17s} | nat_w={st_w['mean_pp']:+.3f} pp [{st_w['ci_lo']:+.3f},{st_w['ci_hi']:+.3f}] (z={st_w['z']:+.2f}, p={st_w['p']:.4f}) | "
            f"unw={st_u['mean_pp']:+.3f} (p={st_u['p']:.4f}) | r4={st_4['mean_pp']:+.3f} r6={st_6['mean_pp']:+.3f} | "
            f"flips={ns:3d} ({100*ns/n:4.1f}%, E|f={cond:+.2f}) | ~{est_game_pp:+.2f} pp/g"
        )

    # Incremental CF over VLeaf (A3 - A1)
    d_31 = 100.0 * (ref_vals["A3_CF4L_VLeaf"] - ref_vals["A1_VLeaf"])
    st_31 = _paired_boot_pp(d_31, weights=q_weights)
    print(f"  Incremental A3_CF4L_VLeaf - A1_VLeaf: nat_w={st_31['mean_pp']:+.3f} pp [{st_31['ci_lo']:+.3f},{st_31['ci_hi']:+.3f}] (z={st_31['z']:+.2f}, p={st_31['p']:.4f})")

    # 3. Bucket breakdown
    print("\n=== Bucket Breakdown (unweighted pp vs A0_Z4a) ===")
    for bname, lo, hi in [("bag_15_21", 15, 21), ("bag_22_34", 22, 34), ("bag_35_50", 35, 50), ("bag_51_86", 51, 86)]:
        m = (bags >= lo) & (bags <= hi)
        if int(m.sum()) == 0:
            continue
        row = []
        for aname in ["A1_VLeaf", "A2_CF4L_Blind", "A3_CF4L_VLeaf", "A4_Exact1M_VLeaf", "A5_Oracle_VLeaf"]:
            st = _paired_boot_pp(100.0 * (ref_vals[aname][m] - ref_vals["A0_Z4a"][m]))
            row.append(f"{aname.split('_')[1]}:{st['mean_pp']:+.3f}(p={st['p']:.3f})")
        print(f"  {bname:10s} (n={int(m.sum()):3d}): " + " | ".join(row))

    # 4. Production-survivor unbiased split-half tau(b), se_floor binding rate, and Fable's closed-form optimal k*!
    print("\n=== Production-Survivor Unbiased Split-Half tau(b) & Optimal Combiner k* (192+192w, 48+48 ref) ===")
    cal_rep: dict[str, Any] = {}
    for aname, bk, lf in [("A0_Z4a", "v2", "blind"), ("A1_VLeaf", "v2", "vleaf"), ("A2_CF4L_Blind", "cf", "blind"), ("A3_CF4L_VLeaf", "cf", "vleaf")]:
        cal_rep[aname] = {}
        for bname, lo, hi in [("bag_15_34", 15, 34), ("bag_ge_35", 35, 86), ("all_15_86", 15, 86)]:
            covs, sc_list, tc_list, var_s_list = [], [], [], []
            bind_floor, bind_varf, total_p = 0, 0, 0
            for r in recs:
                if not (lo <= int(r["bag"]) <= hi):
                    continue
                sub = r["arm_u_sub"][bk]
                if sub.size < 2:
                    continue
                C = r["u_as"][sub].astype(np.float64); C = C[1:] - C[0]
                wm = r[f"{bk}_{lf}_wp"][sub].astype(np.float64)
                S1 = wm[:, :192].mean(axis=1); S1 = S1[1:] - S1[0]
                S2 = wm[:, 192:].mean(axis=1); S2 = S2[1:] - S2[0]
                S = wm.mean(axis=1); S = S[1:] - S[0]
                d = wm[1:] - wm[0:1]
                vs = d.var(axis=1, ddof=1) / wm.shape[1]
                bind_floor += int(np.sum(vs < 0.005 * 0.005))
                bind_varf += int(np.sum(vs < 0.01 / wm.shape[1]))
                total_p += int(vs.size)
                # Split-half referee truth
                Ta = 0.5 * (r["ref_4L_a"][sub] + r["ref_6L_a"][sub]); Ta = Ta[1:] - Ta[0]
                Tb = 0.5 * (r["ref_4L_b"][sub] + r["ref_6L_b"][sub]); Tb = Tb[1:] - Tb[0]
                T = 0.5 * (Ta + Tb)
                covs.append((S1 - C) * (S2 - C))
                sc_list.append(S - C)
                tc_list.append(T - C)
                var_s_list.append(vs)
            if not covs:
                continue
            cov_a = np.concatenate(covs)
            sc_a = np.concatenate(sc_list)
            tc_a = np.concatenate(tc_list)
            tau_hat = math.sqrt(max(float(cov_a.mean()), 0.0))
            k_star = float(np.mean(sc_a * tc_a) / max(float(np.mean(sc_a * sc_a)), 1e-12))
            cal_rep[aname][bname] = {
                "n_pairs": int(cov_a.size), "tau_hat": tau_hat, "k_star": k_star,
                "bind_se_floor_pct": 100.0 * bind_floor / max(total_p, 1),
                "bind_001R_pct": 100.0 * bind_varf / max(total_p, 1),
                "med_se": float(np.sqrt(np.median(np.concatenate(var_s_list)))),
            }
            if bname in ("bag_15_34", "bag_ge_35"):
                print(
                    f"  {aname:15s} {bname:10s} (n_p={cov_a.size:4d}): tau_hat={tau_hat:.4f} | k*={k_star:.3f} | "
                    f"med_se={cal_rep[aname][bname]['med_se']:.4f} | bind(0.005)={cal_rep[aname][bname]['bind_se_floor_pct']:.1f}%"
                )

    # 5. Game-grouped 5-fold CV test of combiner: frozen Z4a tau vs recalibrated tau vs no-se-floor vs unshrunk!
    print("\n=== 5. Combiner Ablation on A0_Z4a & A1_VLeaf (natural-weighted pp vs frozen A0_Z4a) ===")
    base_v = ref_vals["A0_Z4a"]
    for aname, bk, lf in [("A0_Z4a", "v2", "blind"), ("A1_VLeaf", "v2", "vleaf"), ("A3_CF4L_VLeaf", "cf", "vleaf")]:
        t15 = cal_rep[aname]["bag_15_34"]["tau_hat"]
        t35 = cal_rep[aname]["bag_ge_35"]["tau_hat"]
        configs = [
            ("frozen_z4a_tau", lambda b: _tau_for_bag(b), 0.005, True),
            ("recal_tau_floor", lambda b, t15=t15, t35=t35: t35 if b >= 35 else t15, 0.005, True),
            ("recal_tau_nofloor", lambda b, t15=t15, t35=t35: t35 if b >= 35 else t15, 0.0, False),
            ("unshrunk_inf", lambda b: 100.0, 0.0, False),
        ]
        row = []
        for cname, tfn, sf, uvf in configs:
            vs = np.empty(n)
            for i, r in enumerate(recs):
                sub = r["arm_u_sub"][bk]
                pr = r["u_as"][sub].astype(np.float64)
                wm = r[f"{bk}_{lf}_wp"][sub].astype(np.float64)
                u_p = int(sub[_shrinkage_pick(pr, wm, tfn(int(r["bag"])), se_floor=sf, use_var_floor=uvf)])
                vs[i] = 0.25 * (float(r["ref_4L_a"][u_p]) + float(r["ref_4L_b"][u_p]) + float(r["ref_6L_a"][u_p]) + float(r["ref_6L_b"][u_p]))
            st = _paired_boot_pp(100.0 * (vs - base_v), weights=q_weights)
            row.append(f"{cname}:{st['mean_pp']:+.3f}(p={st['p']:.3f})")
        print(f"  {aname:15s}: " + " | ".join(row))

    report = {
        "n_games": n,
        "total_games_played": tot_g,
        "total_qual_turns_seen": tot_q,
        "mean_qual_turns_per_game": mean_qual_per_game,
        "vleaf_ckpt": args.vleaf_ckpt,
        "beta_wp": args.beta_wp,
        "arms": arms_rep,
        "incremental_A3_minus_A1": st_31,
        "calibration": cal_rep,
    }
    rep_path = out_dir / "report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {rep_path}")


if __name__ == "__main__":
    main()
