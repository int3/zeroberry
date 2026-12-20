#!/usr/bin/env python3
"""Rung 9 Kill-Gate C Part 2: Downstream Midgame Decision-Value 5x2 Factorial (bag 15..50, n=288).

Tests whether Zero-Prior Counterfactual Belief (`CF4L_Pure` & `CF4L_Blend` using fast 1.3M 4L160)
unlocks real downstream midgame decision value AND the `Belief x Ply-2 CachedVLeaf-10L` synergy
discovered in Kill-Gate B!

Anti-circularity design:
  - Trajectory & opponent's observed move played by INDEPENDENT zero-prior `AS11` (4.52M Gen-11),
    which shares ZERO weights with `4L160` (belief observer) or `AS12-a` (search leaf)!
  - Fresh disjoint VAL seeds (`VAL_SEED + 70000`).
  - Adjudicated by 100% non-circular true-rack play-to-terminal + exact `bag==0` EG referees
    (`ref_4L` + `ref_6L`, 96+96 worlds per candidate — ZERO `AS12` leaf in the referee!).
  - Evaluated under BOTH pure WP shrinkage AND exact `Z4a` hybrid (spread/100 for bag>21, WP for bag<=21).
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
    post: RackPosterior | None, rng: np.random.Generator, n_w: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if post is None or post.weights.size == 0:
        return None, None
    n_p = int(post.weights.size)
    idx = rng.choice(n_p, size=n_w, replace=(n_w > n_p))
    lv = post.opp_leaves[idx].copy()
    ex = post.opp_exchanged[idx].copy() if post.opp_exchanged is not None else None
    return lv, ex


def _build_cf4l_posteriors(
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
    n_prop: int,
    n_out: int,
    beta: float,
    alpha_post: float,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Compute exact Belief v2 + CF4L_Pure (lam=0.0) + CF4L_Blend (lam=0.5) resampled worlds & exact bits."""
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

    # 2. Proposal leaves from defensive q(L) = 0.85 * q_v2 + 0.15 * p_unif
    prop_leaves = sample_multiset_dp_numpy(
        pi_probs, f_keep, unseen, k_keep, n_prop, EPS_Q, rng, logit_scale=1.0, shuffle=True,
    )
    uniq_leaves, inv_idx = np.unique(prop_leaves, axis=0, return_inverse=True)
    U = int(uniq_leaves.shape[0])
    counts = np.bincount(inv_idx, minlength=U).astype(np.float64)

    # Evaluate true_leave separately at index U (strictly excluded from importance sampling!)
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

    # 3. Full-rack counterfactual likelihood using fast 1.3M 4L160 (hybrid units matching search)
    placed = public_move.placed_counts.astype(np.uint8)
    q_pol = ro4_pol.proposal_policy
    use_sp_hybrid = int(public_move.bag_before) > 21
    log_pi = np.full(U_eval, -30.0, dtype=np.float64)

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
            hybs = (q_sp_np[lo:hi] / 100.0) if use_sp_hybrid else q_wp_np[lo:hi]
            sel_set: list[np.ndarray] = []
            k_q = min(TOP_K_CF - 1, n_mv)
            if n_mv <= k_q:
                sel_set.append(np.arange(n_mv, dtype=np.int32))
            else:
                top_q = np.argpartition(hybs, n_mv - k_q)[n_mv - k_q :]
                sel_set.append(top_q.astype(np.int32))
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

        vals_all = np.empty((n_items,), dtype=np.float64)
        bs = ro4_pol.as_batch_size
        with torch.inference_mode():
            for s in range(0, n_items, bs):
                e = min(s + bs, n_items)
                p_sub = parent_ci[s:e]
                probs, sp_f = ro4_pol._eval_as_batch(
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
                if use_sp_hybrid:
                    vals_all[s:e] = sp_f.cpu().numpy()
                else:
                    pr = probs.cpu().numpy()
                    vals_all[s:e] = pr[:, 2] + 0.5 * pr[:, 1]

        pos = 0
        for j_loc in range(m):
            j = start + j_loc
            cnt = cand_counts_m[j_loc]
            if cnt <= 0:
                continue
            obs_pos = cand_obs_pos[j_loc]
            seg = vals_all[pos : pos + cnt]
            pos += cnt
            x = beta * (seg - seg[obs_pos])
            mx = float(x.max())
            log_pi[j] = -(mx + math.log(float(np.exp(x - mx).sum())))

    # 4. Build stratified defensive resampled worlds (n_unif uniform + n_model systematic resample)
    n_unif = int(round(alpha_post * n_out))
    n_model = n_out - n_unif
    unif_leaves = (
        sample_multiset_dp_numpy(pi_probs, f_keep, unseen, k_keep, n_unif, 1.0, rng, logit_scale=1.0, shuffle=False)
        if n_unif > 0
        else np.zeros((0, ALPHABET_SIZE), dtype=np.uint8)
    )
    log2 = math.log(2.0)

    def _resample_for_lam(lam: float) -> tuple[np.ndarray, float, float]:
        log_iw = (lam - 1.0) * log_q_over_p0[:U] + log_pi[:U]
        mx = float(log_iw.max())
        iw_s = np.exp(log_iw - mx)
        z_hat = float(np.dot(counts, iw_s)) / float(n_prop)
        log_z = mx + math.log(max(z_hat, 1e-300))
        sw = float(np.dot(counts, iw_s))
        sw2 = float(np.dot(counts, iw_s * iw_s))
        ess = (sw * sw) / max(sw2, 1e-300)
        lr = float(lam * log_q_over_p0[U] + log_pi[U]) - log_z
        lr_def = float(np.logaddexp(math.log(1.0 - alpha_post) + lr, math.log(alpha_post)))
        bits = lr_def / log2

        p_u = counts * iw_s
        p_u /= max(float(p_u.sum()), 1e-300)
        res_idx = systematic_resample_indices(p_u, n_model, rng)
        leaves_out = np.concatenate([unif_leaves, uniq_leaves[res_idx]], axis=0)
        leaves_out = leaves_out[rng.permutation(n_out)]
        return leaves_out, bits, ess

    lv_pure, bits_pure, ess_pure = _resample_for_lam(0.0)
    lv_blend, bits_blend, ess_blend = _resample_for_lam(0.5)
    bits_v2 = float(log_q_over_p0[U] / log2)

    return {
        "lv_pure": lv_pure,
        "lv_blend": lv_blend,
        "bits_v2": bits_v2,
        "bits_pure": bits_pure,
        "bits_blend": bits_blend,
        "ess_pure": ess_pure,
        "ess_blend": ess_blend,
    }


def _eval_ply2_blind_and_vleaf_paired(
    srch: OnlineASSearchPolicy,
    cv_eval: CachedVLeafEvaluator,
    parent_vec: VecGameEnv,
    root_mover: int,
    cand_locals: np.ndarray,
    world_seeds: np.ndarray,
    world_opp_leaves: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(blind_wp, vleaf_wp, blind_sp, vleaf_sp)` each `[M, R]` on exact paired worlds."""
    M = int(cand_locals.size)
    R = int(world_seeds.size)
    blind_wp = np.zeros((M, R), dtype=np.float64)
    vleaf_wp = np.zeros((M, R), dtype=np.float64)
    blind_sp = np.zeros((M, R), dtype=np.float64)
    vleaf_sp = np.zeros((M, R), dtype=np.float64)
    S = srch.sim_batch_size
    total = M * R

    src_buf = np.full((S,), -1, dtype=np.int32)
    cand_buf = np.zeros((S,), dtype=np.int32)
    seed_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_leaves is not None else None
    q_pol = srch.as_policy.proposal_policy

    def _term_vals(t_mask: np.ndarray, ob_w: np.ndarray, ov_w: np.ndarray, ob_s: np.ndarray, ov_s: np.ndarray) -> None:
        if not np.any(t_mask):
            return
        s0, s1 = srch._sim_vec.get_scores()
        ti = np.flatnonzero(t_mask)
        my_s = s0[ti] if root_mover == 0 else s1[ti]
        op_s = s1[ti] if root_mover == 0 else s0[ti]
        sp = my_s - op_s
        w = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
        spf = sp.astype(np.float64) / 100.0
        ob_w[ti] = w
        ov_w[ti] = w
        ob_s[ti] = spf
        ov_s[ti] = spf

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

        if lv_buf is not None and world_opp_leaves is not None:
            lv_buf[:n_used] = world_opp_leaves[w_ids]
            obs1, csr1 = srch._sim_vec.fork_crn_opp_leave_csr(
                parent_vec, src_buf, cand_buf, seed_buf, lv_buf, None,
                sort_by_equity=False, sort_moves=False,
            )
        else:
            obs1, csr1 = srch._sim_vec.fork_crn_csr(
                parent_vec, src_buf, cand_buf, seed_buf,
                sort_by_equity=False, sort_moves=False, preserve_opp_leave=False,
            )

        wb_c = np.zeros((n_used,), dtype=np.float64)
        wv_c = np.zeros((n_used,), dtype=np.float64)
        sb_c = np.zeros((n_used,), dtype=np.float64)
        sv_c = np.zeros((n_used,), dtype=np.float64)
        active = np.zeros((S,), dtype=bool)
        active[:n_used] = True
        term1 = active & (obs1.game_over == 1)
        live1 = active & (obs1.game_over == 0)
        _term_vals(term1, wb_c, wv_c, sb_c, sv_c)

        if np.any(live1):
            opp_acts = q_pol(obs1, csr1, live1)
            obs2, csr2 = srch._sim_vec.step_obs_gen_csr(
                move_indices=opp_acts, auto_reply_policy=Policy.NONE,
                env_mask=live1.astype(np.uint8), sort_by_equity=False, sort_moves=False,
            )
            term2 = live1 & (obs2.game_over == 1)
            live2 = live1 & (obs2.game_over == 0)
            _term_vals(term2, wb_c, wv_c, sb_c, sv_c)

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
                    sb_l = tout["base_spread_pred"].float().cpu().numpy().astype(np.float64)

                    cache = cv_eval.vleaf_model.encode_cache(tout)
                    w_log, w_sp, _ = cv_eval.vleaf_model.score_worlds(
                        cache, _t(opp_rack_ply2[:, None, :]), _t(my_rack_after_ply2[:, None, :])
                    )
                    pv = torch.softmax(w_log[:, 0, :].float(), dim=-1)
                    wv_l = (pv[:, 2] + 0.5 * pv[:, 1]).cpu().numpy().astype(np.float64)
                    sv_l = w_sp[:, 0].float().cpu().numpy().astype(np.float64)

                wb_c[l2_envs] = wb_l
                wv_c[l2_envs] = wv_l
                sb_c[l2_envs] = sb_l
                sv_c[l2_envs] = sv_l
                term3 = live2 & (obs3.game_over == 1)
                _term_vals(term3, wb_c, wv_c, sb_c, sv_c)

        blind_wp[m_ids, w_ids] = wb_c
        vleaf_wp[m_ids, w_ids] = wv_c
        blind_sp[m_ids, w_ids] = sb_c
        vleaf_sp[m_ids, w_ids] = sv_c

    return blind_wp, vleaf_wp, blind_sp, vleaf_sp


def _worker_main(args: tuple[Any, ...]) -> None:
    wid, n_target, seed_offset, r_ref, n_prop, beta, alpha_post, out_shard = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    device = f"cuda:{wid}"
    torch.cuda.set_device(wid)
    rng = np.random.default_rng(_derived_seed("r9_kgc_p2", wid, seed_offset))

    q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt"
    as_a = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
    as_b = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt"
    as_c = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-c.pt"
    as11_ckpt = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"
    ro4_ckpt = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
    ro6_ckpt = "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_final.pt"
    vleaf_ckpt = "artifacts/checkpoints/r8-cached-vleaf-10L/ckpt_best.pt"
    belief_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-3.8m.pt"
    obs_q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"

    recs: list[dict[str, Any]] = []

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, as_ckpt=as_a, extra_as_ckpts=[as_b, as_c],
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
            tta_transpose=True, compile_models=False, num_threads=2,
        )
        # Independent Gen-11 opponent actor (ZERO shared weights with 4L160 or AS12!)
        as11_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=as11_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        ro4_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=ro4_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        ro6_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as_pol.proposal_policy, as_ckpt=ro6_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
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
                opp_as_k=4, late_bag_thresh=60, hybrid_bag_thresh=0,
                late_rollout_as_k=6, late_max_plies=28,
                late_eg_solve=True, late_eg_max_bag=60,
                late_eg_soft_sec=0.010, late_eg_hard_sec=0.030,
                num_threads=2, seed=seed_s,
            )
            return OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=cfg_s, rollout_as_policy=ro_p)

        ref_4L = _make_ref(ro4_pol, 20261501 + wid * 43)
        ref_6L = _make_ref(ro6_pol, 20261502 + wid * 47)
        mid_cfg = SearchConfig(
            prop_k=24, search_m=18, worlds_r1=256, halve_m2=6, worlds_r2=384,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1",
            leaf_fast_single=True, late_bag_thresh=14, hybrid_bag_thresh=21,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            num_threads=2, seed=20261503 + wid * 59,
        )
        srch_mid = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=mid_cfg, cached_vleaf=cv_eval)

        live1 = np.array([True], dtype=np.bool_)
        hist_len = int(belief_pol.model.config.hist_len)

        try:
            with (
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0,
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1,
                VecGameEnv(ctx, batch_size=128, num_threads=2, include_diagnostics=False) as work_vec,
            ):
                pvecs = [pv0, pv1]
                g_local = 0
                while len(recs) < n_target:
                    game_seed = VAL_SEED + seed_offset + wid * 1000 + g_local
                    game_id = wid * 1000 + g_local
                    g_local += 1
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
                    got_g = False
                    ply = 0

                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                        board_before = obs.board_tiles[0].copy()

                        if (
                            15 <= bag <= 50
                            and len(recs) < n_target
                            and not got_g
                            and has_prev[mover]
                            and last_pub[mover] is not None
                            and last_board[mover] is not None
                            and last_true_leave[mover] is not None
                            and not last_was_exch[mover]
                            and int(last_pub[mover].move_type) == 0
                            and 1 <= int(last_pub[mover].tiles_played) <= 6
                            and int(last_true_leave[mover].sum()) > 0
                            and rng.random() < 0.35
                        ):
                            _, cl2, cw2, cs2, cnc = as_pol.score_top_k(obs, csr, live1, top_k=24)
                            nc = int(cnc[0])
                            if nc >= 2:
                                cl = cl2[0, :nc].astype(np.int32)
                                cw = cw2[0, :nc].astype(np.float64)
                                cs = cs2[0, :nc].astype(np.float64)
                                use_hyb = bag > 21
                                c_val = (cs / 100.0) if use_hyb else cw
                                rk = compute_rank_score_from_wp(torch.from_numpy(cw), torch.from_numpy(cs / 100.0)).numpy()
                                o0 = np.argsort(-c_val) if use_hyb else np.argsort(-rk)
                                cl, cw, cs, c_val = cl[o0], cw[o0], cs[o0], c_val[o0]
                                if 0.02 < float(cw[0]) < 0.98 and float(cw[0] - cw[1]) < 0.08:
                                    keep = np.flatnonzero((cw[0] - cw) <= 0.07)[:18]
                                    if keep.size >= 2:
                                        h_arr = hist_trackers[mover].copy_array()
                                        post_v2_s1 = belief_pol.infer(
                                            obs, pvecs[mover], last_board[mover], last_pub[mover],
                                            last_score[mover], h_arr,
                                            np.random.default_rng(_derived_seed("v2s1", game_seed, ply)),
                                        )
                                        post_v2_s2 = belief_pol.infer(
                                            obs, pvecs[mover], last_board[mover], last_pub[mover],
                                            last_score[mover], h_arr,
                                            np.random.default_rng(_derived_seed("v2s2", game_seed, ply)),
                                        )
                                        cf_res = _build_cf4l_posteriors(
                                            work_vec=work_vec, prev_vec=pvecs[mover], obs_after=obs,
                                            prev_board_tiles=last_board[mover], public_move=last_pub[mover],
                                            last_score=last_score[mover], hist_arr=h_arr,
                                            true_leave=last_true_leave[mover], belief_pol=belief_pol,
                                            ro4_pol=ro4_pol, n_prop=n_prop, n_out=384,
                                            beta=beta, alpha_post=alpha_post,
                                            rng=np.random.default_rng(_derived_seed("cf4l", game_seed, ply)),
                                        )
                                        if post_v2_s1 is not None and post_v2_s2 is not None and cf_res is not None:
                                            s1_locs = cl[keep]
                                            s1_as = cw[keep]
                                            s1_sp = cs[keep] / 100.0
                                            s_s1 = rng.integers(1, (1 << 63) - 1, size=256, dtype=np.uint64)
                                            lv_s1, ex_s1 = _sample_post(post_v2_s1, rng, 256)
                                            w_s1 = cv_eval.eval_worlds_for_cands(
                                                obs, csr, s1_locs, s_s1, use_spread=use_hyb,
                                                world_opp_leaves=lv_s1, world_opp_exch=ex_s1,
                                            )
                                            tau_b = srch_mid._tau_for_bag(bag)
                                            p1 = srch_mid._shrinkage_posterior_deltas(
                                                s1_sp if use_hyb else s1_as, w_s1, tau_override=tau_b
                                            )
                                            M2 = min(6, int(keep.size))
                                            sub = np.argsort(-p1)[:M2].astype(np.int32)
                                            if 0 not in sub:
                                                sub[-1] = 0
                                            c_locs = s1_locs[sub]
                                            c_as = s1_as[sub]
                                            c_sp = s1_sp[sub]

                                            seeds_384 = rng.integers(1, (1 << 63) - 1, size=384, dtype=np.uint64)
                                            lv_v2, _ = _sample_post(post_v2_s2, rng, 384)
                                            true_lv = last_true_leave[mover]
                                            assert true_lv is not None
                                            lv_or = np.repeat(true_lv[None, :], 384, axis=0)

                                            arms_in = {
                                                "off": None,
                                                "v2": lv_v2,
                                                "cf_pure": cf_res["lv_pure"],
                                                "cf_blend": cf_res["lv_blend"],
                                                "oracle": lv_or,
                                            }
                                            rec: dict[str, Any] = {
                                                "game_id": int(game_id), "bag": int(bag),
                                                "k_keep": int(true_lv.sum()),
                                                "c_as": c_as.astype(np.float32),
                                                "c_sp": c_sp.astype(np.float32),
                                                "bits_v2": float(cf_res["bits_v2"]),
                                                "bits_pure": float(cf_res["bits_pure"]),
                                                "bits_blend": float(cf_res["bits_blend"]),
                                                "ess_pure": float(cf_res["ess_pure"]),
                                                "ess_blend": float(cf_res["ess_blend"]),
                                            }
                                            for ak, lv_arm in arms_in.items():
                                                bw, vw, bs, vs = _eval_ply2_blind_and_vleaf_paired(
                                                    srch_mid, cv_eval, vec, mover, c_locs, seeds_384, lv_arm
                                                )
                                                rec[f"{ak}_blind_wp"] = bw.astype(np.float32)
                                                rec[f"{ak}_vleaf_wp"] = vw.astype(np.float32)
                                                rec[f"{ak}_blind_sp"] = bs.astype(np.float32)
                                                rec[f"{ak}_vleaf_sp"] = vs.astype(np.float32)

                                            # Non-circular true-rack terminal+EG referees (4L160 + 6L192)
                                            true_opp = vec.get_opp_racks()[0].copy()
                                            lv_tr = np.repeat(true_opp[None, :], r_ref, axis=0)
                                            s_ref4 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                            s_ref6 = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                            rec["ref_4L"] = ref_4L._eval_worlds_for_cands(
                                                vec, mover, bag, c_locs, s_ref4, leaf_mode_override="late_terminal",
                                                world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                            ).mean(axis=1).astype(np.float32)
                                            rec["ref_6L"] = ref_6L._eval_worlds_for_cands(
                                                vec, mover, bag, c_locs, s_ref6, leaf_mode_override="late_terminal",
                                                world_opp_leaves=lv_tr, parent_obs=obs, parent_csr=csr,
                                            ).mean(axis=1).astype(np.float32)
                                            recs.append(rec)
                                            got_g = True
                                            if len(recs) % 12 == 0:
                                                print(f"[w{wid}] collected {len(recs)}/{n_target}", flush=True)

                        # Step game with INDEPENDENT zero-prior AS11 (4.52M)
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
        finally:
            belief_pol.close()
            ref_4L.close()
            ref_6L.close()
            srch_mid.close()

    torch.save(recs, out_shard)


def _shrinkage_pick(c_prior: np.ndarray, w_mat: np.ndarray, tau: float) -> int:
    """Exact production OnlineASSearchPolicy._shrinkage_posterior_deltas argmax."""
    M, R = w_mat.shape
    tau2 = tau * tau
    means = w_mat.mean(axis=1)
    # Paired delta vs candidate 0
    d_mat = w_mat - w_mat[0:1, :]
    se2 = np.maximum(d_mat.var(axis=1, ddof=1) / max(R, 1), 0.005 * 0.005)
    prior_d = c_prior - c_prior[0]
    post_d = (tau2 * (means - means[0]) + se2 * prior_d) / (tau2 + se2)
    post_d[0] = 0.0
    return int(np.argmax(post_d))


def _tau_for_bag(bag: int) -> float:
    # Exact R8-Champ-Z4a calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861)
    if bag >= 35:
        return 0.0098
    if bag >= 15:
        return 0.0176
    if bag >= 8:
        return 0.0341
    return 0.0861


def _paired_boot_pp(diff_pp: np.ndarray, seed: int = 20260920) -> dict[str, float]:
    n = int(diff_pp.size)
    mu = float(diff_pp.mean())
    se = float(diff_pp.std(ddof=1) / math.sqrt(max(n, 1)))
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
    ap.add_argument("--n-positions", type=int, default=288)
    ap.add_argument("--seed-offset", type=int, default=70000)
    ap.add_argument("--r-ref", type=int, default=96)
    ap.add_argument("--n-prop", type=int, default=256)
    ap.add_argument("--beta", type=float, default=80.0)
    ap.add_argument("--alpha-post", type=float, default=0.15)
    ap.add_argument("--out-dir", type=str, default="runs/r9-killgate-c-belief-teacher")
    ap.add_argument("--skip-collect", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("artifacts/r9_bank/kgc_p2_decision_288.pt")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.skip_collect:
        mp.set_start_method("spawn", force=True)
        shards = [Path(f"artifacts/tmp/r9_kgc_p2_w{w}.pt") for w in range(args.workers)]
        for s in shards:
            s.parent.mkdir(parents=True, exist_ok=True)
            if s.exists():
                s.unlink()
        procs = []
        for w in range(args.workers):
            nw = args.n_positions // args.workers + (1 if w < args.n_positions % args.workers else 0)
            p = mp.Process(
                target=_worker_main,
                args=((w, nw, args.seed_offset, args.r_ref, args.n_prop, args.beta, args.alpha_post, str(shards[w])),),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")
        recs: list[dict[str, Any]] = []
        for s in shards:
            recs.extend(torch.load(s, map_location="cpu", weights_only=False))
            s.unlink()
        torch.save(recs, cache_path)
    else:
        recs = torch.load(cache_path, map_location="cpu", weights_only=False)

    print(f"Collected {len(recs)} bag 15..50 positions (AS11 opponent) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Realised belief bits on these exact 288 independent AS11 positions
    bv2 = np.array([r["bits_v2"] for r in recs], dtype=np.float64)
    bp = np.array([r["bits_pure"] for r in recs], dtype=np.float64)
    bb = np.array([r["bits_blend"] for r in recs], dtype=np.float64)
    ep = np.array([r["ess_pure"] for r in recs], dtype=np.float64)
    eb = np.array([r["ess_blend"] for r in recs], dtype=np.float64)
    print(
        f"\n=== Realised Bits on 288 Independent AS11 Positions (bag 15..50) ===\n"
        f"  BelV2:      {bv2.mean():+.3f} bits (p01={np.percentile(bv2,1):+.2f})\n"
        f"  CF4L_Pure:  {bp.mean():+.3f} bits (d={float((bp-bv2).mean()):+.3f}, p01={np.percentile(bp,1):+.2f}, ESS_med={np.median(ep):.0f})\n"
        f"  CF4L_Blend: {bb.mean():+.3f} bits (d={float((bb-bv2).mean()):+.3f}, p01={np.percentile(bb,1):+.2f}, ESS_med={np.median(eb):.0f})"
    )

    arm_names = [
        ("off", "blind"), ("off", "vleaf"),
        ("v2", "blind"), ("v2", "vleaf"),
        ("cf_pure", "blind"), ("cf_pure", "vleaf"),
        ("cf_blend", "blind"), ("cf_blend", "vleaf"),
        ("oracle", "blind"), ("oracle", "vleaf"),
    ]

    summary: dict[str, Any] = {
        "n": len(recs),
        "opponent_actor": "AS11 (4.52M Gen-11, independent)",
        "beta": args.beta,
        "alpha_post": args.alpha_post,
        "n_prop": args.n_prop,
        "bits_summary": {
            "v2_mean": float(bv2.mean()),
            "cf_pure_mean": float(bp.mean()),
            "cf_blend_mean": float(bb.mean()),
            "ess_pure_med": float(np.median(ep)),
            "ess_blend_med": float(np.median(eb)),
        },
        "modes": {},
    }

    for mode in ["wp", "hybrid"]:
        print(f"\n=== Downstream Decision Value vs BelV2_Blind (mode={mode}, non-circular ref_4L & ref_6L) ===")
        picks: dict[str, np.ndarray] = {}
        r4_vals: dict[str, np.ndarray] = {}
        r6_vals: dict[str, np.ndarray] = {}
        rm_vals: dict[str, np.ndarray] = {}
        for ak, lf in arm_names:
            key = f"{ak}_{lf}"
            pk = np.empty(len(recs), dtype=np.int32)
            v4 = np.empty(len(recs), dtype=np.float64)
            v6 = np.empty(len(recs), dtype=np.float64)
            for i, r in enumerate(recs):
                bag = int(r["bag"])
                use_sp = (mode == "hybrid") and (bag > 21)
                prior = r["c_sp"].astype(np.float64) if use_sp else r["c_as"].astype(np.float64)
                wmat = r[f"{ak}_{lf}_{'sp' if use_sp else 'wp'}"].astype(np.float64)
                p_idx = _shrinkage_pick(prior, wmat, _tau_for_bag(bag))
                pk[i] = p_idx
                v4[i] = float(r["ref_4L"][p_idx])
                v6[i] = float(r["ref_6L"][p_idx])
            picks[key] = pk
            r4_vals[key] = v4
            r6_vals[key] = v6
            rm_vals[key] = 0.5 * (v4 + v6)

        base = "v2_blind"
        mode_rep: dict[str, Any] = {}
        for ak, lf in arm_names:
            key = f"{ak}_{lf}"
            st_m = _paired_boot_pp(100.0 * (rm_vals[key] - rm_vals[base]))
            st_4 = _paired_boot_pp(100.0 * (r4_vals[key] - r4_vals[base]))
            st_6 = _paired_boot_pp(100.0 * (r6_vals[key] - r6_vals[base]))
            flips = int(np.sum(picks[key] != picks[base]))
            mode_rep[key] = {"ref_mean": st_m, "ref_4L": st_4, "ref_6L": st_6, "flips_vs_v2_blind": flips}
            print(
                f"  {key:15s} | mean={st_m['mean_pp']:+.3f} pp [{st_m['ci_lo']:+.3f},{st_m['ci_hi']:+.3f}] (z={st_m['z']:+.2f}, p={st_m['p']:.4f}) | "
                f"ref4={st_4['mean_pp']:+.3f} (p={st_4['p']:.4f}) | ref6={st_6['mean_pp']:+.3f} (p={st_6['p']:.4f}) | flips={flips:3d}"
            )
        # Also print direct pairwise VLeaf lift within each belief arm!
        print(f"  --- Direct Ply-2 VLeaf minus Blind lift (mode={mode}) ---")
        vleaf_lifts = {}
        for ak in ["off", "v2", "cf_pure", "cf_blend", "oracle"]:
            st = _paired_boot_pp(100.0 * (rm_vals[f"{ak}_vleaf"] - rm_vals[f"{ak}_blind"]))
            vleaf_lifts[ak] = st
            print(f"    {ak:8s} (VLeaf - Blind): {st['mean_pp']:+.3f} pp [{st['ci_lo']:+.3f},{st['ci_hi']:+.3f}] (z={st['z']:+.2f}, p={st['p']:.4f})")
        summary["modes"][mode] = {"arms": mode_rep, "vleaf_lifts": vleaf_lifts}

    rep_path = out_dir / "part2_decision_report.json"
    rep_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {rep_path}")


if __name__ == "__main__":
    main()
