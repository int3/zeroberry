#!/usr/bin/env python3
"""Rung 9 Kill-Gate C Part 1: Zero-Prior Proposal-Corrected Counterfactual Belief Teacher Audit.

Evaluates exact defensive-proposal-corrected Bayesian counterfactual importance weighting:
    p_Bayes(L | s_prev, a_obs, U) propto p_unif(L | U, k_keep) * pi_obs(a_obs | s_prev, L + T(a_obs))
using defensive proposal q(L) = (1 - eps_q) * q_v2(L) + eps_q * p_unif(L) (eps_q = 0.15)
with exact proposal ratio p_unif(L) / q(L) via `dp_multiset_log_prob` (zero double-counting,
strictly bounded importance ratio <= 1/eps_q).

Tests 3 strictly zero-prior observers:
  1. Q11-S (all legal moves in CSR — zero top-K truncation)
  2. 4L160 (1.3M fast AS student, top-15 Q11-S + top-1 score + guaranteed a_obs)
  3. AS12-a (7.15M champion AS net, same top-K candidate set)
in BOTH `wp` and `hybrid (sp/100 for bag>21 else wp)` value units.

Datasets (strictly disjoint VAL seeds):
  - sp_as12:      384 turns from AS12-a vs AS12-a (seed_offset=60000)
  - sp_z4a:       384 turns from Z4a search vs Z4a search (seed_offset=64000)
  - eval_macondo: 64 games of AS12-a vs uncapped Macondo bestbot-infer (seed_offset=68000,
                  STRICTLY EVALUATION-ONLY — never used to fit any hyperparameter!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.macondo_bridge import (
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    siu_move_to_csr_idx,
)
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
from zeroberry.models.qnet import compute_rank_score_from_wp
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import PublicOppMove, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

Q_BETAS = np.array([4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 55.0, 75.0, 100.0], dtype=np.float64)
EPS_Q = 0.15
TOP_K_AS = 16  # top-15 Q11-S + top-1 raw score + guaranteed a_obs (max 17)


def _derived_seed(*parts: object) -> int:
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def _bootstrap_mean_ci(
    vals: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20260919,
) -> dict[str, float]:
    v = np.asarray(vals, dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    mu = float(v.mean())
    if n < 2:
        return {"n": n, "mean": mu, "ci_lo": mu, "ci_hi": mu}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = v[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {"n": n, "mean": mu, "ci_lo": float(lo), "ci_hi": float(hi)}


def _eval_turn_observers(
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
    as12_pol: AfterStateRerankerPolicy,
    ro4_pol: AfterStateRerankerPolicy,
    n_prop: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Evaluate Belief v2 + Q11-S + 4L160 + AS12-a on one opponent placement turn."""
    bag_sz = int(obs_after.bag_size[0])
    opp_rs = int(obs_after.opp_rack_size[0])
    drawn = min(int(public_move.bag_before), int(public_move.tiles_played))
    k_keep = max(0, opp_rs - drawn)
    if k_keep <= 0 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    if int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].astype(np.uint8)
    if int(unseen.sum()) < k_keep or np.any(true_leave > unseen):
        return None

    # 1. Run Belief v2 forward pass to get (pi_logits, f_keep)
    bt = obs_after.board_tiles[0].reshape(-1)
    bb = obs_after.board_is_blank[0].reshape(-1)
    lpm = ((bt != 0) & (prev_board_tiles.reshape(-1) == 0)).astype(np.uint8)
    opp_sp = int(obs_after.opp_score[0]) - int(obs_after.my_score[0])
    sc = build_belief_scalars(
        bag_size=bag_sz,
        opp_rack_size=opp_rs,
        k_keep=k_keep,
        k_exch=0,
        opp_spread=opp_sp,
        turn_number=int(obs_after.turn_number[0]),
        scoreless_turns=int(obs_after.consecutive_scoreless[0]),
        last_mtype=0,
        last_score=last_score,
    )
    cf_dim = int(belief_pol.model.config.cf_dim)
    if belief_pol._cf_vec is not None:
        cf = compute_counterfactual_27(
            belief_pol._cf_vec, prev_vec, public_move, last_score, unseen,
            q_policy=belief_pol.q_policy, cf_dim=cf_dim,
        )
    else:
        cf = np.zeros((ALPHABET_SIZE, cf_dim), dtype=np.float32)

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

    # 2. Stratified defensive proposal draw: q(L) = (1 - EPS_Q)*q_v2(L) + EPS_Q*p_unif(L)
    prop_leaves = sample_multiset_dp_numpy(
        pi_probs, f_keep, unseen, k_keep, n_prop, EPS_Q, rng,
        logit_scale=1.0, shuffle=True,
    )
    # Split half indices for MC SE check of log Z_hat
    half = n_prop // 2
    uniq_leaves, inv_idx = np.unique(prop_leaves, axis=0, return_inverse=True)
    U = int(uniq_leaves.shape[0])
    counts_all = np.bincount(inv_idx, minlength=U).astype(np.int32)
    counts_h1 = np.bincount(inv_idx[:half], minlength=U).astype(np.int32)
    counts_h2 = np.bincount(inv_idx[half:], minlength=U).astype(np.int32)

    # Append true_leave as slot U (STRICTLY EXCLUDED from Z_hat!)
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
        log_r_v2 = (lp_m - lp_u).cpu().numpy().astype(np.float64)  # log(q_v2 / p_unif)

    # Defensive proposal ratio log(p_unif / q) = -logaddexp(log(1-eps_q) + log_r_v2, log(eps_q))
    log_q_over_p0 = np.logaddexp(math.log(1.0 - EPS_Q) + log_r_v2, math.log(EPS_Q))
    log_p0_over_q = -log_q_over_p0  # [U_eval], strictly <= -log(EPS_Q)

    # Exact Belief v2 true-leave log-ratio (both raw and eps=0.15)
    v2_raw_bits = float(log_r_v2[U] / math.log(2.0))
    v2_eps15_bits = float(log_q_over_p0[U] / math.log(2.0))

    # 3. Full-rack counterfactual evaluation on prev_vec for all U_eval leaves (0..U-1 proposal, U=true)
    placed = public_move.placed_counts.astype(np.uint8)
    q_pol = as12_pol.proposal_policy  # Q11-S (1.78M)
    bag_prev = int(public_move.bag_before)
    use_sp_hybrid = bag_prev > 21

    n_betas = len(Q_BETAS)
    q_wp_logp = np.full((U_eval, n_betas), -30.0, dtype=np.float32)
    q_hyb_logp = np.full((U_eval, n_betas), -30.0, dtype=np.float32)
    n_legal_arr = np.ones((U_eval,), dtype=np.int32)
    q_regret_wp = np.zeros((U_eval,), dtype=np.float32)

    # Store top-K AS move values relative to v_obs: [U_eval, max_k] + valid count
    max_k = TOP_K_AS + 2
    as4_wp_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as4_hyb_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as12_wp_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as12_hyb_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as_k_cnt = np.zeros((U_eval,), dtype=np.int32)

    t_mg = 0.0
    t_q = 0.0
    t_4l = 0.0
    t_12l = 0.0
    total_as_evals = 0

    chunk = int(work_vec.batch_size)
    betas_t = torch.from_numpy(Q_BETAS).to(device=device, dtype=torch.float32)

    for start in range(0, U_eval, chunk):
        end = min(U_eval, start + chunk)
        m = end - start
        src_idx = np.full((chunk,), -1, dtype=np.int32)
        src_idx[:m] = 0
        racks = np.zeros((chunk, ALPHABET_SIZE), dtype=np.uint8)
        racks[:m] = placed[None, :] + eval_leaves[start:end]

        t0 = time.perf_counter()
        obs_cf, csr_cf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False,
        )
        t_mg += time.perf_counter() - t0

        live_envs = np.arange(m, dtype=np.int32)
        t0 = time.perf_counter()
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, valid_mask = q_pol._score_csr_tensors_with_probs(
                obs_cf, csr_cf, live_envs
            )
            if valid_mask is not None:
                raise RuntimeError("Unexpected partial valid_mask from Q11-S")
            q_wp_np = q_wp_t.cpu().numpy().astype(np.float64)
            q_sp_np = q_sp_t.cpu().numpy().astype(np.float64)
        t_q += time.perf_counter() - t0

        offsets = csr_cf.move_offsets
        scores = csr_cf.score

        # Gather top-K candidates + guaranteed a_obs for AS scoring, and compute exact Q softmax logp
        cand_flat_list: list[np.ndarray] = []
        cand_parent_list: list[np.ndarray] = []
        cand_obs_pos: list[int] = []
        cand_counts_m: list[int] = []

        for j_loc in range(m):
            j = start + j_loc
            lo = int(offsets[j_loc])
            hi = int(offsets[j_loc + 1])
            n_mv = hi - lo
            n_legal_arr[j] = max(1, n_mv)
            m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
            if m_loc < 0 or n_mv <= 0:
                cand_counts_m.append(0)
                cand_obs_pos.append(-1)
                continue

            wps = q_wp_np[lo:hi]
            hybs = (q_sp_np[lo:hi] / 100.0) if use_sp_hybrid else wps
            wp_obs = float(wps[m_loc])
            hyb_obs = float(hybs[m_loc])
            q_regret_wp[j] = float(max(0.0, float(wps.max()) - wp_obs))

            # Exact all-legal-moves Q11-S softmax log_prob(a_obs | R) for all Q_BETAS
            d_wp = wps - wp_obs  # [n_mv], entry m_loc is 0.0
            d_hyb = hybs - hyb_obs
            # log softmax_obs(beta * v) = -logsumexp(beta * (v - v_obs))
            for bi, beta in enumerate(Q_BETAS):
                x1 = beta * d_wp
                mx1 = float(x1.max())
                q_wp_logp[j, bi] = float(-(mx1 + math.log(float(np.exp(x1 - mx1).sum()))))
                x2 = beta * d_hyb
                mx2 = float(x2.max())
                q_hyb_logp[j, bi] = float(-(mx2 + math.log(float(np.exp(x2 - mx2).sum()))))

            # Select top-15 by Q11-S hybrid/wp + top-1 by raw score + guaranteed m_loc
            sel_set: list[np.ndarray] = []
            k_q = min(TOP_K_AS - 1, n_mv)
            if n_mv <= k_q:
                sel_set.append(np.arange(n_mv, dtype=np.int32))
            else:
                top_q = np.argpartition(hybs, n_mv - k_q)[n_mv - k_q :]
                sel_set.append(top_q.astype(np.int32))
                top_sc = int(np.argmax(scores[lo:hi]))
                sel_set.append(np.array([top_sc], dtype=np.int32))
            sel_set.append(np.array([m_loc], dtype=np.int32))
            locs = np.unique(np.concatenate(sel_set))
            obs_pos = int(np.searchsorted(locs, m_loc))
            assert locs[obs_pos] == m_loc
            cand_flat_list.append(lo + locs)
            cand_parent_list.append(np.full((locs.size,), j_loc, dtype=np.int32))
            cand_counts_m.append(int(locs.size))
            cand_obs_pos.append(obs_pos)

        if not cand_flat_list:
            continue

        flat_idx = np.concatenate(cand_flat_list)
        parent_ci = np.concatenate(cand_parent_list)
        n_items = int(flat_idx.size)
        total_as_evals += n_items

        # Build afterstates ONCE and score with BOTH 4L160 and AS12-a!
        pre_bt = obs_cf.board_tiles[:m].reshape(m, 225)
        pre_bb = obs_cf.board_is_blank[:m].reshape(m, 225)
        as_view = as12_pol._pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=parent_ci,
            move_type=csr_cf.move_type[flat_idx],
            row=csr_cf.row[flat_idx],
            col=csr_cf.col[flat_idx],
            direction=csr_cf.dir[flat_idx],
            tiles_length=csr_cf.tiles_length[flat_idx],
            tiles=csr_cf.tiles[flat_idx],
            tile_is_blank=csr_cf.tile_is_blank[flat_idx],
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
            returned = (
                pre_rack[parent_ci[exch_mask]].astype(np.int16)
                - lv_arr[exch_mask].astype(np.int16)
            )
            unseen_after_arr[exch_mask] = np.clip(
                unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255
            ).astype(np.uint8)

        def _score_pol_on_pool(pol: AfterStateRerankerPolicy) -> tuple[np.ndarray, np.ndarray]:
            wp_out = np.empty((n_items,), dtype=np.float32)
            sp_out = np.empty((n_items,), dtype=np.float32)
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
                    pr = probs.cpu().numpy()
                    wp_out[s:e] = pr[:, 2] + 0.5 * pr[:, 1]
                    sp_out[s:e] = sp_f.cpu().numpy()  # already spread / 100.0
            return wp_out, sp_out

        t0 = time.perf_counter()
        wp4, sp4 = _score_pol_on_pool(ro4_pol)
        t_4l += time.perf_counter() - t0

        t0 = time.perf_counter()
        wp12, sp12 = _score_pol_on_pool(as12_pol)
        t_12l += time.perf_counter() - t0

        pos = 0
        for j_loc in range(m):
            j = start + j_loc
            cnt = cand_counts_m[j_loc]
            if cnt <= 0:
                continue
            obs_pos = cand_obs_pos[j_loc]
            sl = slice(pos, pos + cnt)
            pos += cnt
            as_k_cnt[j] = cnt
            w4 = wp4[sl]
            h4 = sp4[sl] if use_sp_hybrid else w4
            w12 = wp12[sl]
            h12 = sp12[sl] if use_sp_hybrid else w12
            as4_wp_deltas[j, :cnt] = w4 - w4[obs_pos]
            as4_hyb_deltas[j, :cnt] = h4 - h4[obs_pos]
            as12_wp_deltas[j, :cnt] = w12 - w12[obs_pos]
            as12_hyb_deltas[j, :cnt] = h12 - h12[obs_pos]

    return {
        "bag": int(bag_sz),
        "bag_prev": int(bag_prev),
        "k_keep": int(k_keep),
        "U": int(U),
        "n_prop": int(n_prop),
        "total_as_evals": int(total_as_evals),
        "t_mg_ms": float(t_mg * 1000.0),
        "t_q_ms": float(t_q * 1000.0),
        "t_4l_ms": float(t_4l * 1000.0),
        "t_12l_ms": float(t_12l * 1000.0),
        "v2_raw_bits": float(v2_raw_bits),
        "v2_eps15_bits": float(v2_eps15_bits),
        "counts_all": counts_all,
        "counts_h1": counts_h1,
        "counts_h2": counts_h2,
        "log_p0_over_q": log_p0_over_q.astype(np.float32),
        "log_r_v2": log_r_v2.astype(np.float32),
        "n_legal": n_legal_arr,
        "q_regret_wp": q_regret_wp,
        "q_wp_logp": q_wp_logp,
        "q_hyb_logp": q_hyb_logp,
        "as_k_cnt": as_k_cnt,
        "as4_wp_deltas": as4_wp_deltas,
        "as4_hyb_deltas": as4_hyb_deltas,
        "as12_wp_deltas": as12_wp_deltas,
        "as12_hyb_deltas": as12_hyb_deltas,
    }


def _worker_main(args: tuple[Any, ...]) -> None:
    wid, n_workers, n_as12_w, n_z4a_w, n_mac_games_w, n_prop, out_shard = args
    device = f"cuda:{wid}"
    torch.cuda.set_device(wid)
    rng = np.random.default_rng(_derived_seed("r9_kgc_p1", wid))

    q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt"
    as_a = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
    as_b = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt"
    as_c = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-c.pt"
    ro4_ckpt = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
    vleaf_ckpt = "artifacts/checkpoints/r8-cached-vleaf-10L/ckpt_best.pt"
    belief_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-3.8m.pt"
    obs_q_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"

    results: dict[str, list[dict[str, Any]]] = {"sp_as12": [], "sp_z4a": [], "eval_macondo": []}

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as12_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, as_ckpt=as_a, extra_as_ckpts=[as_b, as_c],
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        ro4_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, proposal_policy=as12_pol.proposal_policy, as_ckpt=ro4_ckpt,
            top_k=24, device=device, use_bf16=True, rank_mode="hybrid", hybrid_bag_threshold=21,
            tta_transpose=False, compile_models=False, num_threads=2,
        )
        cv_eval = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt, ctx=ctx, device=device, use_bf16=True, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            belief_ckpt, ctx=ctx, device=device, observer_q_ckpt=obs_q_ckpt,
            compile_observer=False, use_bf16=True, num_samples=1024,
            defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2,
        )
        z4a_cfg = SearchConfig(
            prop_k=24, search_m=18, worlds_r1=256, halve_m2=6, worlds_r2=384,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1",
            leaf_fast_single=True, late_bag_thresh=14, late_worlds_cap=160, late_worlds_r2=160,
            late_peg_v2=True, late_peg_all_legal=True, late_halve_m2=6,
            late_rollout_as_k=8, rollout_as_min_bag=3, opp_as_k=4,
            late_eg_solve=True, late_eg_max_bag=14,
            use_exact_bag1=True, use_exact_bag2=True,
            hybrid_bag_thresh=21,
            calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
            num_threads=2, seed=20261401 + wid * 31,
        )
        z4a_pol = OnlineASSearchPolicy(
            ctx=ctx, as_policy=as12_pol, cfg=z4a_cfg,
            rollout_as_policy=ro4_pol, cached_vleaf=cv_eval,
        )
        hist_len = int(belief_pol.model.config.hist_len)
        live1 = np.array([True], dtype=np.bool_)

        def _collect_dataset(
            key: str,
            seed_offset: int,
            target_turns: int,
            max_games: int,
            mode: str,
        ) -> None:
            mac_client: MacondoSIUClient | None = None
            if mode == "macondo":
                mac_spec = MacondoBotSpec(
                    kind="auto", infer_budget=200, infer_time_ms=600_000,
                    movetime_ms=900_000, threads=2, lexicon="NWL23",
                )
                mac_client = MacondoSIUClient(mac_spec)
            try:
                with (
                    VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
                    VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0,
                    VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1,
                    VecGameEnv(ctx, batch_size=128, num_threads=4, include_diagnostics=False) as work_vec,
                ):
                    pvecs = [pv0, pv1]
                    g_local = 0
                    while len(results[key]) < target_turns and g_local < max_games:
                        game_seed = VAL_SEED + seed_offset + wid * 1000 + g_local
                        mac_side = g_local & 1
                        g_local += 1
                        vec.reset_paired(
                            np.array([game_seed], dtype=np.uint64),
                            np.array([mac_side], dtype=np.int32),
                        )
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        has_prev = [False, False]
                        last_pub: list[Any] = [None, None]
                        last_board: list[np.ndarray | None] = [None, None]
                        last_score = [0, 0]
                        last_true_leave: list[np.ndarray | None] = [None, None]
                        hist_trackers = [
                            PublicHistoryTracker(hist_len=hist_len),
                            PublicHistoryTracker(hist_len=hist_len),
                        ]
                        last_siu: str | None = None
                        last_siu_sc: int | None = None
                        ply = 0
                        if mac_client is not None:
                            mac_client.new_game()

                        while not bool(obs.game_over[0]):
                            bag = int(obs.bag_size[0])
                            mover = int(obs.player_on_turn[0])
                            opp = 1 - mover
                            board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy()

                            # Evaluate the OPPONENT's last move (now from mover's viewpoint!)
                            want_eval = (
                                has_prev[mover]
                                and last_pub[mover] is not None
                                and last_board[mover] is not None
                                and last_true_leave[mover] is not None
                                and 1 <= bag <= 86
                                and int(last_pub[mover].move_type) == 0
                                and 1 <= int(last_pub[mover].tiles_played) <= 6
                                and len(results[key]) < target_turns
                            )
                            if mode == "macondo":
                                # Only evaluate Macondo's moves (when mover != mac_side, opp == mac_side!)
                                want_eval = want_eval and (opp == mac_side)
                            else:
                                # Subsample ~40% of turns across games for broad game diversity
                                want_eval = want_eval and (rng.random() < 0.45)

                            if want_eval:
                                h_arr = hist_trackers[mover].copy_array()
                                rec = _eval_turn_observers(
                                    work_vec=work_vec,
                                    prev_vec=pvecs[mover],
                                    obs_after=obs,
                                    prev_board_tiles=last_board[mover],
                                    public_move=last_pub[mover],
                                    last_score=last_score[mover],
                                    hist_arr=h_arr,
                                    true_leave=last_true_leave[mover],
                                    belief_pol=belief_pol,
                                    as12_pol=as12_pol,
                                    ro4_pol=ro4_pol,
                                    n_prop=n_prop,
                                    rng=np.random.default_rng(_derived_seed("kgc_t", key, game_seed, ply)),
                                )
                                if rec is not None:
                                    rec["game_id"] = int(wid * 1000 + g_local)
                                    results[key].append(rec)

                            # Choose move for `mover`
                            if mode == "as12":
                                act = int(as12_pol.score_top_k(obs, csr, live1, top_k=24, fast_single=True)[1][0, 0])
                            elif mode == "z4a":
                                post = None
                                if has_prev[mover] and last_pub[mover] is not None and last_board[mover] is not None and 1 <= bag <= 86:
                                    post = belief_pol.infer(
                                        obs, pvecs[mover], last_board[mover], last_pub[mover],
                                        last_score[mover], hist_trackers[mover].copy_array(),
                                        np.random.default_rng(_derived_seed("z4b", game_seed, ply)),
                                    )
                                act = int(z4a_pol.choose_move(vec, obs, csr, opp_posterior=post))
                            elif mode == "macondo":
                                if mover == mac_side:
                                    assert mac_client is not None
                                    cgp = obs_to_cgp(
                                        obs, 0, lexicon="NWL23",
                                        last_move_siu=last_siu, last_move_score=last_siu_sc,
                                    )
                                    siu_m, _ = mac_client.choose_move(
                                        cgp,
                                        spread_now=int(obs.my_score[0]) - int(obs.opp_score[0]),
                                        bag_size=bag,
                                        sim_seed=int(_derived_seed("mac", game_seed, ply) & 0x7FFFFFFF),
                                    )
                                    g_idx = siu_move_to_csr_idx(siu_m, board_before, blank_before, csr, 0)
                                    act = int(g_idx - int(csr.move_offsets[0]))
                                else:
                                    act = int(as12_pol.score_top_k(obs, csr, live1, top_k=24, fast_single=True)[1][0, 0])
                            else:
                                raise ValueError(mode)

                            # Save pre-move state for `opp` (who will observe mover's move next!)
                            pvecs[opp].copy_slot_from(vec, 0, 0)
                            has_prev[opp] = True
                            g_idx = int(csr.move_offsets[0]) + act
                            pub = extract_public_opp_move(board_before, bag, csr, g_idx)
                            sc_mv = int(csr.score[g_idx])
                            lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                            last_pub[opp] = pub
                            last_board[opp] = board_before
                            last_score[opp] = sc_mv
                            last_true_leave[opp] = csr.leave_counts[g_idx].copy()
                            if mode == "macondo":
                                last_siu = csr_move_to_siu(
                                    board_before, blank_before, csr, g_idx, is_opponent_last_move=True
                                )
                                last_siu_sc = sc_mv

                            obs, csr = vec.step_obs_gen_csr(
                                np.array([act], dtype=np.int32),
                                auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False,
                            )
                            mt_o = int(pub.move_type)
                            opp_rs_o = int(obs.opp_rack_size[0])
                            if mt_o == 0:
                                dr_o = min(int(pub.bag_before), int(pub.tiles_played))
                                kk_o = max(0, opp_rs_o - dr_o)
                            elif mt_o == 1:
                                kk_o = max(0, 7 - int(pub.tiles_played))
                            else:
                                kk_o = opp_rs_o
                            hist_trackers[opp].push(pub, sc_mv, lead_now, kk_o)
                            ply += 1
            finally:
                if mac_client is not None:
                    mac_client.close()

        t_s = time.perf_counter()
        _collect_dataset("sp_as12", 60000, n_as12_w, 500, "as12")
        print(f"[w{wid}] sp_as12: {len(results['sp_as12'])} turns in {time.perf_counter()-t_s:.1f}s", flush=True)
        t_s = time.perf_counter()
        _collect_dataset("sp_z4a", 64000, n_z4a_w, 500, "z4a")
        print(f"[w{wid}] sp_z4a: {len(results['sp_z4a'])} turns in {time.perf_counter()-t_s:.1f}s", flush=True)
        t_s = time.perf_counter()
        _collect_dataset("eval_macondo", 68000, 10000, n_mac_games_w, "macondo")
        print(f"[w{wid}] eval_macondo: {len(results['eval_macondo'])} turns ({n_mac_games_w} games) in {time.perf_counter()-t_s:.1f}s", flush=True)

        belief_pol.close()
        z4a_pol.close()

    torch.save(results, out_shard)


def _score_model_on_records(
    recs: list[dict[str, Any]],
    *,
    obs_kind: str,  # "q_wp", "q_hyb", "as4_wp", "as4_hyb", "as12_wp", "as12_hyb"
    beta: float,
    alpha_move: float,
    alpha_post: float,
    use_prop_correction: bool = True,
) -> dict[str, Any]:
    """Compute exact SNIS/IS log-likelihood gain (bits over uniform), tail stats, ESS & MC SE."""
    n = len(recs)
    bits = np.empty(n, dtype=np.float64)
    ess = np.empty(n, dtype=np.float64)
    mc_se_bits = np.empty(n, dtype=np.float64)
    bags = np.empty(n, dtype=np.int32)
    v2_bits = np.empty(n, dtype=np.float64)

    q_bi = int(np.argmin(np.abs(Q_BETAS - beta))) if obs_kind.startswith("q_") else -1
    log2 = math.log(2.0)

    for i, r in enumerate(recs):
        U = int(r["U"])
        bags[i] = int(r["bag"])
        v2_bits[i] = float(r["v2_eps15_bits"])
        c_all = r["counts_all"].astype(np.float64)  # [U]
        c_h1 = r["counts_h1"].astype(np.float64)
        c_h2 = r["counts_h2"].astype(np.float64)
        n_prop = float(r["n_prop"])
        n_h1 = float(c_h1.sum())
        n_h2 = float(c_h2.sum())

        if obs_kind.startswith("q_"):
            log_pi = r[f"{obs_kind}_logp"][:, q_bi].astype(np.float64)  # [U+1]
        else:
            deltas = r[f"{obs_kind}_deltas"].astype(np.float64)  # [U+1, K]
            ks = r["as_k_cnt"]
            log_pi = np.full(U + 1, -30.0, dtype=np.float64)
            for j in range(U + 1):
                k = int(ks[j])
                if k > 0:
                    x = beta * deltas[j, :k]
                    mx = float(x.max())
                    log_pi[j] = -(mx + math.log(float(np.exp(x - mx).sum())))

        # Optional move-level defensive floor: (1-a_m)*pi_beta + a_m / n_legal
        if alpha_move > 0.0:
            n_leg = np.maximum(r["n_legal"].astype(np.float64), 1.0)
            log_lik = np.logaddexp(
                math.log(1.0 - alpha_move) + log_pi,
                math.log(alpha_move) - np.log(n_leg),
            )
        else:
            log_lik = log_pi

        # Importance weights on proposal leaves 0..U-1:
        # w_u = (c_u / n_prop) * (p_unif(L_u) / q(L_u)) * lik(L_u)
        log_corr = r["log_p0_over_q"][:U].astype(np.float64) if use_prop_correction else np.zeros(U, dtype=np.float64)
        log_iw = log_corr + log_lik[:U]  # per-draw log weight (excluding multiplicity)

        # Estimate Z_hat = (1/n_prop) * sum_u c_u * exp(log_iw[u])
        mx_iw = float(log_iw.max())
        iw_s = np.exp(log_iw - mx_iw)
        z_all = float(np.dot(c_all, iw_s)) / n_prop
        log_z = mx_iw + math.log(max(z_all, 1e-300))

        # Split-half MC SE of log_2(Z_hat)
        z1 = float(np.dot(c_h1, iw_s)) / max(n_h1, 1.0)
        z2 = float(np.dot(c_h2, iw_s)) / max(n_h2, 1.0)
        lz1 = mx_iw + math.log(max(z1, 1e-300))
        lz2 = mx_iw + math.log(max(z2, 1e-300))
        mc_se_bits[i] = abs(lz1 - lz2) / (2.0 * log2)

        # Effective sample size over the n_prop proposal draws
        sw = float(np.dot(c_all, iw_s))
        sw2 = float(np.dot(c_all, iw_s * iw_s))
        ess[i] = (sw * sw) / max(sw2, 1e-300)

        # Posterior ratio on TRUE leave (slot U, strictly out-of-sample from Z_hat!):
        # p_Bayes(L*) / p_unif(L*) = lik(L*) / Z_hat  (if prop-corrected)
        # If NOT prop-corrected (naive Belief v2 * lik), ratio = (q(L*)/p_unif(L*)) * lik(L*) / Z_naive
        if use_prop_correction:
            log_ratio_bayes = float(log_lik[U]) - log_z
        else:
            log_q_over_p0_true = -float(r["log_p0_over_q"][U])
            log_ratio_bayes = log_q_over_p0_true + float(log_lik[U]) - log_z

        if alpha_post > 0.0:
            log_ratio = float(np.logaddexp(math.log(1.0 - alpha_post) + log_ratio_bayes, math.log(alpha_post)))
        else:
            log_ratio = log_ratio_bayes
        bits[i] = log_ratio / log2

    diff_vs_v2 = bits - v2_bits
    buckets = {
        "bag_1_7": (bags >= 1) & (bags <= 7),
        "bag_8_14": (bags >= 8) & (bags <= 14),
        "bag_15_50": (bags >= 15) & (bags <= 50),
        "bag_51_86": (bags >= 51) & (bags <= 86),
    }
    by_bucket = {}
    for bk, m in buckets.items():
        if int(m.sum()) > 0:
            by_bucket[bk] = {
                "n": int(m.sum()),
                "bits": float(bits[m].mean()),
                "v2_bits": float(v2_bits[m].mean()),
                "delta_vs_v2": _bootstrap_mean_ci(diff_vs_v2[m]),
                "p01": float(np.percentile(bits[m], 1)),
                "lt_m3_pct": float(100.0 * np.mean(bits[m] < -3.0)),
                "ess_med": float(np.median(ess[m])),
            }
    return {
        "n": n,
        "bits_mean": float(bits.mean()),
        "v2_bits_mean": float(v2_bits.mean()),
        "delta_vs_v2": _bootstrap_mean_ci(diff_vs_v2),
        "p01": float(np.percentile(bits, 1)),
        "p05": float(np.percentile(bits, 5)),
        "lt_m3_pct": float(100.0 * np.mean(bits < -3.0)),
        "lt_m2_pct": float(100.0 * np.mean(bits < -2.0)),
        "ess_med": float(np.median(ess)),
        "ess_mean": float(np.mean(ess)),
        "mc_se_bits_mean": float(np.mean(mc_se_bits)),
        "by_bucket": by_bucket,
    }


def _fit_grid(
    train_recs: list[dict[str, Any]],
    obs_kind: str,
    *,
    allow_alpha_move: bool = True,
    allow_alpha_post: bool = True,
    use_prop_correction: bool = True,
) -> tuple[dict[str, float], float]:
    betas = Q_BETAS.tolist() if obs_kind.startswith("q_") else [4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 55.0, 75.0, 100.0]
    a_moves = [0.0, 0.01, 0.03, 0.08, 0.15] if allow_alpha_move else [0.0]
    a_posts = [0.0, 0.03, 0.07, 0.12, 0.18, 0.25] if allow_alpha_post else [0.0]
    best_cfg: dict[str, float] = {"beta": 20.0, "alpha_move": 0.0, "alpha_post": 0.0}
    best_bits = -1e9
    for b in betas:
        for am in a_moves:
            for ap in a_posts:
                res = _score_model_on_records(
                    train_recs, obs_kind=obs_kind, beta=b, alpha_move=am, alpha_post=ap,
                    use_prop_correction=use_prop_correction,
                )
                if res["bits_mean"] > best_bits:
                    best_bits = res["bits_mean"]
                    best_cfg = {"beta": float(b), "alpha_move": float(am), "alpha_post": float(ap)}
    return best_cfg, float(best_bits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-as12", type=int, default=384)
    ap.add_argument("--n-z4a", type=int, default=384)
    ap.add_argument("--n-mac-games", type=int, default=64)
    ap.add_argument("--n-prop", type=int, default=256)
    ap.add_argument("--out-dir", type=str, default="runs/r9-killgate-c-belief-teacher")
    ap.add_argument("--skip-collect", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path("artifacts/r9_bank/kgc_p1_records.pt")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if not args.skip_collect:
        mp.set_start_method("spawn", force=True)
        shards = [Path(f"artifacts/tmp/r9_kgc_p1_w{w}.pt") for w in range(args.workers)]
        for s in shards:
            s.parent.mkdir(parents=True, exist_ok=True)
            if s.exists():
                s.unlink()
        procs = []
        for w in range(args.workers):
            n_a = args.n_as12 // args.workers + (1 if w < args.n_as12 % args.workers else 0)
            n_z = args.n_z4a // args.workers + (1 if w < args.n_z4a % args.workers else 0)
            n_m = args.n_mac_games // args.workers + (1 if w < args.n_mac_games % args.workers else 0)
            p = mp.Process(
                target=_worker_main,
                args=((w, args.workers, n_a, n_z, n_m, args.n_prop, str(shards[w])),),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")
        merged: dict[str, list[dict[str, Any]]] = {"sp_as12": [], "sp_z4a": [], "eval_macondo": []}
        for s in shards:
            d = torch.load(s, map_location="cpu", weights_only=False)
            for k in merged:
                merged[k].extend(d[k])
            s.unlink()
        torch.save(merged, cache_path)
    else:
        merged = torch.load(cache_path, map_location="cpu", weights_only=False)

    print(
        f"Collected: sp_as12={len(merged['sp_as12'])}, sp_z4a={len(merged['sp_z4a'])}, "
        f"eval_macondo={len(merged['eval_macondo'])} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Timing & baseline Belief v2 summary
    all_recs = merged["sp_as12"] + merged["sp_z4a"] + merged["eval_macondo"]
    timing = {
        "mean_U": float(np.mean([r["U"] for r in all_recs])),
        "mean_as_evals": float(np.mean([r["total_as_evals"] for r in all_recs])),
        "mean_t_mg_ms": float(np.mean([r["t_mg_ms"] for r in all_recs])),
        "mean_t_q_ms": float(np.mean([r["t_q_ms"] for r in all_recs])),
        "mean_t_4l_ms": float(np.mean([r["t_4l_ms"] for r in all_recs])),
        "mean_t_12l_ms": float(np.mean([r["t_12l_ms"] for r in all_recs])),
    }
    baselines = {}
    for dk, recs in merged.items():
        v2r = np.array([r["v2_raw_bits"] for r in recs], dtype=np.float64)
        v2e = np.array([r["v2_eps15_bits"] for r in recs], dtype=np.float64)
        baselines[dk] = {
            "n": len(recs),
            "v2_raw_bits": float(v2r.mean()),
            "v2_raw_p01": float(np.percentile(v2r, 1)),
            "v2_raw_lt_m3_pct": float(100.0 * np.mean(v2r < -3.0)),
            "v2_eps15_bits": float(v2e.mean()),
            "v2_eps15_p01": float(np.percentile(v2e, 1)),
            "v2_eps15_lt_m3_pct": float(100.0 * np.mean(v2e < -3.0)),
        }

    # Strict zero-prior LOPO calibration & zero-shot Macondo evaluation
    obs_kinds = ["q_wp", "q_hyb", "as4_wp", "as4_hyb", "as12_wp", "as12_hyb"]
    variants = [
        ("pure_bayes", False, False, True),        # 1-param neutral control: (beta, 0, 0)
        ("post_mix", False, True, True),           # 2-param: (beta, 0, alpha_post)
        ("move_and_post", True, True, True),       # 3-param: (beta, alpha_move, alpha_post)
        ("naive_no_corr", True, True, False),      # ablation: NO proposal correction (double-count check)
    ]

    report: dict[str, Any] = {
        "n_prop": args.n_prop,
        "eps_q": EPS_Q,
        "timing_h100": timing,
        "baselines_belief_v2": baselines,
        "models": {},
    }

    for ok in obs_kinds:
        report["models"][ok] = {}
        for vname, allow_am, allow_ap, use_corr in variants:
            # 1) Fit on sp_as12 -> eval on sp_z4a & eval_macondo
            cfg_from_as12, tr_as12 = _fit_grid(
                merged["sp_as12"], ok,
                allow_alpha_move=allow_am, allow_alpha_post=allow_ap, use_prop_correction=use_corr,
            )
            ev_z4a = _score_model_on_records(
                merged["sp_z4a"], obs_kind=ok, use_prop_correction=use_corr, **cfg_from_as12
            )
            ev_mac_from_as12 = _score_model_on_records(
                merged["eval_macondo"], obs_kind=ok, use_prop_correction=use_corr, **cfg_from_as12
            )
            # 2) Fit on sp_z4a -> eval on sp_as12 & eval_macondo
            cfg_from_z4a, tr_z4a = _fit_grid(
                merged["sp_z4a"], ok,
                allow_alpha_move=allow_am, allow_alpha_post=allow_ap, use_prop_correction=use_corr,
            )
            ev_as12 = _score_model_on_records(
                merged["sp_as12"], obs_kind=ok, use_prop_correction=use_corr, **cfg_from_z4a
            )
            ev_mac_from_z4a = _score_model_on_records(
                merged["eval_macondo"], obs_kind=ok, use_prop_correction=use_corr, **cfg_from_z4a
            )
            report["models"][ok][vname] = {
                "fit_as12": {"cfg": cfg_from_as12, "train_bits": tr_as12, "eval_z4a": ev_z4a, "eval_macondo": ev_mac_from_as12},
                "fit_z4a": {"cfg": cfg_from_z4a, "train_bits": tr_z4a, "eval_as12": ev_as12, "eval_macondo": ev_mac_from_z4a},
            }

    rep_path = out_dir / "part1_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")

    # Crisp summary table
    print("\n=== Belief v2 Baselines (bits over uniform) ===")
    for dk, b in baselines.items():
        print(
            f"  {dk:13s} (n={b['n']:4d}): raw={b['v2_raw_bits']:+.3f} (p01={b['v2_raw_p01']:+.2f}, <-3={b['v2_raw_lt_m3_pct']:.2f}%) | "
            f"eps15={b['v2_eps15_bits']:+.3f} (p01={b['v2_eps15_p01']:+.2f}, <-3={b['v2_eps15_lt_m3_pct']:.2f}%)"
        )
    print(f"\n=== H100 Per-Turn Cost (mean U={timing['mean_U']:.1f}, AS evals={timing['mean_as_evals']:.0f}) ===")
    print(
        f"  movegen={timing['mean_t_mg_ms']:.2f}ms | Q11-S={timing['mean_t_q_ms']:.2f}ms | "
        f"4L160={timing['mean_t_4l_ms']:.2f}ms | AS12-a={timing['mean_t_12l_ms']:.2f}ms"
    )
    print("\n=== Zero-Prior Counterfactual Posterior (fit on sp_z4a -> eval_as12 & zero-shot eval_macondo) ===")
    for ok in obs_kinds:
        for vname in ["pure_bayes", "post_mix", "move_and_post", "naive_no_corr"]:
            d = report["models"][ok][vname]["fit_z4a"]
            cfg = d["cfg"]
            ea = d["eval_as12"]
            em = d["eval_macondo"]
            em_mid = em["by_bucket"].get("bag_15_50", {})
            print(
                f"  {ok:8s} {vname:13s} b={cfg['beta']:4.0f} am={cfg['alpha_move']:.2f} ap={cfg['alpha_post']:.2f} | "
                f"AS12={ea['bits_mean']:+.3f} (d={ea['delta_vs_v2']['mean']:+.3f}) | "
                f"MAC={em['bits_mean']:+.3f} (d={em['delta_vs_v2']['mean']:+.3f} [{em['delta_vs_v2']['ci_lo']:+.3f},{em['delta_vs_v2']['ci_hi']:+.3f}]) "
                f"mid={em_mid.get('bits', float('nan')):+.3f} (d={em_mid.get('delta_vs_v2', {}).get('mean', float('nan')):+.3f}) "
                f"p01={em['p01']:+.2f} <-3={em['lt_m3_pct']:.2f}% ESS={em['ess_med']:.0f}"
            )
    print(f"\nSaved {rep_path}")


if __name__ == "__main__":
    main()
