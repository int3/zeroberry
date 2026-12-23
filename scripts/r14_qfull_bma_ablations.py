#!/usr/bin/env python3
"""Principled `q_full_logit_bma` ablations following Fable + Astra 6.3 pre-launch audit.

Tests cleanly isolated factors in ONE shared GPU pass per turn (`n_prop = 512`, exact enumeration
when `C(unseen, k_keep) <= 128`, exact rack-vs-leave Jacobian, game-cluster bootstrap CIs on BOTH
mean bits AND CVaR-5%):
  0. Precision audit: BF16 vs FP32 `beta * logit(clip(Q_wp))` at `beta = 32, 64` (Fable check).
  1. `old_q_c0_nlegal` vs `old_q_c0_32_swap`: Fable's diagnostic test confirming whether the
     hidden `-log(mean_n_legal)` vs `-log(32)` constant drove the entire CVaR-5% gap.
  2. `q_pure_static`: 100% proper all-action `logit(Q)` dyadic BMA `{0.5, 1, 2, 4, 8, 16, 32, 64}`,
     static uniform prior, NO `c0` hack, `eps = 0`.
  3. `q_pure_def`: `q_pure_static` + separate defensive posterior mixture `(1 - eps) P_bma + eps P_unif`
     (exact pointwise floor `log2(eps)` bits; `eps` fit ONLY on self-play dev via continuous 1D opt).
  4. `q_sc_hier_def`: Astra's hierarchical 2-family BMA (`50%` Q ladder + `50%` score-greedy dyadic
     ladder `{0.0625, 0.125, 0.25, 0.5}`, zero extra GPU cost!) + defensive `eps` fit on self-play dev.
  5. `q_pure_hmm_def` & `q_sc_hier_hmm_def`: HMM forgetting `gamma` ablated LAST (per Astra), fit
     strictly on self-play dev including a strictly zero-prior `vocab_gap_lapse` OOD mechanism family
     (random per-game word-hash masking + per-turn lapses & temperature shifts, per Fable).

Strictly zero-peeking: `eps` and `gamma` are fit ONLY on self-play dev (`AS-10L`, `Greedy`,
`vocab_gap_lapse`). `69` `human_sealed_test` games remain 100% SEALED and untouched!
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
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

INV_LN2 = 1.0 / math.log(2.0)
Q_BETAS_OLD = np.array([2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float64)
Q_BETAS_DYADIC = np.array([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float64)
SC_BETAS_DYADIC = np.array([0.0625, 0.125, 0.25, 0.5], dtype=np.float64)


def _lse(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(np.clip(a - m, -700.0, 0.0)), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _propose_leaves(unseen: np.ndarray, k_keep: int, n_prop: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, bool]:
    n_dist = g2b._count_distinct_multiset_leaves(unseen, k_keep)
    if 0 < n_dist <= 128:
        lvs = g2b._enumerate_multiset_leaves(unseen, k_keep)
        log_w = g2b._log_p0_leaves(lvs, unseen, k_keep)
        return lvs, log_w, True
    pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
    n_pool = int(pool_tiles.size)
    if n_pool < k_keep:
        return np.zeros((0, ALPHABET_SIZE), dtype=np.uint8), np.zeros((0,), dtype=np.float64), False
    raw_lvs = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
    for s_i in range(n_prop):
        pick = pool_tiles[rng.choice(n_pool, size=k_keep, replace=False)]
        raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
    uniq_lvs, counts = np.unique(raw_lvs, axis=0, return_counts=True)
    log_w = np.log(counts.astype(np.float64)) - math.log(float(n_prop))
    return uniq_lvs, log_w, False


def _eval_turn_qfull(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after,
    public_move,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    n_prop: int,
    rng: np.random.Generator,
    check_fp32_pol: NeuralQPolicy | None = None,
) -> dict[str, Any] | None:
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(int(public_move.bag_before), int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    prop_leaves, log_q_w, exact_flag = _propose_leaves(unseen, k_keep, n_prop, rng)
    U = int(prop_leaves.shape[0])
    if U == 0:
        return None

    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([prop_leaves, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    B_w = int(work_vec.batch_size)
    src_idx = np.full((B_w,), -1, dtype=np.int32)
    src_idx[:M_tot] = 0
    racks_pad = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
    racks_pad[:M_tot] = all_racks

    obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
        prev_vec, src_idx, racks_pad,
        sort_by_equity=False, sort_moves=False,
    )
    with torch.inference_mode():
        _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
            obs_inf, csr_inf, np.arange(M_tot, dtype=np.int32)
        )
    q_wp = q_wp_t.cpu().numpy().astype(np.float64)

    fp32_diff = None
    if check_fp32_pol is not None:
        with torch.inference_mode():
            _, q_fp32_t, _, _, _, _ = check_fp32_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(M_tot, dtype=np.int32)
            )
        q_fp32 = q_fp32_t.cpu().numpy().astype(np.float64)
        l_bf = np.log(np.clip(q_wp, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(q_wp, 1e-4, 1.0 - 1e-4)))
        l_fp = np.log(np.clip(q_fp32, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(q_fp32, 1e-4, 1.0 - 1e-4)))
        fp32_diff = {
            "max_wp_diff": float(np.max(np.abs(q_wp - q_fp32))),
            "max_logit_diff": float(np.max(np.abs(l_bf - l_fp))),
            "mean_logit_diff": float(np.mean(np.abs(l_bf - l_fp))),
        }

    offsets = csr_inf.move_offsets
    scores_all = csr_inf.score.astype(np.float64)
    n_qb = len(Q_BETAS_DYADIC)
    n_sb = len(SC_BETAS_DYADIC)
    lp_q = np.full((n_qb, M_tot), -1e9, dtype=np.float64)
    lp_sc = np.full((n_sb, M_tot), -1e9, dtype=np.float64)
    n_legals = np.zeros((M_tot,), dtype=np.int32)

    for i in range(M_tot):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi <= lo:
            continue
        m_loc = _match_placement_in_csr(csr_inf, lo, hi, public_move)
        if m_loc < 0:
            continue
        n_legals[i] = hi - lo
        seg_q = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
        lgt = np.log(seg_q / (1.0 - seg_q))
        best_l = float(np.max(lgt))
        act_l = float(lgt[m_loc])
        diff_l = lgt - best_l
        act_dl = act_l - best_l
        for bi, b in enumerate(Q_BETAS_DYADIC):
            lse_b = float(np.log(np.sum(np.exp(np.clip(b * diff_l, -700.0, 0.0)))))
            lp_q[bi, i] = b * act_dl - lse_b

        seg_s = scores_all[lo:hi]
        best_s = float(np.max(seg_s))
        act_s = float(seg_s[m_loc])
        diff_s = seg_s - best_s
        act_ds = act_s - best_s
        for bi, b in enumerate(SC_BETAS_DYADIC):
            lse_b = float(np.log(np.sum(np.exp(np.clip(b * diff_s, -700.0, 0.0)))))
            lp_sc[bi, i] = b * act_ds - lse_b

    if lp_q[0, U] <= -1e8:
        return None

    # Exact rack-vs-leave Jacobian: log [P(R=L+p) / P(L)] = -sum_c log C(L[c]+p[c], p[c])
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    log_jac_u = log_jac[:U]
    log_jac_t = float(log_jac[U])
    log_z_jac = float(_lse(log_q_w + log_jac_u, axis=0))

    # For each tier m, compute exact:
    #   log_ratio[m] = log [ P(L_true | a_obs, m) / P_unif(L_true) ]
    #   log_ev[m]    = log P(a_obs | m) = log E_{R ~ P_unif(R | a_obs feasible)}[ P(a_obs | R, m) ]
    def _tier_stats(lp_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K = lp_mat.shape[0]
        lr = np.zeros((K,), dtype=np.float64)
        ev = np.zeros((K,), dtype=np.float64)
        for m in range(K):
            log_num = log_jac_t + lp_mat[m, U]
            log_den = float(_lse(log_q_w + log_jac_u + lp_mat[m, :U], axis=0))
            lr[m] = log_num - log_den
            ev[m] = log_den - log_z_jac
        return lr, ev

    lr_q, ev_q = _tier_stats(lp_q)
    lr_sc, ev_sc = _tier_stats(lp_sc)
    mean_n_legal = float(np.mean(n_legals[:U][n_legals[:U] > 0])) if np.any(n_legals[:U] > 0) else 32.0
    return {
        "bag": bag_after,
        "k_keep": k_keep,
        "exact_enum": exact_flag,
        "mean_n_legal": mean_n_legal,
        "lr_q": lr_q.tolist(),
        "ev_q": ev_q.tolist(),
        "lr_sc": lr_sc.tolist(),
        "ev_sc": ev_sc.tolist(),
        "fp32_diff": fp32_diff,
    }


def _collect_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    n_prop = int(cfg["n_prop"])
    check_fp32_max = int(cfg.get("check_fp32_max", 0))

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = "cuda:0"
    rel = load_release_defaults("artifacts/weights/v1.2/nwl23", preset="search")
    ctx = GameContext()
    q_ckpt = "artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt"
    q_pol = NeuralQPolicy.from_checkpoint(q_ckpt, device=device, use_bf16=True)
    q_fp32 = NeuralQPolicy.from_checkpoint(q_ckpt, device=device, use_bf16=False) if check_fp32_max > 0 else None
    as_pol = None
    if pop.startswith("sp_as10") or pop.startswith("sp_greedy") or pop.startswith("sp_vocab"):
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=q_ckpt, as_ckpt=rel["as_checkpoint"],
            top_k=12, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False, num_threads=1,
        )

    games_out: list[dict[str, Any]] = []
    fp32_done = 0
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=n_prop + 1, num_threads=2) as work_vec:

            for idx_item, it in enumerate(items):
                turns_out: list[dict[str, Any]] = []
                if pop.startswith("sp_"):
                    seed = int(it)
                    rng = np.random.default_rng(seed * 97 + 13)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    salt = int(rng.integers(1, 2**31 - 1))
                    vkeep = float(rng.uniform(0.35, 0.85))
                    ply = 0
                    while int(obs.game_over[0]) == 0 and ply < 80:
                        seat = int(obs.player_on_turn[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if seat == 0:
                            assert as_pol is not None
                            _, cl, _, _, _ = as_pol.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                            obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), auto_reply_policy=Policy.NONE, sort_by_equity=False, sort_moves=False)
                        else:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            if pop.startswith("sp_as10"):
                                assert as_pol is not None
                                _, cl, _, _, _ = as_pol.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])
                            elif pop.startswith("sp_greedy"):
                                act = int(np.argmax(csr.score[lo:hi]))
                            else:
                                # Strictly zero-prior vocab_gap_lapse OOD mechanism family
                                with torch.inference_mode():
                                    _, qwp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32))
                                    qwp = qwp_t.cpu().numpy().astype(np.float64)
                                tiles_seg = csr.tiles[lo:hi].astype(np.int64)
                                h_w = ((tiles_seg * np.arange(1, tiles_seg.shape[1] + 1, dtype=np.int64)[None, :]).sum(axis=1) * 2654435761 + salt) & 0xFFFFFFFF
                                known = (h_w.astype(np.float64) / float(0xFFFFFFFF)) < vkeep
                                known |= (csr.move_type[lo:hi] != 0) | (csr.tiles_played[lo:hi] <= 2)
                                if not np.any(known):
                                    known[:] = True
                                k_idx = np.flatnonzero(known)
                                if rng.random() < 0.20:
                                    scs = csr.score[lo + k_idx].astype(np.float64)
                                    bsc = float(math.exp(rng.uniform(math.log(0.05), math.log(0.4))))
                                    x = np.clip((scs - scs.max()) * bsc, -60.0, 0.0)
                                    p = np.exp(x); p /= p.sum()
                                    act = int(k_idx[int(rng.choice(k_idx.size, p=p))])
                                else:
                                    wpc = np.clip(qwp[k_idx], 1e-4, 1.0 - 1e-4)
                                    lgt = np.log(wpc / (1.0 - wpc))
                                    bt = float(math.exp(rng.uniform(math.log(1.0), math.log(32.0))))
                                    x = np.clip((lgt - lgt.max()) * bt, -60.0, 0.0)
                                    p = np.exp(x); p /= p.sum()
                                    act = int(k_idx[int(rng.choice(k_idx.size, p=p))])

                            mi = lo + act
                            bt_bef = obs.board_tiles[0].copy()
                            rk_bef = obs.my_rack[0].copy()
                            pub = extract_public_opp_move(bt_bef, int(obs.bag_size[0]), csr, mi)
                            lv_true = (rk_bef.astype(np.int32) - pub.placed_counts.astype(np.int32)).clip(min=0).astype(np.uint8) if (pub.move_type == 0 and pub.placed_counts is not None) else rk_bef.copy()
                            obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), auto_reply_policy=Policy.NONE, sort_by_equity=False, sort_moves=False)
                            if int(obs.game_over[0]) == 0 and pub.move_type == 0:
                                rec = _eval_turn_qfull(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol, n_prop=n_prop,
                                    rng=rng, check_fp32_pol=(q_fp32 if fp32_done < check_fp32_max else None),
                                )
                                if rec is not None:
                                    if rec["fp32_diff"] is not None:
                                        fp32_done += 1
                                    turns_out.append(rec)
                        ply += 1
                    games_out.append({"game_id": f"{pop}_{seed}", "turns": turns_out})

                elif pop == "macondo_eval":
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(seed * 131 + start_seat * 7 + 19)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    for idx_t, t in enumerate(g["turns"]):
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        rack_before = obs.my_rack[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                            lv_true = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), auto_reply_policy=Policy.NONE, sort_by_equity=False, sort_moves=False)
                            if not bool(obs.game_over[0]) and pub.move_type == 0:
                                rec = _eval_turn_qfull(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol, n_prop=n_prop,
                                    rng=rng, check_fp32_pol=(q_fp32 if fp32_done < check_fp32_max else None),
                                )
                                if rec is not None:
                                    if rec["fp32_diff"] is not None:
                                        fp32_done += 1
                                    turns_out.append(rec)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), auto_reply_policy=Policy.NONE, sort_by_equity=False, sort_moves=False)
                    games_out.append({"game_id": str(it["gid"]), "turns": turns_out})

                elif pop == "human_dev":
                    gcg_path = Path(str(it))
                    gcg_text = gcg_path.read_text(encoding="utf-8", errors="replace")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    rng = np.random.default_rng((hash(gcg_path.name) & 0xFFFFFFFF) + 31)
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)
                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        nxt_opp_rack = (
                            str(states[idx_s + 1]["my_rack"])
                            if (idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 1 - seat)
                            else ""
                        )
                        if not nxt_opp_rack:
                            break
                        cgp = elb._cgp_from_board_racks(
                            bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp_rack,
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
                        board_before = obs.board_tiles[0].copy()
                        rack_before = obs.my_rack[0].copy()
                        if seat == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                            true_leave = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                            if idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                st_us = states[idx_s + 1]
                                opp_r_next = (
                                    str(states[idx_s + 2]["my_rack"])
                                    if (idx_s + 2 < len(states) and int(states[idx_s + 2]["seat"]) == 1)
                                    else ""
                                )
                                if not opp_r_next:
                                    break
                                cgp_us = elb._cgp_from_board_racks(
                                    bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next,
                                    int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                )
                                try:
                                    vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                    obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                except Exception:
                                    break
                                if pub.move_type == 0:
                                    rec = _eval_turn_qfull(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                        public_move=pub, true_leave=true_leave, q_pol=q_pol, n_prop=n_prop,
                                        rng=rng, check_fp32_pol=None,
                                    )
                                    if rec is not None:
                                        turns_out.append(rec)
                        else:
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                    if turns_out:
                        games_out.append({"game_id": gcg_path.name, "turns": turns_out})
    finally:
        if as_pol is not None:
            as_pol.close()
        ctx.close()
    return games_out


def _score_game_bma(
    turns: list[dict[str, Any]],
    *,
    mode: str,
    gamma: float = 0.0,
    eps: float = 0.0,
) -> tuple[list[float], list[int], list[np.ndarray]]:
    """Replay a single game's cached per-tier `(lr, ev)` under one clean BMA specification.

    Returns `(bits_per_turn, bags_per_turn, post_tier_weights_per_turn)`.
    """
    if mode in ("old_q_c0_nlegal", "old_q_c0_32_swap"):
        # Tiers: [tier 0 uniform-rack with c0, Q beta in {2,4,8,16,32}]
        K = 1 + len(Q_BETAS_OLD)
        pi0 = np.full((K,), 1.0 / K, dtype=np.float64)
        idx_old = [2, 3, 4, 5, 6]  # indices into Q_BETAS_DYADIC = [0.5, 1, 2, 4, 8, 16, 32, 64]
    elif mode in ("q_pure_static", "q_pure_def", "q_pure_hmm_def"):
        K = len(Q_BETAS_DYADIC)
        pi0 = np.full((K,), 1.0 / K, dtype=np.float64)
    elif mode in ("q_sc_hier_def", "q_sc_hier_hmm_def"):
        # Hierarchical prior: 50% Q-logit family (split evenly across 8 betas), 50% score family (split evenly across 4 betas)
        Kq, Ks = len(Q_BETAS_DYADIC), len(SC_BETAS_DYADIC)
        K = Kq + Ks
        pi0 = np.concatenate([np.full((Kq,), 0.5 / Kq), np.full((Ks,), 0.5 / Ks)])
    else:
        raise ValueError(mode)

    w = pi0.copy()
    bits_out: list[float] = []
    bags_out: list[int] = []
    post_w_out: list[np.ndarray] = []

    for t in turns:
        lr_q = np.asarray(t["lr_q"], dtype=np.float64)
        ev_q = np.asarray(t["ev_q"], dtype=np.float64)
        lr_sc = np.asarray(t["lr_sc"], dtype=np.float64)
        ev_sc = np.asarray(t["ev_sc"], dtype=np.float64)
        if mode in ("old_q_c0_nlegal", "old_q_c0_32_swap"):
            c0 = -math.log(max(2.0, float(t["mean_n_legal"]))) if mode == "old_q_c0_nlegal" else -math.log(32.0)
            lr = np.concatenate([[0.0], lr_q[idx_old]])
            ev = np.concatenate([[c0], ev_q[idx_old]])
        elif mode in ("q_pure_static", "q_pure_def", "q_pure_hmm_def"):
            lr = lr_q
            ev = ev_q
        else:
            lr = np.concatenate([lr_q, lr_sc])
            ev = np.concatenate([ev_q, ev_sc])

        # Prior over tiers before this turn: static (`gamma=1.0` resets to pi0) or HMM forgetting `(1-g)*w + g*pi0`
        w_prior = pi0 if mode in ("q_pure_static", "q_pure_def", "q_sc_hier_def") else ((1.0 - gamma) * w + gamma * pi0)
        log_w = np.log(np.maximum(w_prior, 1e-300))
        log_joint = log_w + ev
        log_z = float(_lse(log_joint, axis=0))
        w_post = np.exp(np.clip(log_joint - log_z, -700.0, 0.0))
        w_post = w_post / float(w_post.sum())

        # Exact BMA posterior predictive ratio P_bma(L_true | a_obs) / P_unif(L_true)
        log_r_bma = float(_lse(np.log(np.maximum(w_post, 1e-300)) + lr, axis=0))
        if eps > 0.0:
            log_r = float(np.logaddexp(math.log(1.0 - eps) + log_r_bma, math.log(eps)))
        else:
            log_r = log_r_bma

        bits_out.append(log_r * INV_LN2)
        bags_out.append(int(t["bag"]))
        post_w_out.append(w_post)
        w = w_post

    return bits_out, bags_out, post_w_out


def _cluster_boot_mean_cvar5(games_bits: list[np.ndarray], B: int = 2000, seed: int = 42) -> dict[str, Any]:
    non_empty = [g for g in games_bits if g.size > 0]
    G = len(non_empty)
    if G == 0:
        return {"n_turns": 0, "n_games": 0, "mean": 0.0, "mean_ci95": [0.0, 0.0], "cvar5": 0.0, "cvar5_ci95": [0.0, 0.0], "min": 0.0}
    flat = np.concatenate(non_empty)
    k5 = max(1, int(math.ceil(0.05 * flat.size)))
    mean_pt = float(flat.mean())
    cvar_pt = float(np.sort(flat)[:k5].mean())
    min_pt = float(flat.min())

    rng = np.random.default_rng(seed)
    means = np.empty((B,), dtype=np.float64)
    cvars = np.empty((B,), dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, G, size=G)
        samp = np.concatenate([non_empty[i] for i in idx])
        means[b] = float(samp.mean())
        ks = max(1, int(math.ceil(0.05 * samp.size)))
        cvars[b] = float(np.sort(samp)[:ks].mean())
    return {
        "n_turns": int(flat.size),
        "n_games": G,
        "mean": round(mean_pt, 4),
        "mean_ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "cvar5": round(cvar_pt, 4),
        "cvar5_ci95": [round(float(np.percentile(cvars, 2.5)), 4), round(float(np.percentile(cvars, 97.5)), 4)],
        "min": round(min_pt, 4),
    }


def _eval_pop_mode(games: list[dict[str, Any]], mode: str, gamma: float, eps: float) -> dict[str, Any]:
    all_g, mid_g, late_g = [], [], []
    all_w, all_b = [], []
    for g in games:
        bs, bgs, ws = _score_game_bma(g["turns"], mode=mode, gamma=gamma, eps=eps)
        b_arr = np.asarray(bs, dtype=np.float64)
        bg_arr = np.asarray(bgs, dtype=np.int32)
        all_g.append(b_arr)
        mid_g.append(b_arr[bg_arr >= 15])
        late_g.append(b_arr[bg_arr <= 14])
        all_w.extend(ws)
        all_b.extend(bs)
    # Tier responsibility on worst 5% turns
    tail_resp = []
    if all_b:
        order = np.argsort(all_b)
        k5 = max(1, int(math.ceil(0.05 * len(all_b))))
        tail_resp = np.mean([all_w[i] for i in order[:k5]], axis=0).round(4).tolist()
    return {
        "ALL": _cluster_boot_mean_cvar5(all_g),
        "MID": _cluster_boot_mean_cvar5(mid_g),
        "LATE": _cluster_boot_mean_cvar5(late_g),
        "tail5_tier_resp": tail_resp,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="4,7")
    ap.add_argument("--n-prop", type=int, default=512)
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--gate2b-report", default="runs/r14-belief-gate2b/report.json")
    ap.add_argument("--human-dir", default="artifacts/tmp/elbbarcs/rawdata/gcg")
    ap.add_argument("--out", default="runs/r14-qfull-bma-ablations/report.json")
    args = ap.parse_args()
    t0 = time.perf_counter()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    # Load exact human_dev split from Gate 2b (keeping 69 human_sealed_test games 100% UNTOUCHED!)
    g2b_rep = json.loads(Path(args.gate2b_report).read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path(args.human_dir).glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    print(f"[qfull_bma_abl] human_dev={len(hum_dev_paths)} (SEALED human_test={len(hum_sealed)} untouched)", flush=True)

    # Load 128 Macondo traces (same eval slice as mech-ab)
    mac_games = []
    with open(args.macondo_traces) as f:
        for line in f:
            if not line.strip() or len(mac_games) >= 128:
                break
            p = json.loads(line)
            for gi, g in enumerate(p["games"]):
                if len(mac_games) >= 128:
                    break
                mac_games.append({"gid": f"mac_{p['pair_idx']}_{gi}", "seed": int(p["seed"]), "game": g})

    pop_items: dict[str, list[Any]] = {
        # Strictly zero-prior self-play DEV calibration populations (seeds 7_200_000+ strictly disjoint)
        "sp_as10_dev": list(range(7_200_000, 7_200_048)),
        "sp_greedy_dev": list(range(7_210_000, 7_210_048)),
        "sp_vocab_dev": list(range(7_220_000, 7_220_048)),
        # Strictly disjoint EVAL populations
        "sp_as10_eval": list(range(7_250_000, 7_250_064)),
        "sp_greedy_eval": list(range(7_260_000, 7_260_064)),
        "sp_vocab_eval": list(range(7_270_000, 7_270_064)),
        "macondo_eval": mac_games,
        "human_dev": hum_dev_paths,
    }

    # Fan out workers across GPUs
    jobs = []
    ji = 0
    for pop, items in pop_items.items():
        n_chunks = min(len(gpu_ids) * 2, max(1, len(items) // 8))
        for c in range(n_chunks):
            sub = items[c::n_chunks]
            if not sub: continue
            jobs.append({
                "gpu_id": gpu_ids[ji % len(gpu_ids)],
                "pop": pop,
                "items": sub,
                "n_prop": args.n_prop,
                "check_fp32_max": 25 if (pop == "macondo_eval" and c == 0) else 0,
            })
            ji += 1

    print(f"[qfull_bma_abl] Collecting per-tier likelihoods across {len(jobs)} workers on GPUs {gpu_ids}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    pop_games: dict[str, list[dict[str, Any]]] = {p: [] for p in pop_items}
    with ctx_mp.Pool(processes=min(len(jobs), len(gpu_ids) * 2)) as pool:
        for job, res in zip(jobs, pool.map(_collect_worker, jobs)):
            pop_games[job["pop"]].extend(res)
    t_col = time.perf_counter() - t0
    print(f"[qfull_bma_abl] Collection complete in {t_col:.1f}s!", flush=True)

    # 0. FP32 vs BF16 precision summary
    fp32_diffs = [t["fp32_diff"] for g in pop_games["macondo_eval"] for t in g["turns"] if t.get("fp32_diff")]
    fp32_summary = {
        "n_turns": len(fp32_diffs),
        "max_wp_diff": round(max((d["max_wp_diff"] for d in fp32_diffs), default=0.0), 6),
        "max_logit_diff": round(max((d["max_logit_diff"] for d in fp32_diffs), default=0.0), 6),
        "mean_logit_diff": round(float(np.mean([d["mean_logit_diff"] for d in fp32_diffs])) if fp32_diffs else 0.0, 6),
    }
    print(f"[FP32 vs BF16 audit] {fp32_summary}", flush=True)

    # 1. Fit `eps` (and `gamma` LAST) strictly on the 3 self-play DEV populations by continuous 1D opt
    #    maximizing a single pre-registered scalar: worst-family mean bits across {sp_as10_dev, sp_greedy_dev, sp_vocab_dev}!
    dev_pops = ["sp_as10_dev", "sp_greedy_dev", "sp_vocab_dev"]

    def _dev_worst_mean(mode: str, gamma: float, eps: float) -> float:
        vals = []
        for dp in dev_pops:
            bs = []
            for g in pop_games[dp]:
                b_g, _, _ = _score_game_bma(g["turns"], mode=mode, gamma=gamma, eps=eps)
                bs.extend(b_g)
            vals.append(float(np.mean(bs)) if bs else -1e9)
        return min(vals)

    def _fit_eps(mode: str, gamma: float = 0.0) -> tuple[float, float]:
        res = minimize_scalar(lambda e: -_dev_worst_mean(mode, gamma, float(e)), bounds=(1e-4, 0.5), method="bounded")
        return float(res.x), float(-res.fun)

    def _fit_gamma_then_eps(mode: str) -> tuple[float, float, float]:
        # Coordinate refinement on dev (3 passes): continuous 1D opt for gamma and eps
        g_cur, e_cur = 0.25, 0.05
        for _ in range(3):
            rg = minimize_scalar(lambda g: -_dev_worst_mean(mode, float(g), e_cur), bounds=(0.0, 1.0), method="bounded")
            g_cur = float(rg.x)
            re = minimize_scalar(lambda e: -_dev_worst_mean(mode, g_cur, float(e)), bounds=(1e-4, 0.5), method="bounded")
            e_cur = float(re.x)
        return g_cur, e_cur, _dev_worst_mean(mode, g_cur, e_cur)

    eps_q_pure, obj_q_pure = _fit_eps("q_pure_def", 0.0)
    eps_q_sc, obj_q_sc = _fit_eps("q_sc_hier_def", 0.0)
    gam_q_hmm, eps_q_hmm, obj_q_hmm = _fit_gamma_then_eps("q_pure_hmm_def")
    gam_qsc_hmm, eps_qsc_hmm, obj_qsc_hmm = _fit_gamma_then_eps("q_sc_hier_hmm_def")

    fitted = {
        "q_pure_def": {"eps": round(eps_q_pure, 5), "dev_worst_mean": round(obj_q_pure, 4)},
        "q_sc_hier_def": {"eps": round(eps_q_sc, 5), "dev_worst_mean": round(obj_q_sc, 4)},
        "q_pure_hmm_def": {"gamma": round(gam_q_hmm, 5), "eps": round(eps_q_hmm, 5), "dev_worst_mean": round(obj_q_hmm, 4)},
        "q_sc_hier_hmm_def": {"gamma": round(gam_qsc_hmm, 5), "eps": round(eps_qsc_hmm, 5), "dev_worst_mean": round(obj_qsc_hmm, 4)},
    }
    print(f"[Self-play DEV fitted (minimax worst-family bits)] {json.dumps(fitted)}", flush=True)

    arms = [
        ("old_q_c0_nlegal", "old_q_c0_nlegal", 0.35, 0.0),
        ("old_q_c0_32_swap", "old_q_c0_32_swap", 0.35, 0.0),
        ("q_pure_static", "q_pure_static", 0.0, 0.0),
        ("q_pure_def", "q_pure_def", 0.0, eps_q_pure),
        ("q_sc_hier_def", "q_sc_hier_def", 0.0, eps_q_sc),
        ("q_pure_hmm_def", "q_pure_hmm_def", gam_q_hmm, eps_q_hmm),
        ("q_sc_hier_hmm_def", "q_sc_hier_hmm_def", gam_qsc_hmm, eps_qsc_hmm),
    ]

    eval_pops = ["sp_as10_eval", "sp_greedy_eval", "sp_vocab_eval", "macondo_eval", "human_dev"]
    results: dict[str, Any] = {}
    for arm_name, mode, gam, ep in arms:
        results[arm_name] = {}
        for epop in eval_pops:
            results[arm_name][epop] = _eval_pop_mode(pop_games[epop], mode, gam, ep)

    # Print crisp summary table
    print("\n=== q_full_logit_bma PRINCIPLED ABLATIONS (BITS over uniform, [95% cluster CI], CVaR5 [CI]) ===")
    for epop in eval_pops:
        print(f"\n--- {epop} ---")
        for arm_name, _, gam, ep in arms:
            a = results[arm_name][epop]["ALL"]
            m = results[arm_name][epop]["MID"]
            l = results[arm_name][epop]["LATE"]
            print(
                f"  {arm_name:20s} | ALL={a['mean']:+.3f} [{a['mean_ci95'][0]:+.3f},{a['mean_ci95'][1]:+.3f}] "
                f"CVaR5={a['cvar5']:+.2f} [{a['cvar5_ci95'][0]:+.2f},{a['cvar5_ci95'][1]:+.2f}] min={a['min']:+.2f} | "
                f"MID={m['mean']:+.3f} LATE={l['mean']:+.3f}"
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fp32_vs_bf16_audit": fp32_summary,
        "selfplay_dev_fitted": fitted,
        "results": results,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
