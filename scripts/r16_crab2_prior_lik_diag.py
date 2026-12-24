#!/usr/bin/env python3
"""Rung 16 Wave 2 — Crab #2 Prior/Likelihood Double-Counting & Exponent Diagnostic (Fable).

Tests whether `lagged_v5_x_qfull` over-sharpens or double-counts information between the
lagged Belief v5 prior (`log_v5`) and the exact all-legal `ZeroBerry-Q` BMA likelihood (`lp_q`)
across bag regimes (`ALL`, `bag >= 35`, `15..34`, `8..14`, `3..7`, `1..2`) on:
  - `sp_as10_eval` (64g)
  - `macondo_eval` (64g)
  - `human_dev` (75g — keeping all 69 `human_sealed_test` games 100% UNTOUCHED!)

Evaluates out-of-fold (5-fold game-grouped CV) held-out leave bits above uniform for:
  1. `lagged_v5_only`      (a=1, b=0)
  2. `qfull_only`          (a=0, b=1, shipped defensive eps=0.2585)
  3. `product_1_1`         (a=1, b=1, shipped v1.3)
  4. `exp_ab_global`       (2-param (a, b) in [0, 2]^2 fit out-of-fold across all bags)
  5. `exp_ab_split14`      (separate (a, b) for `bag >= 15` vs `bag <= 14`)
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
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    extract_public_opp_move,
    compute_lagged_neural_log_prior_ratios,
)

BETA_GRID_8 = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)


def _lse(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(np.clip(a - m, -700.0, 0.0)), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _eval_turn_components(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    public_move: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_state: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1 or int(public_move.move_type) != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(int(public_move.bag_before), int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = g2b._count_distinct_multiset_leaves(unseen, k_keep)
    exact_flag = 0 < n_dist <= n_prop
    if exact_flag:
        uniq_lvs = g2b._enumerate_multiset_leaves(unseen, k_keep)
        log_q_w = g2b._log_p0_leaves(uniq_lvs, unseen, k_keep)
    else:
        pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        n_pool = int(pool_tiles.size)
        if n_pool < k_keep:
            return None
        raw_lvs = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool_tiles[rng.choice(n_pool, size=k_keep, replace=False)]
            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, counts = np.unique(raw_lvs, axis=0, return_counts=True)
        log_q_w = np.log(counts.astype(np.float64)) - math.log(float(n_prop))

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    u_before_t = unseen.astype(np.int64) + placed.astype(np.int64)
    has_lag = prev_v5_state is not None
    log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5_state, u_before_t, all_racks, log_comb_cpu)

    B_w = int(work_vec.batch_size)
    K_b = int(BETA_GRID_8.size)
    lp_q = np.full((K_b, M_tot), -1e9, dtype=np.float64)
    for st in range(0, M_tot, B_w):
        en = min(st + B_w, M_tot)
        nu = en - st
        src_idx = np.full((B_w,), -1, dtype=np.int32)
        src_idx[:nu] = 0
        racks_pad = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
        racks_pad[:nu] = all_racks[st:en]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks_pad, sort_by_equity=False, sort_moves=False
        )
        with torch.inference_mode():
            _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32)
            )
        q_wp = q_wp_t.cpu().numpy().astype(np.float64)
        offs = csr_inf.move_offsets
        for loc_i in range(nu):
            g_i = st + loc_i
            lo, hi = int(offs[loc_i]), int(offs[loc_i + 1])
            if hi <= lo:
                continue
            m_loc = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if m_loc < 0:
                continue
            seg_q = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
            lgt = np.log(seg_q / (1.0 - seg_q))
            best_l = float(np.max(lgt))
            diff_l = lgt - best_l
            act_dl = float(lgt[m_loc]) - best_l
            for bi, b in enumerate(BETA_GRID_8):
                lse_b = float(np.log(np.sum(np.exp(np.clip(b * diff_l, -700.0, 0.0)))))
                lp_q[bi, g_i] = b * act_dl - lse_b

    if lp_q[0, U] <= -1e8:
        return None
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)

    return {
        "bag": bag_after,
        "has_lag": bool(has_lag),
        "log_q_w": log_q_w.astype(np.float32),
        "log_jac": log_jac.astype(np.float32),
        "log_v5": log_v5.astype(np.float32),
        "lp_q": lp_q.astype(np.float32),
    }


def _turn_bits(turn: dict[str, Any], a: float, b: float, eps_def: float) -> float:
    log_q_w = turn["log_q_w"].astype(np.float64)
    log_jac = turn["log_jac"].astype(np.float64)
    log_v5 = turn["log_v5"].astype(np.float64)
    lp_q = turn["lp_q"].astype(np.float64)
    U = log_q_w.size
    log_jac_u, log_jac_t = log_jac[:U], float(log_jac[U])
    log_v5_u, log_v5_t = log_v5[:U], float(log_v5[U])
    lp_u, lp_t = lp_q[:, :U], lp_q[:, U]

    if b == 0.0:
        l_num = log_jac_t + a * log_v5_t
        l_den = float(_lse(log_q_w + log_jac_u + a * log_v5_u, axis=0))
        r_raw = math.exp(max(-700.0, min(700.0, l_num - l_den)))
        return math.log2((1.0 - eps_def) * r_raw + eps_def)

    K = lp_q.shape[0]
    ev = np.empty((K,), dtype=np.float64)
    lr = np.empty((K,), dtype=np.float64)
    l_z_prior = float(_lse(log_q_w + log_jac_u + a * log_v5_u, axis=0))
    for k in range(K):
        l_num = log_jac_t + a * log_v5_t + b * float(lp_t[k])
        l_den = float(_lse(log_q_w + log_jac_u + a * log_v5_u + b * lp_u[k], axis=0))
        lr[k] = l_num - l_den
        ev[k] = l_den - l_z_prior
    ev_n = ev - float(_lse(ev, axis=0))
    wk = np.exp(np.clip(ev_n, -700.0, 0.0))
    wk /= float(wk.sum())
    r_bma = float(np.dot(wk, np.exp(np.clip(lr, -700.0, 700.0))))
    return math.log2((1.0 - eps_def) * r_bma + eps_def)


def _update_v5_state(
    v5_pol: NeuralRackBeliefPolicy,
    obs_after: Any,
    prev_vec: VecGameEnv,
    prev_board: np.ndarray,
    pub: Any,
    last_sc: int,
    hist: PublicHistoryTracker,
    rng: np.random.Generator,
) -> dict | None:
    if int(obs_after.bag_size[0]) < 1 or int(pub.bag_before) <= 0:
        return None
    v5_p: dict[str, Any] = {}
    _ = v5_pol.infer(obs_after, prev_vec, prev_board, pub, last_sc, hist.copy_array(), rng, out_params=v5_p)
    if int(pub.move_type) == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
        eff_sc = float(v5_p.get("eff_scale", 1.0))
        return {
            "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
            "f_logits": (v5_p["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
            "k_keep": int(v5_p["k_keep"]),
            "u_after": obs_after.unseen_counts[0].copy(),
            "eps": float(v5_pol.defensive_eps),
        }
    return None


def _collect_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    weights_dir = str(cfg["weights_dir"])
    n_prop = int(cfg["n_prop"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"],
        ctx=ctx,
        device=device,
        observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False,
        use_bf16=True,
        logit_scale=float(rel.get("belief_scale", 1.0)),
        defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)),
        min_bag=1,
        num_threads=1,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    as_pol = None
    if pop == "sp_as10_eval":
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            proposal_policy=q_pol,
            as_ckpt=rel["as_checkpoint"],
            top_k=12,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            compile_models=False,
            num_threads=1,
        )

    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:

            for it in items:
                g_turns: list[dict[str, Any]] = []
                hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                prev_v5_st: dict | None = None

                if pop == "sp_as10_eval":
                    seed = int(it)
                    rng = np.random.default_rng(seed * 29 + 3)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    for _ in range(80):
                        if bool(obs.game_over[0]):
                            break
                        seat = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        _, cl, _, _, _ = as_pol.score_top_k(obs, csr, np.array([True]), top_k=12)
                        act = int(cl[0, 0])
                        lo = int(csr.move_offsets[0])
                        if seat == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            bt_b = obs.board_tiles[0].copy()
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                            last_sc = int(csr.score[lo + act])
                            lv_true = csr.leave_counts[lo + act].copy()
                            hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
                            obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                if int(pub.move_type) == 0:
                                    rec = _eval_turn_components(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                        prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                        n_prop=n_prop, rng=rng,
                                    )
                                    if rec is not None:
                                        g_turns.append(rec)
                                prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    games_out.append({"gid": f"sp_{seed}", "turns": g_turns})

                elif pop == "macondo_eval":
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(seed * 131 + start_seat * 7 + 19)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    for t in g["turns"]:
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        bt_b = obs.board_tiles[0].copy()
                        bb_b = obs.board_is_blank[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            lv_true = csr.leave_counts[mi].copy()
                            hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                if int(pub.move_type) == 0:
                                    rec = _eval_turn_components(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                        prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                        n_prop=n_prop, rng=rng,
                                    )
                                    if rec is not None:
                                        g_turns.append(rec)
                                prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    games_out.append({"gid": str(it["gid"]), "turns": g_turns})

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
                        bt_b = obs.board_tiles[0].copy()
                        if seat == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            lv_true = csr.leave_counts[mi].copy()
                            hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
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
                                if int(obs_us.bag_size[0]) >= 1:
                                    if int(pub.move_type) == 0:
                                        rec = _eval_turn_components(
                                            work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                            public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                            prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                            n_prop=n_prop, rng=rng,
                                        )
                                        if rec is not None:
                                            g_turns.append(rec)
                                    prev_v5_st = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                    if g_turns:
                        games_out.append({"gid": gcg_path.name, "turns": g_turns})
    finally:
        v5_pol.close()
        if as_pol is not None:
            as_pol.close()
        ctx.close()
    return games_out


def _fit_ab(games: list[dict[str, Any]], bag_fn, eps_def: float) -> tuple[float, float]:
    turns = [t for g in games for t in g["turns"] if bag_fn(t["bag"])]
    if len(turns) < 20:
        return 1.0, 1.0
    def _obj(x):
        a, b = float(x[0]), float(x[1])
        return -float(np.mean([_turn_bits(t, a, b, eps_def) for t in turns]))
    res = minimize(_obj, x0=[1.0, 1.0], bounds=[(0.0, 2.0), (0.0, 2.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _cluster_ci(vals_arm: list[list[float]], vals_base: list[list[float]]) -> dict[str, Any]:
    pairs = [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
             for a, b in zip(vals_arm, vals_base) if len(a) > 0]
    if not pairs:
        return {"n_turns": 0}
    all_a = np.concatenate([p[0] for p in pairs])
    all_b = np.concatenate([p[1] for p in pairs])
    mean_a = float(all_a.mean())
    delta = mean_a - float(all_b.mean())
    n_cvar = max(1, int(math.ceil(0.05 * all_a.size)))
    cvar5 = float(np.sort(all_a)[:n_cvar].mean())
    rng = np.random.default_rng(123)
    ng = len(pairs)
    sd = np.array([(a - b).sum() for a, b in pairs])
    cnt = np.array([a.size for a, _ in pairs], dtype=np.float64)
    bs = np.empty((2000,), dtype=np.float64)
    for i in range(2000):
        idx = rng.integers(0, ng, size=ng)
        bs[i] = sd[idx].sum() / max(cnt[idx].sum(), 1.0)
    return {
        "n_turns": int(all_a.size),
        "mean_bits": round(mean_a, 4),
        "delta_vs_prod": round(delta, 4),
        "ci95_lo": round(float(np.percentile(bs, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(bs, 97.5)), 4),
        "cvar5": round(cvar5, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-sp", type=int, default=64)
    ap.add_argument("--n-macondo", type=int, default=64)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-crab2-prior-lik-diag/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    eps_def = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)

    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    assert len(hum_dev_paths) > 0, "human_dev glob returned 0 files!"

    mac_games = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                mac_games.append({"gid": f"mac_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(mac_games) >= args.n_macondo:
                break
    mac_games = mac_games[: args.n_macondo]

    pop_items = {
        "sp_as10_eval": [945_000 + i for i in range(args.n_sp)],
        "macondo_eval": mac_games,
        "human_dev": hum_dev_paths,
    }
    jobs = []
    for pop, items in pop_items.items():
        for ci in range(len(gpus)):
            sub = items[ci :: len(gpus)]
            if sub:
                jobs.append({
                    "gpu_id": gpus[ci],
                    "pop": pop,
                    "items": sub,
                    "weights_dir": args.weights_dir,
                    "n_prop": args.n_prop,
                })

    print(f"[R16 Crab #2] Collecting lagged_v5 + qfull components on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        chunks = pool.map(_collect_worker, jobs)

    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    for j, ch in zip(jobs, chunks):
        pop_games[j["pop"]].extend(ch)

    buckets = [
        ("ALL", lambda b: True),
        ("bag_ge35", lambda b: b >= 35),
        ("bag_15_34", lambda b: 15 <= b <= 34),
        ("bag_8_14", lambda b: 8 <= b <= 14),
        ("bag_3_7", lambda b: 3 <= b <= 7),
        ("bag_1_2", lambda b: 1 <= b <= 2),
    ]
    arms = ("lagged_v5_only", "qfull_only", "product_1_1", "exp_ab_global", "exp_ab_split14")

    results: dict[str, Any] = {}
    fitted_ab: dict[str, list[dict[str, Any]]] = {}
    print("\n=== CRAB #2: PRIOR/LIKELIHOOD DOUBLE-COUNTING & EXPONENT DIAGNOSTIC (5-FOLD CV) ===", flush=True)
    for pop in ("sp_as10_eval", "macondo_eval", "human_dev"):
        games = [g for g in pop_games[pop] if g["turns"]]
        if not games:
            continue
        fids = [i % 5 for i in range(len(games))]
        fitted_ab[pop] = []
        oof: dict[str, dict[str, list[list[float]]]] = {bn: {arm: [] for arm in arms} for bn, _ in buckets}
        for fi in range(5):
            tr = [g for gi, g in enumerate(games) if fids[gi] != fi]
            te = [g for gi, g in enumerate(games) if fids[gi] == fi]
            a_all, b_all = _fit_ab(tr, lambda b: True, eps_def)
            a_hi, b_hi = _fit_ab(tr, lambda b: b >= 15, eps_def)
            a_lo, b_lo = _fit_ab(tr, lambda b: b <= 14, eps_def)
            fitted_ab[pop].append({
                "fold": fi,
                "all": [round(a_all, 3), round(b_all, 3)],
                "bag_ge15": [round(a_hi, 3), round(b_hi, 3)],
                "bag_le14": [round(a_lo, 3), round(b_lo, 3)],
            })
            for g in te:
                for bn, bfn in buckets:
                    ts = [t for t in g["turns"] if bfn(t["bag"])]
                    if not ts:
                        continue
                    oof[bn]["lagged_v5_only"].append([_turn_bits(t, 1.0, 0.0, eps_def) for t in ts])
                    oof[bn]["qfull_only"].append([_turn_bits(t, 0.0, 1.0, eps_def) for t in ts])
                    oof[bn]["product_1_1"].append([_turn_bits(t, 1.0, 1.0, eps_def) for t in ts])
                    oof[bn]["exp_ab_global"].append([_turn_bits(t, a_all, b_all, eps_def) for t in ts])
                    oof[bn]["exp_ab_split14"].append([
                        _turn_bits(t, a_hi if t["bag"] >= 15 else a_lo, b_hi if t["bag"] >= 15 else b_lo, eps_def)
                        for t in ts
                    ])
        results[pop] = {}
        print(f"\n--- Population: {pop} ({len(games)} games) ---", flush=True)
        print("  Fitted (a_v5, b_qfull) across 5 folds:", fitted_ab[pop], flush=True)
        for bn, _ in buckets:
            results[pop][bn] = {}
            base = oof[bn]["product_1_1"]
            if not base:
                continue
            parts = []
            for arm in arms:
                st = _cluster_ci(oof[bn][arm], base)
                results[pop][bn][arm] = st
                parts.append(f"{arm}={st['mean_bits']:+.3f} (d={st['delta_vs_prod']:+.3f})")
            n_t = results[pop][bn]["product_1_1"]["n_turns"]
            print(f"  {bn:9s} (n={n_t:4d}) | " + " | ".join(parts), flush=True)

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "fitted_ab": fitted_ab,
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
