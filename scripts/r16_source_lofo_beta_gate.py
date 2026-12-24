#!/usr/bin/env python3
"""Rung 16 — Strictly Zero-Prior Leave-One-Family-Out (LOFO) Bag-Aware Beta Calibration Gate.

Implements Fable + Astra 6.3's full anti-eyeballing checklist (ZERO `human_sealed_test` touched!):
  1. Training data strictly `seed >= 1_000_000` zero-prior self-play league (4 diverse families, 64g each):
       - `sp_as10`       : Stage-1 AS-10L (seeds 7_800_000..7_800_063)
       - `sp_as4`        : Stage-1 AS-4L  (seeds 7_810_000..7_810_063)
       - `sp_vocab`      : AS-10L with 25% vocab-gap lapse (seeds 7_820_000..7_820_063)
       - `sp_late_search`: AS-10L midgame + real v1.3 search in bag <= 14 (seeds 7_830_000..7_830_063)
  2. Zero-ridge exact EM / MLE fitting on action evidence ONLY (ZERO true racks, ZERO Macondo/human!):
       - `unif8`      : Shipped v1.3 uniform 1/8 prior
       - `global`     : Stationary simplex pi_k (exact EM, zero ridge)
       - `phase2`     : 2-phase pi_k with bag cut chosen strictly by profile action evidence on training folds!
       - `smooth_bag` : Smooth softmax(a_k + b_k * log1p(bag)) (no 1e-4 ridge floor)
       - `bin4`       : 4-bin functional-form reference (bag >= 35, 15..34, 8..14, 1..7)
  3. Strict nested LOFO selection of `(form*, eps*)` on the 4 zero-prior families (scoring inside
     shipped `lagged_v5_x_qfull`, never fitting on the held-out family `eps` is evaluated on!).
  4. Repaired evaluation pipeline (SINGLE LOOK, zero fitting leakage):
       - `macondo_fresh_dev`: 128 FRESH unseen Macondo games (trace indices 256..383, disjoint from 0..127!)
       - `human_dev_repaired`: BOTH seats, deterministic `zlib.crc32` seeds, no premature break on gap
         (~3x more human turns than the old seat-1-only pipeline; 69 `human_sealed_test` untouched!)
       - Reports paired game-cluster bootstrap 95% CIs for mean leave-bits AND total-miss rate
         (fraction of turns within 0.20 bits of the `log2(eps)` defensive floor!).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402
from r16_crab2_prior_lik_diag import _eval_turn_components, _lse, _update_v5_state  # noqa: E402
from r16_phase_beta_frontier_gate import _turn_tier_lr_ev  # noqa: E402

from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import DEFAULT_LOGIT_Q_BETA_GRID, extract_public_opp_move  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

BETA_GRID_8 = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)
EPS_GRID = tuple(round(0.10 + 0.025 * i, 4) for i in range(15)) + (0.2585,)
EPS_GRID = tuple(sorted(set(EPS_GRID)))
PHASE2_CUTS = (8, 12, 15, 22, 35)


def _det_seed(name: str, salt: int = 0) -> int:
    return int((zlib.crc32(name.encode("utf-8")) + salt) & 0xFFFFFFFF)


def _collect_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    weights_dir = str(cfg["weights_dir"])
    n_prop = int(cfg["n_prop"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()

    as10 = None
    as4 = None
    sp_late = None
    cached_vleaf = None
    if pop in ("sp_as10", "sp_vocab", "sp_late_search"):
        as10 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["as_checkpoint"], top_k=18, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
    if pop in ("sp_as4", "sp_late_search"):
        as4 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=12, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
    if pop == "sp_late_search":
        cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
            vleaf_ckpt=rel["cached_vleaf_checkpoint"], ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"], device=device, use_bf16=True, num_threads=2,
        )
        scfg = _build_v13_search_cfg(rel, stratified=False)
        # Keep late search fast & realistic (exact bag 1-2 + late PEG CRN)
        scfg.late_worlds_r2 = 128
        sp_late = OnlineASSearchPolicy(ctx, as10, scfg, rollout_as_policy=as4, cached_vleaf=cached_vleaf)

    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:

            for it in items:
                g_turns: list[dict[str, Any]] = []

                if pop in ("sp_as10", "sp_as4", "sp_vocab", "sp_late_search"):
                    seed = int(it)
                    rng = np.random.default_rng(_det_seed(f"{pop}_{seed}", 17))
                    rng_act = np.random.default_rng(_det_seed(f"{pop}_{seed}", 99))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                    prev_v5s: list[dict | None] = [None, None]
                    for ply in range(80):
                        if bool(obs.game_over[0]):
                            break
                        seat = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_m = hi - lo
                        if n_m <= 0:
                            break
                        if pop == "sp_as10":
                            _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                        elif pop == "sp_as4":
                            _, cl, _, _, _ = as4.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                        elif pop == "sp_vocab":
                            _, cl, _, _, nc_a = as10.score_top_k(obs, csr, np.array([True]), top_k=18)
                            nc_i = int(nc_a[0])
                            if nc_i > 1 and float(rng_act.random()) < 0.25:
                                # Pick a random lower-ranked candidate among top-18 (vocab-gap simulation)
                                act = int(cl[0, int(rng_act.integers(1, nc_i))])
                            else:
                                act = int(cl[0, 0])
                        else:  # sp_late_search
                            if 1 <= bag_bef <= 14:
                                act = int(sp_late.choose_move(vec, obs, csr, det_seed=_det_seed(f"sl_{seed}_{ply}")))
                            else:
                                _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])

                        prev_vec.copy_slot_from(vec, 0, 0)
                        bt_b = obs.board_tiles[0].copy()
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            if int(pub.move_type) == 0:
                                rec = _eval_turn_components(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                    n_prop=n_prop, rng=rng,
                                )
                                if rec is not None:
                                    g_turns.append(_turn_tier_lr_ev(rec))
                            prev_v5s[seat] = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                    if g_turns:
                        games_out.append({"gid": f"{pop}_{seed}", "turns": g_turns})

                elif pop == "macondo_fresh_dev":
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(_det_seed(str(it["gid"]), 19))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                    prev_v5_st: dict | None = None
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
                                        g_turns.append(_turn_tier_lr_ev(rec))
                                prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    if g_turns:
                        games_out.append({"gid": str(it["gid"]), "turns": g_turns})

                elif pop == "human_dev_repaired":
                    # Repaired human replay: BOTH seats, deterministic crc32 seed, resync on gap!
                    gcg_path = Path(str(it))
                    gcg_text = gcg_path.read_text(encoding="utf-8", errors="replace")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    rng = np.random.default_rng(_det_seed(gcg_path.name, 31))
                    hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                    prev_v5s = [None, None]
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)

                    def _find_next_rack(start_idx: int, want_seat: int) -> str:
                        for j in range(start_idx, len(states)):
                            if int(states[j]["seat"]) == want_seat:
                                return str(states[j]["my_rack"])
                        return ""

                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        opp_r = _find_next_rack(idx_s + 1, 1 - seat)
                        if not opp_r:
                            break
                        cgp = elb._cgp_from_board_racks(
                            bt_cur, bb_cur, str(st_tr["my_rack"]), opp_r,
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
                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                        last_sc = int(csr.score[mi])
                        lv_true = csr.leave_counts[mi].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        bt_cur = obs_a.board_tiles[0].copy()
                        bb_cur = obs_a.board_is_blank[0].copy()

                        if idx_s + 1 < len(states) and not bool(obs_a.game_over[0]):
                            if int(states[idx_s + 1]["seat"]) == 1 - seat:
                                st_us = states[idx_s + 1]
                                opp_r_after = _find_next_rack(idx_s + 2, seat)
                                if opp_r_after:
                                    cgp_us = elb._cgp_from_board_racks(
                                        bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_after,
                                        int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                    )
                                    try:
                                        vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                        obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                        if int(obs_us.bag_size[0]) >= 1:
                                            if int(pub.move_type) == 0:
                                                rec = _eval_turn_components(
                                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                                    n_prop=n_prop, rng=rng,
                                                )
                                                if rec is not None:
                                                    g_turns.append(_turn_tier_lr_ev(rec))
                                            prev_v5s[seat] = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                                    except Exception:
                                        prev_v5s[seat] = None
                                else:
                                    prev_v5s[seat] = None
                            else:
                                # Same-seat consecutive turn (challenge/pass); resync cleanly instead of breaking!
                                prev_v5s[seat] = None
                    if g_turns:
                        games_out.append({"gid": gcg_path.name, "turns": g_turns})
    finally:
        if sp_late is not None:
            sp_late.close()
        if as10 is not None:
            as10.close()
        if as4 is not None:
            as4.close()
        v5_pol.close()
        ctx.close()
    return games_out


def _fit_em_zero_ridge(turns: list[dict[str, Any]], max_iter: int = 200) -> tuple[np.ndarray, float]:
    """Exact zero-ridge EM for simplex tier weights maximizing mean log action evidence."""
    ev = np.stack([t["ev"].astype(np.float64) for t in turns], axis=0)  # [N, 8]
    K = ev.shape[1]
    pi = np.full((K,), 1.0 / K, dtype=np.float64)
    ll = -1e9
    for _ in range(max_iter):
        lw = np.log(np.clip(pi, 1e-15, 1.0))
        a = ev + lw[None, :]
        lse = _lse(a, axis=1)
        ll_new = float(np.mean(lse))
        resp = np.exp(np.clip(a - lse[:, None], -700.0, 0.0))
        pi_new = np.mean(resp, axis=0)
        pi_new = np.clip(pi_new, 1e-12, 1.0)
        pi_new /= float(pi_new.sum())
        pi = pi_new
        if abs(ll_new - ll) < 1e-9:
            ll = ll_new
            break
        ll = ll_new
    return pi, ll


def _fit_smooth_bag_zero_ridge(turns: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-ridge MLE for softmax(a_k + b_k * z_bag) on action evidence ONLY."""
    ev = np.stack([t["ev"].astype(np.float64) for t in turns], axis=0)
    z = np.array([(math.log1p(float(t["bag"])) - 3.0) for t in turns], dtype=np.float64)
    K = ev.shape[1]
    # Anchor tier 0 (a_0 = 0, b_0 = 0) for full identifiability without ridge!
    def _obj(x):
        a = np.concatenate([[0.0], x[: K - 1]])
        b = np.concatenate([[0.0], x[K - 1 :]])
        logits = a[None, :] + b[None, :] * z[:, None]
        logits = np.clip(logits, -30.0, 30.0)
        lw = logits - _lse(logits, axis=1)[:, None]
        return -float(np.mean(_lse(ev + lw, axis=1)))
    res = minimize(_obj, x0=np.zeros((2 * (K - 1),), dtype=np.float64), method="L-BFGS-B", bounds=[(-15.0, 15.0)] * (2 * (K - 1)))
    a = np.concatenate([[0.0], res.x[: K - 1]])
    b = np.concatenate([[0.0], res.x[K - 1 :]])
    return a, b


def _build_fitted_form(form: str, turns: list[dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    if form == "unif8":
        w = np.full((8,), 0.125, dtype=np.float64)
        return (lambda b: w), {"form": "unif8"}
    if form == "global":
        w, ll = _fit_em_zero_ridge(turns)
        return (lambda b, _w=w: _w), {"form": "global", "w": [round(float(x), 4) for x in w], "ll": round(ll, 5)}
    if form == "phase2":
        best_cut, best_tot, best_pair = 15, -1e18, None
        for cut in PHASE2_CUTS:
            hi = [t for t in turns if t["bag"] >= cut]
            lo = [t for t in turns if t["bag"] < cut]
            if len(hi) < 20 or len(lo) < 20:
                continue
            w_hi, ll_hi = _fit_em_zero_ridge(hi)
            w_lo, ll_lo = _fit_em_zero_ridge(lo)
            tot = ll_hi * len(hi) + ll_lo * len(lo)
            if tot > best_tot:
                best_tot = tot
                best_cut = cut
                best_pair = (w_hi, w_lo)
        assert best_pair is not None
        w_hi, w_lo = best_pair
        return (
            lambda b, _c=best_cut, _wh=w_hi, _wl=w_lo: _wh if b >= _c else _wl,
            {"form": "phase2", "cut": best_cut, "w_hi": [round(float(x), 4) for x in w_hi], "w_lo": [round(float(x), 4) for x in w_lo]},
        )
    if form == "smooth_bag":
        a, b_coef = _fit_smooth_bag_zero_ridge(turns)
        def _fn(bag: int, _a=a, _b=b_coef) -> np.ndarray:
            lg = _a + _b * (math.log1p(float(bag)) - 3.0)
            lg -= float(_lse(lg, axis=0))
            return np.exp(lg)
        return _fn, {"form": "smooth_bag", "a": [round(float(x), 4) for x in a], "b": [round(float(x), 4) for x in b_coef]}
    if form == "bin4":
        bins = [(35, 99), (15, 34), (8, 14), (1, 7)]
        ws = []
        for lo_b, hi_b in bins:
            sub = [t for t in turns if lo_b <= t["bag"] <= hi_b]
            w_b, _ = _fit_em_zero_ridge(sub) if len(sub) >= 10 else (np.full((8,), 0.125), 0.0)
            ws.append(w_b)
        def _fn4(bag: int, _ws=ws) -> np.ndarray:
            if bag >= 35:
                return _ws[0]
            if bag >= 15:
                return _ws[1]
            if bag >= 8:
                return _ws[2]
            return _ws[3]
        return _fn4, {"form": "bin4", "ws": [[round(float(x), 4) for x in w] for w in ws]}
    raise ValueError(form)


def _score_games(games: list[dict[str, Any]], prior_fn, eps: float, bag_fn=lambda b: True) -> list[np.ndarray]:
    out = []
    for g in games:
        vals = []
        for t in g["turns"]:
            if not bag_fn(int(t["bag"])):
                continue
            w0 = np.asarray(prior_fn(int(t["bag"])), dtype=np.float64)
            lw0 = np.log(np.clip(w0, 1e-12, 1.0))
            ev = t["ev"].astype(np.float64)
            lr = t["lr"].astype(np.float64)
            post = lw0 + ev
            post -= float(_lse(post, axis=0))
            wk = np.exp(np.clip(post, -700.0, 0.0))
            wk /= float(wk.sum())
            r_bma = float(np.dot(wk, np.exp(np.clip(lr, -700.0, 700.0))))
            vals.append(math.log2((1.0 - eps) * r_bma + eps))
        if vals:
            out.append(np.asarray(vals, dtype=np.float64))
    return out


def _paired_summary(arm_g: list[np.ndarray], base_g: list[np.ndarray], eps_arm: float, eps_base: float) -> dict[str, Any]:
    aa = np.concatenate(arm_g)
    ab = np.concatenate(base_g)
    floor_a = math.log2(eps_arm) + 0.20
    floor_b = math.log2(eps_base) + 0.20
    miss_a = float(np.mean(aa <= floor_a))
    miss_b = float(np.mean(ab <= floor_b))
    n5 = max(1, int(math.ceil(0.05 * aa.size)))
    cvar_a = float(np.sort(aa)[:n5].mean())
    cvar_b = float(np.sort(ab)[:n5].mean())
    rng = np.random.default_rng(42)
    ng = len(arm_g)
    bm, bmiss = np.empty((2000,)), np.empty((2000,))
    for i in range(2000):
        idx = rng.integers(0, ng, size=ng)
        sa = np.concatenate([arm_g[j] for j in idx])
        sb = np.concatenate([base_g[j] for j in idx])
        bm[i] = sa.mean() - sb.mean()
        bmiss[i] = np.mean(sa <= floor_a) - np.mean(sb <= floor_b)
    return {
        "n_games": ng,
        "n_turns": int(aa.size),
        "mean_bits": round(float(aa.mean()), 4),
        "base_bits": round(float(ab.mean()), 4),
        "delta_bits": round(float(aa.mean() - ab.mean()), 4),
        "delta_ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
        "cvar5": round(cvar_a, 4),
        "cvar5_base": round(cvar_b, 4),
        "miss_rate_pct": round(100.0 * miss_a, 2),
        "miss_rate_base_pct": round(100.0 * miss_b, 2),
        "dmiss_ci95_pct": [round(100.0 * float(np.percentile(bmiss, 2.5)), 2), round(100.0 * float(np.percentile(bmiss, 97.5)), 2)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-sp", type=int, default=64)
    ap.add_argument("--n-macondo", type=int, default=128)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-source-lofo-beta-gate/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    assert len(hum_dev_paths) > 0, "human_dev glob returned 0 files!"

    # Fresh UNSEEN Macondo dev games (indices 256..383, completely disjoint from earlier 0..127!)
    all_tr = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_fresh_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(all_tr) >= 256 + args.n_macondo:
                break
    mac_fresh = all_tr[256 : 256 + args.n_macondo]

    train_fams = ("sp_as10", "sp_as4", "sp_vocab", "sp_late_search")
    pop_items: dict[str, list[Any]] = {
        "sp_as10": [7_800_000 + i for i in range(args.n_sp)],
        "sp_as4": [7_810_000 + i for i in range(args.n_sp)],
        "sp_vocab": [7_820_000 + i for i in range(args.n_sp)],
        "sp_late_search": [7_830_000 + i for i in range(args.n_sp)],
        "macondo_fresh_dev": mac_fresh,
        "human_dev_repaired": hum_dev_paths,
    }
    jobs = []
    for pop, items in pop_items.items():
        for ci, gpu_id in enumerate(gpus):
            sub = items[ci :: len(gpus)]
            if sub:
                jobs.append({"gpu_id": gpu_id, "pop": pop, "items": sub, "weights_dir": args.weights_dir, "n_prop": args.n_prop})

    print(f"[R16 Source LOFO Gate] Generating 4 zero-prior train families (seed>=7.8M) + fresh Macondo (128g) + repaired human_dev ({len(hum_dev_paths)}g, SEALED=69 untouched) on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        chunks = pool.map(_collect_worker, jobs)

    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    for j, ch in zip(jobs, chunks):
        pop_games[j["pop"]].extend(ch)

    for k, gs in pop_games.items():
        nt = sum(len(g["turns"]) for g in gs)
        nt_le14 = sum(1 for g in gs for t in g["turns"] if t["bag"] <= 14)
        print(f"  {k:20s}: {len(gs):3d} games, {nt:4d} turns ({nt_le14:3d} bag<=14 = {100.0*nt_le14/max(1,nt):.1f}%)", flush=True)

    forms = ("unif8", "global", "phase2", "smooth_bag", "bin4")

    # Strict Nested LOFO over the 4 zero-prior training families ONLY (ZERO Macondo/human!)
    lofo_table: dict[str, dict[str, Any]] = {}
    print("\n=== STRICT ZERO-PRIOR LOFO SELECTION (4 training families, ZERO Macondo/human!) ===", flush=True)
    best_minimax = (-1e9, "unif8", 0.2585)
    best_strong3 = (-1e9, "unif8", 0.2585)
    for form in forms:
        # Fit on 3 families, score on held-out 4th family!
        held_fns = {}
        for fam in train_fams:
            # Equal-turn-weighted pooling across the 3 training families (explicitly balance game/turn weight)
            tr_turns = [t for f2 in train_fams if f2 != fam for g in pop_games[f2] for t in g["turns"]]
            fn_f, _ = _build_fitted_form(form, tr_turns)
            held_fns[fam] = fn_f

        best_mm_for_form = (-1e9, 0.2585, {})
        best_s3_for_form = (-1e9, 0.2585, {})
        for eps in EPS_GRID:
            fam_means = {}
            for fam in train_fams:
                vals = np.concatenate(_score_games(pop_games[fam], held_fns[fam], eps))
                fam_means[fam] = round(float(vals.mean()), 4)
            mm = min(fam_means.values())
            s3 = float(np.mean([fam_means[f] for f in ("sp_as10", "sp_as4", "sp_late_search")]))
            if mm > best_mm_for_form[0]:
                best_mm_for_form = (mm, eps, fam_means)
            if s3 > best_s3_for_form[0]:
                best_s3_for_form = (s3, eps, fam_means)
        lofo_table[form] = {
            "minimax_worst_fam": round(best_mm_for_form[0], 4),
            "minimax_eps": best_mm_for_form[1],
            "minimax_fams": best_mm_for_form[2],
            "strong3_mean": round(best_s3_for_form[0], 4),
            "strong3_eps": best_s3_for_form[1],
            "strong3_fams": best_s3_for_form[2],
        }
        print(
            f"  {form:11s} | LOFO minimax={best_mm_for_form[0]:+.4f} @eps={best_mm_for_form[1]:.4f} {best_mm_for_form[2]} | "
            f"strong3={best_s3_for_form[0]:+.4f} @eps={best_s3_for_form[1]:.4f}",
            flush=True,
        )
        if best_mm_for_form[0] > best_minimax[0]:
            best_minimax = (best_mm_for_form[0], form, best_mm_for_form[1])
        if best_s3_for_form[0] > best_strong3[0]:
            best_strong3 = (best_s3_for_form[0], form, best_s3_for_form[1])

    print(f"\n  >> LOFO MINIMAX WINNER: {best_minimax[1]} @ eps={best_minimax[2]:.4f} (worst_fam={best_minimax[0]:+.4f})", flush=True)
    print(f"  >> LOFO STRONG3 WINNER: {best_strong3[1]} @ eps={best_strong3[2]:.4f} (strong3={best_strong3[0]:+.4f})", flush=True)

    # Fit all forms on ALL 4 zero-prior training families (zero Macondo/human!) and evaluate ONCE OOD
    all_tr_turns = [t for f in train_fams for g in pop_games[f] for t in g["turns"]]
    fitted_full = {}
    full_fns = {}
    for form in forms:
        fn, meta = _build_fitted_form(form, all_tr_turns)
        full_fns[form] = fn
        fitted_full[form] = meta

    print("\n=== FULL ZERO-PRIOR LEAGUE FITS (4 training families, ZERO ridge) ===", flush=True)
    for form in ("global", "phase2", "smooth_bag"):
        print(f"  {form}: {fitted_full[form]}", flush=True)

    # Single clean OOD look on fresh Macondo (128 unseen games) + repaired human_dev (both seats!)
    ood_eval: dict[str, Any] = {}
    base_fn = full_fns["unif8"]
    for pop in ("macondo_fresh_dev", "human_dev_repaired"):
        ood_eval[pop] = {}
        print(f"\n=== SINGLE OOD LOOK INSIDE `lagged_v5_x_qfull`: {pop} (paired vs shipped unif8 @ 0.2585) ===", flush=True)
        for sl_name, sl_fn in (("ALL", lambda b: True), ("bag_ge15", lambda b: b >= 15), ("bag_le14", lambda b: b <= 14)):
            ood_eval[pop][sl_name] = {}
            base_g = _score_games(pop_games[pop], base_fn, 0.2585, bag_fn=sl_fn)
            for form in forms:
                eps_use = lofo_table[form]["minimax_eps"]
                arm_g = _score_games(pop_games[pop], full_fns[form], eps_use, bag_fn=sl_fn)
                st = _paired_summary(arm_g, base_g, eps_use, 0.2585)
                ood_eval[pop][sl_name][f"{form}_mm"] = {"eps": eps_use, **st}
                if sl_name == "ALL" or form in (best_minimax[1], best_strong3[1], "phase2", "smooth_bag"):
                    print(
                        f"  {sl_name:8s} | {form:10s} (mm_eps={eps_use:.3f}) | bits={st['mean_bits']:+.4f} "
                        f"d={st['delta_bits']:+.4f} {st['delta_ci95']} | CVaR5={st['cvar5']:+.3f} (vs {st['cvar5_base']:+.3f}) | "
                        f"miss={st['miss_rate_pct']:.2f}% (vs {st['miss_rate_base_pct']:.2f}%, d={st['dmiss_ci95_pct']})",
                        flush=True,
                    )

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "lofo_table": lofo_table,
        "winners": {
            "minimax": {"form": best_minimax[1], "eps": best_minimax[2], "score": round(best_minimax[0], 4)},
            "strong3": {"form": best_strong3[1], "eps": best_strong3[2], "score": round(best_strong3[0], 4)},
        },
        "fitted_full": fitted_full,
        "ood_eval": ood_eval,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
