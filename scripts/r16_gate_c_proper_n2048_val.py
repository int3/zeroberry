#!/usr/bin/env python3
"""Rung 16 — Unbiased `N = 2048` Split-Half Jackknife Validation of `C1_proper` vs `C1_old` vs `v1.3`.

Implements Fable + Astra 6.3's exact bias-elimination protocol:
  1. Fit `C1_proper` strictly on the 8 cached zero-prior families (768 games, seed >= 8.5M/9.0M)
     using Fable's strictly proper `(N+1)`-way likelihood ratio `r_proper = (N+1)*r / (N + r)`
     (zero human, zero Macondo, zero ALLETEN, zero magic constants!).
  2. Evaluate `v1.3`, `C1_old` (biased `N=128` fit), and `C1_proper` (proper `(N+1)`-way fit) at
     **`N = 2048`** shared IID proposals per turn (`exact` whenever `U <= 2048`) WITH exact
     split-half jackknife (`theta_JK = 2 * theta_2048 - 0.5 * (theta_1024_A + theta_1024_B)`) on:
       - 256 Macondo games (`phase1a_traces.jsonl[768:1024]`),
       - `human_dev_repaired` (58g/531t; 69 `human_sealed_test` remain 100% SEALED AND UNTOUCHED!),
       - `ALLETEN` Ply 22 exact marginals (`U = 1,201`) + exact `bag == 0` (`R = 2,048`).
  3. Also checks Fable's KKT condition `E[r_k^{proper} / r_mix^{proper}] <= 1` for `beta = 2.0, 4.0 / pt`
     on the 10-tier spread grid (`SP10`) so Opus's upper-beta question is settled cleanly!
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
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
import r16_gate_c_valuation_diversity as gc  # noqa: E402
from r14_verify_iconic_nigel_qfull import _worker as _alleten_eg_worker  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu, siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)

BETA_SP10 = (2.0 ** np.arange(-7, 3, dtype=np.float64))
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)


def _fit_c1_proper_from_cache() -> tuple[np.ndarray, np.ndarray]:
    raw_b = json.loads(Path("artifacts/tmp/r16_gate_b_zp_cache.json").read_text())
    raw_n = json.loads(Path("artifacts/tmp/r16_gate_c_new3_cache.json").read_text())
    pop_games: dict[str, list[dict]] = {}
    for src in (raw_b, raw_n):
        for fam, gs in src.items():
            pop_games[fam] = gs

    N = 128.0
    fit_sp, floors, bench = {}, {}, {}
    for f in gc.ALL8_FAMS:
        rows_sp, rows_lg, xs, v13s = [], [], [], []
        for g in pop_games[f]:
            for t in g["turns"]:
                ba = int(t["bag_after"])
                rsp = np.asarray(t["r_sp"], dtype=np.float64)
                rlg = np.asarray(t["r_lgt"], dtype=np.float64)
                rb = float(t["r_bma"])
                if ba >= 3:
                    rsp = ((N + 1.0) * rsp) / (N + rsp)
                    rlg = ((N + 1.0) * rlg) / (N + rlg)
                    rb = float(((N + 1.0) * rb) / (N + rb))
                rows_sp.append(np.concatenate([[1.0], rsp]))
                rows_lg.append(np.concatenate([[1.0], rlg]))
                xs.append(min(1.0, float(t["bag_before"]) / 86.0))
                v13s.append(math.log2(max(1e-12, (1.0 - EPS_V13) * rb + EPS_V13)))
        Rf = np.vstack(rows_sp); Rl = np.vstack(rows_lg); xf = np.asarray(xs)
        v13 = np.asarray(v13s)
        cv = float(np.sort(v13)[: max(1, int(math.ceil(0.05 * v13.size)))].mean())
        fit_sp[f] = (Rf, xf); floors[f] = cv
        p_sp = gc.fit_cvar_safe({f: (Rf, xf)}, {f: 0.0}, {f: cv}, linear=False)
        p_lg = gc.fit_cvar_safe({f: (Rl, xf)}, {f: 0.0}, {f: cv}, linear=False)
        bench[f] = max(
            float(np.mean(np.log2(np.maximum(1e-12, Rf @ np.asarray(p_sp["w"]))))),
            float(np.mean(np.log2(np.maximum(1e-12, Rl @ np.asarray(p_lg["w"]))))),
        )
    p_prop = gc.fit_cvar_safe(fit_sp, bench, floors, linear=True)
    return np.asarray(p_prop["w0"], dtype=np.float64), np.asarray(p_prop["w1"], dtype=np.float64)


def _eval_turn_n2048_jk(
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    public_move: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
    b_lgt_t: torch.Tensor,
    b_sp10_t: torch.Tensor,
) -> dict[str, Any] | None:
    """Evaluate exact or N=2048 MC turn AND split-half A/B (`N/2` each) on identical shared proposals."""
    bag_a = int(obs_after.bag_size[0])
    bag_bef = int(public_move.bag_before)
    if bag_a < 1 or bag_bef <= 0 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(bag_bef, int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=n_prop)
    is_exact = 0 < n_dist <= n_prop
    if is_exact:
        uniq_lvs = enumerate_multiset_leaves(unseen, k_keep)
        log_q_full = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
        log_q_a = None
        log_q_b = None
    else:
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        if int(pool.size) < k_keep:
            return None
        half = n_prop // 2
        raw = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool[rng.choice(pool.size, size=k_keep, replace=False)]
            raw[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, inv = np.unique(raw, axis=0, return_inverse=True)
        U = int(uniq_lvs.shape[0])
        c_full = np.bincount(inv, minlength=U).astype(np.float64)
        c_a = np.bincount(inv[:half], minlength=U).astype(np.float64)
        c_b = np.bincount(inv[half:], minlength=U).astype(np.float64)
        log_q_full = np.log(c_full) - math.log(float(n_prop))
        log_q_a = np.where(c_a > 0, np.log(np.maximum(c_a, 1e-300)) - math.log(float(half)), -1e9)
        log_q_b = np.where(c_b > 0, np.log(np.maximum(c_b, 1e-300)) - math.log(float(half)), -1e9)

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    # Chunk scoring if M_tot > work_vec.batch_size
    B_w = int(work_vec.batch_size)
    dev = b_lgt_t.device
    K_lgt = int(b_lgt_t.shape[0])
    K_sp = int(b_sp10_t.shape[0])
    lp_lgt = np.full((K_lgt, M_tot), -1e9, dtype=np.float64)
    lp_sp10 = np.full((K_sp, M_tot), -1e9, dtype=np.float64)
    valid_all = np.zeros((M_tot,), dtype=bool)

    for s0 in range(0, M_tot, B_w):
        s1 = min(s0 + B_w, M_tot)
        nu = s1 - s0
        src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = all_racks[s0:s1]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src, rp, sort_by_equity=False, sort_moves=False
        )
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
            )
        offsets = csr_inf.move_offsets
        total_m = int(offsets[nu])
        if total_m <= 0:
            continue
        act_idx = np.zeros((nu,), dtype=np.int64)
        valid = np.zeros((nu,), dtype=bool)
        for i in range(nu):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                continue
            ml = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if ml >= 0:
                act_idx[i] = lo + ml
                valid[i] = True
        valid_all[s0:s1] = valid
        env_ids = np.repeat(np.arange(nu, dtype=np.int64), np.diff(offsets[: nu + 1]))
        ei_t = torch.from_numpy(env_ids).to(dev)
        act_t = torch.from_numpy(act_idx).to(dev)
        val_t = torch.from_numpy(valid).to(dev)
        wp_f = q_wp_t[:total_m].double().clamp(1e-4, 1.0 - 1e-4)
        lgt_f = torch.log(wp_f / (1.0 - wp_f))
        sp_f = q_sp_t[:total_m].double()
        lp_lgt[:, s0:s1] = gb._gpu_batch_lse(lgt_f, ei_t, nu, b_lgt_t, act_t, val_t)
        lp_sp10[:, s0:s1] = gb._gpu_batch_lse(sp_f, ei_t, nu, b_sp10_t, act_t, val_t)

    if not bool(valid_all[U]):
        return None

    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    if prev_v5 is not None:
        u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
        log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5, u_bef, all_racks, log_comb_cpu)
    else:
        log_v5 = np.zeros((M_tot,), dtype=np.float64)

    def _ratios(lq: np.ndarray) -> tuple[float, np.ndarray]:
        r_l, ev_l = gb._posterior_ratios_from_lp(lq, log_jac, log_v5, lp_lgt)
        r_s, _ = gb._posterior_ratios_from_lp(lq, log_jac, log_v5, lp_sp10)
        lw = ev_l - _lse(ev_l, axis=0)
        w_b = np.exp(np.clip(lw, -700.0, 0.0)); w_b /= float(w_b.sum())
        return float(np.dot(w_b, r_l)), r_s

    rb_f, rs_f = _ratios(log_q_full)
    if is_exact or log_q_a is None or log_q_b is None:
        rb_a, rs_a = rb_f, rs_f
        rb_b, rs_b = rb_f, rs_f
    else:
        rb_a, rs_a = _ratios(log_q_a)
        rb_b, rs_b = _ratios(log_q_b)

    return {
        "bag_before": bag_bef,
        "bag_after": bag_a,
        "is_exact": is_exact,
        "rb_f": rb_f, "rs_f": rs_f.tolist(),
        "rb_a": rb_a, "rs_a": rs_a.tolist(),
        "rb_b": rb_b, "rs_b": rs_b.tolist(),
    }


def _worker(args: tuple) -> list[tuple[str, list[dict[str, Any]]]]:
    gpu_id, weights_dir, n_prop, jobs = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_lgt_t = torch.tensor(DEFAULT_LOGIT_Q_BETA_GRID, device=device, dtype=torch.float64)
    b_sp10_t = torch.tensor(BETA_SP10, device=device, dtype=torch.float64)

    out_bundle = []
    try:
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as pvec,
            VecGameEnv(ctx, batch_size=512, num_threads=4) as work_vec,
        ):
            for pop, items in jobs:
                games_out = []
                for it in items:
                    turns_out = []
                    ht = PublicHistoryTracker(hist_len=12)
                    prev_v5 = None
                    if pop.startswith("macondo"):
                        seed = int(it["seed"]); g = it["game"]; ss = int(g["start_seat"])
                        rng = np.random.default_rng(seed * 131 + ss * 7 + 99)
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([ss], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        for t in g["turns"]:
                            if bool(obs.game_over[0]): break
                            lo = int(csr.move_offsets[0]); bt_b = obs.board_tiles[0].copy(); bb_b = obs.board_is_blank[0].copy(); rk_b = obs.my_rack[0].copy()
                            mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                            if mi < lo: break
                            ml = mi - lo
                            if int(t["mover"]) == 1:
                                pvec.copy_slot_from(vec, 0, 0)
                                bag_bef = int(obs.bag_size[0])
                                pub = extract_public_opp_move(bt_b, bag_bef, csr, mi)
                                lsc = int(csr.score[mi]); lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                lv_t = (rk_b.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                    if int(pub.move_type) == 0:
                                        rec = _eval_turn_n2048_jk(work_vec, pvec, obs, pub, lv_t, q_pol, prev_v5, log_comb_cpu, n_prop, rng, b_lgt_t, b_sp10_t)
                                        if rec is not None:
                                            turns_out.append(rec)
                                    prev_v5 = _update_v5_state(v5_pol, obs, pvec, bt_b, pub, lsc, ht, rng)
                                    kk = max(0, int(obs.opp_rack_size[0]) - min(bag_bef, int(pub.tiles_played))) if int(pub.move_type) == 0 else max(0, 7 - int(pub.tiles_played))
                                    ht.push(pub, lsc, lsp, kk)
                            else:
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if turns_out:
                            games_out.append({"gid": it["gid"], "turns": turns_out})
                    else:
                        gcg_path = Path(str(it))
                        headers, raw_turns = elb._clean_gcg_lines(gcg_path.read_text(encoding="utf-8", errors="replace"))
                        ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                        if not ok_rep or len(states) < 4:
                            continue
                        rng = np.random.default_rng(gc._det_seed(gcg_path.name, 77))
                        bt_cur = np.zeros((15, 15), dtype=np.uint8); bb_cur = np.zeros((15, 15), dtype=np.uint8)
                        for idx_s, st_tr in enumerate(states):
                            seat = int(st_tr["seat"])
                            nxt_opp = str(states[idx_s + 1]["my_rack"]) if (idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 1 - seat) else ""
                            if not nxt_opp: break
                            cgp = elb._cgp_from_board_racks(bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp, int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]))
                            try:
                                vec.load_cgp(cgp, slot=0, turn_number=idx_s)
                            except Exception:
                                break
                            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            ml = int(st_tr["played_ml"]); lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if ml < 0 or ml >= (hi - lo): break
                            mi = lo + ml; bt_b = obs.board_tiles[0].copy(); rk_b = obs.my_rack[0].copy(); bag_bef = int(obs.bag_size[0])
                            if seat == 1:
                                pvec.copy_slot_from(vec, 0, 0)
                                pub = extract_public_opp_move(bt_b, bag_bef, csr, mi)
                                lsc = int(csr.score[mi]); lsp = int(st_tr["my_score"]) - int(st_tr["opp_score"])
                                lv_t = (rk_b.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy(); bb_cur = obs_a.board_is_blank[0].copy()
                                if idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                    st_us = states[idx_s + 1]
                                    opp_r_next = str(states[idx_s + 2]["my_rack"]) if (idx_s + 2 < len(states) and int(states[idx_s + 2]["seat"]) == 1) else ""
                                    if not opp_r_next: break
                                    cgp_us = elb._cgp_from_board_racks(bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next, int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]))
                                    try:
                                        vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                        obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                    except Exception:
                                        break
                                    if int(pub.move_type) == 0 and int(obs_us.bag_size[0]) >= 1:
                                        rec = _eval_turn_n2048_jk(work_vec, pvec, obs_us, pub, lv_t, q_pol, prev_v5, log_comb_cpu, n_prop, rng, b_lgt_t, b_sp10_t)
                                        if rec is not None:
                                            turns_out.append(rec)
                                    prev_v5 = _update_v5_state(v5_pol, obs_us, pvec, bt_b, pub, lsc, ht, rng)
                                    kk = max(0, int(obs_us.opp_rack_size[0]) - min(bag_bef, int(pub.tiles_played))) if int(pub.move_type) == 0 else max(0, 7 - int(pub.tiles_played))
                                    ht.push(pub, lsc, lsp, kk)
                            else:
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy(); bb_cur = obs_a.board_is_blank[0].copy()
                        if turns_out:
                            games_out.append({"gid": gcg_path.name, "turns": turns_out})
                out_bundle.append((pop, games_out))
    finally:
        v5_pol.close(); ctx.close()
    return out_bundle


def _score_models(games: list[dict], models: dict[str, tuple[np.ndarray, np.ndarray] | None], filt: str, B: int = 2000) -> dict[str, Any]:
    pred = (lambda b: True) if filt == "all" else ((lambda b: b <= 14) if filt == "le14" else (lambda b: b >= 15))
    per_g: dict[str, list[np.ndarray]] = {m: [] for m in models}
    per_g_jk: dict[str, list[np.ndarray]] = {m: [] for m in models}
    for g in games:
        ts = [t for t in g["turns"] if pred(t["bag_after"])]
        if not ts:
            continue
        for m, wpair in models.items():
            sf, sjk = [], []
            for t in ts:
                x = min(1.0, float(t["bag_before"]) / 86.0)
                if wpair is None:
                    lf = math.log2(max(1e-12, (1.0 - EPS_V13) * t["rb_f"] + EPS_V13))
                    la = math.log2(max(1e-12, (1.0 - EPS_V13) * t["rb_a"] + EPS_V13))
                    lb = math.log2(max(1e-12, (1.0 - EPS_V13) * t["rb_b"] + EPS_V13))
                else:
                    w0, w1 = wpair
                    w = (1.0 - x) * w0 + x * w1
                    k = w.size - 1
                    lf = math.log2(max(1e-12, float(w[0]) + float(np.dot(w[1:], t["rs_f"][:k]))))
                    la = math.log2(max(1e-12, float(w[0]) + float(np.dot(w[1:], t["rs_a"][:k]))))
                    lb = math.log2(max(1e-12, float(w[0]) + float(np.dot(w[1:], t["rs_b"][:k]))))
                sf.append(lf)
                sjk.append(2.0 * lf - 0.5 * (la + lb))
            per_g[m].append(np.asarray(sf, dtype=np.float64))
            per_g_jk[m].append(np.asarray(sjk, dtype=np.float64))
    G = len(per_g["v13"])
    rng = np.random.default_rng(42)
    out = {}
    ref_f = np.concatenate(per_g["v13"])
    ref_jk = np.concatenate(per_g_jk["v13"])
    for m in models:
        fa = np.concatenate(per_g[m]); fjk = np.concatenate(per_g_jk[m])
        k5 = max(1, int(math.ceil(0.05 * fa.size)))
        djk_b = np.empty(B)
        for b in range(B):
            idx = rng.integers(0, G, size=G)
            sa = np.concatenate([per_g_jk[m][i] for i in idx])
            sb = np.concatenate([per_g_jk["v13"][i] for i in idx])
            djk_b[b] = float((sa - sb).mean())
        out[m] = {
            "n_games": G, "n_turns": int(fa.size),
            "mean_2048": round(float(fa.mean()), 4),
            "mean_jk": round(float(fjk.mean()), 4),
            "jk_corr": round(float(fjk.mean() - fa.mean()), 4),
            "delta_jk_vs_v13": round(float((fjk - ref_jk).mean()), 4),
            "delta_jk_se": round(float(djk_b.std(ddof=1)), 4),
            "delta_jk_ci95": [round(float(np.percentile(djk_b, 2.5)), 4), round(float(np.percentile(djk_b, 97.5)), 4)],
            "cvar5_2048": round(float(np.sort(fa)[:k5].mean()), 4),
            "miss_lt_m2_pct": round(100.0 * float(np.mean(fa < -2.0)), 2),
        }
    return out


def main() -> int:
    t0 = time.time()
    w0_prop, w1_prop = _fit_c1_proper_from_cache()
    w0_old = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64)
    w1_old = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64)
    print("C1_proper w0:", [round(float(x), 6) for x in w0_prop], flush=True)
    print("C1_proper w1:", [round(float(x), 6) for x in w1_prop], flush=True)

    all_tr = []
    with open("artifacts/r13/phase1a_traces.jsonl") as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_gc_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
    mac_new = all_tr[768:1024]
    hum_sealed = set(json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())["human_sealed_test_files"])
    hum_dev = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]

    print(f"[N=2048 Split-Half Jackknife Validation] 256 Macondo [768:1024] + {len(hum_dev)} human_dev (69 sealed UNTOUCHED)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    w_args = [(g, "artifacts/weights/v1.3/nwl23", 2048, [("macondo_256g", mac_new[g::8]), ("human_dev", hum_dev[g::8])]) for g in range(8)]
    with ctx_mp.Pool(8) as pool:
        res = pool.map(_worker, w_args)
    mac_gs, hum_gs = [], []
    for r in res:
        for pop, gs in r:
            (mac_gs if pop == "macondo_256g" else hum_gs).extend(gs)

    models = {"v13": None, "C1_old": (w0_old, w1_old), "C1_proper": (w0_prop, w1_prop)}
    rep: dict[str, Any] = {
        "C1_proper_w0": w0_prop.tolist(), "C1_proper_w1": w1_prop.tolist(),
        "eval": {}, "kkt_sp10_at_C1_proper": {},
    }
    for pname, gs in [("macondo_256g_n2048", mac_gs), ("human_dev_n2048", hum_gs)]:
        print(f"\n=== {pname} ({len(gs)} games, {sum(len(g['turns']) for g in gs)} turns) ===", flush=True)
        rep["eval"][pname] = {}
        for filt in ("all", "le14", "ge15"):
            st = _score_models(gs, models, filt)
            rep["eval"][pname][filt] = st
            print(f"  [{filt}]", flush=True)
            for m in ("v13", "C1_old", "C1_proper"):
                s = st[m]
                print(
                    f"    {m:10s}: JK={s['mean_jk']:+.4f} (N2048={s['mean_2048']:+.4f}, corr={s['jk_corr']:+.4f}) "
                    f"| dJK={s['delta_jk_vs_v13']:+.4f}±{s['delta_jk_se']:.4f} {s['delta_jk_ci95']} "
                    f"| CVaR5={s['cvar5_2048']:+.3f} miss<-2b={s['miss_lt_m2_pct']:.2f}%",
                    flush=True,
                )
        # Fable KKT directional derivative check E[r_k / r_mix - 1] at C1_proper for all 10 spread tiers!
        kkt = np.zeros(10); nt = 0
        for g in gs:
            for t in g["turns"]:
                x = min(1.0, float(t["bag_before"]) / 86.0)
                w = (1.0 - x) * w0_prop + x * w1_prop
                r_mix = max(1e-12, float(w[0]) + float(np.dot(w[1:], t["rs_f"][:8])))
                kkt += (np.asarray(t["rs_f"]) / r_mix) - 1.0
                nt += 1
        kkt /= max(1, nt)
        rep["kkt_sp10_at_C1_proper"][pname] = [round(float(v), 4) for v in kkt]
        print(f"  KKT E[r_k/r_mix - 1] at C1_proper (1/128..4.0): {[round(float(v), 3) for v in kkt]}", flush=True)

    # ALLETEN Ply 22 exact marginals + exact bag==0 (R=2048) for C1_proper!
    rel = load_release_defaults("artifacts/weights/v1.3/nwl23", preset="search")
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)
    device = "cuda:0"; ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb = v5_pol.model.log_comb_table.detach().cpu().float(); rng = np.random.default_rng(42)
    with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_p, VecGameEnv(ctx, batch_size=512, num_threads=2) as work_vec:
        vec_a.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number); obs_20, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vec_p.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number); vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        v5_p20 = {}; v5_pol.infer(obs_20, vec_p, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
        prev_v5 = {"pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0), "f_logits": (v5_p20["f_keep"].detach().cpu().float() * float(v5_p20["eff_scale"])).unsqueeze(0), "k_keep": int(v5_p20["k_keep"]), "u_after": obs_20.unseen_counts[0].copy(), "eps": float(v5_pol.defensive_eps)}
        vec_a.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number); obs_22, csr_22 = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vec_p.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number); vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        unseen = obs_22.unseen_counts[0].copy()
        uniq_lvs = enumerate_multiset_leaves(unseen, 6); log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, 6); p0 = np.exp(log_p0); p0 /= p0.sum()
        U = uniq_lvs.shape[0]; placed = pub_22.last_public_opp_move.placed_counts.astype(np.uint8); racks = uniq_lvs + placed[None, :]
        log_jac = g2b._log_rack_leave_jacobian(uniq_lvs, placed)
        log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb)
        lp_sp = np.full((len(DEFAULT_SPREAD_Q_BETA_GRID), U), -1e9, dtype=np.float64)
        for s0 in range(0, U, 512):
            s1 = min(s0 + 512, U); nu = s1 - s0
            src = np.full((512,), -1, dtype=np.int32); src[:nu] = 0
            rp = np.zeros((512, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
            oi, ci = work_vec.fork_set_mover_rack_csr(vec_p, src, rp, sort_by_equity=False, sort_moves=False)
            with torch.inference_mode():
                _, _, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(512, dtype=np.int32), use_coarse_filter=False)
            sp_np = q_sp_t.cpu().numpy().astype(np.float64)
            for i in range(nu):
                lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
                ml = _match_placement_in_csr(ci, lo_i, hi_i, pub_22.last_public_opp_move)
                if ml < 0: continue
                seg = sp_np[lo_i:hi_i]; mx = float(seg.max()); du = seg - mx; ad = float(seg[ml]) - mx
                for bi, b in enumerate(DEFAULT_SPREAD_Q_BETA_GRID):
                    lp_sp[bi, s0 + i] = b * ad - float(np.log(np.sum(np.exp(np.clip(b * du, -700.0, 0.0)))))
        log_pr = log_p0 + log_jac + log_v5_lag
        w_tiers = np.zeros((len(DEFAULT_SPREAD_Q_BETA_GRID), U), dtype=np.float64)
        for bi in range(len(DEFAULT_SPREAD_Q_BETA_GRID)):
            lj = log_pr + lp_sp[bi]; w_tiers[bi] = np.exp(np.clip(lj - _lse(lj, axis=0), -700.0, 0.0)); w_tiers[bi] /= w_tiers[bi].sum()
        x22 = float(pub_22.last_public_opp_move.bag_before) / 86.0
        w22 = (1.0 - x22) * w0_prop + x22 * w1_prop
        w_al = float(w22[0]) * p0 + (w22[1:, None] * w_tiers).sum(axis=0); w_al /= w_al.sum()
        true_lv = rack_str_to_counts("EIRSTU")
        idx_t = int(np.flatnonzero(np.all(uniq_lvs == true_lv[None, :], axis=1))[0])
        p_s = float(w_al[uniq_lvs[:, 19] > 0].sum()); p_e = float(w_al[uniq_lvs[:, 5] > 0].sum())
        p_ers = float(w_al[(uniq_lvs[:, 5] > 0) & (uniq_lvs[:, 18] > 0) & (uniq_lvs[:, 19] > 0)].sum())
        al_marg = {"P_S": round(p_s, 4), "P_E": round(p_e, 4), "P_ERS": round(p_ers, 4), "P_EIRSTU": round(float(w_al[idx_t]), 5), "bits_EIRSTU": round(math.log2(float(w_al[idx_t]) / float(p0[idx_t])), 4)}
        print(f"\n=== ALLETEN Ply 22 Marginals (C1_proper) ===\n  P(S)={100*p_s:.1f}% P(E)={100*p_e:.1f}% P(ERS)={100*p_ers:.1f}% EIRSTU={100*w_al[idx_t]:.2f}% ({al_marg['bits_EIRSTU']:+.3f}b)", flush=True)
        # Exact bag==0 R=2048
        targets = ["ex.ELLT", "ex.AEELLNT", "ex.EELLNT", "ex.EELLT", "B6.ALLEE", "8K.(YE)NTE", "B6.ANELE"]
        siu_to_ml = {}
        lo0, hi0 = int(csr_22.move_offsets[0]), int(csr_22.move_offsets[1])
        for loc in range(hi0 - lo0):
            s = csr_move_to_siu(obs_22.board_tiles[0], obs_22.board_is_blank[0], csr_22, lo0 + loc)
            if s in targets:
                siu_to_ml[s] = loc
        cands_siu = [s for s in targets if s in siu_to_ml]; cands_ml = [siu_to_ml[s] for s in cands_siu]
    v5_pol.close(); ctx.close()

    rng_s = np.random.default_rng(20261224)
    R = 2048
    seeds = rng_s.integers(1, (1 << 63) - 1, size=R, dtype=np.uint64)
    lvs_s = uniq_lvs[rng_s.choice(U, size=R, replace=True, p=w_al)]
    w_eg = [(g, "artifacts/weights/v1.3/nwl23", pub_22.current_cgp, pub_22.turn_number, cands_ml, seeds[g::8], lvs_s[g::8], 256000) for g in range(8)]
    with ctx_mp.Pool(8) as pool:
        eg_res = pool.map(_alleten_eg_worker, w_eg)
    wp_mat = np.concatenate(eg_res, axis=1)
    means = wp_mat.mean(axis=1); order = np.argsort(-means); best_i = int(order[0])
    print("\n=== ALLETEN Ply 22 (C1_proper, R=2048, exact bag==0) ===", flush=True)
    al_rows = []
    for rk, idx in enumerate(order):
        diff = wp_mat[idx] - wp_mat[best_i]; se = float(diff.std(ddof=1) / math.sqrt(R))
        z = float(diff.mean() / se) if se > 0 else 0.0
        print(f"  #{rk+1} {cands_siu[idx]:10s}: {100*means[idx]:6.2f}% (d={100*diff.mean():+6.2f}%, z={z:+5.2f})", flush=True)
        al_rows.append({"rank": rk + 1, "move": cands_siu[idx], "wp": round(float(means[idx]), 5), "delta_vs_top1": round(float(diff.mean()), 5), "z": round(z, 2)})

    rep["alleten"] = {"marginals": al_marg, "exact_bag0_R2048": al_rows}
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = Path("runs/r16-gate-c-proper-n2048/report.json"); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\nSaved {out_p} in {rep['elapsed_sec']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
