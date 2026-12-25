#!/usr/bin/env python3
"""Rung 18 Step 2d — Zero-Parameter Trembling-Hand Exact Bayesian Model Averaging Test.

Tests Selten's trembling-hand likelihood inside strictly 0-fitted-parameter exact BMA:
  p(a | R; beta, lam) = (1 - lam) * softmax_beta(Q_sp(R, a)) + lam / |A(R)|
with uniform prior over a standard dyadic grid — ZERO fitted stacking weights, ZERO
`defensive_eps`, ZERO synthetic lapse simulators (`sp_partial_dict`/`sp_vocab`), ZERO human data!

Also evaluates:
  - `th_bma_sp`:       0-param Trembling-Hand Spread BMA (beta in {0, 2^-7..2^0}, lam in {0, 2^-4, 2^-2, 2^-1}, lag v5 eps=0)
  - `th_bma_sp_mix`:   Same with mixture-prior lagged v5 (exact 50/50 BMA over {hg_prior, lag_v5_prior} -> zero v5 eps constant!)
  - `th_bma_sp_hg`:    Same with pure hypergeom prior (zero Belief v5!)
  - `th_bma_sp_sc`:    Adds parameter-free rule-book immediate `score` softmax (0 neural params!) into the BMA!
  - `v1.3` and `v1.4` (references, with exact R16 lagged-v5 tracking parity!).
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
import r16_gate_b_zeroprior as gb  # noqa: E402
from r16_crab2_prior_lik_diag import _lse  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
)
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
from zeroberry.safe_subgame import log_rack_leave_jacobian  # noqa: E402

BETAS_SP8 = tuple(DEFAULT_SPREAD_Q_BETA_GRID)
BETAS_LGT8 = tuple(DEFAULT_LOGIT_Q_BETA_GRID)
LAMS_TH = (0.0, 0.0625, 0.25, 0.5)  # 0, 2^-4, 2^-2, 2^-1 (dyadic grid, zero fitted weights!)

MODEL_NAMES = (
    "th_bma_sp_hg",
    "th_bma_sp_lagv5",
    "th_bma_sp_2prior",
    "th_bma_sp_sc_2prior",
    "v1.3",
    "v1.4",
)


def _logaddexp_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.logaddexp(a, b)


def _th_likelihoods(lp_soft: np.ndarray, lp_unif: np.ndarray, lams: tuple[float, ...]) -> np.ndarray:
    """Build `[K * len(lams), M_tot]` log-likelihoods `log((1-lam)*exp(lp_soft) + lam*exp(lp_unif))`."""
    rows = []
    for lam in lams:
        if lam <= 0.0:
            rows.append(lp_soft)
        else:
            la = math.log(1.0 - lam) + lp_soft
            lb = math.log(lam) + lp_unif[None, :]
            rows.append(np.logaddexp(la, lb))
    return np.vstack(rows)


def _bma_multi_prior_bits(
    priors_q: list[np.ndarray],
    priors_t: list[float],
    lp_models: np.ndarray,
    log_q_prop: np.ndarray,
    idx_sub: np.ndarray | None = None,
) -> float:
    """Exact 0-parameter BMA over Cartesian product `(prior_j, likelihood_k)` with uniform prior."""
    K = lp_models.shape[0]
    P = len(priors_q)
    lq_u = log_q_prop[idx_sub] if idx_sub is not None else log_q_prop
    lp_u = lp_models[:, :-1][:, idx_sub] if idx_sub is not None else lp_models[:, :-1]
    lp_t = lp_models[:, -1]

    evs = []
    lrs = []
    for j in range(P):
        lpr_u = priors_q[j][idx_sub] if idx_sub is not None else priors_q[j]
        lpr_t = priors_t[j]
        lw_b = lq_u + lpr_u
        lz_pr = _lse(lw_b, axis=0)
        for k in range(K):
            lz = _lse(lw_b + lp_u[k], axis=0)
            evs.append(lz - lz_pr)
            lrs.append((lpr_t + float(lp_t[k])) - lz)
    ev_arr = np.asarray(evs, dtype=np.float64)
    lr_arr = np.asarray(lrs, dtype=np.float64)
    lw_m = ev_arr - _lse(ev_arr, axis=0)
    return float(_lse(lw_m + lr_arr, axis=0) / math.log(2.0))


def _eval_turn(
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    pm: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_0: dict[str, Any] | None,
    prev_v5_14: dict[str, Any] | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
    b_sp8_t: torch.Tensor,
    b_lgt8_t: torch.Tensor,
) -> dict[str, Any] | None:
    bag_a = int(obs_after.bag_size[0]); bag_bef = int(pm.bag_before)
    if bag_a < 1 or bag_bef <= 0 or pm.move_type != 0 or pm.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(bag_bef, int(pm.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=n_prop)
    is_exact = 0 < n_dist <= n_prop
    if is_exact:
        uniq_lvs = enumerate_multiset_leaves(unseen, k_keep)
        log_q_f = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
        log_q_a = log_q_b = sub_a = sub_b = None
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
        c_f = np.bincount(inv, minlength=U).astype(np.float64)
        c_a = np.bincount(inv[:half], minlength=U).astype(np.float64)
        c_b = np.bincount(inv[half:], minlength=U).astype(np.float64)
        log_q_f = np.log(c_f) - math.log(float(n_prop))
        sub_a = np.flatnonzero(c_a > 0); sub_b = np.flatnonzero(c_b > 0)
        log_q_a = np.log(np.maximum(c_a, 1e-300)) - math.log(float(half))
        log_q_b = np.log(np.maximum(c_b, 1e-300)) - math.log(float(half))

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = pm.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    B_w = int(work_vec.batch_size); dev = b_sp8_t.device
    lp_sp8 = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_sc8 = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_lgt8 = np.full((8, M_tot), -1e9, dtype=np.float64)
    lp_b0 = np.full((M_tot,), -1e9, dtype=np.float64)
    valid_all = np.zeros((M_tot,), dtype=bool)

    for s0 in range(0, M_tot, B_w):
        s1 = min(s0 + B_w, M_tot); nu = s1 - s0
        src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = all_racks[s0:s1]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(prev_vec, src, rp, sort_by_equity=False, sort_moves=False)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
            )
        offsets = csr_inf.move_offsets; total_m = int(offsets[nu])
        if total_m <= 0:
            continue
        act_idx = np.zeros((nu,), dtype=np.int64); valid = np.zeros((nu,), dtype=bool)
        for i in range(nu):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                continue
            ml = _match_placement_in_csr(csr_inf, lo, hi, pm)
            if ml >= 0:
                act_idx[i] = lo + ml; valid[i] = True
                lp_b0[s0 + i] = -math.log(float(hi - lo))
        valid_all[s0:s1] = valid
        env_ids = np.repeat(np.arange(nu, dtype=np.int64), np.diff(offsets[: nu + 1]))
        ei_t = torch.from_numpy(env_ids).to(dev)
        act_t = torch.from_numpy(act_idx).to(dev); val_t = torch.from_numpy(valid).to(dev)
        wp_f = q_wp_t[:total_m].double().clamp(1e-4, 1.0 - 1e-4)
        lgt_f = torch.log(wp_f / (1.0 - wp_f))
        sp_f = q_sp_t[:total_m].double()
        sc_f = torch.from_numpy(csr_inf.score[:total_m].astype(np.float64)).to(dev)
        lp_lgt8[:, s0:s1] = gb._gpu_batch_lse(lgt_f, ei_t, nu, b_lgt8_t, act_t, val_t)
        lp_sp8[:, s0:s1] = gb._gpu_batch_lse(sp_f, ei_t, nu, b_sp8_t, act_t, val_t)
        lp_sc8[:, s0:s1] = gb._gpu_batch_lse(sc_f, ei_t, nu, b_sp8_t, act_t, val_t)

    if not valid_all[-1]:
        return None

    log_jac = log_rack_leave_jacobian(all_leaves, placed)
    u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
    l_v5_0 = compute_lagged_neural_log_prior_ratios(prev_v5_0, u_bef, all_racks, log_comb_cpu) if prev_v5_0 is not None else np.zeros(M_tot)
    l_v5_14 = compute_lagged_neural_log_prior_ratios(prev_v5_14, u_bef, all_racks, log_comb_cpu) if prev_v5_14 is not None else np.zeros(M_tot)

    lpr_hg = log_jac
    lpr_0 = log_jac + l_v5_0
    lpr_14 = log_jac + l_v5_14

    # Trembling-hand likelihood families (including exact beta=0 null!)
    lp_th_sp = np.vstack([lp_b0[None, :], _th_likelihoods(lp_sp8, lp_b0, LAMS_TH)])
    lp_th_spsc = np.vstack([lp_b0[None, :], _th_likelihoods(lp_sp8, lp_b0, LAMS_TH), _th_likelihoods(lp_sc8, lp_b0, LAMS_TH)])

    def _eval_v13_v14(lq: np.ndarray, sub: np.ndarray | None) -> tuple[float, float]:
        lpr_u = lpr_14[:-1][sub] if sub is not None else lpr_14[:-1]
        lq_u = lq[sub] if sub is not None else lq
        lp_lu = lp_lgt8[:, :-1][:, sub] if sub is not None else lp_lgt8[:, :-1]
        lp_su = lp_sp8[:, :-1][:, sub] if sub is not None else lp_sp8[:, :-1]
        lw_b = lq_u + lpr_u; lz_p = _lse(lw_b, axis=0)
        ev_l = np.empty(8); r_l = np.empty(8)
        for k in range(8):
            lz = _lse(lw_b + lp_lu[k], axis=0); ev_l[k] = lz - lz_p
            r_l[k] = math.exp(max(-700.0, min(700.0, (lpr_14[-1] + lp_lgt8[k, -1]) - lz)))
        wm_l = np.exp(ev_l - _lse(ev_l, axis=0)); wm_l /= wm_l.sum()
        eps13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
        b13 = math.log2(max(1e-300, (1.0 - eps13) * float(wm_l @ r_l) + eps13))
        r_s = np.empty(8)
        for k in range(8):
            lz = _lse(lw_b + lp_su[k], axis=0)
            r_s[k] = math.exp(max(-700.0, min(700.0, (lpr_14[-1] + lp_sp8[k, -1]) - lz)))
        xb = float(bag_bef) / 86.0
        w0 = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64); w0 /= w0.sum()
        w1 = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64); w1 /= w1.sum()
        wb = (1.0 - xb) * w0 + xb * w1
        b14 = math.log2(max(1e-300, float(wb[0]) + float(wb[1:] @ r_s)))
        return b13, b14

    def _score_split(lq: np.ndarray, sub: np.ndarray | None) -> dict[str, float]:
        b13, b14 = _eval_v13_v14(lq, sub)
        return {
            "th_bma_sp_hg": _bma_multi_prior_bits([lpr_hg[:-1]], [float(lpr_hg[-1])], lp_th_sp, lq, sub),
            "th_bma_sp_lagv5": _bma_multi_prior_bits([lpr_0[:-1]], [float(lpr_0[-1])], lp_th_sp, lq, sub),
            "th_bma_sp_2prior": _bma_multi_prior_bits([lpr_hg[:-1], lpr_0[:-1]], [float(lpr_hg[-1]), float(lpr_0[-1])], lp_th_sp, lq, sub),
            "th_bma_sp_sc_2prior": _bma_multi_prior_bits([lpr_hg[:-1], lpr_0[:-1]], [float(lpr_hg[-1]), float(lpr_0[-1])], lp_th_spsc, lq, sub),
            "v1.3": b13,
            "v1.4": b14,
        }

    sf = _score_split(log_q_f, None)
    if is_exact:
        sjk = dict(sf)
    else:
        sa = _score_split(log_q_a, sub_a)
        sb = _score_split(log_q_b, sub_b)
        sjk = {k: 2.0 * sf[k] - 0.5 * (sa[k] + sb[k]) for k in MODEL_NAMES}
    return {"bag_after": bag_a, "full": sf, "jk": sjk}


def _human_worker(args_t: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, n_prop, gcg_paths = args_t
    os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"; torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_sp8_t = torch.tensor(BETAS_SP8, dtype=torch.float64, device=device)
    b_lgt8_t = torch.tensor(BETAS_LGT8, dtype=torch.float64, device=device)
    rng = np.random.default_rng(18800 + gpu_id)
    games_out = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=256, num_threads=8) as wv:
            for gp in gcg_paths:
                p_gcg = Path(gp)
                lines = p_gcg.read_text(errors="ignore").splitlines()
                move_lines = [i for i, l in enumerate(lines) if l.startswith(">")]
                prev_v5_0: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                prev_v5_14: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                turns_out = []
                for m_idx in range(1, len(move_lines)):
                    parts = lines[move_lines[m_idx]].split()
                    if len(parts) < 4:
                        continue
                    prefix = "\n".join(lines[: move_lines[m_idx]])
                    try:
                        pub = reconstruct_public_state(redact_gcg_to_public_payload(prefix, parts[1]), hist_len=12)
                    except Exception:
                        continue
                    if pub.last_public_opp_move is None or pub.prev_opp_cgp is None:
                        continue
                    pm = pub.last_public_opp_move
                    va.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
                    obs_a, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    vp.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)
                    vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    seat_opp = (m_idx - 1) % 2
                    prev_parts = lines[move_lines[m_idx - 1]].split()
                    if len(prev_parts) >= 2 and pm.move_type == 0 and pm.placed_counts is not None and "(" not in prev_parts[1]:
                        try:
                            opp_rk = rack_str_to_counts(prev_parts[1])
                        except Exception:
                            opp_rk = None
                        if opp_rk is not None:
                            true_lv = opp_rk.astype(np.int32) - pm.placed_counts.astype(np.int32)
                            if np.all(true_lv >= 0):
                                res = _eval_turn(
                                    wv, vp, obs_a, pm, true_lv.astype(np.uint8), q_pol,
                                    prev_v5_0[seat_opp], prev_v5_14[seat_opp], log_comb_cpu,
                                    n_prop, rng, b_sp8_t, b_lgt8_t,
                                )
                                if res is not None:
                                    turns_out.append(res)
                    # Always update lagged v5 cleanly (matching production & R16!)
                    if int(obs_a.bag_size[0]) >= 1:
                        v5_p: dict[str, Any] = {}
                        v5_pol.infer(obs_a, vp, pub.prev_opp_board_tiles, pm, int(pub.last_opp_score), pub.opp_hist_array, rng, out_params=v5_p, skip_sampling=True)
                        if pm.move_type == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                            base_d = {
                                "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                "f_logits": (v5_p["f_keep"].detach().cpu().float() * float(v5_p["eff_scale"])).unsqueeze(0),
                                "k_keep": int(v5_p["k_keep"]),
                                "u_after": obs_a.unseen_counts[0].copy(),
                            }
                            prev_v5_0[seat_opp] = dict(base_d, eps=0.0)
                            prev_v5_14[seat_opp] = dict(base_d, eps=0.1102)
                        else:
                            prev_v5_0[seat_opp] = prev_v5_14[seat_opp] = None
                if turns_out:
                    games_out.append({"game_id": p_gcg.name, "turns": turns_out})
    finally:
        v5_pol.close(); ctx.close()
    return games_out


def _selfplay_worker(args_t: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, n_prop, opp_kind, seeds = args_t
    os.environ["OMP_NUM_THREADS"] = "4"; os.environ["MKL_NUM_THREADS"] = "4"; torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"; torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=8, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_sp8_t = torch.tensor(BETAS_SP8, dtype=torch.float64, device=device)
    b_lgt8_t = torch.tensor(BETAS_LGT8, dtype=torch.float64, device=device)
    rng = np.random.default_rng(18900 + gpu_id)
    games_out = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as env, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=256, num_threads=8) as wv:
            for sd in seeds:
                env.reset_paired(np.array([sd], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = env.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                hists = {0: PublicHistoryTracker(hist_len=12), 1: PublicHistoryTracker(hist_len=12)}
                prev_v5_0: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                prev_v5_14: dict[int, dict[str, Any] | None] = {0: None, 1: None}
                turns_out = []
                for _ply in range(55):
                    if obs.game_over[0] != 0:
                        break
                    vp.copy_slot_from(env, 0, 0)
                    vp.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    seat_m = int(obs.player_on_turn[0])
                    prev_bt = obs.board_tiles[0].copy()
                    prev_rk = obs.my_rack[0].copy()
                    prev_sc = int(obs.my_score[0])
                    prev_sp = prev_sc - int(obs.opp_score[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    if opp_kind == "greedy" and seat_m == 1:
                        ml = int(np.argmax(csr.score[lo:hi]))
                    else:
                        _, cl, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=8)
                        ml = int(cl[0, 0])
                    pm = extract_public_opp_move(prev_bt, int(obs.bag_size[0]), csr, lo + ml)
                    obs, csr = env.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, env_mask=np.array([1], dtype=np.uint8), sort_by_equity=False, sort_moves=False)
                    move_sc = int(obs.opp_score[0]) - prev_sc
                    drawn = min(int(pm.bag_before), int(pm.tiles_played))
                    k_k = max(0, int(obs.opp_rack_size[0]) - drawn) if pm.move_type == 0 else (max(0, 7 - int(pm.tiles_played)) if pm.move_type == 1 else int(obs.opp_rack_size[0]))
                    hists[seat_m].push(pm, move_sc, prev_sp, k_k)
                    if obs.game_over[0] == 0 and seat_m == 1:
                        if pm.move_type == 0 and pm.placed_counts is not None:
                            true_lv = prev_rk.astype(np.int32) - pm.placed_counts.astype(np.int32)
                            if np.all(true_lv >= 0):
                                res = _eval_turn(
                                    wv, vp, obs, pm, true_lv.astype(np.uint8), q_pol,
                                    prev_v5_0[seat_m], prev_v5_14[seat_m], log_comb_cpu,
                                    n_prop, rng, b_sp8_t, b_lgt8_t,
                                )
                                if res is not None:
                                    turns_out.append(res)
                        if int(obs.bag_size[0]) >= 1:
                            v5_p: dict[str, Any] = {}
                            v5_pol.infer(obs, vp, prev_bt, pm, move_sc, hists[seat_m].hist, rng, out_params=v5_p, skip_sampling=True)
                            if pm.move_type == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                                base_d = {
                                    "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                    "f_logits": (v5_p["f_keep"].detach().cpu().float() * float(v5_p["eff_scale"])).unsqueeze(0),
                                    "k_keep": int(v5_p["k_keep"]),
                                    "u_after": obs.unseen_counts[0].copy(),
                                }
                                prev_v5_0[seat_m] = dict(base_d, eps=0.0)
                                prev_v5_14[seat_m] = dict(base_d, eps=0.1102)
                            else:
                                prev_v5_0[seat_m] = prev_v5_14[seat_m] = None
                if turns_out:
                    games_out.append({"game_id": f"{opp_kind}_{sd}", "turns": turns_out})
    finally:
        v5_pol.close(); as_ens.close(); ctx.close()
    return games_out


def _summarize(tag: str, games: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [t for g in games for t in g["turns"]]
    print(f"\n=== {tag} ({len(games)} games, {len(turns)} turns, N=1024 JK) ===", flush=True)
    out = {}
    for m in MODEL_NAMES:
        jk = np.array([t["jk"][m] for t in turns], dtype=np.float64)
        fl = np.array([t["full"][m] for t in turns], dtype=np.float64)
        k5 = max(1, int(math.ceil(0.05 * fl.size)))
        cvar5 = float(np.sort(fl)[:k5].mean())
        miss2 = 100.0 * float(np.mean(fl < -2.0))
        out[m] = {"jk_bits": round(float(jk.mean()), 4), "cvar5": round(cvar5, 3), "min_bits": round(float(fl.min()), 3), "miss_lt_m2_pct": round(miss2, 2)}
        print(f"  {m:22s}: JK={jk.mean():+.4f}b | CVaR5={cvar5:+.3f}b | min={fl.min():+.3f}b | miss<-2b={miss2:4.2f}%", flush=True)
    return out


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    n_gpus = min(8, torch.cuda.device_count())
    n_prop = 1024
    ctx_mp = mp.get_context("spawn")

    sp_as_seeds = [VAL_SEED + 240000 + i for i in range(64)]
    sp_gr_seeds = [VAL_SEED + 241000 + i for i in range(64)]
    human_dir = Path("artifacts/tmp/elbbarcs/rawdata/gcg")
    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    sealed_paths = [str(human_dir / fn) for fn in sorted(g2b_rep["human_sealed_test_files"]) if (human_dir / fn).is_file()]

    print("[R18 Step 2d] Evaluating 0-param Trembling-Hand BMA (zero fitted weights/eps/lapse sims)...", flush=True)
    with ctx_mp.Pool(n_gpus) as pool:
        g_as = [g for sub in pool.map(_selfplay_worker, [(g, weights_dir, n_prop, "as10", sp_as_seeds[g::n_gpus]) for g in range(n_gpus)]) for g in sub]
        g_gr = [g for sub in pool.map(_selfplay_worker, [(g, weights_dir, n_prop, "greedy", sp_gr_seeds[g::n_gpus]) for g in range(n_gpus)]) for g in sub]
        g_hum = [g for sub in pool.map(_human_worker, [(g, weights_dir, n_prop, sealed_paths[g::n_gpus]) for g in range(n_gpus)]) for g in sub]

    s_as = _summarize("VAL_SELFPLAY_AS10L", g_as)
    s_gr = _summarize("VAL_SELFPLAY_GREEDY", g_gr)
    s_hum = _summarize("READONLY_HUMAN_68G", g_hum)

    out_p = Path("runs/r18-step2d-trembling-bma/report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "val_as10l": s_as, "val_greedy": s_gr, "readonly_human": s_hum}, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
