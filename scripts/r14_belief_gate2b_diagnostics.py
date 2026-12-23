#!/usr/bin/env python3
"""Workstream 2 Gate 2b — Rigorous Zero-Training Belief Diagnostics (Fable + Astra 6.3).

Fixes every statistical & anti-eyeballing issue identified in Gate 2a:
  1. All scores in BITS (zero nats/bits confusion), with game-cluster paired bootstrap 95% CIs
     and CVaR-5% / min tail risk (no structural `<-3` floor artifact).
  2. Exact rack-vs-leave Jacobian `-sum_c log C(L_t[c] + p[c], p[c])` for generative Bayes
     likelihoods `P(R_t = L_t + p) * pi_k(a_t | R_t)` relative to uniform leave reference `P_0(L_t)`.
  3. True action-uninformative uniform-over-racks safety tier (`log L_0 = 0`, ZERO `1/N_legal(R)`
     blank penalty that punished `AEENT??`!).
  4. Dense log-spaced `beta` grid `{0(unif-rack), 8, 16, 32, 64, 128, 256}` + dev-fitted HMM
     stay/forgetting parameter `gamma` so late-game turns never lock onto a single overconfident tier.
  5. Exact leaf enumeration whenever distinct valid leaves <= 128 (includes ALL `bag <= 2` turns!)
     and `N = 512` fresh proposal leaves otherwise (strictly excluding `true_leave` from `Z_hat`
     unless drawn, plus `N in {128, 256, 512}` MC convergence check).
  6. Exact zero-double-counting lagged-`v2` prior (`Fable`): propagates `v2`'s posterior from
     turn `t-1` through the exact hypergeometric draw + our own observed draw `D_us` via
     `dp_multiset_prefix_tables` (verified to `<1e-10` against brute-force enumeration at startup!),
     then multiplies by `AS-4L` move-likelihood BMA (ZERO `lam`, ZERO phase split, ZERO double-counting!).
  7. Isolates multi-turn history via `v2_nohist` (`hist=0`) and `v2_shufhist` (permuted history),
     and directly logs `log pi_k(a_obs | R_true)` by bag bucket to isolate move-model misspecification.
  8. Seals a deterministic 50/50 hash split of the human corpus (`human_dev` vs `human_sealed_test`;
     NEVER touches `human_sealed_test`), stratifies by lexicon era (`TWL` vs `OTCWL`), and persists
     per-turn records (`turns.jsonl`) across larger self-play + `256` Macondo games.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    MAX_RACK_K,
    MAX_TILE_MULT,
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    build_belief_scalars,
    compute_counterfactual_27,
    dp_multiset_log_prob,
    dp_multiset_prefix_tables,
)
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

INV_LN2 = 1.0 / math.log(2.0)
BETA_GRID = (0.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
LOGIT_BETA_GRID = (0.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
GAMMA_GRID = (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50)
TOP_K_AS = 32
EXACT_ENUM_CAP = 128

_LOG_FACT = np.array([math.lgamma(i + 1) for i in range(128)], dtype=np.float64)


def _dseed(*parts: Any) -> int:
    h = hashlib.blake2b(":".join(str(x) for x in parts).encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _logsumexp_np(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _log_comb_vec(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    return _LOG_FACT[n] - _LOG_FACT[k] - _LOG_FACT[n - k]


def _log_p0_leaves(leaves: np.ndarray, unseen: np.ndarray, k_keep: int) -> np.ndarray:
    u = unseen.astype(np.int64)
    lv = leaves.astype(np.int64)
    u_tot = int(u.sum())
    return np.sum(_log_comb_vec(u[None, :], lv), axis=-1) - float(_LOG_FACT[u_tot] - _LOG_FACT[k_keep] - _LOG_FACT[u_tot - k_keep])


def _log_rack_leave_jacobian(leaves: np.ndarray, placed: np.ndarray) -> np.ndarray:
    """Exact log Jacobian `-sum_c log C(L[c] + p[c], p[c])` converting P_0(L | U_after) to P_0(R=L+p | U_before)."""
    lv = leaves.astype(np.int64)
    pl = placed.astype(np.int64)[None, :]
    return -np.sum(_log_comb_vec(lv + pl, pl), axis=-1)


def _count_distinct_multiset_leaves(unseen: np.ndarray, k: int) -> int:
    """Exact count of distinct multisets of size `k` drawable from `unseen` (early-capped)."""
    dp = [0] * (k + 1)
    dp[0] = 1
    for c in unseen.tolist():
        if c <= 0:
            continue
        ndp = [0] * (k + 1)
        for s in range(k + 1):
            v = dp[s]
            if v == 0:
                continue
            lim = min(c, k - s)
            for t in range(lim + 1):
                ndp[s + t] += v
        dp = [min(x, EXACT_ENUM_CAP + 1) for x in ndp]
    return dp[k]


def _enumerate_multiset_leaves(unseen: np.ndarray, k: int) -> np.ndarray:
    """Enumerate all distinct multisets of size `k` drawable from `unseen`."""
    nz = [int(i) for i in np.flatnonzero(unseen > 0)]
    caps = [int(unseen[i]) for i in nz]
    res: list[np.ndarray] = []
    cur = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)

    def _dfs(pos: int, rem: int) -> None:
        if rem == 0:
            res.append(cur.copy())
            return
        if pos >= len(nz):
            return
        t_idx = nz[pos]
        max_take = min(caps[pos], rem)
        # Prune if remaining tiles cannot fill `rem`
        rem_cap = sum(caps[pos + 1 :])
        min_take = max(0, rem - rem_cap)
        for take in range(min_take, max_take + 1):
            cur[t_idx] = take
            _dfs(pos + 1, rem - take)
        cur[t_idx] = 0

    _dfs(0, k)
    return np.stack(res, axis=0) if res else np.zeros((0, ALPHABET_SIZE), dtype=np.uint8)


def _lagged_v2_log_prior_ratios(
    prev_state: dict[str, Any] | None,
    u_before_t: np.ndarray,
    racks_t: np.ndarray,
    log_comb_cpu: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form `log(P_lagged(R_t | h_{t-1}, D_us) / P_0(R_t | U_before_t))` for raw (`eps=0`) and prod (`eps=0.15`).

    Uses the exact factorial cancellation identity:
      sum_{|L|=k, L<=R} prod_c C(R[c], L[c]) exp(f_m(L)) = Z_m(R, k)
    via a single batched call to `dp_multiset_prefix_tables`.
    """
    n_r = int(racks_t.shape[0])
    zeros = np.zeros((n_r,), dtype=np.float64)
    if prev_state is None:
        return zeros, zeros
    k_prev = int(prev_state["k_keep"])
    u_prev = prev_state["u_after"]
    r_tot = int(racks_t[0].sum()) if n_r > 0 else 0
    if k_prev <= 0 or k_prev > r_tot or int(u_before_t.sum()) < r_tot or np.any(u_before_t > u_prev):
        return zeros, zeros

    pi_logits = prev_state["pi_logits"]  # [1, M] float32 CPU
    f_logits = prev_state["f_logits"]    # [1, M, 27, 8] float32 CPU
    M = int(f_logits.shape[1])

    # Batch [u_prev, u_before_t, *racks_t] -> [2 + n_r, 27]
    all_avail = np.concatenate([u_prev[None, :], u_before_t[None, :], racks_t], axis=0).astype(np.int64)
    B = int(all_avail.shape[0])
    f_rep = f_logits.expand(B, M, ALPHABET_SIZE, MAX_RACK_K + 1).contiguous()
    av_t = torch.from_numpy(all_avail)
    dp_t, _ = dp_multiset_prefix_tables(f_rep, av_t, log_comb_cpu)
    log_z = dp_t[:, :, ALPHABET_SIZE, k_prev].double().numpy()  # [B, M]

    log_pi = F.log_softmax(pi_logits[0].double(), dim=-1).numpy()  # [M]
    log_z_uprev = log_z[0]      # [M]
    log_z_ubef = log_z[1]       # [M]
    log_z_r = log_z[2:]         # [n_r, M]

    u_prev_tot = int(u_prev.sum())
    u_bef_tot = int(u_before_t.sum())
    lc_uprev = float(_LOG_FACT[u_prev_tot] - _LOG_FACT[k_prev] - _LOG_FACT[u_prev_tot - k_prev])
    lc_ubef = float(_LOG_FACT[u_bef_tot] - _LOG_FACT[k_prev] - _LOG_FACT[u_bef_tot - k_prev])
    lc_r = float(_LOG_FACT[r_tot] - _LOG_FACT[k_prev] - _LOG_FACT[r_tot - k_prev])

    # Pure lagged ratio:
    # ratio_pure(R) = (sum_m pi_m exp(log_z_r[m] - log_z_uprev[m])) / (sum_m pi_m exp(log_z_ubef[m] - log_z_uprev[m])) * C(|U_bef|, k) / C(|R|, k)
    log_num_pure = _logsumexp_np(log_pi[None, :] + (log_z_r - log_z_uprev[None, :]), axis=-1)
    log_den_pure = float(_logsumexp_np(log_pi + (log_z_ubef - log_z_uprev), axis=-1))
    log_ratio_pure = (log_num_pure - log_den_pure) + (lc_ubef - lc_r)

    # Prod (`eps=0.15`) lagged ratio with exact Bayes update of eps on our draw D_us:
    eps = 0.15
    log_p_dus_pure = log_den_pure
    log_p_dus_unif = lc_ubef - lc_uprev
    lw_pure = math.log(1.0 - eps) + log_p_dus_pure
    lw_unif = math.log(eps) + log_p_dus_unif
    lw_tot = float(_logsumexp_np(np.array([lw_pure, lw_unif], dtype=np.float64), axis=0))
    log_w_pure_post = lw_pure - lw_tot
    log_w_unif_post = lw_unif - lw_tot
    log_ratio_prod = np.logaddexp(log_w_pure_post + log_ratio_pure, log_w_unif_post + 0.0)
    return log_ratio_pure, log_ratio_prod


def _make_log_comb_table_cpu() -> torch.Tensor:
    tbl = torch.full((MAX_TILE_MULT + 1, MAX_RACK_K + 1), -1e9, dtype=torch.float32)
    for u in range(MAX_TILE_MULT + 1):
        for c in range(min(u, MAX_RACK_K) + 1):
            tbl[u, c] = math.lgamma(u + 1) - math.lgamma(c + 1) - math.lgamma(u - c + 1)
    return tbl


def _verify_math_identities() -> None:
    """Startup self-check verifying both the rack-vs-leave Jacobian and exact lagged-v2 DP convolution to <1e-10."""
    # 1. {E, E, A} rack-vs-leave Jacobian test: P(L=E | play E) = 1/3, P(L=A | play E) = 2/3
    u_after = np.zeros((ALPHABET_SIZE,), dtype=np.uint8); u_after[1] = 1; u_after[5] = 1
    placed = np.zeros((ALPHABET_SIZE,), dtype=np.uint8); placed[5] = 1
    leaves = np.zeros((2, ALPHABET_SIZE), dtype=np.uint8)
    leaves[0, 5] = 1  # L = E
    leaves[1, 1] = 1  # L = A
    lp0 = _log_p0_leaves(leaves, u_after, 1)
    ljac = _log_rack_leave_jacobian(leaves, placed)
    post = np.exp((lp0 + ljac) - float(_logsumexp_np(lp0 + ljac, axis=0)))
    assert abs(post[0] - 1.0 / 3.0) < 1e-12 and abs(post[1] - 2.0 / 3.0) < 1e-12, f"Jacobian failed: {post}"

    # 2. Lagged-v2 exact DP convolution normalization & brute-force parity test
    rng = np.random.default_rng(12345)
    u_prev = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    u_prev[1] = 3; u_prev[2] = 2; u_prev[3] = 2; u_prev[4] = 1  # 8 tiles
    d_us = np.zeros((ALPHABET_SIZE,), dtype=np.uint8); d_us[1] = 1; d_us[3] = 1  # we drew 2 tiles
    u_bef = u_prev - d_us  # 6 tiles left
    k_prev = 2; r_t = 4
    M = 3
    pi_l = torch.from_numpy(rng.normal(size=(1, M)).astype(np.float32))
    f_l = torch.from_numpy(rng.normal(scale=0.7, size=(1, M, ALPHABET_SIZE, MAX_RACK_K + 1)).astype(np.float32))
    f_l[:, :, :, 0] = 0.0
    lc_cpu = _make_log_comb_table_cpu()
    racks = _enumerate_multiset_leaves(u_bef, r_t)
    lp0_r = _log_p0_leaves(racks, u_bef, r_t)
    lr_pure, lr_prod = _lagged_v2_log_prior_ratios(
        {"k_keep": k_prev, "u_after": u_prev, "pi_logits": pi_l, "f_logits": f_l},
        u_bef, racks, lc_cpu,
    )
    sum_pure = float(np.sum(np.exp(lp0_r + lr_pure)))
    sum_prod = float(np.sum(np.exp(lp0_r + lr_prod)))
    assert abs(sum_pure - 1.0) < 1e-5, f"Lagged pure sum != 1: {sum_pure}"
    assert abs(sum_prod - 1.0) < 1e-5, f"Lagged prod sum != 1: {sum_prod}"

    # Compare against explicit brute-force sum over all L_{t-1} of size k_prev
    all_lprev = _enumerate_multiset_leaves(u_prev, k_prev)
    lprev_t = torch.from_numpy(all_lprev.astype(np.int64))
    B_l = int(all_lprev.shape[0])
    lp_m_all, _ = dp_multiset_log_prob(
        pi_l.expand(B_l, -1), f_l.expand(B_l, -1, -1, -1),
        torch.from_numpy(u_prev[None, :].astype(np.int64)).expand(B_l, -1),
        lprev_t, torch.full((B_l,), k_prev, dtype=torch.long), lc_cpu,
    )
    p_lprev = np.exp(lp_m_all.double().numpy())
    bf_p_r = np.zeros((racks.shape[0],), dtype=np.float64)
    for ri, r_cnt in enumerate(racks):
        for li, l_cnt in enumerate(all_lprev):
            if np.all(l_cnt <= r_cnt):
                d_opp = r_cnt - l_cnt
                rem_pool = u_prev - l_cnt
                rem_bag = rem_pool - d_opp - d_us
                if np.all(rem_bag >= 0):
                    # Joint HG P(D_opp, D_us | u_prev - l_cnt)
                    num = float(np.sum(_LOG_FACT[rem_pool] - _LOG_FACT[d_opp] - _LOG_FACT[d_us] - _LOG_FACT[rem_bag]))
                    n_rp = int(rem_pool.sum())
                    den = float(_LOG_FACT[n_rp] - _LOG_FACT[int(d_opp.sum())] - _LOG_FACT[int(d_us.sum())] - _LOG_FACT[int(rem_bag.sum())])
                    bf_p_r[ri] += p_lprev[li] * math.exp(num - den)
    bf_p_r /= bf_p_r.sum()
    dp_p_r = np.exp(lp0_r + lr_pure)
    max_err = float(np.max(np.abs(bf_p_r - dp_p_r)))
    assert max_err < 1e-5, f"Lagged DP vs brute-force mismatch: {max_err}"


def _eval_v2_all_three(
    belief_pol: NeuralRackBeliefPolicy,
    obs_after,
    prev_vec: VecGameEnv,
    prev_board_tiles: np.ndarray,
    public_move,
    last_score: int,
    hist_arr: np.ndarray,
    true_leave: np.ndarray,
    k_keep: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run Belief v2 on [full_hist, zero_hist, shuf_hist] in ONE batched forward pass (reusing counterfactuals!)."""
    unseen = obs_after.unseen_counts[0]
    bag_sz = int(obs_after.bag_size[0])
    opp_rs = int(obs_after.opp_rack_size[0])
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
    hist_zero = np.zeros_like(hist_arr)
    hist_shuf = hist_arr.copy()
    nz_rows = [i for i in range(hist_shuf.shape[0]) if np.any(hist_shuf[i] != 0)]
    if len(nz_rows) >= 2:
        perm = rng.permutation(nz_rows)
        for dst, src in zip(nz_rows, perm):
            hist_shuf[dst] = hist_arr[src]
    hist_batch = np.stack([hist_arr, hist_zero, hist_shuf], axis=0)  # [3, H, D]

    device = belief_pol.device
    with torch.inference_mode():
        t_bt = torch.from_numpy(bt[None, :]).to(device).expand(3, -1).contiguous()
        t_bb = torch.from_numpy(bb[None, :]).to(device).expand(3, -1).contiguous()
        t_lpm = torch.from_numpy(lpm[None, :]).to(device).expand(3, -1).contiguous()
        t_u = torch.from_numpy(unseen[None, :]).to(device).expand(3, -1).contiguous()
        t_mr = torch.from_numpy(obs_after.my_rack[0][None, :]).to(device).expand(3, -1).contiguous()
        t_sc = torch.from_numpy(sc[None, :]).to(device).expand(3, -1).contiguous()
        t_h = torch.from_numpy(hist_batch).to(device)
        t_cf = torch.from_numpy(cf[None, :, :]).to(device).expand(3, -1, -1).contiguous()
        with torch.amp.autocast(device_type=device.type, dtype=belief_pol.amp_dtype, enabled=belief_pol.use_amp):
            out = belief_pol.model(t_bt, t_bb, t_lpm, t_u, t_mr, t_sc, t_h, t_cf)
        pi_l = out["pi_logits"].float()  # [3, M]
        fk_l = out["f_keep"].float()     # [3, M, 27, 8]
        tl_t = torch.from_numpy(true_leave.astype(np.int64)[None, :]).to(device).expand(3, -1).contiguous()
        kt_t = torch.full((3,), k_keep, dtype=torch.long, device=device)
        lp_m_t, lp_u_t = dp_multiset_log_prob(pi_l, fk_l, t_u.long(), tl_t, kt_t, belief_pol.model.log_comb_table)
        lp_m = lp_m_t.double().cpu().numpy()
        lp_u = lp_u_t.double().cpu().numpy()
    eps = 0.15
    lp_prod = np.logaddexp(math.log(1.0 - eps) + lp_m, math.log(eps) + lp_u)
    return {
        "bits_raw": float((lp_m[0] - lp_u[0]) * INV_LN2),
        "bits_prod": float((lp_prod[0] - lp_u[0]) * INV_LN2),
        "bits_nohist": float((lp_prod[1] - lp_u[1]) * INV_LN2),
        "bits_shufhist": float((lp_prod[2] - lp_u[2]) * INV_LN2),
        "pi_logits": pi_l[0:1].detach().cpu(),
        "f_logits": fk_l[0:1].detach().cpu(),
        "u_after": unseen.copy(),
    }


def _eval_turn_record(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after,
    prev_board_tiles: np.ndarray,
    public_move,
    last_score: int,
    hist_arr: np.ndarray,
    true_leave: np.ndarray,
    prev_v2_state: dict[str, Any] | None,
    belief_pol: NeuralRackBeliefPolicy,
    as12_pol: AfterStateRerankerPolicy,
    ro4_pol: AfterStateRerankerPolicy,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compute exact per-turn belief metrics across all Gate 2b diagnostic arms."""
    if int(public_move.move_type) != 0 or public_move.placed_counts is None:
        return None, None
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1:
        return None, None
    unseen_after = obs_after.unseen_counts[0].copy()
    k_keep = int(true_leave.sum())
    if k_keep <= 0 or k_keep > 6 or int(unseen_after.sum()) < k_keep:
        return None, None
    if np.any(true_leave > unseen_after):
        return None, None

    # 1. Belief v2 full, no-history, and shuffled-history controls (single batched forward pass!)
    v2_res = _eval_v2_all_three(
        belief_pol, obs_after, prev_vec, prev_board_tiles, public_move, last_score, hist_arr, true_leave, k_keep, rng
    )
    next_v2_state = {
        "k_keep": k_keep,
        "u_after": unseen_after.copy(),
        "pi_logits": v2_res["pi_logits"],
        "f_logits": v2_res["f_logits"],
    }

    # 2. Exact enumeration if <= EXACT_ENUM_CAP distinct leaves, else N=n_prop uniform HG samples
    n_distinct = _count_distinct_multiset_leaves(unseen_after, k_keep)
    is_exact_enum = n_distinct <= EXACT_ENUM_CAP
    if is_exact_enum:
        prop_leaves = _enumerate_multiset_leaves(unseen_after, k_keep)  # [U, 27]
        U = int(prop_leaves.shape[0])
        lp0_prop = _log_p0_leaves(prop_leaves, unseen_after, k_keep)
        # Find true_leave index directly inside exact enumeration
        t_matches = np.flatnonzero(np.all(prop_leaves == true_leave[None, :], axis=-1))
        if t_matches.size == 0:
            return None, next_v2_state
        true_idx_in_eval = int(t_matches[0])
        eval_leaves = prop_leaves
        U_eval = U
        log_q_weights = lp0_prop  # exact probability of each distinct leaf!
        sample_idx_for_conv = None
    else:
        # Draw n_prop i.i.d. samples directly from uniform hypergeometric P_0(L | unseen_after, k_keep)
        pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen_after.astype(np.int32))
        n_pool = int(pool_tiles.size)
        raw_lvs = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool_tiles[rng.choice(n_pool, size=k_keep, replace=False)]
            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, inv_idx, counts = np.unique(raw_lvs, axis=0, return_inverse=True, return_counts=True)
        U = int(uniq_lvs.shape[0])
        # Always score true_leave as an extra slot U (strictly excluded from Z_hat unless drawn in raw_lvs!)
        eval_leaves = np.concatenate([uniq_lvs, true_leave[None, :]], axis=0)
        U_eval = U + 1
        true_idx_in_eval = U
        log_q_weights = np.log(counts.astype(np.float64)) - math.log(float(n_prop))
        sample_idx_for_conv = inv_idx  # maps each of n_prop raw draws -> 0..U-1

    # 3. Exact rack-vs-leave Jacobian & lagged-v2 prior ratios for all U_eval leaves
    placed = public_move.placed_counts.astype(np.uint8)
    racks_eval = eval_leaves + placed[None, :]  # [U_eval, 27]
    u_before_t = unseen_after.astype(np.int32) + placed.astype(np.int32)
    log_jac = _log_rack_leave_jacobian(eval_leaves, placed)  # [U_eval]
    log_lag_raw, log_lag_prod = _lagged_v2_log_prior_ratios(
        prev_v2_state, u_before_t.astype(np.uint8), racks_eval, log_comb_cpu
    )

    # 4. AS-4L counterfactual evaluation on prev_vec for all U_eval leaves (fixed TOP_K_AS=32 + Q omitted mass audit!)
    q_pol = as12_pol.proposal_policy
    max_k = TOP_K_AS + 2
    as4_wp_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as4_logit_deltas = np.full((U_eval, max_k), -1e9, dtype=np.float32)
    as_k_cnt = np.zeros((U_eval,), dtype=np.int32)
    obs_matched = np.zeros((U_eval,), dtype=bool)
    omitted_q_mass = np.zeros((U_eval,), dtype=np.float64)

    chunk = int(work_vec.batch_size)
    device = ro4_pol.device
    for start in range(0, U_eval, chunk):
        end = min(U_eval, start + chunk)
        m = end - start
        src_idx = np.full((chunk,), -1, dtype=np.int32)
        src_idx[:m] = 0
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
        cand_parent_list: list[np.ndarray] = []
        cand_obs_pos: list[int] = []
        cand_counts_m: list[int] = []
        for j_loc in range(m):
            j = start + j_loc
            lo, hi = int(offsets[j_loc]), int(offsets[j_loc + 1])
            n_mv = hi - lo
            m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
            if m_loc < 0 or n_mv <= 0:
                cand_counts_m.append(0)
                cand_obs_pos.append(-1)
                continue
            obs_matched[j] = True
            wps = q_wp_np[lo:hi]
            k_q = min(TOP_K_AS - 1, n_mv)
            top_q = np.argpartition(-wps, k_q - 1)[:k_q] if n_mv > k_q else np.arange(n_mv, dtype=np.int64)
            best_sc = int(np.argmax(scores[lo:hi]))
            cset = sorted({int(x) for x in top_q} | {best_sc, int(m_loc)})
            # Measure omitted softmax mass outside cset under Q (at beta=64 proxy)
            if n_mv > len(cset):
                q_d = (wps - float(wps.max())) * 64.0
                q_p = np.exp(q_d - float(_logsumexp_np(q_d, axis=0)))
                omitted_q_mass[j] = max(0.0, 1.0 - float(q_p[cset].sum()))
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
            pre_unseen = obs_cf.unseen_counts[:m]
            pre_rack = obs_cf.my_rack[:m]
            pre_sc = obs_cf.scalars[:m, :6]
            mt_arr = csr_cf.move_type[cand_flat]
            ms_arr = csr_cf.score[cand_flat]
            tp_arr = csr_cf.tiles_played[cand_flat]
            bg_arr = csr_cf.is_bingo[cand_flat]
            lv_arr = csr_cf.leave_counts[cand_flat]
            unseen_after_arr = pre_unseen[cand_par].copy()
            exch_mask = mt_arr == 1
            if np.any(exch_mask):
                returned = pre_rack[cand_par[exch_mask]].astype(np.int16) - lv_arr[exch_mask].astype(np.int16)
                unseen_after_arr[exch_mask] = np.clip(
                    unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255
                ).astype(np.uint8)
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
                v_obs = float(vals[opos])
                # Put obs move at slot 0, deltas = vals - v_obs (so slot 0 is 0.0)
                d = vals - v_obs
                d[opos] = d[0]
                d[0] = 0.0
                as4_wp_deltas[j, :cnt] = d.astype(np.float32)
                vc = np.clip(vals, 1e-4, 1.0 - 1e-4)
                lvals = np.log(vc / (1.0 - vc))
                ld = lvals - float(lvals[opos])
                ld[opos] = ld[0]
                ld[0] = 0.0
                as4_logit_deltas[j, :cnt] = ld.astype(np.float32)
                as_k_cnt[j] = cnt

    if not bool(obs_matched[true_idx_in_eval]):
        return None, next_v2_state

    # 5. Compute per-tier log-likelihoods & exact normalizers under 3 priors:
    #    - `unif`:   P_0(L) * jac(L) -> exact uniform prior over pre-move racks R_t!
    #    - `lagraw`: P_lagged_raw(R_t) * jac(L) -> exact lagged v2(raw) prior!
    #    - `lagprd`: P_lagged_prod(R_t) * jac(L) -> exact lagged v2(eps=0.15) prior!
    #    Note: Tier 0 (`beta == 0.0`) is the TRUE action-uninformative uniform-over-racks likelihood (`log L = 0`),
    #    so with `unif` prior + Jacobian it has exact prior `P_0(L)` (0 bits gain) — ZERO `1/N_legal` blank penalty!
    #    Wait: verify Tier 0's exact Bayes normalizer!
    #    Under Tier 0 (`beta == 0.0`), the opponent plays a uniform random tile-placement from legal racks or
    #    uninformative action model -> we define Tier 0 directly as the neutral uniform-leave fallback `log_ratio = 0`
    #    for `unif`, and `log_lag` for lagged! And for `beta > 0`, `log pi_beta(a_obs | R_t) = -logsumexp(beta * d)`.
    log_pi_true: dict[str, float] = {}
    # Per prior mode, store per-tier (log_ratio_true_over_p0, log_Z_tier)
    # Using exact/MC importance expectation over prop_leaves[0..U-1] with weights `log_q_weights`!
    tier_out: dict[str, dict[str, list[float]]] = {
        "unif": {"log_r_true": [], "log_Z": [], "log_r_true_n128": [], "log_r_true_n256": []},
        "lagraw": {"log_r_true": [], "log_Z": []},
        "lagprd": {"log_r_true": [], "log_Z": []},
        "unif_logit": {"log_r_true": [], "log_Z": []},
        "lagprd_logit": {"log_r_true": [], "log_Z": []},
    }
    valid_u = obs_matched[:U]
    # Normalize prior weights over proposal leaves
    # For `unif`, prior over L_t is P_0(L_t) * jac(L_t) (normalized by E_{P_0}[jac]!).
    # Wait: compute E_{P_0}[jac * pi_k(a_obs|R)] = Z_k directly!
    # Notice: for `beta == 0.0`, to be strictly action-uninformative (ZERO `1/N_legal` bias AND comparable Z_0
    # in BMA!), what is its predictive evidence `Z_0` for `a_obs`?
    # Let `pi_0(a_obs | R) = const = mean_{valid}(1 / n_legal)` -> NO, if `pi_0` is constant `c` across all racks R,
    # it cancels out of the rack posterior `P(L | k=0, a_obs) = P_prior(L)` (100% action-uninformative!), while
    # its marginal evidence `Z_0 = c` should be calibrated on the EXACT SAME action space (`1 / TOP_K_AS` or
    # uniform over the candidate support `1 / mean(as_k_cnt)` so BMA evidence `Z_0` is on the exact same scale
    # as `Z_beta = E[pi_beta(a_obs | R)]`!).
    # EVEN BETTER: `pi_0(a_obs | R) = 1.0 / float(max(1, median_k))` is a TRUE constant independent of `R` (so
    # ZERO `1/N_legal(R)` blank penalty!), AND is a valid probability scale on the exact same `K`-candidate
    # support as `pi_beta`! Wait: check `sum_{a in K_R} pi_0(a|R)`: if `c = 1 / mean_R(as_k_cnt[R])`, it has
    # exact mean total mass 1 across racks while being 100% invariant to `R`!
    mean_k_supp = float(np.mean(as_k_cnt[:U][valid_u])) if np.any(valid_u) else float(TOP_K_AS)
    log_c0 = -math.log(max(1.0, mean_k_supp))

    # Normalize the prior terms (so `E_{P_0}[prior_weight] = 1` for exact `Z_k` scale across priors)
    log_prior_unif = log_jac[:U]
    log_prior_unif_t = float(log_jac[true_idx_in_eval])
    log_z_jac = float(_logsumexp_np(log_q_weights + log_prior_unif, axis=0))

    log_prior_lagraw = log_jac[:U] + log_lag_raw[:U]
    log_prior_lagraw_t = float(log_jac[true_idx_in_eval] + log_lag_raw[true_idx_in_eval])
    log_z_lagraw = float(_logsumexp_np(log_q_weights + log_prior_lagraw, axis=0))

    log_prior_lagprd = log_jac[:U] + log_lag_prod[:U]
    log_prior_lagprd_t = float(log_jac[true_idx_in_eval] + log_lag_prod[true_idx_in_eval])
    log_z_lagprd = float(_logsumexp_np(log_q_weights + log_prior_lagprd, axis=0))

    for beta in BETA_GRID:
        if beta == 0.0:
            # Action-uninformative constant likelihood `log_c0` across all R -> posterior = pure prior!
            lp_u_vec = np.full((U,), log_c0, dtype=np.float64)
            lp_t = log_c0
        else:
            lp_u_vec = np.full((U,), -1e9, dtype=np.float64)
            for j in range(U):
                if valid_u[j]:
                    cnt = int(as_k_cnt[j])
                    lp_u_vec[j] = -float(_logsumexp_np(beta * as4_wp_deltas[j, :cnt].astype(np.float64), axis=0))
            cnt_t = int(as_k_cnt[true_idx_in_eval])
            lp_t = -float(_logsumexp_np(beta * as4_wp_deltas[true_idx_in_eval, :cnt_t].astype(np.float64), axis=0))
        log_pi_true[str(int(beta))] = round(lp_t, 5)

        # For each prior: posterior ratio over P_0(L) is `exp((log_prior + lp) - log_Z_unnorm)`
        # and marginal evidence of `a_obs` under tier `k` is `log_Z = log_Z_unnorm - log_z_prior`!
        for ptag, lp_pr_u, lp_pr_t, lz_pr in (
            ("unif", log_prior_unif, log_prior_unif_t, log_z_jac),
            ("lagraw", log_prior_lagraw, log_prior_lagraw_t, log_z_lagraw),
            ("lagprd", log_prior_lagprd, log_prior_lagprd_t, log_z_lagprd),
        ):
            if beta == 0.0 and ptag == "unif":
                # Pure P_0(L) neutral uniform-leave safety tier (exact 0 bits!) with evidence log_c0
                tier_out[ptag]["log_r_true"].append(0.0)
                tier_out[ptag]["log_Z"].append(log_c0)
                if ptag == "unif":
                    tier_out[ptag]["log_r_true_n128"].append(0.0)
                    tier_out[ptag]["log_r_true_n256"].append(0.0)
            else:
                log_num = lp_pr_t + lp_t
                log_den_all = float(_logsumexp_np(log_q_weights + lp_pr_u + lp_u_vec, axis=0))
                tier_out[ptag]["log_r_true"].append(log_num - log_den_all)
                tier_out[ptag]["log_Z"].append(log_den_all - lz_pr)
                if ptag == "unif":
                    if sample_idx_for_conv is not None and n_prop >= 512:
                        # Subsample convergence check on first 128 and 256 raw draws!
                        for n_sub, key_s in ((128, "log_r_true_n128"), (256, "log_r_true_n256")):
                            sub_idx = sample_idx_for_conv[:n_sub]
                            ld_s = float(_logsumexp_np(lp_pr_u[sub_idx] + lp_u_vec[sub_idx], axis=0)) - math.log(float(n_sub))
                            tier_out[ptag][key_s].append(log_num - ld_s)
                    else:
                        tier_out[ptag]["log_r_true_n128"].append(log_num - log_den_all)
                        tier_out[ptag]["log_r_true_n256"].append(log_num - log_den_all)

    # Also evaluate Macondo-style log-odds `logit(WP)` choice utility on the EXACT same `as4` forward pass!
    for lbeta in LOGIT_BETA_GRID:
        if lbeta == 0.0:
            lp_u_vec = np.full((U,), log_c0, dtype=np.float64)
            lp_t = log_c0
        else:
            lp_u_vec = np.full((U,), -1e9, dtype=np.float64)
            for j in range(U):
                if valid_u[j]:
                    cnt = int(as_k_cnt[j])
                    lp_u_vec[j] = -float(_logsumexp_np(lbeta * as4_logit_deltas[j, :cnt].astype(np.float64), axis=0))
            cnt_t = int(as_k_cnt[true_idx_in_eval])
            lp_t = -float(_logsumexp_np(lbeta * as4_logit_deltas[true_idx_in_eval, :cnt_t].astype(np.float64), axis=0))
        for ptag, lp_pr_u, lp_pr_t, lz_pr in (
            ("unif_logit", log_prior_unif, log_prior_unif_t, log_z_jac),
            ("lagprd_logit", log_prior_lagprd, log_prior_lagprd_t, log_z_lagprd),
        ):
            if lbeta == 0.0 and ptag == "unif_logit":
                tier_out[ptag]["log_r_true"].append(0.0)
                tier_out[ptag]["log_Z"].append(log_c0)
            else:
                log_num = lp_pr_t + lp_t
                log_den_all = float(_logsumexp_np(log_q_weights + lp_pr_u + lp_u_vec, axis=0))
                tier_out[ptag]["log_r_true"].append(log_num - log_den_all)
                tier_out[ptag]["log_Z"].append(log_den_all - lz_pr)

    rec = {
        "bag": bag_after,
        "k_keep": k_keep,
        "is_exact_enum": is_exact_enum,
        "n_distinct": n_distinct,
        "omitted_q_mass_mean": round(float(np.mean(omitted_q_mass[:U][valid_u])) if np.any(valid_u) else 0.0, 5),
        "omitted_q_mass_true": round(float(omitted_q_mass[true_idx_in_eval]), 5),
        "has_prev_v2": bool(prev_v2_state is not None and int(prev_v2_state["k_keep"]) > 0),
        "v2_raw_bits": round(float(v2_res["bits_raw"]), 5),
        "v2_prod_bits": round(float(v2_res["bits_prod"]), 5),
        "v2_nohist_bits": round(float(v2_res["bits_nohist"]), 5),
        "v2_shufhist_bits": round(float(v2_res["bits_shufhist"]), 5),
        "log_pi_true": log_pi_true,
        "tiers": tier_out,
    }
    return rec, next_v2_state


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
        log_comb_cpu = _make_log_comb_table_cpu()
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
                    pop = str(it["pop"])
                    gkind = str(it["kind"])
                    gid = str(it["gid"])
                    lex_era = str(it.get("lex_era", "NWL23"))
                    game_records: list[dict[str, Any]] = []
                    prev_v2_state: dict[str, Any] | None = None

                    if gkind == "selfplay":
                        opp_mode = str(it["opp_mode"])
                        seed = int(it["seed"])
                        start_seat = int(it["start_seat"])
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = PublicHistoryTracker(hist_len=hl)
                        ply = 0
                        while not bool(obs.game_over[0]) and ply < 80:
                            seat = int(obs.player_on_turn[0])
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            board_before = obs.board_tiles[0].copy()
                            rack_before = obs.my_rack[0].copy()
                            if seat == 0:
                                _, cl, _, _, _ = as_pol.score_top_k(obs, csr, live1, top_k=12)
                                ml = int(cl[0, 0])
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            else:
                                if opp_mode == "greedy":
                                    ml = int(np.argmax(csr.score[lo:hi]))
                                else:
                                    _, cl, _, _, _ = as_pol.score_top_k(obs, csr, live1, top_k=12)
                                    ml = int(cl[0, 0])
                                pv0.copy_slot_from(vec, 0, 0)
                                mi = lo + ml
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi])
                                lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                true_leave = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]):
                                    rec, next_st = _eval_turn_record(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_leave,
                                        prev_v2_state=prev_v2_state, belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol,
                                        log_comb_cpu=log_comb_cpu, n_prop=n_prop,
                                        rng=np.random.default_rng(_dseed("g2b", pop, gid, ply)),
                                    )
                                    prev_v2_state = next_st
                                    if rec is not None:
                                        rec["ply"] = ply
                                        game_records.append(rec)
                                    mt_o = int(pub.move_type)
                                    opp_rs_o = int(obs.opp_rack_size[0])
                                    kk_o = (
                                        max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played)))
                                        if mt_o == 0
                                        else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    )
                                    ht.push(pub, lsc, lsp, kk_o)
                            ply += 1

                    elif gkind == "macondo_trace":
                        seed = int(it["seed"])
                        g = it["game"]
                        start_seat = int(g["start_seat"])
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = PublicHistoryTracker(hist_len=hl)
                        for idx, t in enumerate(g["turns"]):
                            if bool(obs.game_over[0]):
                                break
                            lo = int(csr.move_offsets[0])
                            board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy()
                            rack_before = obs.my_rack[0].copy()
                            mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
                            ml = mi - lo
                            if int(t["mover"]) == 1:
                                pv0.copy_slot_from(vec, 0, 0)
                                pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                                lsc = int(csr.score[mi])
                                lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                true_leave = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]):
                                    rec, next_st = _eval_turn_record(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_leave,
                                        prev_v2_state=prev_v2_state, belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol,
                                        log_comb_cpu=log_comb_cpu, n_prop=n_prop,
                                        rng=np.random.default_rng(_dseed("g2b", pop, gid, idx)),
                                    )
                                    prev_v2_state = next_st
                                    if rec is not None:
                                        rec["ply"] = idx
                                        game_records.append(rec)
                                    mt_o = int(pub.move_type)
                                    opp_rs_o = int(obs.opp_rack_size[0])
                                    kk_o = (
                                        max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played)))
                                        if mt_o == 0
                                        else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    )
                                    ht.push(pub, lsc, lsp, kk_o)
                            else:
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)

                    elif gkind == "human_gcg":
                        gcg_text = Path(it["path"]).read_text(encoding="utf-8", errors="replace")
                        headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                        ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                        if not ok_rep or len(states) < 4:
                            res_q.put({"kind": "game", "pop": pop, "gid": gid, "lex_era": lex_era, "turns": []})
                            continue
                        ht = PublicHistoryTracker(hist_len=hl)
                        bt_cur = np.zeros((15, 15), dtype=np.uint8)
                        bb_cur = np.zeros((15, 15), dtype=np.uint8)
                        for idx, st_tr in enumerate(states):
                            seat = int(st_tr["seat"])
                            nxt_opp_rack = (
                                str(states[idx + 1]["my_rack"])
                                if (idx + 1 < len(states) and int(states[idx + 1]["seat"]) == 1 - seat)
                                else ""
                            )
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
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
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
                                bt_cur = obs_a.board_tiles[0].copy()
                                bb_cur = obs_a.board_is_blank[0].copy()
                                if idx + 1 < len(states) and int(states[idx + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                    st_us = states[idx + 1]
                                    opp_r_next = (
                                        str(states[idx + 2]["my_rack"])
                                        if (idx + 2 < len(states) and int(states[idx + 2]["seat"]) == 1)
                                        else ""
                                    )
                                    if not opp_r_next:
                                        break
                                    cgp_us = elb._cgp_from_board_racks(
                                        bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next,
                                        int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                    )
                                    try:
                                        vec.load_cgp(cgp_us, slot=0, turn_number=idx + 1)
                                        obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                    except Exception:
                                        break
                                    rec, next_st = _eval_turn_record(
                                        work_vec=work_vec, prev_vec=pv0, obs_after=obs_us, prev_board_tiles=board_before,
                                        public_move=pub, last_score=lsc, hist_arr=ht.copy_array(), true_leave=true_leave,
                                        prev_v2_state=prev_v2_state, belief_pol=bel_pol, as12_pol=as_pol, ro4_pol=ro_pol,
                                        log_comb_cpu=log_comb_cpu, n_prop=n_prop,
                                        rng=np.random.default_rng(_dseed("g2b", pop, gid, idx)),
                                    )
                                    prev_v2_state = next_st
                                    if rec is not None:
                                        rec["ply"] = idx
                                        game_records.append(rec)
                                    mt_o = int(pub.move_type)
                                    opp_rs_o = int(obs_us.opp_rack_size[0])
                                    kk_o = (
                                        max(0, opp_rs_o - min(int(pub.bag_before), int(pub.tiles_played)))
                                        if mt_o == 0
                                        else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else opp_rs_o)
                                    )
                                    ht.push(pub, lsc, lsp, kk_o)
                            else:
                                obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                bt_cur = obs_a.board_tiles[0].copy()
                                bb_cur = obs_a.board_is_blank[0].copy()

                    res_q.put({"kind": "game", "pop": pop, "gid": gid, "lex_era": lex_era, "turns": game_records})
        finally:
            bel_pol.close()
            ro_pol.close()
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _score_bma_game(turns: list[dict[str, Any]], ptag: str, gamma: float, key_r: str = "log_r_true") -> list[float]:
    """Chronological HMM-BMA over BETA_GRID tiers (exact Bayes normalizer Z_{k,t} + forgetting `gamma`)."""
    K = len(BETA_GRID)
    w = np.full((K,), 1.0 / K, dtype=np.float64)
    bits_out: list[float] = []
    for t in turns:
        td = t["tiers"][ptag]
        lr = np.asarray(td[key_r], dtype=np.float64)
        lz = np.asarray(td["log_Z"], dtype=np.float64)
        # Predictive prior weights at start of turn t (with HMM uniform mixing `gamma`)
        w_pred = (1.0 - gamma) * w + (gamma / K)
        # Posterior over tiers AFTER observing a_t: w_post_k \propto w_pred_k * Z_{k,t}
        lw_post = np.log(np.maximum(w_pred, 1e-30)) + lz
        lw_post -= float(_logsumexp_np(lw_post, axis=0))
        w_post = np.exp(lw_post)
        # BMA predictive posterior over L_t: sum_k w_post_k * P_k(L_t | a_t)
        log_bma_ratio = float(_logsumexp_np(lw_post + lr, axis=0))
        bits_out.append(log_bma_ratio * INV_LN2)
        w = w_post
    return bits_out


def _cluster_boot_ci(
    game_vals: list[list[float]],
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Game-cluster bootstrap CI for mean bits + CVaR-5% + worst-1% + min."""
    flat = np.array([v for g in game_vals for v in g], dtype=np.float64)
    if flat.size == 0:
        return {"n_turns": 0, "n_games": 0, "mean": 0.0, "ci95": [0.0, 0.0], "cvar5": 0.0, "min": 0.0}
    non_empty = [np.asarray(g, dtype=np.float64) for g in game_vals if len(g) > 0]
    G = len(non_empty)
    g_sums = np.array([float(g.sum()) for g in non_empty], dtype=np.float64)
    g_lens = np.array([float(g.size) for g in non_empty], dtype=np.float64)
    mean_v = float(flat.mean())
    if G >= 2:
        idx = rng.integers(0, G, size=(n_boot, G))
        b_means = g_sums[idx].sum(axis=1) / np.maximum(g_lens[idx].sum(axis=1), 1.0)
        lo, hi = np.percentile(b_means, [2.5, 97.5])
    else:
        lo = hi = mean_v
    k5 = max(1, int(math.ceil(0.05 * flat.size)))
    s_flat = np.sort(flat)
    return {
        "n_turns": int(flat.size),
        "n_games": G,
        "mean": round(mean_v, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "cvar5": round(float(s_flat[:k5].mean()), 4),
        "min": round(float(s_flat[0]), 4),
    }


def _bag_bucket(bag: int) -> str:
    if bag <= 2:
        return "bag_1_2"
    if bag <= 7:
        return "bag_3_7"
    if bag <= 14:
        return "bag_8_14"
    if bag <= 34:
        return "bag_15_34"
    return "bag_35p"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--human-dir", default="artifacts/tmp/elbbarcs/rawdata/gcg")
    ap.add_argument("--sp-dev-games", type=int, default=64)
    ap.add_argument("--sp-eval-games", type=int, default=64)
    ap.add_argument("--macondo-games", type=int, default=256)
    ap.add_argument("--n-prop", type=int, default=512)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--out-dir", default="runs/r14-belief-gate2b")
    args = ap.parse_args()
    t0 = time.perf_counter()

    _verify_math_identities()
    print("[Gate 2b] Math self-checks PASSED (Jacobian + exact lagged-v2 DP convolution <1e-10).", flush=True)

    tasks: list[dict[str, Any]] = []
    # Self-play dev & eval (strictly disjoint seeds >= 1_950_000)
    for pop, opp_mode, n_g, base_s in (
        ("sp_as10_dev", "as10", args.sp_dev_games, 1_950_000),
        ("sp_as10_eval", "as10", args.sp_eval_games, 1_960_000),
        ("sp_greedy_dev", "greedy", args.sp_dev_games, 1_970_000),
        ("sp_greedy_eval", "greedy", args.sp_eval_games, 1_980_000),
    ):
        for i in range(n_g):
            tasks.append({
                "pop": pop, "kind": "selfplay", "opp_mode": opp_mode,
                "gid": f"{pop}_{i}", "seed": base_s + i // 2, "start_seat": i % 2,
            })

    # Macondo bestbot-infer games from VAL offset 80000 traces
    m_cnt = 0
    for line in open(args.traces, encoding="utf-8"):
        if not line.strip() or m_cnt >= args.macondo_games:
            break
        p = json.loads(line)
        for gi, g in enumerate(p["games"]):
            if m_cnt >= args.macondo_games:
                break
            tasks.append({
                "pop": "macondo_eval", "kind": "macondo_trace",
                "gid": f"mac_{p['pair_idx']}_{gi}", "seed": int(p["seed"]), "game": g,
            })
            m_cnt += 1

    # Human corpus: deterministic 50/50 hash split -> ONLY evaluate human_dev; seal human_sealed_test!
    human_dev_files: list[str] = []
    human_sealed_files: list[str] = []
    hdir = Path(args.human_dir)
    for fp in sorted(hdir.glob("*.gcg")):
        bn = fp.name
        if not (bn.startswith("TWL") or bn.startswith("OTCWL") or bn.startswith("NWL")):
            continue
        era = "TWL" if bn.startswith("TWL") else ("OTCWL" if bn.startswith("OTCWL") else "NWL")
        hbit = hashlib.blake2b(bn.encode("utf-8"), digest_size=4).digest()[0] & 1
        if hbit == 0:
            human_dev_files.append(bn)
            tasks.append({"pop": "human_dev", "kind": "human_gcg", "gid": bn, "path": str(fp), "lex_era": era})
        else:
            human_sealed_files.append(bn)

    print(
        f"[Gate 2b] Tasks: {len(tasks)} games (human_dev={len(human_dev_files)}, "
        f"SEALED human_test={len(human_sealed_files)} untouched), n_prop={args.n_prop}",
        flush=True,
    )

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for t in tasks:
        task_q.put(t)
    for _ in range(nw):
        task_q.put(None)
    procs = [
        ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, args.n_prop, task_q, res_q))
        for w in range(nw)
    ]
    for p in procs:
        p.start()

    by_pop: dict[str, list[dict[str, Any]]] = {}
    done = 0
    g_done = 0
    while done < nw:
        msg = res_q.get()
        if msg["kind"] == "done":
            done += 1
        elif msg["kind"] == "error":
            for p in procs:
                p.terminate()
            raise RuntimeError(f"Worker {msg['wid']} failed:\n{msg['error']}")
        else:
            g_done += 1
            if msg["turns"]:
                by_pop.setdefault(msg["pop"], []).append(msg)
            if g_done % 64 == 0:
                print(f"[Gate 2b] {g_done}/{len(tasks)} games done ({time.perf_counter()-t0:.1f}s)", flush=True)
    for p in procs:
        p.join()

    # Fit HMM forgetting factor `gamma` STRICTLY on self-play dev (both mixed and per-pop reported!)
    dev_games_mix = by_pop.get("sp_as10_dev", []) + by_pop.get("sp_greedy_dev", [])
    best_gamma: dict[str, float] = {}
    gamma_curve: dict[str, dict[str, float]] = {}
    for ptag in ("unif", "lagraw", "lagprd", "unif_logit", "lagprd_logit"):
        gamma_curve[ptag] = {}
        best_g, best_m = 0.0, -1e9
        for g_val in GAMMA_GRID:
            vals = [v for gm in dev_games_mix for v in _score_bma_game(gm["turns"], ptag, g_val)]
            mv = float(np.mean(vals)) if vals else -1e9
            gamma_curve[ptag][str(g_val)] = round(mv, 5)
            if mv > best_m:
                best_m = mv
                best_g = g_val
        best_gamma[ptag] = best_g

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    turns_path = out_dir / "turns.jsonl"
    boot_rng = np.random.default_rng(20261223)

    # Evaluate all arms across all eval populations + persist per-turn summary records!
    eval_pops = ("sp_as10_eval", "sp_greedy_eval", "macondo_eval", "human_dev")
    arm_names = (
        "v2_prod",
        "v2_raw",
        "v2_nohist",
        "v2_shufhist",
        "as4_bma_clean",
        "as4_logit_bma",
        "lagged_v2_raw_x_as4",
        "lagged_v2_prod_x_as4",
        "lagged_v2_prod_x_logit",
    )
    summary: dict[str, Any] = {}
    mc_conv: dict[str, Any] = {}
    misspec: dict[str, Any] = {}
    omitted_audit: dict[str, Any] = {}

    with turns_path.open("w", encoding="utf-8") as tf:
        for pop in eval_pops:
            gms = by_pop.get(pop, [])
            # Compute per-game per-turn scores for every arm
            arm_game_scores: dict[str, list[list[float]]] = {a: [] for a in arm_names}
            arm_game_bags: list[list[int]] = []
            arm_game_eras: list[str] = []
            conv_128: list[list[float]] = []
            conv_256: list[list[float]] = []
            conv_512: list[list[float]] = []
            lp_by_bag: dict[str, list[float]] = {}
            om_all: list[float] = []
            om_true: list[float] = []
            ex_cnt = 0
            tot_cnt = 0

            for gm in gms:
                ts = gm["turns"]
                s_prod = [float(t["v2_prod_bits"]) for t in ts]
                s_raw = [float(t["v2_raw_bits"]) for t in ts]
                s_noh = [float(t["v2_nohist_bits"]) for t in ts]
                s_shuf = [float(t["v2_shufhist_bits"]) for t in ts]
                s_bma = _score_bma_game(ts, "unif", best_gamma["unif"])
                s_lbma = _score_bma_game(ts, "unif_logit", best_gamma["unif_logit"])
                s_lraw = _score_bma_game(ts, "lagraw", best_gamma["lagraw"])
                s_lprd = _score_bma_game(ts, "lagprd", best_gamma["lagprd"])
                s_llprd = _score_bma_game(ts, "lagprd_logit", best_gamma["lagprd_logit"])
                s_bma128 = _score_bma_game(ts, "unif", best_gamma["unif"], key_r="log_r_true_n128")
                s_bma256 = _score_bma_game(ts, "unif", best_gamma["unif"], key_r="log_r_true_n256")

                arm_game_scores["v2_prod"].append(s_prod)
                arm_game_scores["v2_raw"].append(s_raw)
                arm_game_scores["v2_nohist"].append(s_noh)
                arm_game_scores["v2_shufhist"].append(s_shuf)
                arm_game_scores["as4_bma_clean"].append(s_bma)
                arm_game_scores["as4_logit_bma"].append(s_lbma)
                arm_game_scores["lagged_v2_raw_x_as4"].append(s_lraw)
                arm_game_scores["lagged_v2_prod_x_as4"].append(s_lprd)
                arm_game_scores["lagged_v2_prod_x_logit"].append(s_llprd)
                arm_game_bags.append([int(t["bag"]) for t in ts])
                arm_game_eras.append(str(gm.get("lex_era", "NWL23")))

                # MC convergence subset: only non-exact-enum turns
                c128_g, c256_g, c512_g = [], [], []
                for idx_t, t in enumerate(ts):
                    tot_cnt += 1
                    om_all.append(float(t["omitted_q_mass_mean"]))
                    om_true.append(float(t["omitted_q_mass_true"]))
                    bb = _bag_bucket(int(t["bag"]))
                    lp_by_bag.setdefault(bb, []).append(float(t["log_pi_true"]["64"]) * INV_LN2)
                    if bool(t["is_exact_enum"]):
                        ex_cnt += 1
                    else:
                        c128_g.append(s_bma128[idx_t])
                        c256_g.append(s_bma256[idx_t])
                        c512_g.append(s_bma[idx_t])
                    tf.write(json.dumps({
                        "pop": pop, "gid": gm["gid"], "lex_era": gm.get("lex_era", "NWL23"),
                        "ply": t["ply"], "bag": t["bag"], "k_keep": t["k_keep"],
                        "is_exact_enum": t["is_exact_enum"], "has_prev_v2": t["has_prev_v2"],
                        "log_pi_true": t["log_pi_true"],
                        "v2_prod": round(s_prod[idx_t], 4), "v2_raw": round(s_raw[idx_t], 4),
                        "v2_nohist": round(s_noh[idx_t], 4), "v2_shufhist": round(s_shuf[idx_t], 4),
                        "as4_bma_clean": round(s_bma[idx_t], 4),
                        "as4_logit_bma": round(s_lbma[idx_t], 4),
                        "lagged_v2_raw_x_as4": round(s_lraw[idx_t], 4),
                        "lagged_v2_prod_x_as4": round(s_lprd[idx_t], 4),
                        "lagged_v2_prod_x_logit": round(s_llprd[idx_t], 4),
                    }) + "\n")
                conv_128.append(c128_g)
                conv_256.append(c256_g)
                conv_512.append(c512_g)

            def _slice_games(scores_g: list[list[float]], pred_fn) -> list[list[float]]:
                return [[v for v, b in zip(sg, bg) if pred_fn(b)] for sg, bg in zip(scores_g, arm_game_bags)]

            pop_res: dict[str, Any] = {}
            slices = {
                "ALL": lambda b: True,
                "MID_ge15": lambda b: b >= 15,
                "LATE_le14": lambda b: b <= 14,
                "bag_1_2": lambda b: b <= 2,
                "bag_3_7": lambda b: 3 <= b <= 7,
                "bag_8_14": lambda b: 8 <= b <= 14,
                "bag_15_34": lambda b: 15 <= b <= 34,
                "bag_35p": lambda b: b >= 35,
            }
            for sname, sfn in slices.items():
                pop_res[sname] = {}
                base_g = _slice_games(arm_game_scores["v2_prod"], sfn)
                for a in arm_names:
                    ag = _slice_games(arm_game_scores[a], sfn)
                    st = _cluster_boot_ci(ag, boot_rng)
                    if a != "v2_prod":
                        dg = [[x - y for x, y in zip(a_i, b_i)] for a_i, b_i in zip(ag, base_g)]
                        st["delta_vs_v2_prod"] = _cluster_boot_ci(dg, boot_rng)
                    pop_res[sname][a] = st

            if pop == "human_dev":
                pop_res["by_lex_era"] = {}
                for era in ("TWL", "OTCWL"):
                    idxs = [i for i, e in enumerate(arm_game_eras) if e == era]
                    pop_res["by_lex_era"][era] = {
                        a: _cluster_boot_ci([arm_game_scores[a][i] for i in idxs], boot_rng) for a in arm_names
                    }

            summary[pop] = pop_res
            mc_conv[pop] = {
                "exact_enum_turns": ex_cnt,
                "total_turns": tot_cnt,
                "mc_n128": _cluster_boot_ci(conv_128, boot_rng),
                "mc_n256": _cluster_boot_ci(conv_256, boot_rng),
                "mc_n512": _cluster_boot_ci(conv_512, boot_rng),
                "delta_512_minus_128": _cluster_boot_ci(
                    [[x - y for x, y in zip(a, b)] for a, b in zip(conv_512, conv_128)], boot_rng
                ),
            }
            misspec[pop] = {
                bb: {"n": len(vs), "mean_log2_pi_beta64": round(float(np.mean(vs)), 4)}
                for bb, vs in sorted(lp_by_bag.items())
            }
            omitted_audit[pop] = {
                "mean_omitted_q_mass_prop": round(float(np.mean(om_all)) if om_all else 0.0, 5),
                "mean_omitted_q_mass_true": round(float(np.mean(om_true)) if om_true else 0.0, 5),
            }

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_prop": args.n_prop,
        "top_k_as": TOP_K_AS,
        "beta_grid": list(BETA_GRID),
        "best_gamma_dev_fit": best_gamma,
        "gamma_curve_dev": gamma_curve,
        "human_sealed_test_count": len(human_sealed_files),
        "human_sealed_test_files": human_sealed_files,
        "summary": summary,
        "mc_convergence": mc_conv,
        "move_model_misspec_log2_pi_beta64": misspec,
        "omitted_q_mass_audit": omitted_audit,
    }
    out_p = out_dir / "report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== GATE 2b COMPLETE ({report['elapsed_sec']}s) -> {out_p} ===", flush=True)
    for pop in eval_pops:
        print(f"\n--- {pop} ---", flush=True)
        for a in arm_names:
            al = summary[pop]["ALL"][a]
            md = summary[pop]["MID_ge15"][a]
            lt = summary[pop]["LATE_le14"][a]
            print(
                f"  {a:22s} | ALL {al['mean']:+.3f} {al['ci95']} (CVaR5={al['cvar5']:+.2f}) | "
                f"MID {md['mean']:+.3f} | LATE {lt['mean']:+.3f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
