#!/usr/bin/env python3
"""Rung 16 Option 1 — Zero-Training Consideration-Set (Missed-Word) Rack Inference Gate.

Implements Astra 6.3 + Fable's pre-registered design addressing Jez's motivation:
  "we should not confuse tactical blunders with inability to play basic strategy."

Gate 0 (runs automatically before data collection):
  - Exact 2^G subset enumeration parity (with/without mandatory actions, ties, unequal groups, beta=64)
  - Exact p=0 bitwise parent recovery & sum(P)=1 normalization
  - Permutation invariance
  - Gauss-Legendre N_p=16 vs 32 convergence + analytic Plackett-Luce check
  - Canonical formed-word extractor invariance check

Arm Matrix (ZERO training, ZERO extra Q forward passes, identical -1.95b safety floor, 69 human_sealed_test UNTOUCHED):
  A      : Shipped v1.3 `qfull` (exact p=0 neutral control)
  B      : `qfull_plus_lv_sge` (50% qfull + 50% kept-leave nested-logit beta_S >= beta_T)
  C      : `lv_S_only` (pure kept-leave strategic choice; severe-tail comparator)
  D      : Move-level omission, all optional (D = 1 - p^n), p ~ Uniform(0, 1)
  E      : Move-level omission, mandatory exchanges/pass (D = 1), p ~ Uniform(0, 1)
  F      : [PRIMARY TACTICAL] Word-level omission (canonical formed words), mandatory exch/pass, p ~ Uniform(0, 1)
  F_opt  : Word-level omission, all optional (D = 1 - p^G), p ~ Uniform(0, 1)
  F_jeff : Word-level omission, mandatory exch/pass, p ~ Beta(1/2, 1/2) (sensitivity check)
  F_ss   : Word-level omission, mandatory exch/pass, 0.5*delta(p=0) + 0.5*Uniform(0, 1)
  G      : Kept-leave omission, mandatory exch/pass, p ~ Uniform(0, 1)
  H      : Exact tie-handled hard-argmax rank-miss (p^r (1-p^m) / (m (1-p^n))), p ~ Uniform(0, 1)
  I      : [PRIMARY PROMOTION] B with qfull replaced by F (50% F + 50% lv_2d_s_ge_t)
  I_ss   : B with qfull replaced by F_ss (50% F_ss + 50% lv_2d_s_ge_t)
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
from numpy.polynomial.legendre import leggauss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    compute_lagged_neural_log_prior_ratios,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

BETA_S_GRID = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)
BETA_T_GRID = np.asarray((0.0,) + DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)  # 0.2585

# Gauss-Legendre 16-pt on (0, 1) for p ~ Uniform(0, 1) and Beta(1, 3) (prior-sensitivity toward small p)
_GL_X, _GL_W = leggauss(16)
P_UNIF_NODES = 0.5 * (_GL_X + 1.0)
LOG_W_UNIF = np.log(0.5 * _GL_W)
# Beta(1, 3) (E[p]=0.25) and Beta(1, 7) (E[p]=0.125) on the exact same GL16 nodes!
_W_B13 = 0.5 * _GL_W * (3.0 * ((1.0 - P_UNIF_NODES) ** 2))
_W_B13 /= float(_W_B13.sum())
LOG_W_BETA13 = np.log(_W_B13)
_W_B17 = 0.5 * _GL_W * (7.0 * ((1.0 - P_UNIF_NODES) ** 6))
_W_B17 /= float(_W_B17.sum())
LOG_W_BETA17 = np.log(_W_B17)

# Gauss-Chebyshev Type 1 16-pt on (0, 1) for p ~ Beta(1/2, 1/2)
_K_CHEB = np.arange(1, 17, dtype=np.float64)
P_JEFF_NODES = 0.5 * (1.0 + np.cos((2.0 * _K_CHEB - 1.0) * math.pi / 32.0))
LOG_W_JEFF = np.full((16,), -math.log(16.0), dtype=np.float64)


def _det_seed(name: str, salt: int = 0) -> int:
    return int((zlib.crc32(name.encode("utf-8")) + salt) & 0xFFFFFFFF)


def _extract_move_formed_words(
    bt2d: np.ndarray,
    r0: int,
    c0: int,
    d: int,
    tlen: int,
    tiles_row: np.ndarray,
) -> tuple[str, ...]:
    """Orientation-, blank-, and provenance-invariant sorted tuple of all newly formed words (>=2 letters)."""
    words: list[str] = []
    main_chars: list[str] = []
    # Main span
    for k in range(tlen):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (k if d == 0 else 0)
        bt = int(bt2d[r, c])
        tid = bt if bt != 0 else int(tiles_row[k])
        ch = chr(ord("A") + tid - 1) if 1 <= tid <= 26 else "?"
        main_chars.append(ch)
        if bt == 0:
            # Perpendicular cross-word scan
            dr = 1 if d == 0 else 0
            dc = 1 if d == 1 else 0
            r_lo, c_lo = r, c
            while 0 <= r_lo - dr < BOARD_DIM and 0 <= c_lo - dc < BOARD_DIM and int(bt2d[r_lo - dr, c_lo - dc]) != 0:
                r_lo -= dr
                c_lo -= dc
            r_hi, c_hi = r, c
            while 0 <= r_hi + dr < BOARD_DIM and 0 <= c_hi + dc < BOARD_DIM and int(bt2d[r_hi + dr, c_hi + dc]) != 0:
                r_hi += dr
                c_hi += dc
            if (r_hi != r_lo) or (c_hi != c_lo):
                cw: list[str] = []
                rr, cc = r_lo, c_lo
                while True:
                    if rr == r and cc == c:
                        cw.append(ch)
                    else:
                        t2 = int(bt2d[rr, cc])
                        cw.append(chr(ord("A") + t2 - 1) if 1 <= t2 <= 26 else "?")
                    if rr == r_hi and cc == c_hi:
                        break
                    rr += dr
                    cc += dc
                if len(cw) >= 2:
                    words.append("".join(cw))
    if tlen >= 2:
        words.append("".join(main_chars))
    if not words:
        words.append("".join(main_chars))
    return tuple(sorted(set(words)))


def _extract_main_word(
    bt2d: np.ndarray,
    r0: int,
    c0: int,
    d: int,
    tlen: int,
    tiles_row: np.ndarray,
) -> str:
    """Fable Catch #2: Main formed word only (orientation-, blank-, provenance-invariant; avoids hook-splitting G!)."""
    words = _extract_move_formed_words(bt2d, r0, c0, d, tlen, tiles_row)
    # Longest formed word (deterministic alphabetical tie-break) -> invariant for 1-tile plays too!
    return max(words, key=lambda w: (len(w), w))
def _fast_main_word_groups(
    bt2d: np.ndarray,
    mt_seg: np.ndarray,
    rows_seg: np.ndarray,
    cols_seg: np.ndarray,
    dirs_seg: np.ndarray,
    tlens_seg: np.ndarray,
    tiles_seg: np.ndarray,
) -> np.ndarray:
    """9x faster vectorized main-word group IDs (bit-identical to `_extract_main_word`, handles tlen==1 via fallback)."""
    n_m = int(mt_seg.size)
    word_grp = np.empty((n_m,), dtype=np.int32)
    pl_idx = np.flatnonzero(mt_seg == 0)
    n_w = 0
    if pl_idx.size > 0:
        rows = rows_seg[pl_idx].astype(np.int32)
        cols = cols_seg[pl_idx].astype(np.int32)
        dirs = dirs_seg[pl_idx].astype(np.int32)
        tlens = tlens_seg[pl_idx].astype(np.int32)
        tiles = tiles_seg[pl_idx]  # [M, 15]
        k = np.arange(15, dtype=np.int32)[None, :]
        valid = k < tlens[:, None]
        rr = np.clip(rows[:, None] + k * dirs[:, None], 0, 14)
        cc = np.clip(cols[:, None] + k * (1 - dirs[:, None]), 0, 14)
        bt_vals = bt2d[rr, cc]
        wbytes = np.where(valid, np.where(bt_vals != 0, bt_vals, tiles), 0).astype(np.uint8)
        # Rare tlen == 1 placements: fill main perpendicular cross-word bytes via `_extract_main_word`
        single = np.flatnonzero(tlens <= 1)
        for si in single:
            mw = _extract_main_word(bt2d, int(rows[si]), int(cols[si]), int(dirs[si]), int(tlens[si]), tiles[si])
            wbytes[si, :] = 0
            for ci, ch in enumerate(mw[:15]):
                wbytes[si, ci] = (ord(ch) - ord("A") + 1) if ("A" <= ch <= "Z") else 27
        v15 = np.ascontiguousarray(wbytes).view(np.dtype((np.void, 15))).ravel()
        _, inv = np.unique(v15, return_inverse=True)
        word_grp[pl_idx] = inv.astype(np.int32)
        n_w = int(inv.max()) + 1
    non_pl = np.flatnonzero(mt_seg != 0)
    if non_pl.size > 0:
        word_grp[non_pl] = np.arange(n_w, n_w + non_pl.size, dtype=np.int32)
    return word_grp


def _word_recognized(word: str, salt: int, p_dict: float) -> bool:
    if p_dict <= 0.0:
        return True
    if p_dict >= 1.0:
        return False
    h = zlib.crc32(f"{salt}:{word}".encode("utf-8")) & 0xFFFFFFFF
    u = (h + 0.5) / 4294967296.0
    return u > p_dict


def _schwinger_core_gpu(
    lw_opt_other: torch.Tensor,  # [M, G]
    lam_min: torch.Tensor,       # [M]
    L: torch.Tensor,             # [M]
    span: torch.Tensor,          # [M]
    p_nodes: torch.Tensor,       # [P]
    h_max: float,
) -> torch.Tensor:
    """Compute exact log_int [P, M] for a uniform-span sub-batch."""
    device = lw_opt_other.device
    M = int(lw_opt_other.shape[0])
    G_dim = int(lw_opt_other.shape[1])
    P = int(p_nodes.shape[0])
    max_span = float(span.max().item())
    n_s = max(8, int(math.ceil(max_span / h_max)))
    h_n = span / float(n_s)
    log_h = torch.log(h_n)
    # Keep [M, Tc, G] <= ~128 MB peak VRAM even on 4000-move blank racks
    t_chunk = max(8, min(128, 131072 // max(1, G_dim)))
    log_int = torch.full((P, M), -float("inf"), dtype=torch.float64, device=device)
    total_t = n_s + 1
    for t0 in range(0, total_t, t_chunk):
        t1 = min(t0 + t_chunk, total_t)
        idx = torch.arange(t0, t1, dtype=torch.float64, device=device)[None, :]
        x = L[:, None] + h_n[:, None] * idx
        base = x - torch.exp(torch.clamp(x + lam_min[:, None], max=700.0))
        tw = log_h[:, None].expand(M, t1 - t0).clone()
        if t0 == 0:
            tw[:, 0] += math.log(0.5)
        if t1 == total_t:
            tw[:, -1] += math.log(0.5)
        base_tw = base + tw

        if G_dim > 0:
            z = torch.exp(torch.clamp(x[:, :, None] + lw_opt_other[:, None, :], max=700.0))
            e_term = torch.exp(-torch.clamp(z, max=700.0))
            for pi in range(P):
                pv = p_nodes[pi]
                log_prod = torch.log(pv + (1.0 - pv) * e_term).sum(dim=2)
                log_int[pi] = torch.logaddexp(log_int[pi], torch.logsumexp(base_tw + log_prod, dim=1))
        else:
            chunk_lse = torch.logsumexp(base_tw, dim=1)
            for pi in range(P):
                log_int[pi] = torch.logaddexp(log_int[pi], chunk_lse)
    return log_int


@torch.inference_mode()
def _schwinger_batch_logp_gpu(
    lw_opt_other: torch.Tensor,  # [N, G_max] float64, -inf for unused slots AND masked target group
    lw_all_opt_lse: torch.Tensor,  # [N] float64, logsumexp over ALL optional groups (incl. target)
    lw_mand: torch.Tensor,       # [N] float64, -inf if no mandatory moves
    lw_targ_grp: torch.Tensor,   # [N] float64, log(W_h) for target optional group (or log(W_0) if mandatory)
    lw_action: torch.Tensor,     # [N] float64, log(w_a)
    g_counts: torch.Tensor,      # [N] float64, count of active optional groups G_i
    has_mand: torch.Tensor,      # [N] bool
    targ_is_mand: torch.Tensor,  # [N] bool
    p_nodes: torch.Tensor,       # [P] float64 in (0, 1)
    log_w_p: torch.Tensor,       # [P] float64 quadrature log-weights
    eps: float = 1e-8,
    h_max: float = 0.45,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Astra log-time trapezoid Schwinger integral on GPU FP64 (bucketed by span for 10x speedup!)."""
    device = lw_opt_other.device
    N = int(lw_opt_other.shape[0])
    P = int(p_nodes.shape[0])

    lam_max = torch.where(has_mand, torch.logaddexp(lw_mand, lw_all_opt_lse), lw_all_opt_lse)
    lam_min = torch.where(
        targ_is_mand,
        lw_mand,
        torch.where(has_mand, torch.logaddexp(lw_mand, lw_targ_grp), lw_targ_grp),
    )

    L = math.log(eps / 3.0) - lam_max  # [N]
    U = math.log(math.log(3.0 / eps)) - lam_min  # [N]
    span = torch.clamp(U - L, min=2.0)

    # Bucket racks by span so 1 extreme-regret rack (span=800) never forces 128 normal racks (span=30) to do 25x extra work!
    log_int = torch.empty((P, N), dtype=torch.float64, device=device)
    hi_mask = span > 80.0
    if bool(torch.any(~hi_mask)):
        idx_lo = torch.nonzero(~hi_mask, as_tuple=True)[0]
        log_int[:, idx_lo] = _schwinger_core_gpu(
            lw_opt_other[idx_lo], lam_min[idx_lo], L[idx_lo], span[idx_lo], p_nodes, h_max
        )
    if bool(torch.any(hi_mask)):
        idx_hi = torch.nonzero(hi_mask, as_tuple=True)[0]
        log_int[:, idx_hi] = _schwinger_core_gpu(
            lw_opt_other[idx_hi], lam_min[idx_hi], L[idx_hi], span[idx_hi], p_nodes, h_max
        )

    # Denominator D = 1 if has_mand else (1 - p^G)
    log_p_mat = torch.log(p_nodes)[:, None]
    log_1mp_mat = torch.log1p(-p_nodes)[:, None]
    g_safe = torch.clamp(g_counts, min=1.0)[None, :]
    log_D_nomand = torch.log(torch.clamp(-torch.expm1(g_safe * log_p_mat), min=1e-300))
    log_D = torch.where(has_mand[None, :], torch.zeros_like(log_D_nomand), log_D_nomand)
    log_q = torch.where(targ_is_mand[None, :], torch.zeros_like(log_D_nomand), log_1mp_mat.expand(P, N))

    log_p_grid = log_q + lw_action[None, :] - log_D + log_int
    log_p_int = torch.logsumexp(log_p_grid + log_w_p[:, None], dim=0)
    return log_p_int, log_p_grid


def _run_gate0_tests(device: torch.device) -> dict[str, Any]:
    """Astra Gate 0: Exhaustive 2^G parity, p=0 recovery, norm, permutation invariance, quadrature convergence."""
    p_test = torch.tensor([0.05, 0.25, 0.5, 0.8, 0.95], dtype=torch.float64, device=device)
    log_w_eq = torch.full((5,), -math.log(5.0), dtype=torch.float64, device=device)
    max_ex_err = 0.0
    max_norm_err = 0.0
    max_perm_err = 0.0
    max_p0_err = 0.0

    for has_mand_flag in (False, True):
        for beta in (0.5, 4.0, 32.0, 64.0):
            u_groups = [
                np.array([2.0, 2.0]),
                np.array([1.95]),
                np.array([0.5, 0.2, -0.1]),
                np.array([-1.0]),
                np.array([-2.5, -2.5]),
                np.array([0.0]),
            ]
            u_mand = np.array([0.3, -0.5]) if has_mand_flag else np.array([])
            u_max = max([g.max() for g in u_groups] + ([u_mand.max()] if has_mand_flag else []))
            lw_opt_np = np.array([np.logaddexp.reduce(beta * (g - u_max)) for g in u_groups], dtype=np.float64)
            lw_mand_f = float(np.logaddexp.reduce(beta * (u_mand - u_max))) if has_mand_flag else -float("inf")
            W_opt = np.exp(lw_opt_np)
            W_mand = math.exp(lw_mand_f) if has_mand_flag else 0.0
            G = len(u_groups)
            sum_p = np.zeros((5,), dtype=np.float64)

            for gi, g in enumerate(u_groups):
                for u_a in g:
                    lw_a = float(beta * (u_a - u_max))
                    other = lw_opt_np.copy()
                    other[gi] = -float("inf")
                    _, grid = _schwinger_batch_logp_gpu(
                        torch.tensor(other[None, :], dtype=torch.float64, device=device),
                        torch.tensor([np.logaddexp.reduce(lw_opt_np)], dtype=torch.float64, device=device),
                        torch.tensor([lw_mand_f], dtype=torch.float64, device=device),
                        torch.tensor([lw_opt_np[gi]], dtype=torch.float64, device=device),
                        torch.tensor([lw_a], dtype=torch.float64, device=device),
                        torch.tensor([float(G)], dtype=torch.float64, device=device),
                        torch.tensor([has_mand_flag], dtype=torch.bool, device=device),
                        torch.tensor([False], dtype=torch.bool, device=device),
                        p_test,
                        log_w_eq,
                    )
                    probs = np.exp(grid[:, 0].cpu().numpy())
                    sum_p += probs
                    # Exhaustive 2^G check
                    ex_p = np.zeros((5,), dtype=np.float64)
                    p_np = p_test.cpu().numpy()
                    for mask in range(1 << G):
                        if not (mask & (1 << gi)):
                            continue
                        k_on = bin(mask).count("1")
                        ws = W_mand + sum(W_opt[j] for j in range(G) if (mask & (1 << j)))
                        ex_p += ((1.0 - p_np) ** k_on) * (p_np ** (G - k_on)) * (math.exp(lw_a) / ws)
                    if not has_mand_flag:
                        ex_p /= (1.0 - (p_np ** G))
                    max_ex_err = max(max_ex_err, float(np.max(np.abs(probs - ex_p))))

                    # Permutation invariance check
                    perm = np.array([3, 0, 5, 2, 4, 1])
                    inv_gi = int(np.where(perm == gi)[0][0])
                    other_p = lw_opt_np[perm].copy()
                    other_p[inv_gi] = -float("inf")
                    _, grid_p = _schwinger_batch_logp_gpu(
                        torch.tensor(other_p[None, :], dtype=torch.float64, device=device),
                        torch.tensor([np.logaddexp.reduce(lw_opt_np[perm])], dtype=torch.float64, device=device),
                        torch.tensor([lw_mand_f], dtype=torch.float64, device=device),
                        torch.tensor([lw_opt_np[gi]], dtype=torch.float64, device=device),
                        torch.tensor([lw_a], dtype=torch.float64, device=device),
                        torch.tensor([float(G)], dtype=torch.float64, device=device),
                        torch.tensor([has_mand_flag], dtype=torch.bool, device=device),
                        torch.tensor([False], dtype=torch.bool, device=device),
                        p_test,
                        log_w_eq,
                    )
                    max_perm_err = max(max_perm_err, float(torch.max(torch.abs(grid - grid_p)).item()))

            if has_mand_flag:
                for u_a in u_mand:
                    lw_a = float(beta * (u_a - u_max))
                    _, grid = _schwinger_batch_logp_gpu(
                        torch.tensor(lw_opt_np[None, :], dtype=torch.float64, device=device),
                        torch.tensor([np.logaddexp.reduce(lw_opt_np)], dtype=torch.float64, device=device),
                        torch.tensor([lw_mand_f], dtype=torch.float64, device=device),
                        torch.tensor([lw_mand_f], dtype=torch.float64, device=device),
                        torch.tensor([lw_a], dtype=torch.float64, device=device),
                        torch.tensor([float(G)], dtype=torch.float64, device=device),
                        torch.tensor([True], dtype=torch.bool, device=device),
                        torch.tensor([True], dtype=torch.bool, device=device),
                        p_test,
                        log_w_eq,
                    )
                    probs = np.exp(grid[:, 0].cpu().numpy())
                    sum_p += probs
                    ex_p = np.zeros((5,), dtype=np.float64)
                    p_np = p_test.cpu().numpy()
                    for mask in range(1 << G):
                        k_on = bin(mask).count("1")
                        ws = W_mand + sum(W_opt[j] for j in range(G) if (mask & (1 << j)))
                        ex_p += ((1.0 - p_np) ** k_on) * (p_np ** (G - k_on)) * (math.exp(lw_a) / ws)
                    max_ex_err = max(max_ex_err, float(np.max(np.abs(probs - ex_p))))
            max_norm_err = max(max_norm_err, float(np.max(np.abs(sum_p - 1.0))))

            # Exact p -> 0 limit check vs softmax
            p_tiny = torch.tensor([1e-12], dtype=torch.float64, device=device)
            lw_a0 = float(beta * (u_groups[2][0] - u_max))
            other0 = lw_opt_np.copy()
            other0[2] = -float("inf")
            _, g_p0 = _schwinger_batch_logp_gpu(
                torch.tensor(other0[None, :], dtype=torch.float64, device=device),
                torch.tensor([np.logaddexp.reduce(lw_opt_np)], dtype=torch.float64, device=device),
                torch.tensor([lw_mand_f], dtype=torch.float64, device=device),
                torch.tensor([lw_opt_np[2]], dtype=torch.float64, device=device),
                torch.tensor([lw_a0], dtype=torch.float64, device=device),
                torch.tensor([float(G)], dtype=torch.float64, device=device),
                torch.tensor([has_mand_flag], dtype=torch.bool, device=device),
                torch.tensor([False], dtype=torch.bool, device=device),
                p_tiny,
                torch.zeros((1,), dtype=torch.float64, device=device),
            )
            sm_den = float(np.logaddexp(lw_mand_f, np.logaddexp.reduce(lw_opt_np))) if has_mand_flag else float(np.logaddexp.reduce(lw_opt_np))
            max_p0_err = max(max_p0_err, abs(math.exp(float(g_p0[0, 0].item())) - math.exp(lw_a0 - sm_den)))

    # Gauss-Legendre 16-pt vs 32-pt convergence on realistic 80-group rack at beta=32
    rng = np.random.default_rng(42)
    u80 = rng.normal(0.0, 0.8, size=80)
    u80_m = -0.3
    umx = max(float(u80.max()), u80_m)
    lw80 = 32.0 * (u80 - umx)
    lw80_m = 32.0 * (u80_m - umx)
    other80 = lw80.copy()
    other80[10] = -float("inf")
    x32, w32 = leggauss(32)
    p32 = torch.tensor(0.5 * (x32 + 1.0), dtype=torch.float64, device=device)
    lw32 = torch.tensor(np.log(0.5 * w32), dtype=torch.float64, device=device)
    p16 = torch.tensor(P_UNIF_NODES, dtype=torch.float64, device=device)
    lw16 = torch.tensor(LOG_W_UNIF, dtype=torch.float64, device=device)
    lp16, _ = _schwinger_batch_logp_gpu(
        torch.tensor(other80[None, :], dtype=torch.float64, device=device),
        torch.tensor([np.logaddexp.reduce(lw80)], dtype=torch.float64, device=device),
        torch.tensor([lw80_m], dtype=torch.float64, device=device),
        torch.tensor([lw80[10]], dtype=torch.float64, device=device),
        torch.tensor([lw80[10]], dtype=torch.float64, device=device),
        torch.tensor([80.0], dtype=torch.float64, device=device),
        torch.tensor([True], dtype=torch.bool, device=device),
        torch.tensor([False], dtype=torch.bool, device=device),
        p16, lw16,
    )
    lp32, _ = _schwinger_batch_logp_gpu(
        torch.tensor(other80[None, :], dtype=torch.float64, device=device),
        torch.tensor([np.logaddexp.reduce(lw80)], dtype=torch.float64, device=device),
        torch.tensor([lw80_m], dtype=torch.float64, device=device),
        torch.tensor([lw80[10]], dtype=torch.float64, device=device),
        torch.tensor([lw80[10]], dtype=torch.float64, device=device),
        torch.tensor([80.0], dtype=torch.float64, device=device),
        torch.tensor([True], dtype=torch.bool, device=device),
        torch.tensor([False], dtype=torch.bool, device=device),
        p32, lw32,
    )
    gl_bits_diff = abs(float(lp16[0].item() - lp32[0].item())) / math.log(2.0)

    # Analytic Plackett-Luce check: beta=64 with well-separated groups (rank r=2 -> 1/((r+1)(r+2)) = 1/12)
    u_sep = np.array([10.0, 8.0, 6.0, 4.0, 2.0, 0.0], dtype=np.float64)
    lw_sep = 64.0 * (u_sep - 10.0)
    other_sep = lw_sep.copy()
    other_sep[2] = -float("inf")
    lp_pl, _ = _schwinger_batch_logp_gpu(
        torch.tensor(other_sep[None, :], dtype=torch.float64, device=device),
        torch.tensor([np.logaddexp.reduce(lw_sep)], dtype=torch.float64, device=device),
        torch.tensor([64.0 * (-2.0 - 10.0)], dtype=torch.float64, device=device),
        torch.tensor([lw_sep[2]], dtype=torch.float64, device=device),
        torch.tensor([lw_sep[2]], dtype=torch.float64, device=device),
        torch.tensor([6.0], dtype=torch.float64, device=device),
        torch.tensor([True], dtype=torch.bool, device=device),
        torch.tensor([False], dtype=torch.bool, device=device),
        p16, lw16,
    )
    pl_err = abs(math.exp(float(lp_pl[0].item())) - (1.0 / 12.0))

    res = {
        "max_ex_err": max_ex_err,
        "max_norm_err": max_norm_err,
        "max_perm_err": max_perm_err,
        "max_p0_err": max_p0_err,
        "gl16_vs_gl32_bits": gl_bits_diff,
        "analytic_pl_r2_err": pl_err,
    }
    assert max_ex_err < 1e-7, f"Gate 0 exhaustive parity failed: {res}"
    assert max_norm_err < 1e-7, f"Gate 0 normalization failed: {res}"
    assert max_perm_err < 1e-11, f"Gate 0 permutation invariance failed: {res}"
    assert max_p0_err < 1e-7, f"Gate 0 p=0 recovery failed: {res}"
    assert gl_bits_diff < 1e-2, f"Gate 0 GL16 vs GL32 convergence failed: {res}"
    assert pl_err < 1e-6, f"Gate 0 analytic PL check failed: {res}"
    return res


def _bma_ev_lr(
    lp_grid: np.ndarray,  # [..., M_tot]
    log_q_w: np.ndarray,  # [U]
    log_jac: np.ndarray,  # [U + 1]
    log_v5: np.ndarray,   # [U + 1]
) -> tuple[np.ndarray, np.ndarray]:
    orig_shape = lp_grid.shape[:-1]
    M = lp_grid.shape[-1]
    U = M - 1
    flat = lp_grid.reshape(-1, M)
    base_u = log_q_w + log_jac[:U] + log_v5[:U]
    base_t = float(log_jac[U] + log_v5[U])
    l_z_prior = float(_lse(base_u, axis=0))
    l_num = base_t + flat[:, U]
    l_den = _lse(base_u[None, :] + flat[:, :U], axis=1)
    lr = l_num - l_den
    ev = l_den - l_z_prior
    return ev.reshape(orig_shape), lr.reshape(orig_shape)


def _ratio_from_ev_lr(ev: np.ndarray, lr: np.ndarray, prior_w: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    ev_f = ev.reshape(-1).astype(np.float64)
    lr_f = lr.reshape(-1).astype(np.float64)
    if prior_w is not None:
        a = ev_f + np.log(np.clip(prior_w.reshape(-1).astype(np.float64), 1e-15, 1.0))
    else:
        a = ev_f
    post = a - float(_lse(a, axis=0))
    wk = np.exp(np.clip(post, -700.0, 0.0))
    wk /= float(wk.sum())
    r = float(np.dot(wk, np.exp(np.clip(lr_f, -700.0, 700.0))))
    return r, wk


def _eval_grouped_omission_betas(
    racks_meta: list[dict[str, Any] | None],
    mode: str,
    device: torch.device,
    p_unif_t: torch.Tensor,
    lw_unif_t: torch.Tensor,
    lw_b13_t: torch.Tensor | None = None,
    p_jeff_t: torch.Tensor | None = None,
    lw_jeff_t: torch.Tensor | None = None,
    return_p_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, float]:
    """Compute exact [KS, M_tot] integrated log-likelihoods on GPU FP64 for a given omission grouping.

    Fable Catch #1: Mandatory exchanges/passes are nested as ONE single mandatory competitor with
    weight `exp(beta * (max(u_mand) - u_max))` (prevents 127-exchange distinct-rack multiplicity bias!).
    """
    KS = BETA_S_GRID.size
    M_tot = len(racks_meta)
    lp_unif_out = np.full((KS, M_tot), -1e9, dtype=np.float64)
    lp_b13_out = np.full((KS, M_tot), -1e9, dtype=np.float64) if lw_b13_t is not None else None
    lp_jeff_out = np.full((KS, M_tot), -1e9, dtype=np.float64) if p_jeff_t is not None else None
    lp_pgrid_out = np.full((KS, int(p_unif_t.shape[0]), M_tot), -1e9, dtype=np.float64) if return_p_grid else None
    valid_idx = [i for i, rm in enumerate(racks_meta) if rm is not None]
    if not valid_idx:
        return lp_unif_out, lp_b13_out, lp_jeff_out, lp_pgrid_out, 0.0

    # For each valid rack, extract optional group move-lists and mandatory mask
    key_name = "move_grp" if mode.startswith("move_") else ("word_grp" if mode.startswith("word_") else "lv_grp")
    use_mand = mode.endswith("_mand")

    # Pre-group per rack (once across all 8 betas!)
    rack_specs: list[tuple[np.ndarray, np.ndarray, int, int, np.ndarray, int]] = []
    # (lgt, opt_grp_ids_for_opt_moves, n_opt_groups, targ_opt_grp, mand_lgt, m_loc_lgt_idx_unused)
    max_G = 1
    for idx in valid_idx:
        rm = racks_meta[idx]
        lgt = rm["lgt"]
        mt = rm["mt"]
        m_loc = rm["m_loc"]
        if use_mand:
            opt_mask = mt == 0
            mand_mask = ~opt_mask
        else:
            opt_mask = np.ones_like(mt, dtype=bool)
            mand_mask = np.zeros_like(mt, dtype=bool)
        if mode.startswith("move_"):
            # Each optional move is its own group
            opt_lgt = lgt[opt_mask]
            n_g = int(opt_lgt.size)
            # Observed move is always placement (move_type == 0) in evaluated turns
            opt_pos = int(np.sum(opt_mask[:m_loc]))
            rack_specs.append((opt_lgt, np.arange(n_g, dtype=np.int32), n_g, opt_pos, lgt[mand_mask], float(lgt[m_loc])))
        else:
            gids = rm[key_name]  # int32 group id over all moves
            opt_lgt = lgt[opt_mask]
            opt_gids = gids[opt_mask]
            uniq_g, inv_g = np.unique(opt_gids, return_inverse=True)
            n_g = int(uniq_g.size)
            targ_gid = int(gids[m_loc])
            targ_opt_g = int(np.searchsorted(uniq_g, targ_gid))
            rack_specs.append((opt_lgt, inv_g.astype(np.int32), n_g, targ_opt_g, lgt[mand_mask], float(lgt[m_loc])))
        if n_g > max_G:
            max_G = n_g

    Nv = len(valid_idx)
    p_mand_true_accum = 0.0
    for bi, beta in enumerate(BETA_S_GRID):
        lw_other_np = np.full((Nv, max_G), -float("inf"), dtype=np.float64)
        lw_all_lse_np = np.full((Nv,), -float("inf"), dtype=np.float64)
        lw_mand_np = np.full((Nv,), -float("inf"), dtype=np.float64)
        lw_targ_np = np.full((Nv,), -float("inf"), dtype=np.float64)
        lw_act_np = np.full((Nv,), -float("inf"), dtype=np.float64)
        g_cnt_np = np.zeros((Nv,), dtype=np.float64)
        has_mand_np = np.zeros((Nv,), dtype=bool)
        targ_mand_np = np.zeros((Nv,), dtype=bool)

        for vi, (opt_lgt, inv_g, n_g, targ_g, mand_lgt, act_u) in enumerate(rack_specs):
            u_max = float(opt_lgt.max()) if opt_lgt.size > 0 else -1e9
            if mand_lgt.size > 0:
                u_max = max(u_max, float(mand_lgt.max()))
            lw_opt_m = beta * (opt_lgt - u_max)
            # Group logsumexp:
            if mode.startswith("move_"):
                grp_lw = lw_opt_m
            else:
                # Vectorized group logsumexp via max + sum(exp)
                gmax = np.full((n_g,), -1e9, dtype=np.float64)
                np.maximum.at(gmax, inv_g, lw_opt_m)
                gsum = np.zeros((n_g,), dtype=np.float64)
                np.add.at(gsum, inv_g, np.exp(np.clip(lw_opt_m - gmax[inv_g], -700.0, 0.0)))
                grp_lw = gmax + np.log(np.maximum(gsum, 1e-300))

            lw_all_lse_np[vi] = float(_lse(grp_lw, axis=0))
            lw_targ_np[vi] = float(grp_lw[targ_g])
            lw_act_np[vi] = float(beta * (act_u - u_max))
            g_cnt_np[vi] = float(n_g)
            lw_other_np[vi, :n_g] = grp_lw
            lw_other_np[vi, targ_g] = -float("inf")
            if mand_lgt.size > 0:
                has_mand_np[vi] = True
                # Fable Catch #1: single nested mandatory competitor (max utility, immune to 7 vs 127 exchange count!)
                lw_mand_np[vi] = float(beta * (float(mand_lgt.max()) - u_max))

        t_other = torch.from_numpy(lw_other_np).to(device)
        t_all = torch.from_numpy(lw_all_lse_np).to(device)
        t_mand = torch.from_numpy(lw_mand_np).to(device)
        t_targ = torch.from_numpy(lw_targ_np).to(device)
        t_act = torch.from_numpy(lw_act_np).to(device)
        t_gcnt = torch.from_numpy(g_cnt_np).to(device)
        t_hm = torch.from_numpy(has_mand_np).to(device)
        t_tm = torch.from_numpy(targ_mand_np).to(device)

        lp_u, lp_grid_t = _schwinger_batch_logp_gpu(
            t_other, t_all, t_mand, t_targ, t_act, t_gcnt, t_hm, t_tm, p_unif_t, lw_unif_t
        )
        lp_u_np = lp_u.cpu().numpy()
        for vi, idx in enumerate(valid_idx):
            lp_unif_out[bi, idx] = lp_u_np[vi]

        if lw_b13_t is not None and lp_b13_out is not None:
            lp_b13_t = torch.logsumexp(lp_grid_t + lw_b13_t[:, None], dim=0)
            lp_b13_np = lp_b13_t.cpu().numpy()
            for vi, idx in enumerate(valid_idx):
                lp_b13_out[bi, idx] = lp_b13_np[vi]

        if lp_pgrid_out is not None:
            pg_np = lp_grid_t.cpu().numpy()  # [P, Nv]
            for vi, idx in enumerate(valid_idx):
                lp_pgrid_out[bi, :, idx] = pg_np[:, vi]

        if p_jeff_t is not None and lw_jeff_t is not None and lp_jeff_out is not None:
            lp_j, _ = _schwinger_batch_logp_gpu(
                t_other, t_all, t_mand, t_targ, t_act, t_gcnt, t_hm, t_tm, p_jeff_t, lw_jeff_t
            )
            lp_j_np = lp_j.cpu().numpy()
            for vi, idx in enumerate(valid_idx):
                lp_jeff_out[bi, idx] = lp_j_np[vi]

        # Mandatory-action distortion diagnostic on true rack (last valid index = M_tot - 1)
        if use_mand and valid_idx[-1] == M_tot - 1 and has_mand_np[-1]:
            # Compute P(any mandatory action | true rack, beta, p) integrated over p ~ Uniform(0,1)!
            vi_t = Nv - 1
            # Restore ALL optional groups into t_other for mandatory target:
            all_opt_t = torch.from_numpy(
                np.where(np.arange(max_G) < int(g_cnt_np[vi_t]), lw_other_np[vi_t], -float("inf"))[None, :]
            ).to(device)
            all_opt_t[0, rack_specs[vi_t][3]] = lw_targ_np[vi_t]
            lp_m, _ = _schwinger_batch_logp_gpu(
                all_opt_t,
                t_all[vi_t : vi_t + 1],
                t_mand[vi_t : vi_t + 1],
                t_mand[vi_t : vi_t + 1],
                t_mand[vi_t : vi_t + 1],
                t_gcnt[vi_t : vi_t + 1],
                torch.tensor([True], dtype=torch.bool, device=device),
                torch.tensor([True], dtype=torch.bool, device=device),
                p_unif_t,
                lw_unif_t,
            )
            p_mand_true_accum += math.exp(float(lp_m[0].item())) / float(KS)

    return lp_unif_out, lp_b13_out, lp_jeff_out, lp_pgrid_out, p_mand_true_accum


def _eval_turn_cs(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    bt_before: np.ndarray,
    obs_after: Any,
    public_move: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_state: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
    device: torch.device,
    p_unif_t: torch.Tensor,
    lw_unif_t: torch.Tensor,
    lw_b13_t: torch.Tensor,
    p_jeff_t: torch.Tensor,
    lw_jeff_t: torch.Tensor,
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
    if 0 < n_dist <= n_prop:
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
    log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5_state, u_before_t, all_racks, log_comb_cpu)

    bt2d = bt_before.reshape(BOARD_DIM, BOARD_DIM)
    B_w = int(work_vec.batch_size)
    KS = int(BETA_S_GRID.size)
    KT = int(BETA_T_GRID.size)

    lp_q = np.full((KS, M_tot), -1e9, dtype=np.float64)
    lp_lv_s = np.full((KS, M_tot), -1e9, dtype=np.float64)
    lp_lv_t = np.full((KT, M_tot), -1e9, dtype=np.float64)
    lp_rank_h = np.full((1, M_tot), -1e9, dtype=np.float64)
    racks_meta: list[dict[str, Any] | None] = [None] * M_tot
    true_diag: dict[str, Any] = {}
    obs_tp = int(public_move.tiles_played)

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
        mtypes_all = csr_inf.move_type
        tplayed_all = csr_inf.tiles_played
        leaves_all = csr_inf.leave_counts
        rows_all = csr_inf.row
        cols_all = csr_inf.col
        dirs_all = csr_inf.dir
        tlens_all = csr_inf.tiles_length
        tiles_all = csr_inf.tiles

        for loc_i in range(nu):
            g_i = st + loc_i
            lo, hi = int(offs[loc_i]), int(offs[loc_i + 1])
            n_m = hi - lo
            if n_m <= 0:
                continue
            m_loc = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if m_loc < 0:
                continue

            seg_q = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
            lgt = np.log(seg_q / (1.0 - seg_q))
            best_loc = int(np.argmax(lgt))
            best_l = float(lgt[best_loc])
            diff_l = lgt - best_l
            act_l = float(lgt[m_loc])
            act_dl = act_l - best_l

            # A: Standard qfull (exact p=0 neutral control)
            lse_q = np.log(np.sum(np.exp(np.clip(BETA_S_GRID[:, None] * diff_l[None, :], -700.0, 0.0)), axis=1))
            lp_q[:, g_i] = BETA_S_GRID * act_dl - lse_q

            # B/C: Kept-leave nested-logit
            mt_seg = mtypes_all[lo:hi].astype(np.int32)
            tp_seg = tplayed_all[lo:hi].astype(np.int32)
            row28 = np.empty((n_m, 28), dtype=np.uint8)
            row28[:, 0] = mt_seg.astype(np.uint8)
            row28[:, 1:] = leaves_all[lo:hi]
            v28 = np.ascontiguousarray(row28).view(np.dtype((np.void, 28))).ravel()
            _, inv_lv = np.unique(v28, return_inverse=True)
            n_clv = int(inv_lv.max()) + 1
            obs_c_lv = int(inv_lv[m_loc])
            vmax_lv = np.full((n_clv,), -1e9, dtype=np.float64)
            np.maximum.at(vmax_lv, inv_lv, lgt)
            v_lv_max = float(np.max(vmax_lv))
            lse_lv_s = np.log(np.sum(np.exp(np.clip(BETA_S_GRID[:, None] * (vmax_lv - v_lv_max)[None, :], -700.0, 0.0)), axis=1))
            lp_lv_s[:, g_i] = BETA_S_GRID * (float(vmax_lv[obs_c_lv]) - v_lv_max) - lse_lv_s

            in_lv = inv_lv == obs_c_lv
            lgt_in_lv = lgt[in_lv]
            dlv = lgt_in_lv - float(np.max(lgt_in_lv))
            lse_lv_t = np.log(np.sum(np.exp(np.clip(BETA_T_GRID[:, None] * dlv[None, :], -700.0, 0.0)), axis=1))
            lp_lv_t[:, g_i] = BETA_T_GRID * (act_l - float(np.max(lgt_in_lv))) - lse_lv_t

            # H: Exact tie-handled hard-argmax rank-miss integrated over p ~ Uniform(0,1)
            # P_inf(a | R; p) = p^r * (1 - p^m) / (m * (1 - p^n))
            r_strict = int(np.sum(lgt > act_l + 1e-9))
            m_tied = int(np.sum(np.abs(lgt - act_l) <= 1e-9))
            log_p_h = (
                r_strict * np.log(P_UNIF_NODES)
                + np.log(np.maximum(-np.expm1(m_tied * np.log(P_UNIF_NODES)), 1e-300))
                - math.log(float(m_tied))
                - np.log(np.maximum(-np.expm1(n_m * np.log(P_UNIF_NODES)), 1e-300))
            )
            lp_rank_h[0, g_i] = float(_lse(log_p_h + LOG_W_UNIF, axis=0))

            # Vectorized main formed word grouping (9x faster, Fable Catch #2!)
            word_grp = _fast_main_word_groups(
                bt2d, mt_seg, rows_all[lo:hi], cols_all[lo:hi],
                dirs_all[lo:hi], tlens_all[lo:hi], tiles_all[lo:hi],
            )

            racks_meta[g_i] = {
                "lgt": lgt,
                "mt": mt_seg,
                "m_loc": m_loc,
                "word_grp": word_grp,
                "lv_grp": inv_lv.astype(np.int32),
            }

            if g_i == U:
                b_mt = int(mt_seg[best_loc])
                b_tp = int(tp_seg[best_loc])
                t_rank = int(np.sum(lgt > act_l))
                same_lv = bool(b_mt == 0 and np.array_equal(leaves_all[lo + best_loc], true_leave))
                same_tp = bool(b_mt == 0 and b_tp == obs_tp)
                if t_rank == 0:
                    cat = "matched"
                elif b_mt == 1:
                    cat = "q_wanted_exchange"
                elif b_mt == 2:
                    cat = "q_wanted_pass"
                elif same_lv:
                    cat = "same_leave_diff_place"
                elif same_tp:
                    cat = "diff_word_same_tp"
                else:
                    cat = "diff_word_diff_tp"
                # Effective competitor count N_eff at beta = 16 (Astra Section 2.3 diagnostic!)
                w16 = np.exp(np.clip(16.0 * diff_l, -700.0, 0.0))
                n_eff_16 = float((w16.sum() ** 2) / max(float(np.sum(w16 * w16)), 1e-300))
                n_words_true = int(np.unique(word_grp[mt_seg == 0]).size)
                true_diag = {
                    "cat": cat,
                    "true_rank": t_rank,
                    "regret_wp": round(float(seg_q[best_loc] - seg_q[m_loc]), 4),
                    "n_legal_true": n_m,
                    "n_words_true": n_words_true,
                    "n_eff_16": round(n_eff_16, 2),
                }

    if lp_q[0, U] <= -1e8:
        return None
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)

    # Evaluate grouped Schwinger omission arms on GPU FP64!
    lp_move_opt, _, _, _, _ = _eval_grouped_omission_betas(racks_meta, "move_all_opt", device, p_unif_t, lw_unif_t)
    lp_move_mand, _, _, _, _ = _eval_grouped_omission_betas(racks_meta, "move_mand", device, p_unif_t, lw_unif_t)
    lp_word_mand, lp_word_b13, lp_word_jeff, lp_word_pgrid, p_mand_word = _eval_grouped_omission_betas(
        racks_meta, "word_mand", device, p_unif_t, lw_unif_t, lw_b13_t=lw_b13_t,
        p_jeff_t=p_jeff_t, lw_jeff_t=lw_jeff_t, return_p_grid=True,
    )
    lp_word_opt, _, _, _, _ = _eval_grouped_omission_betas(racks_meta, "word_all_opt", device, p_unif_t, lw_unif_t)
    lp_lv_mand, _, _, _, _ = _eval_grouped_omission_betas(racks_meta, "leave_mand", device, p_unif_t, lw_unif_t)
    assert lp_word_b13 is not None and lp_word_jeff is not None and lp_word_pgrid is not None

    # Compute exact BMA ev/lr for all arms!
    ev_A, lr_A = _bma_ev_lr(lp_q, log_q_w, log_jac, log_v5)
    ev_lv_s, lr_lv_s = _bma_ev_lr(lp_lv_s, log_q_w, log_jac, log_v5)
    lp_lv_2d = lp_lv_s[:, None, :] + lp_lv_t[None, :, :]
    ev_lv_2d, lr_lv_2d = _bma_ev_lr(lp_lv_2d, log_q_w, log_jac, log_v5)

    ev_D, lr_D = _bma_ev_lr(lp_move_opt, log_q_w, log_jac, log_v5)
    ev_E, lr_E = _bma_ev_lr(lp_move_mand, log_q_w, log_jac, log_v5)
    ev_F, lr_F = _bma_ev_lr(lp_word_mand, log_q_w, log_jac, log_v5)
    ev_F_b13, lr_F_b13 = _bma_ev_lr(lp_word_b13, log_q_w, log_jac, log_v5)
    # Beta(1, 7) (E[p]=0.125) computed for FREE directly from lp_word_pgrid!
    lp_word_b17 = _lse(lp_word_pgrid + LOG_W_BETA17[None, :, None], axis=1)
    ev_F_b17, lr_F_b17 = _bma_ev_lr(lp_word_b17, log_q_w, log_jac, log_v5)
    ev_F_opt, lr_F_opt = _bma_ev_lr(lp_word_opt, log_q_w, log_jac, log_v5)
    ev_F_jeff, lr_F_jeff = _bma_ev_lr(lp_word_jeff, log_q_w, log_jac, log_v5)
    ev_G, lr_G = _bma_ev_lr(lp_lv_mand, log_q_w, log_jac, log_v5)
    ev_H, lr_H = _bma_ev_lr(lp_rank_h, log_q_w, log_jac, log_v5)

    # Fable Catch #3: Per-turn posterior mean E[p | a_obs] AND exact log-evidence profile over p_nodes!
    ev_pg, _ = _bma_ev_lr(lp_word_pgrid, log_q_w, log_jac, log_v5)  # [KS, P]
    # Marginalize beta uniformly -> log evidence(p_k) [P]
    ev_p_profile = _lse(ev_pg, axis=0) - math.log(float(KS))  # [P]
    ev_p0 = float(_lse(ev_A, axis=0) - math.log(float(KS)))   # scalar: p=0 evidence
    # Posterior over p ~ Uniform(0,1) on this turn:
    lp_post_p = ev_p_profile + LOG_W_UNIF
    lp_post_p -= float(_lse(lp_post_p, axis=0))
    p_hat_turn = float(np.dot(np.exp(np.clip(lp_post_p, -700.0, 0.0)), P_UNIF_NODES))

    mask_sge = np.zeros((KS, KT), dtype=np.float64)
    for i, bs in enumerate(BETA_S_GRID):
        for j, bt in enumerate(BETA_T_GRID):
            if bs >= bt:
                mask_sge[i, j] = 1.0
    mask_sge /= float(mask_sge.sum())

    r_A, wk_A = _ratio_from_ev_lr(ev_A, lr_A)
    r_C, _ = _ratio_from_ev_lr(ev_lv_s, lr_lv_s)
    r_D, _ = _ratio_from_ev_lr(ev_D, lr_D)
    r_E, _ = _ratio_from_ev_lr(ev_E, lr_E)
    r_F, _ = _ratio_from_ev_lr(ev_F, lr_F)
    r_F_b13, _ = _ratio_from_ev_lr(ev_F_b13, lr_F_b13)
    r_F_b17, _ = _ratio_from_ev_lr(ev_F_b17, lr_F_b17)
    r_F_opt, _ = _ratio_from_ev_lr(ev_F_opt, lr_F_opt)
    r_F_jeff, _ = _ratio_from_ev_lr(ev_F_jeff, lr_F_jeff)
    r_G, _ = _ratio_from_ev_lr(ev_G, lr_G)
    r_H, _ = _ratio_from_ev_lr(ev_H, lr_H)

    # Spike-and-slab F_ss: 50% delta(p=0) (exact qfull) + 50% word_mand (exact BMA over both!)
    r_F_ss, _ = _ratio_from_ev_lr(
        np.concatenate([ev_A, ev_F]), np.concatenate([lr_A, lr_F]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), np.full((KS,), 0.5 / KS)]),
    )
    # Arm B: 50% qfull + 50% lv_2d_s_ge_t
    r_B, _ = _ratio_from_ev_lr(
        np.concatenate([ev_A, ev_lv_2d.reshape(-1)]), np.concatenate([lr_A, lr_lv_2d.reshape(-1)]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_sge.reshape(-1)]),
    )
    # Arm I (PRIMARY PROMOTION): 50% F (word_mand) + 50% lv_2d_s_ge_t
    r_I, _ = _ratio_from_ev_lr(
        np.concatenate([ev_F, ev_lv_2d.reshape(-1)]), np.concatenate([lr_F, lr_lv_2d.reshape(-1)]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_sge.reshape(-1)]),
    )
    # Arm I_b13 / I_b17: 50% F_b13 (or F_b17) + 50% lv_2d_s_ge_t
    r_I_b13, _ = _ratio_from_ev_lr(
        np.concatenate([ev_F_b13, ev_lv_2d.reshape(-1)]), np.concatenate([lr_F_b13, lr_lv_2d.reshape(-1)]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_sge.reshape(-1)]),
    )
    r_I_b17, _ = _ratio_from_ev_lr(
        np.concatenate([ev_F_b17, ev_lv_2d.reshape(-1)]), np.concatenate([lr_F_b17, lr_lv_2d.reshape(-1)]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_sge.reshape(-1)]),
    )
    # Arm I_ss: 50% F_ss + 50% lv_2d_s_ge_t
    r_I_ss, _ = _ratio_from_ev_lr(
        np.concatenate([ev_A, ev_F, ev_lv_2d.reshape(-1)]), np.concatenate([lr_A, lr_F, lr_lv_2d.reshape(-1)]),
        prior_w=np.concatenate([np.full((KS,), 0.25 / KS), np.full((KS,), 0.25 / KS), 0.5 * mask_sge.reshape(-1)]),
    )
    # Arm I_opt: 50% F_opt (word_all_opt) + 50% lv_2d_s_ge_t
    r_I_opt, _ = _ratio_from_ev_lr(
        np.concatenate([ev_F_opt, ev_lv_2d.reshape(-1)]), np.concatenate([lr_F_opt, lr_lv_2d.reshape(-1)]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), 0.5 * mask_sge.reshape(-1)]),
    )
    # Diagnostic: 50% qfull + 50% exact tie-handled hard-argmax rank-miss H
    r_qH, _ = _ratio_from_ev_lr(
        np.concatenate([ev_A, ev_H]), np.concatenate([lr_A, lr_H]),
        prior_w=np.concatenate([np.full((KS,), 0.5 / KS), np.array([0.5])]),
    )

    return {
        "bag": bag_after,
        "obs_tp": obs_tp,
        "eff_beta_A": round(float(np.dot(wk_A, BETA_S_GRID)), 3),
        "p_hat_turn": round(p_hat_turn, 4),
        "ev_p0": float(ev_p0),
        "ev_p_profile": ev_p_profile.astype(np.float32),
        "p_mand_word_true": round(float(p_mand_word), 4),
        "diag": true_diag,
        "ratios": {
            "A_v13": float(r_A),
            "B_q_plus_lv": float(r_B),
            "C_lv_S_only": float(r_C),
            "D_move_opt": float(r_D),
            "E_move_mand": float(r_E),
            "F_word_mand": float(r_F),
            "F_word_b13": float(r_F_b13),
            "F_word_b17": float(r_F_b17),
            "F_word_opt": float(r_F_opt),
            "F_word_jeff": float(r_F_jeff),
            "F_word_spike": float(r_F_ss),
            "G_leave_mand": float(r_G),
            "H_rank_hard": float(r_H),
            "H_q_plus_rank": float(r_qH),
            "I_word_plus_lv": float(r_I),
            "I_b13_plus_lv": float(r_I_b13),
            "I_b17_plus_lv": float(r_I_b17),
            "I_spike_plus_lv": float(r_I_ss),
            "I_wopt_plus_lv": float(r_I_opt),
        },
    }


def _collect_worker_bundle(bundle: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Run all jobs pinned to ONE worker / ONE GPU (prevents multi-GPU CUDA context leakage!)."""
    results = []
    for job in bundle["jobs"]:
        results.append(_collect_worker(job))
        torch.cuda.empty_cache()
    return results


def _collect_worker(cfg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    weights_dir = str(cfg["weights_dir"])
    v5_ckpt = str(cfg["v5_ckpt"])
    n_prop = int(cfg["n_prop"])

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        v5_ckpt, ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    p_unif_t = torch.tensor(P_UNIF_NODES, dtype=torch.float64, device=device)
    lw_unif_t = torch.tensor(LOG_W_UNIF, dtype=torch.float64, device=device)
    lw_b13_t = torch.tensor(LOG_W_BETA13, dtype=torch.float64, device=device)
    p_jeff_t = torch.tensor(P_JEFF_NODES, dtype=torch.float64, device=device)
    lw_jeff_t = torch.tensor(LOG_W_JEFF, dtype=torch.float64, device=device)

    as10 = None
    as4 = None
    sp_late = None
    cached_vleaf = None
    if pop in ("sp_as10", "sp_vocab", "sp_late_search", "sp_partial_dict"):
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
        scfg.late_worlds_cap = 32
        scfg.late_worlds_r2 = 32
        scfg.late_peg_all_legal = False
        scfg.bag1_m = 16
        scfg.bag2_m = 12
        scfg.late_eg_movegen_budget = 8000
        scfg.bag1_eg_movegen_budget = 8000
        scfg.bag2_eg_movegen_budget = 8000
        scfg.num_threads = 4
        sp_late = OnlineASSearchPolicy(ctx, as10, scfg, rollout_as_policy=as4, cached_vleaf=cached_vleaf)

    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:

            for it in items:
                g_turns: list[dict[str, Any]] = []

                if pop in ("sp_as10", "sp_as4", "sp_vocab", "sp_late_search", "sp_greedy", "sp_partial_dict"):
                    if pop == "sp_partial_dict":
                        seed = int(it["seed"])
                        p_dict = float(it["p_dict"])
                        dict_salt = _det_seed(f"pdict_salt_{seed}", 777)
                    else:
                        seed = int(it)
                        p_dict = 0.0
                        dict_salt = 0
                    rng = np.random.default_rng(_det_seed(f"{pop}_{seed}", 17))
                    rng_act = np.random.default_rng(_det_seed(f"{pop}_{seed}", 99))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                    prev_v5s: list[dict | None] = [None, None]
                    pdict_exch = 0
                    pdict_tot = 0

                    for ply in range(80):
                        if bool(obs.game_over[0]):
                            break
                        seat = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_m = hi - lo
                        if n_m <= 0:
                            break
                        bt_b = obs.board_tiles[0].copy()

                        if pop == "sp_greedy":
                            act = int(np.argmax(csr.score[lo:hi]))
                        elif pop == "sp_as10":
                            _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                        elif pop == "sp_as4":
                            _, cl, _, _, _ = as4.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                        elif pop == "sp_vocab":
                            _, cl, _, _, nc_a = as10.score_top_k(obs, csr, np.array([True]), top_k=18)
                            nc_i = int(nc_a[0])
                            if nc_i > 1 and float(rng_act.random()) < 0.25:
                                act = int(cl[0, int(rng_act.integers(1, nc_i))])
                            else:
                                act = int(cl[0, 0])
                        elif pop == "sp_partial_dict":
                            if seat == 0:
                                # Full-vocabulary opponent
                                _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])
                            else:
                                # Partial-vocabulary player: filter placements to recognized formed words;
                                # exchanges & pass are ALWAYS recognized!
                                bt2d = bt_b.reshape(BOARD_DIM, BOARD_DIM)
                                rec_locs: list[int] = []
                                for loc_k in range(n_m):
                                    g_abs = lo + loc_k
                                    if int(csr.move_type[g_abs]) != 0:
                                        rec_locs.append(loc_k)
                                    else:
                                        ws = _extract_move_formed_words(
                                            bt2d, int(csr.row[g_abs]), int(csr.col[g_abs]),
                                            int(csr.dir[g_abs]), int(csr.tiles_length[g_abs]), csr.tiles[g_abs],
                                        )
                                        if all(_word_recognized(w, dict_salt, p_dict) for w in ws):
                                            rec_locs.append(loc_k)
                                if not rec_locs:
                                    rec_locs = [0]
                                # Score all legal moves with Q, pick top-18 recognized, rerank with AS-10L!
                                with torch.inference_mode():
                                    _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                                        obs, csr, np.array([0], dtype=np.int32)
                                    )
                                q_seg = q_wp_t[lo:hi].cpu().numpy()
                                rec_arr = np.asarray(rec_locs, dtype=np.int32)
                                if rec_arr.size > 18:
                                    top_sub = np.argpartition(-q_seg[rec_arr], 18)[:18]
                                    cand_rec = rec_arr[top_sub]
                                else:
                                    cand_rec = rec_arr
                                _, cl, _, _, nc_a = as10.score_top_k(
                                    obs, csr, np.array([True]), top_k=1, force_include_local=cand_rec
                                )
                                rec_set = set(int(x) for x in cand_rec.tolist())
                                act = int(cand_rec[0])
                                for ci in range(int(nc_a[0])):
                                    loc_c = int(cl[0, ci])
                                    if loc_c in rec_set:
                                        act = loc_c
                                        break
                                pdict_tot += 1
                                if int(csr.move_type[lo + act]) != 0:
                                    pdict_exch += 1
                        else:
                            if 1 <= bag_bef <= 14:
                                act = int(sp_late.choose_move(vec, obs, csr, det_seed=_det_seed(f"sl_{seed}_{ply}")))
                            else:
                                _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])

                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            # For sp_partial_dict, evaluate ONLY seat 1 (the vocabulary-restricted player)!
                            do_eval = (pop != "sp_partial_dict") or (seat == 1)
                            if do_eval and int(pub.move_type) == 0:
                                rec = _eval_turn_cs(
                                    work_vec=work_vec, prev_vec=prev_vec, bt_before=bt_b, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                    n_prop=n_prop, rng=rng, device=device,
                                    p_unif_t=p_unif_t, lw_unif_t=lw_unif_t, lw_b13_t=lw_b13_t, p_jeff_t=p_jeff_t, lw_jeff_t=lw_jeff_t,
                                )
                                if rec is not None:
                                    rec["p_dict"] = round(p_dict, 4)
                                    g_turns.append(rec)
                            prev_v5s[seat] = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                    if g_turns:
                        games_out.append({
                            "gid": f"{pop}_{seed}",
                            "p_dict": round(p_dict, 4),
                            "pdict_exch": pdict_exch,
                            "pdict_tot": pdict_tot,
                            "turns": g_turns,
                        })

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
                                    rec = _eval_turn_cs(
                                        work_vec=work_vec, prev_vec=prev_vec, bt_before=bt_b, obs_after=obs,
                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                        prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                        n_prop=n_prop, rng=rng, device=device,
                                        p_unif_t=p_unif_t, lw_unif_t=lw_unif_t, lw_b13_t=lw_b13_t, p_jeff_t=p_jeff_t, lw_jeff_t=lw_jeff_t,
                                    )
                                    if rec is not None:
                                        g_turns.append(rec)
                                prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    if g_turns:
                        games_out.append({"gid": str(it["gid"]), "turns": g_turns})

                elif pop == "human_dev_repaired":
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
                                                rec = _eval_turn_cs(
                                                    work_vec=work_vec, prev_vec=prev_vec, bt_before=bt_b, obs_after=obs_us,
                                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                                    n_prop=n_prop, rng=rng, device=device,
                                                    p_unif_t=p_unif_t, lw_unif_t=lw_unif_t, lw_b13_t=lw_b13_t, p_jeff_t=p_jeff_t, lw_jeff_t=lw_jeff_t,
                                                )
                                                if rec is not None:
                                                    rec["gid"] = gcg_path.name
                                                    rec["ply"] = idx_s
                                                    g_turns.append(rec)
                                            prev_v5s[seat] = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                                    except Exception:
                                        prev_v5s[seat] = None
                                else:
                                    prev_v5s[seat] = None
                            else:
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
    return pop, games_out


def _bits_from_ratio(r: float, floored: bool = True) -> float:
    if floored:
        return math.log2((1.0 - EPS_V13) * r + EPS_V13)
    return math.log2(max(1e-12, r))


def _paired_arm_vs_ref(
    games: list[dict[str, Any]],
    arm: str,
    ref: str,
    floored: bool = True,
    turn_fn=lambda t: True,
) -> dict[str, Any]:
    arm_g: list[np.ndarray] = []
    ref_g: list[np.ndarray] = []
    for g in games:
        av = [_bits_from_ratio(t["ratios"][arm], floored) for t in g["turns"] if turn_fn(t)]
        rv = [_bits_from_ratio(t["ratios"][ref], floored) for t in g["turns"] if turn_fn(t)]
        if av:
            arm_g.append(np.asarray(av, dtype=np.float64))
            ref_g.append(np.asarray(rv, dtype=np.float64))
    aa = np.concatenate(arm_g)
    ab = np.concatenate(ref_g)
    miss_thr = math.log2(EPS_V13) + 0.20
    miss_a = int(np.sum(aa <= miss_thr))
    miss_b = int(np.sum(ab <= miss_thr))
    n5 = max(1, int(math.ceil(0.05 * aa.size)))
    cvar_a = float(np.sort(aa)[:n5].mean())
    cvar_b = float(np.sort(ab)[:n5].mean())
    rng = np.random.default_rng(42)
    ng = len(arm_g)
    bm = np.empty((2000,))
    for i in range(2000):
        idx = rng.integers(0, ng, size=ng)
        sa = np.concatenate([arm_g[j] for j in idx])
        sb = np.concatenate([ref_g[j] for j in idx])
        bm[i] = sa.mean() - sb.mean()
    return {
        "n_games": ng,
        "n_turns": int(aa.size),
        "mean_bits": round(float(aa.mean()), 4),
        "ref_bits": round(float(ab.mean()), 4),
        "delta_bits": round(float(aa.mean() - ab.mean()), 4),
        "delta_ci95": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
        "cvar5": round(cvar_a, 4),
        "cvar5_ref": round(cvar_b, 4),
        "miss_n": miss_a,
        "miss_ref_n": miss_b,
        "miss_pct": round(100.0 * miss_a / aa.size, 2),
        "miss_ref_pct": round(100.0 * miss_b / aa.size, 2),
    }


def _eval_alleten_fixture(weights_dir: str, gpu_id: int) -> dict[str, Any]:
    device = torch.device(f"cuda:{gpu_id}")
    rel = load_release_defaults(weights_dir, preset="search")
    gcg_path = "web/app/src/data/games/02_johnson_richards_55430.gcg"
    all_lines = Path(gcg_path).read_text().splitlines()

    prefix_22 = []
    for ln in all_lines:
        if "ALLETEN -EELLT" in ln:
            break
        prefix_22.append(ln)
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(prefix_22), "ALLETEN"), hist_len=12)

    prefix_20 = []
    for ln in all_lines:
        if "O11 FUN" in ln:
            break
        prefix_20.append(ln)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(prefix_20), "FUNATEN"), hist_len=12)

    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False, use_bf16=True,
        num_samples=1, logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)), min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    p_unif_t = torch.tensor(P_UNIF_NODES, dtype=torch.float64, device=device)
    lw_unif_t = torch.tensor(LOG_W_UNIF, dtype=torch.float64, device=device)
    lw_b13_t = torch.tensor(LOG_W_BETA13, dtype=torch.float64, device=device)
    p_jeff_t = torch.tensor(P_JEFF_NODES, dtype=torch.float64, device=device)
    lw_jeff_t = torch.tensor(LOG_W_JEFF, dtype=torch.float64, device=device)
    rng = np.random.default_rng(2026)

    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_p, \
             VecGameEnv(ctx, batch_size=512, num_threads=2) as work_vec:

            vec_a.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number)
            obs_20, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            assert pub_20.prev_opp_cgp is not None and pub_20.prev_opp_board_tiles is not None and pub_20.last_public_opp_move is not None
            vec_p.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            v5_p20: dict[str, Any] = {}
            _ = v5_pol.infer(obs_20, vec_p, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
            prev_v5 = None
            if v5_p20 and "pi_logits" in v5_p20 and int(v5_p20.get("k_keep", 0)) > 0:
                eff_sc = float(v5_p20.get("eff_scale", 1.0))
                prev_v5 = {
                    "pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0),
                    "f_logits": (v5_p20["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                    "k_keep": int(v5_p20["k_keep"]),
                    "u_after": obs_20.unseen_counts[0].copy(),
                    "eps": float(v5_pol.defensive_eps),
                }

            vec_a.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number)
            obs_22, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            assert pub_22.prev_opp_cgp is not None and pub_22.prev_opp_board_tiles is not None and pub_22.last_public_opp_move is not None
            vec_p.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            true_leave = rack_str_to_counts("EIRSTU")
            rec = _eval_turn_cs(
                work_vec=work_vec, prev_vec=vec_p, bt_before=pub_22.prev_opp_board_tiles, obs_after=obs_22,
                public_move=pub_22.last_public_opp_move, true_leave=true_leave, q_pol=q_pol,
                prev_v5_state=prev_v5, log_comb_cpu=log_comb_cpu, n_prop=4096, rng=rng, device=device,
                p_unif_t=p_unif_t, lw_unif_t=lw_unif_t, lw_b13_t=lw_b13_t, p_jeff_t=p_jeff_t, lw_jeff_t=lw_jeff_t,
            )
            assert rec is not None
            return {
                "true_leave": "EIRSTU",
                "bag": int(rec["bag"]),
                "diag": rec["diag"],
                "bits": {k: round(_bits_from_ratio(v, True), 4) for k, v in rec["ratios"].items()},
            }
    finally:
        v5_pol.close()
        ctx.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-sp", type=int, default=32)
    ap.add_argument("--n-pdict", type=int, default=64)
    ap.add_argument("--n-macondo", type=int, default=128)
    ap.add_argument("--n-human", type=int, default=0)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--gate0-only", action="store_true")
    ap.add_argument("--out", default="runs/r16-consideration-set-gate/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    # Gate 0: Mathematical & numerical correctness BEFORE any evaluation!
    print("[Gate 0] Running exhaustive 2^G parity, p=0 recovery, norm, permutation & quadrature checks...", flush=True)
    gate0 = _run_gate0_tests(torch.device(f"cuda:{gpus[0]}"))
    print(f"[Gate 0] PASSED: {gate0}", flush=True)
    if args.gate0_only:
        return 0

    rel = load_release_defaults(args.weights_dir, preset="search")
    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    if args.n_human > 0:
        hum_dev_paths = hum_dev_paths[: args.n_human]
    assert len(hum_dev_paths) > 0

    all_tr = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_fresh_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(all_tr) >= 256 + args.n_macondo:
                break
    mac_fresh = all_tr[256 : 256 + args.n_macondo]

    v5_loo_f0 = "artifacts/checkpoints/r14-belief-v5-loo-f0/ckpt_final.pt"
    v5_loo_f4 = "artifacts/checkpoints/r14-belief-v5-loo-f4/ckpt_final.pt"
    v5_loo_f5 = "artifacts/checkpoints/r14-belief-v5-loo-f5/ckpt_final.pt"
    v5_prod = str(rel["belief_checkpoint"])

    pop_v5 = {
        "sp_as10": v5_loo_f5,
        "sp_as4": v5_loo_f4,
        "sp_vocab": v5_loo_f5,
        "sp_late_search": v5_loo_f5,
        "sp_greedy": v5_loo_f0,
        "sp_partial_dict": v5_loo_f5,
        "macondo_fresh_dev": v5_prod,
        "human_dev_repaired": v5_prod,
    }
    pop_items: dict[str, list[Any]] = {
        "sp_as10": [7_800_000 + i for i in range(args.n_sp)],
        "sp_as4": [7_810_000 + i for i in range(args.n_sp)],
        "sp_vocab": [7_820_000 + i for i in range(args.n_sp)],
        "sp_late_search": [7_830_000 + i for i in range(args.n_sp)],
        "sp_greedy": [7_840_000 + i for i in range(args.n_sp)],
        "sp_partial_dict": [
            {"seed": 7_850_000 + i, "p_dict": (i + 0.5) / float(args.n_pdict)} for i in range(args.n_pdict)
        ],
        "macondo_fresh_dev": mac_fresh,
        "human_dev_repaired": hum_dev_paths,
    }

    worker_gpus = gpus + gpus
    n_workers = len(worker_gpus)
    pop_order = (
        "sp_late_search", "sp_partial_dict", "macondo_fresh_dev", "human_dev_repaired",
        "sp_as10", "sp_as4", "sp_vocab", "sp_greedy",
    )
    bundles: list[dict[str, Any]] = [{"gpu_id": g, "jobs": []} for g in worker_gpus]
    total_jobs = 0
    for pop in pop_order:
        items = pop_items[pop]
        for ci in range(n_workers):
            sub = items[ci :: n_workers]
            if sub:
                bundles[ci]["jobs"].append({
                    "gpu_id": worker_gpus[ci], "pop": pop, "items": sub,
                    "weights_dir": args.weights_dir, "v5_ckpt": pop_v5[pop], "n_prop": args.n_prop,
                })
                total_jobs += 1
    active_bundles = [b for b in bundles if b["jobs"]]

    print(
        f"[R16 Consideration-Set Gate] Collecting 6 zero-prior families ({args.n_sp}g each, incl. sp_partial_dict) + "
        f"{len(mac_fresh)} fresh Macondo + {len(hum_dev_paths)} human_dev (SEALED=69 untouched) across {len(active_bundles)} pinned workers ({total_jobs} jobs)...",
        flush=True,
    )
    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(active_bundles)) as pool:
        done_w = 0
        for res_list in pool.imap_unordered(_collect_worker_bundle, active_bundles):
            for pop, ch in res_list:
                pop_games[pop].extend(ch)
            done_w += 1
            print(f"  [worker {done_w:2d}/{len(active_bundles)} done] ({time.perf_counter()-t0:5.1f}s)", flush=True)
    for k in pop_games:
        pop_games[k].sort(key=lambda g: str(g["gid"]))

    for k, gs in pop_games.items():
        nt = sum(len(g["turns"]) for g in gs)
        extra = ""
        if k == "sp_partial_dict":
            ex = sum(g.get("pdict_exch", 0) for g in gs)
            tt = sum(g.get("pdict_tot", 0) for g in gs)
            extra = f" | restricted exch/pass={100.0*ex/max(1,tt):.1f}% ({ex}/{tt})"
        print(f"  {k:20s}: {len(gs):3d} games, {nt:4d} turns{extra}", flush=True)

    arms = (
        "A_v13", "B_q_plus_lv", "C_lv_S_only",
        "D_move_opt", "E_move_mand",
        "F_word_mand", "F_word_b13", "F_word_b17", "F_word_opt", "F_word_jeff", "F_word_spike",
        "G_leave_mand", "H_rank_hard", "H_q_plus_rank",
        "I_word_plus_lv", "I_b13_plus_lv", "I_b17_plus_lv", "I_spike_plus_lv", "I_wopt_plus_lv",
    )

    # Full Arm Matrix vs A_v13 across ALL populations (floored AND raw!)
    eval_vs_A: dict[str, Any] = {}
    eval_vs_B: dict[str, Any] = {}
    eval_raw_vs_A: dict[str, Any] = {}
    for pop in ("sp_partial_dict", "human_dev_repaired", "macondo_fresh_dev", "sp_vocab", "sp_as10", "sp_as4", "sp_late_search", "sp_greedy"):
        eval_vs_A[pop] = {}
        eval_vs_B[pop] = {}
        eval_raw_vs_A[pop] = {}
        print(f"\n=== {pop} (paired vs A_v13 @ eps=0.2585) ===", flush=True)
        for arm in arms:
            st = _paired_arm_vs_ref(pop_games[pop], arm, "A_v13", floored=True)
            eval_vs_A[pop][arm] = st
            eval_raw_vs_A[pop][arm] = _paired_arm_vs_ref(pop_games[pop], arm, "A_v13", floored=False)
            if arm in ("F_word_mand", "F_word_b13", "F_word_b17", "F_word_opt", "F_word_spike", "I_word_plus_lv", "I_b13_plus_lv", "I_b17_plus_lv", "I_spike_plus_lv", "I_wopt_plus_lv"):
                eval_vs_B[pop][arm] = _paired_arm_vs_ref(pop_games[pop], arm, "B_q_plus_lv", floored=True)
            if pop in ("sp_partial_dict", "human_dev_repaired", "macondo_fresh_dev", "sp_as10", "sp_greedy") or arm in ("A_v13", "B_q_plus_lv", "F_word_mand", "F_word_b13", "F_word_b17", "F_word_spike", "I_word_plus_lv", "I_b13_plus_lv", "I_b17_plus_lv", "I_spike_plus_lv"):
                raw_d = eval_raw_vs_A[pop][arm]["delta_bits"]
                print(
                    f"  {arm:16s} | bits={st['mean_bits']:+.4f} dA={st['delta_bits']:+.4f} {st['delta_ci95']} (raw_d={raw_d:+.4f}) | "
                    f"CVaR5={st['cvar5']:+.3f} (vs {st['cvar5_ref']:+.3f}) | miss={st['miss_n']:2d} ({st['miss_pct']:.2f}% vs {st['miss_ref_n']})",
                    flush=True,
                )

    print("\n=== PRIMARY PROMOTION CHECK (Gate 2): I_* vs B_q_plus_lv ===", flush=True)
    for pop in ("human_dev_repaired", "sp_partial_dict", "macondo_fresh_dev", "sp_as10", "sp_as4", "sp_vocab", "sp_late_search", "sp_greedy"):
        line = f"  {pop:20s}: "
        for arm in ("I_word_plus_lv", "I_b13_plus_lv", "I_b17_plus_lv", "I_spike_plus_lv"):
            st = eval_vs_B[pop][arm]
            line += f"{arm}={st['delta_bits']:+.4f} {st['delta_ci95']} | "
        print(line, flush=True)

    # Fable Negative Control: Population-level MLE p_hat & P(p>0) evidence across populations!
    print("\n=== FABLE NEGATIVE CONTROL: POPULATION MLE p_hat (0.0 expected on Macondo/sp_as10!) & G(R) SURPRISE CORR ===", flush=True)
    p_neg_ctrl: dict[str, Any] = {}
    p_grid_full = np.concatenate([[0.0], P_UNIF_NODES])
    for pop in ("sp_as10", "sp_as4", "macondo_fresh_dev", "sp_vocab", "sp_partial_dict", "human_dev_repaired", "sp_greedy"):
        ts = [t for g in pop_games[pop] for t in g["turns"]]
        ev0_sum = float(np.sum([t["ev_p0"] for t in ts]))
        evp_sum = np.sum(np.stack([t["ev_p_profile"].astype(np.float64) for t in ts], axis=0), axis=0)
        all_ev = np.concatenate([[ev0_sum], evp_sum])
        best_idx = int(np.argmax(all_ev))
        p_mle = float(p_grid_full[best_idx])
        mean_pt = float(np.mean([t["p_hat_turn"] for t in ts]))
        regs = np.array([t["diag"]["regret_wp"] for t in ts])
        thr = float(np.percentile(regs, 75))
        hi = [t for t in ts if t["diag"]["regret_wp"] >= thr and t["diag"]["n_words_true"] > 0]
        if len(hi) >= 10:
            dFA = np.array([_bits_from_ratio(t["ratios"]["F_word_mand"], True) - _bits_from_ratio(t["ratios"]["A_v13"], True) for t in hi])
            lg = np.log(np.array([float(t["diag"]["n_words_true"]) for t in hi]))
            corr_g = float(np.corrcoef(dFA, lg)[0, 1]) if np.std(dFA) > 1e-9 and np.std(lg) > 1e-9 else 0.0
        else:
            corr_g = 0.0
        p_neg_ctrl[pop] = {
            "p_mle_pop": round(p_mle, 4),
            "ev_gain_over_p0_per_turn": round((float(all_ev[best_idx]) - ev0_sum) / max(1, len(ts)), 4),
            "mean_p_hat_turn": round(mean_pt, 4),
            "high_surprise_corr_dFA_logG": round(corr_g, 4),
        }
        print(f"  {pop:20s}: p_mle={p_mle:.3f} (dEv/turn={(all_ev[best_idx]-ev0_sum)/max(1,len(ts)):+.4f}) | mean_turn_p={mean_pt:.3f} | corr(F-A, log G | hi_surp)={corr_g:+.3f}", flush=True)

    # Frozen human_dev loss decomposition (Astra Gate 1!)
    print("\n=== FROZEN `human_dev_repaired` LOSS DECOMPOSITION (A vs B vs F vs F_opt vs F_ss vs I vs I_ss) ===", flush=True)
    hum_turns = [t for g in pop_games["human_dev_repaired"] for t in g["turns"]]
    decomp: dict[str, Any] = {}
    for cat in ("matched", "same_leave_diff_place", "diff_word_same_tp", "diff_word_diff_tp", "q_wanted_exchange"):
        sub = [t for t in hum_turns if t["diag"]["cat"] == cat]
        if not sub:
            continue
        row = {"n": len(sub)}
        for arm in ("A_v13", "B_q_plus_lv", "C_lv_S_only", "E_move_mand", "F_word_mand", "F_word_opt", "F_word_spike", "H_rank_hard", "I_word_plus_lv", "I_spike_plus_lv"):
            row[arm] = round(float(np.mean([_bits_from_ratio(t["ratios"][arm], True) for t in sub])), 4)
        decomp[cat] = row
        print(
            f"  {cat:22s} (n={len(sub):3d}): A={row['A_v13']:+.3f} B={row['B_q_plus_lv']:+.3f} C={row['C_lv_S_only']:+.3f} | "
            f"F={row['F_word_mand']:+.3f} Fopt={row['F_word_opt']:+.3f} Fss={row['F_word_spike']:+.3f} | "
            f"I={row['I_word_plus_lv']:+.3f} Iss={row['I_spike_plus_lv']:+.3f}",
            flush=True,
        )

    # Individual severe-miss transitions on human_dev (Astra Gate 1 & 2!)
    miss_thr = math.log2(EPS_V13) + 0.20
    print("\n=== INDIVIDUAL HUMAN_DEV SEVERE-MISS TRANSITIONS (v1.3 baseline misses + any new misses in F/I/I_ss) ===", flush=True)
    miss_report = []
    for t in hum_turns:
        bA = _bits_from_ratio(t["ratios"]["A_v13"], True)
        bB = _bits_from_ratio(t["ratios"]["B_q_plus_lv"], True)
        bF = _bits_from_ratio(t["ratios"]["F_word_mand"], True)
        bI = _bits_from_ratio(t["ratios"]["I_word_plus_lv"], True)
        bIss = _bits_from_ratio(t["ratios"]["I_spike_plus_lv"], True)
        if min(bA, bF, bI, bIss) <= miss_thr:
            rec_m = {
                "gid": t.get("gid", ""), "ply": t.get("ply", -1), "bag": t["bag"], "cat": t["diag"]["cat"],
                "regWP": t["diag"]["regret_wp"], "rank": t["diag"]["true_rank"], "neff16": t["diag"]["n_eff_16"],
                "bA": round(bA, 3), "bB": round(bB, 3), "bF": round(bF, 3), "bI": round(bI, 3), "bIss": round(bIss, 3),
            }
            miss_report.append(rec_m)
            print(
                f"  {rec_m['gid'][:26]:26s} ply={rec_m['ply']:2d} bag={rec_m['bag']:2d} {rec_m['cat']:18s} reg={rec_m['regWP']:.2f} r={rec_m['rank']:3d} | "
                f"A={rec_m['bA']:+.2f} B={rec_m['bB']:+.2f} F={rec_m['bF']:+.2f} I={rec_m['bI']:+.2f} Iss={rec_m['bIss']:+.2f}",
                flush=True,
            )

    # Astra Section 2.2 & 2.3 diagnostics: N_eff tertiles + P(mandatory) check + sp_partial_dict p_dict bins
    neff_vals = np.array([t["diag"]["n_eff_16"] for t in hum_turns])
    q1, q2 = np.percentile(neff_vals, [33.3, 66.7])
    neff_diag = {}
    print(f"\n=== ASTRA N_eff DIAGNOSTIC (human_dev tertiles: <= {q1:.1f}, {q1:.1f}..{q2:.1f}, > {q2:.1f}) ===", flush=True)
    for bname, fn in (("low_neff", lambda t: t["diag"]["n_eff_16"] <= q1), ("mid_neff", lambda t: q1 < t["diag"]["n_eff_16"] <= q2), ("high_neff", lambda t: t["diag"]["n_eff_16"] > q2)):
        sub = [t for t in hum_turns if fn(t)]
        dF = float(np.mean([_bits_from_ratio(t["ratios"]["F_word_mand"], True) - _bits_from_ratio(t["ratios"]["A_v13"], True) for t in sub]))
        dI = float(np.mean([_bits_from_ratio(t["ratios"]["I_word_plus_lv"], True) - _bits_from_ratio(t["ratios"]["B_q_plus_lv"], True) for t in sub]))
        pm = float(np.mean([t["p_mand_word_true"] for t in sub]))
        neff_diag[bname] = {"n": len(sub), "dF_vs_A": round(dF, 4), "dI_vs_B": round(dI, 4), "mean_P_mand_word": round(pm, 4)}
        print(f"  {bname:10s} (n={len(sub):3d}): F-A={dF:+.4f} | I-B={dI:+.4f} | mean P_word(mandatory)={pm:.3f}", flush=True)

    # sp_partial_dict stratified by p_dict terciles (check extreme p_dict separately!)
    pdict_diag = {}
    print("\n=== sp_partial_dict BY p_dict RANGE ===", flush=True)
    for rname, lo_p, hi_p in (("p<0.33", 0.0, 0.333), ("0.33..0.67", 0.333, 0.667), ("p>0.67", 0.667, 1.01)):
        gs_sub = [g for g in pop_games["sp_partial_dict"] if lo_p <= g["p_dict"] < hi_p]
        if gs_sub:
            stF = _paired_arm_vs_ref(gs_sub, "F_word_mand", "A_v13", floored=True)
            stI = _paired_arm_vs_ref(gs_sub, "I_word_plus_lv", "B_q_plus_lv", floored=True)
            pdict_diag[rname] = {"F_vs_A": stF, "I_vs_B": stI}
            print(f"  {rname:10s} ({stF['n_games']:2d}g, {stF['n_turns']:3d}t): F-A={stF['delta_bits']:+.4f} {stF['delta_ci95']} | I-B={stI['delta_bits']:+.4f} {stI['delta_ci95']}", flush=True)

    # ALLETEN Ply 22 pure diagnostic fixture
    print("\n=== ALLETEN PLY 22 (`EIRSTU`, ZERO SELECTION WEIGHT) ===", flush=True)
    alleten_fix = _eval_alleten_fixture(args.weights_dir, gpus[0])
    for k, v in alleten_fix["bits"].items():
        print(f"  {k:18s}: {v:+.4f} bits", flush=True)

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "gate0": gate0,
        "eval_vs_A": eval_vs_A,
        "eval_vs_B": eval_vs_B,
        "eval_raw_vs_A": eval_raw_vs_A,
        "fable_neg_ctrl": p_neg_ctrl,
        "human_decomp": decomp,
        "human_miss_transitions": miss_report,
        "neff_diag": neff_diag,
        "pdict_by_range": pdict_diag,
        "alleten_fixture": alleten_fix,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} in {out_d['elapsed_sec']}s cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
