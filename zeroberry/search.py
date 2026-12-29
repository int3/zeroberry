"""Online GPU-batched CRN search wrapping `ZeroBerry-AS` + exact `bag == 0` solver.

Strictly zero-prior (zero KLV2, zero static equity, strictly public CRN resampling
with `preserve_opp_leave=False`). Implements the Fable + Astra 6.3 joint search design:
  1. `bag == 0`: exact pure-rules minimax via `VecGameEnv.solve_endgame`.
  2. Root Stage 1: `ZeroBerry-Q` proposes top-`prop_k`, `ZeroBerry-AS` evaluates
     all `prop_k` after-states and provides calibrated Bayesian prior `prior_wp(a)`.
     Smart early exit skips search on forced/decided turns.
  3. Stage 2 (CRN Rollouts with Bayesian Shrinkage):
     - Forks `M * R` shared-world child games in one C thread-pooled call.
     - Midgame (`bag > late_bag_thresh`):
       - `leaf_mode="as_ply1"` (Astra S2): opponent's top-`opp_as_k` Q proposals
         are evaluated by `ZeroBerry-AS`, picking `b* = argmax V_AS(opp_after)`
         and reusing `1 - wp_opp(b*)` as the root leaf value in a single pass!
       - `leaf_mode="q_ply2"`: opponent plays `ZeroBerry-Q` best reply; leaf is
         root's ply-2 `ZeroBerry-Q` value.
     - Late game (`bag <= late_bag_thresh`): plays live worlds out to terminal
       with batched `ZeroBerry-Q` (and optional exact `bag == 0` solves) so
       endgame/pre-endgame candidates are scored by real `0 / 0.5 / 1` win outcomes.
     - Combines paired CRN difference `d_bar[k] = mean(Y[k] - Y[0])` with the
       `ZeroBerry-AS` prior `mu_0[k] = prior_wp[k] - prior_wp[0]` via precision-
       weighted Empirical Bayes shrinkage (`w_k = tau^2 / (tau^2 + SE_diff[k]^2)`),
       eliminating winner's curse at small `R` while letting large `R` override.
     - Optional Stage 2b sequential halving concentrates `worlds_r2` additional
       shared worlds on the top `halve_m2` contenders.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES, Policy
from zeroberry.env import CSRMovesView, GameContext, ObsView, VecGameEnv
from zeroberry.gcg_redactor import _board_to_cgp_rows
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.qnet import compute_rank_score_from_wp
from zeroberry.rack_infer import RackPosterior
import torch


class SearchCancelledError(Exception):
    """Raised when an interactive online search is cancelled via `cancel_event`."""


@dataclass
class SearchConfig:
    prop_k: int = 12
    search_m: int = 4
    worlds_r1: int = 16
    halve_m2: int = 0
    worlds_r2: int = 0
    halve_m3: int = 0
    worlds_r3: int = 0
    leaf_mode: str = "q_ply2"  # "q_ply2", "q_ply4", "as_ply2", "as_ply2_k1", "as_opp_de_ply2", "as_sym_de_ply2", "as_full_ply2", "as_full_ply4", "as_full_ply6", "as_de_ply4", "as_ply4", "as_ply6", "as_ply1", "as_ply1_k1"
    stage1_leaf_mode: str = ""  # if set (e.g. "as_ply2_k1"), use for Stage 2a screening and leaf_mode for Stage 2b
    stage3_leaf_mode: str = ""  # if set (e.g. "as_full_ply6"), use for Stage 2c final shootout
    leaf_fast_single: bool = False  # if True (and leaf_as_policy is None), evaluate inner leaves with 1 model, no TTA
    leaf_static_kv_cutoff: int | None = None  # optional Static-All-KV cutoff (e.g. 6) for midgame fast_single AS leaves (None = exact sparse_last_block)
    s0_static_kv_cutoff: int | None = None  # optional Static-All-KV cutoff for Stage-0 root ENS3+TTA when bag >= leaf_static_kv_min_bag
    leaf_static_kv_mode: str = "streamed"  # "streamed" | "fused"
    leaf_static_kv_min_bag: int = 15  # apply static_kv_cutoff only when root bag_size >= min_bag (keeps bag<=14 100% dense!)
    use_leaf_for_rollout_policy: bool = False  # if True and leaf_as_policy is set, also use it for inner rollout policy picks
    late_use_root_q: bool = False  # keep root Q for late-game (bag <= late_bag_thresh) PEG rollouts even when use_leaf_for_rollout_policy=True
    leaf_min_bag: int = 0  # only use leaf_as_policy (and its fast Q) when root bag_size >= leaf_min_bag (e.g. 8 keeps bag<=7 100% full-precision)
    rollout_as_min_bag: int = 0  # only use rollout_as_policy for inner rollout AS move selection when root bag_size >= rollout_as_min_bag (e.g. 15 = Stage-3 midgame only; 3 = midgame + bag 3..14)
    opp_as_k: int = 4  # top-K moves scored by AS in "as_ply2" / "as_full_ply*" modes
    late_bag_thresh: int = 7
    hybrid_bag_thresh: int = 0  # if >0 (e.g. 21), maximize CRN spread (/100) for bag > thresh and WP for bag <= thresh!
    late_worlds_cap: int = 0  # if >0, cap R1/R2 on bag <= late_bag_thresh to control p95 latency
    late_max_plies: int = 20
    late_include_stick: bool = False  # force-include pass & 1-in-the-bag sticking move when 1<=bag<=late_bag_thresh
    late_diverse_peg_cands: bool = False  # force-include pass + best empty/1-stick/2-stick/1-tile moves on bag<=late_bag_thresh
    late_peg_v2: bool = False  # Fable+Astra PEG v2: per-tiles_played candidate coverage + unbiased fresh Stage-2 confirmation
    late_peg_all_legal: bool = False  # Fable bitter-lesson PEG: score ALL legal moves with AS on 1<=bag<=7 (no Q/bucket scaffolding!)
    late_peg_prop_k: int = 0  # If >0, widen Stage-1 proposal K on 1<=bag<=7 (e.g., 48) without diluting midgame
    late_halve_m2: int = 6  # finalists confirmed on fresh independent worlds in late_peg_v2
    late_worlds_r2: int = 256  # fresh confirmation worlds in late_peg_v2
    late_stage1_tau_wp: float = 0.08  # moderate Stage-1 screening shrinkage in late_peg_v2
    late_search_m: int = 0  # if >0, widen Stage 2a candidate count M on 1<=bag<=late_bag_thresh
    late_prior_tau_wp: float = -1.0  # if >=0, override prior_tau_wp on bag<=late_bag_thresh (0.0 = unshrunk terminal WP!)
    late_rollout_as_k: int = 0  # if >0, use AS top-K instead of Q-greedy for pre-bag0 plies in bag 1..late_bag_thresh
    prior_tau_wp: float = 0.045
    calibrated_tau: tuple[float, float, float, float] | None = None  # Legacy 4-bucket self-play calibrated tau(b)
    tau_curve: tuple[float, float, float] | None = None  # Continuous self-play calibrated power law (c, b0, alpha): tau(b) = c * (max(b, 1) + b0)^(-alpha)
    early_exit_tau_mult: float = 0.0  # If >0, derive WP early-exit gap directly as early_exit_tau_mult * tau(b) (bitter-lesson replacement for 0.08)
    prune_tau_mult: float = 0.0  # If >0, derive WP pruning gap directly as prune_tau_mult * tau(b) (bitter-lesson replacement for 0.07 / 0.40)
    se_floor_wp: float = 0.005
    q_early_exit_wp_gap: float = 0.0  # if >0 and bag>late_bag_thresh, exit on confident Q before AS/search!
    early_exit_wp_gap: float = 0.08
    decided_wp_thresh: float = 0.99
    prune_wp_gap: float = 0.07
    adaptive_halve_z: float = 0.0  # if >0, skip Stage 2b when Stage 2a #1-#2 gap >= z * paired SE
    eoc_stop_eps: float = 0.0  # if >0 (WP units, e.g. 1e-4 = 1 bps), midgame Stage 2/3 whole-stage EB EOC early exit
    eoc_chunk_worlds: int = 96  # worlds per look when eoc_stop_eps > 0 (e.g. 96 -> looks at [96, 192, 288, 384])
    eoc_prune_cands: bool = False  # if True, budgeted per-candidate pruning inside _eval_worlds_with_eoc (sum EOC <= eps)
    late_eoc: bool = False  # if True, extend EB EOC (+ optional pruning) to Late 3..14 Stage 2 & Stage 3
    late_eoc_chunk_worlds: int = 48  # worlds per look for Late 3..14 Stage 2/3 EOC
    late_s1_eoc: bool = False  # if True, top-M2 budgeted EOC racing in Late 3..14 Stage 1
    late_s1_eoc_chunk_worlds: int = 16  # worlds per look for Late 3..14 Stage 1 racing
    use_endgame_solver: bool = True
    eg_backend: str = "magpie"  # "magpie" (default v1.5), "magpie_v2", "blood_late" (Blood Late 3..14 + MAGPIE Bag 0..2), or "blood" (all first_win WDL)
    blood_kwg_path: str | None = None  # optional override for NWL23.kwg path (default: third_party/MAGPIE/data/lexica/NWL23.kwg)
    blood_lib_path: str | None = None  # optional override for libblood_endgame.so
    blood_late_budget: int = 0  # Blood WDL movegen budget for Stage 2/3 late_eg_solve (0 = inherit late_eg_movegen_budget)
    blood_late_s1_budget: int = 0  # Blood WDL movegen budget for discarded Stage-1 screen (0 = inherit late_s1_eg_movegen_budget)
    blood_bag12_budget: int = 0  # Blood WDL movegen budget for bag 1/2 playout loops (0 = inherit bag1/2_eg_movegen_budget)
    blood_late_line_cache: bool = True  # enable Blood SWAR line play-table cache when budget >= 500
    blood_tt_bits: int = 15  # per-worker Blood TT size (2^15 = 1 MiB, deterministic across thread counts)
    blood_peg_bag12: bool = False  # if True, use deterministic MIT Blood solve_peg_family_mt for bag 1/2 bag-emptying candidates
    blood_peg_budget: int = 256  # per-cell Blood movegen budget for root bag 1/2 PEG
    blood_peg_honest_opp_budget: int = 64  # per-cell Blood movegen budget for bag2_honest_1tile opponent bag==1 info-set solves
    blood_peg_eg0_checkpoint: str | None = None  # optional frozen ZeroBerryEG0Net (mode='delta') clipped to Blood [cell_lo, cell_hi] on alive unproven cells
    allow_blood_fallback: bool = False  # opt-in for interactive local UI: fall back to MAGPIE + 1ply EG0 if default Blood lib isn't built yet (keep False in evals!)
    eg_plies: int = 0
    eg_soft_sec: float = 0.05
    eg_hard_sec: float = 0.15
    eg_movegen_budget: int = 0  # if >0, deterministic MAGPIE MovegenBudget (overrides eg_soft_sec/eg_hard_sec)
    eg_first_win: bool = False
    eg_close_fw_margin: int = 0  # if >0 and not eg_first_win, fallback to first_win only when |lead|<=margin & unsolved!
    eg_close_fw_exact_only: bool = False  # if True, adopt close-game first_win fallback ONLY when fw_exact and fw_not_loss
    eg_margin: int = 100
    eg_min_depth: int = 2
    late_eg_solve: bool = False
    late_eg_max_bag: int = 14  # only invoke late_eg_solve when root bag_size <= late_eg_max_bag
    late_eg_soft_sec: float = 0.008
    late_eg_hard_sec: float = 0.025
    late_eg_movegen_budget: int = 0  # if >0, deterministic MAGPIE MovegenBudget for late_eg_solve
    late_s1_eg_movegen_budget: int = 0  # if >0, Stage-1 specific MovegenBudget override (0 = inherit late_eg_movegen_budget)
    late_eg_retry: bool = False  # if True, retry solve_endgame on subsequent bag==0 plies after a budget cap
    late_s1_eg_retry: bool | None = None  # optional Stage-1 override of late_eg_retry (None = inherit)
    bag12_eg_retry: bool | None = None  # optional Bag 1-2 override of late_eg_retry (None = inherit)
    late_eg_no_trunc_fw: bool = False  # if True, never execute non-exact first_win moves (route directly to neural fallback)
    bag12_eg_no_trunc_fw: bool | None = None  # optional override of late_eg_no_trunc_fw specifically for bag 1-2 (None = inherit)
    late_eg_dual_fb: bool = False  # if True, intersect neural + truncated-EG fallback bounds on unproven bag 1-2 worlds
    bag12_interval_bnb: bool = False  # if True, certified interval BnB pruning (`ub < inc_lb`) on bag 1-2
    bag12_minimax_select: bool = False  # if True (with bag12_interval_bnb), select unresolved moves by minimax worst-case regret R_m (else est)
    bag12_escalate_budget: int = 0  # if >0 (with bag12_interval_bnb & base_budget>0), Phase-3 targeted EG escalation budget on overlapping unproven worlds
    bag12_cand0_first: bool = False  # if True, evaluate candidate 0 alone first when c_wp[0] >= decided_wp_thresh (fast 1.000 certification)
    bag12_no_decided_skip: bool = False  # if True, never skip bag 1-2 exact solver on >=0.99 or <=0.01 (uses cand0_first proof-only exit on >=0.99)
    use_exact_bag1: bool = False  # exact pure-rules hypergeometric enumeration over all <=8 bag tiles when bag==1!
    bag1_m: int = 10
    bag1_eg_soft_sec: float = 0.030
    bag1_eg_hard_sec: float = 0.100
    bag1_eg_movegen_budget: int = 0  # if >0, deterministic MAGPIE MovegenBudget for bag==1 exact solves
    use_exact_bag2: bool = False  # exact pure-rules hypergeometric/Bayesian enumeration over all <=36 bag pairs when bag==2!
    bag2_m: int = 14
    bag2_eg_soft_sec: float = 0.050
    bag2_eg_hard_sec: float = 0.150
    bag2_eg_movegen_budget: int = 0  # if >0, deterministic MAGPIE MovegenBudget for bag==2 exact solves
    bag2_honest_1tile: bool = False  # if True, evaluate threatening non-emptying bag==2 candidates vs exact info-set opp (fixes sloppy neural 1-tile inflation!)
    bag2_honest_opp_k: int = 8  # Q11 top-K shortlist for exact opponent bag==1 reply under bag2_honest_1tile
    bag2_honest_opp_budget: int = 2000  # deterministic MovegenBudget for exact opponent bag==1 reply under bag2_honest_1tile
    inner_exact_bag12: bool = False  # high-compute analysis mode: solve inner bag∈{1,2} rollout nodes from public info set (zero clairvoyance!)
    inner_exact_bag12_k: int = 8  # shortlist size for inner_exact_bag12
    inner_exact_bag12_eg_budget: int = 2000  # deterministic MovegenBudget for inner_exact_bag12
    inner_exact_bag12_proposer: str = "q"  # "q" (fast Q11) or "as" (high-recall root AS-10L) for inner_exact_bag12
    inner_eg0_checkpoint: str | None = None  # optional open-hands ZeroBerryEG0Net checkpoint for inner bag∈{1,2} rollouts
    inner_eg0_mode: str = "1ply"  # "0ply", "1ply", "c_fast_hybrid", or "blood_eg0"
    inner_eg0_proposer: str = "q"  # "q", "as4", "as", or "q_as4"
    inner_eg0_k: int = 8
    inner_eg0_refine_top_r: int = 3
    inner_eg0_k_opp: int = 8
    inner_eg0_c_budget: int = 500
    inner_eg0_s23_only: bool = False  # if True, only run inner EG0 on Stage 2/3 (allow_late_as=True), skipping discarded Stage 1 screen
    inner_eg0_max_bag: int = 14  # only invoke inner EG0 on Late roots with 3 <= bag_ref <= inner_eg0_max_bag (e.g. 7 = late-endgame bag 3..7 boundary)
    bag12_branch_and_bound: bool = True  # exact candidate-level B&B pruning in bag==1/2 (zero heuristics)
    infer_importance_weight: bool = False  # use unique un-resampled particles weighted by exact posterior + Kish ESS!
    stratified_belief_resample: bool = False  # unbiased stratified resampling (with shuffle) for unequal belief weights
    infer_max_bag: int = 86  # only apply rack inference when 1 <= bag <= infer_max_bag
    use_draw_cv: bool = False  # exact zero-mean 2-fold cross-fitted ply-0 draw-luck control variate (bag>14, uniform worlds)
    num_threads: int = 4
    seed: int = 20261212


def _stratified_resample_indices(
    w: np.ndarray,
    n_w: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unbiased stratified resampling (independent `U(r/R, (r+1)/R)` jitter per stratum)
    with randomized particle order and output shuffle so EOC prefix chunks remain exchangeable.
    Provably no higher variance than multinomial resampling for any linear estimator."""
    n_p = int(w.size)
    if n_w <= 0 or n_p <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n_p == 1:
        return np.zeros((n_w,), dtype=np.int64)
    perm_p = rng.permutation(n_p)
    w_ord = np.asarray(w[perm_p], dtype=np.float64)
    w_sum = float(w_ord.sum())
    if w_sum > 0.0:
        w_ord = w_ord / w_sum
    cdf = np.cumsum(w_ord)
    cdf[-1] = 1.0
    u = (np.arange(n_w, dtype=np.float64) + rng.random(n_w)) / float(n_w)
    idx_ord = np.searchsorted(cdf, u, side="right")
    np.clip(idx_ord, 0, n_p - 1, out=idx_ord)
    p_idx = perm_p[idx_ord]
    rng.shuffle(p_idx)
    return p_idx


def _compute_bag1_probs(
    unseen: np.ndarray,
    opp_posterior: RackPosterior | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(u_letters, u_probs)` for exact bag==1 tile distribution (hypergeometric or Bayesian)."""
    u_total = int(unseen.sum())
    if u_total <= 0:
        return np.empty((0,), dtype=np.uint8), np.empty((0,), dtype=np.float64)
    u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
    u_probs = unseen[u_letters].astype(np.float64) / float(u_total)
    if (
        opp_posterior is not None
        and opp_posterior.opp_exchanged is None
        and opp_posterior.weights.size > 0
        and np.all(np.isfinite(opp_posterior.weights))
    ):
        # Exact marginalization: P(bag = t | L_i) = (unseen[t] - L_i[t]) / (u_total - |L_i|)
        rem = unseen[None, u_letters].astype(np.float64) - opp_posterior.opp_leaves[:, u_letters].astype(np.float64)
        rem_sum = rem.sum(axis=1, keepdims=True)
        valid_p = np.all(rem >= 0.0, axis=1) & (rem_sum[:, 0] > 0.0)
        if np.any(valid_p):
            w_v = opp_posterior.weights[valid_p]
            w_sum = float(w_v.sum())
            if w_sum > 0.0:
                p_cond = rem[valid_p] / rem_sum[valid_p]
                u_post = (w_v[:, None] * p_cond).sum(axis=0) / w_sum
                if np.all(np.isfinite(u_post)) and float(u_post.sum()) > 0.0:
                    u_probs = u_post / float(u_post.sum())
    return u_letters, u_probs


def _compute_bag2_ordered_probs(
    unseen: np.ndarray,
    opp_posterior: RackPosterior | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(u_letters, p_ord [U, U])` for exact ordered bag==2 tile draws (hypergeometric or Bayesian)."""
    u_total = int(unseen.sum())
    if u_total < 2:
        return np.empty((0,), dtype=np.uint8), np.empty((0, 0), dtype=np.float64)
    u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
    U = int(u_letters.size)
    u_cnt = unseen[u_letters].astype(np.float64)
    p_ord = np.zeros((U, U), dtype=np.float64)
    denom = float(u_total * (u_total - 1))
    for a in range(U):
        ca = u_cnt[a]
        for b in range(U):
            cb = u_cnt[b] - (1.0 if a == b else 0.0)
            if cb > 0.0:
                p_ord[a, b] = (ca * cb) / denom

    if (
        opp_posterior is not None
        and opp_posterior.opp_exchanged is None
        and opp_posterior.weights.size > 0
        and np.all(np.isfinite(opp_posterior.weights))
    ):
        # Exact marginalization: P(t0, t1 | L_i) = (rem[t0]/R) * ((rem[t1] - 1[t0==t1])/(R - 1))
        rem = unseen[None, u_letters].astype(np.float64) - opp_posterior.opp_leaves[:, u_letters].astype(np.float64)
        rem_sum = rem.sum(axis=1)
        valid_p = np.all(rem >= 0.0, axis=1) & (rem_sum >= 2.0)
        if np.any(valid_p):
            w_v = opp_posterior.weights[valid_p]
            w_sum = float(w_v.sum())
            if w_sum > 0.0:
                rem_v = rem[valid_p]  # [V, U]
                rs_v = rem_sum[valid_p]  # [V]
                inv_den = w_v / (w_sum * rs_v * (rs_v - 1.0))  # [V]
                p_post = (rem_v * inv_den[:, None]).T @ rem_v  # [U, U]
                # Compute diagonal directly from rem_v * (rem_v - 1) and explicitly zero when unseen < 2
                # to prevent FP cancellation from creating tiny >0 weights on impossible doubled pairs (ae34fb9).
                diag_exact = (rem_v * np.maximum(rem_v - 1.0, 0.0) * inv_den[:, None]).sum(axis=0)
                diag_idx = np.arange(U)
                p_post[diag_idx, diag_idx] = np.where(u_cnt >= 2.0, diag_exact, 0.0)
                p_post = np.maximum(p_post, 0.0)
                ps = float(p_post.sum())
                if np.isfinite(ps) and ps > 0.0:
                    p_ord = p_post / ps
    return u_letters, p_ord


_CGP_ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _obs_slot_to_public_cgp(obs: ObsView, slot: int) -> str:
    """Serialize env `slot` strictly from the acting player's public information set (ZERO hidden-rack leak!).

    Constructs a deterministic dummy opponent rack of exact size `opp_rack_size` drawn alphabetically from
    public `unseen_counts` so MAGPIE reconstructs the exact `bag_size` and exact public `unseen_counts`
    without exposing the true hidden opponent rack or bag tile order.
    """
    bt = obs.board_tiles[slot].reshape(BOARD_DIM, BOARD_DIM)
    bb = obs.board_is_blank[slot].reshape(BOARD_DIM, BOARD_DIM)
    rows = _board_to_cgp_rows(bt, bb)
    rk = "".join(_CGP_ALPHA[t] * int(obs.my_rack[slot, t]) for t in range(ALPHABET_SIZE))
    rem = int(obs.opp_rack_size[slot])
    opp_chars: list[str] = []
    unseen = obs.unseen_counts[slot]
    for t in range(ALPHABET_SIZE):
        if rem <= 0:
            break
        take = min(rem, int(unseen[t]))
        if take > 0:
            opp_chars.append(_CGP_ALPHA[t] * take)
            rem -= take
    assert rem == 0, f"Public unseen pool smaller than opp_rack_size={int(obs.opp_rack_size[slot])} (rem={rem})"
    opp_rk = "".join(opp_chars)
    return (
        f"{rows} {rk}/{opp_rk} "
        f"{int(obs.my_score[slot])}/{int(obs.opp_score[slot])} "
        f"{int(obs.consecutive_scoreless[slot])}"
    )


def _move_sig_csr(csr: CSRMovesView, global_idx: int) -> tuple:
    return (
        int(csr.move_type[global_idx]),
        int(csr.row[global_idx]),
        int(csr.col[global_idx]),
        int(csr.dir[global_idx]),
        int(csr.tiles_length[global_idx]),
        int(csr.score[global_idx]),
        csr.tiles[global_idx].tobytes(),
        csr.tile_is_blank[global_idx].tobytes(),
    )


def _match_move_sig_in_slot(
    csr: CSRMovesView,
    slot: int,
    target_sig: tuple,
    hint_local: int = -1,
) -> int:
    lo = int(csr.move_offsets[slot])
    hi = int(csr.move_offsets[slot + 1])
    n = hi - lo
    if 0 <= hint_local < n and _move_sig_csr(csr, lo + hint_local) == target_sig:
        return hint_local
    for k in range(n):
        if _move_sig_csr(csr, lo + k) == target_sig:
            return k
    raise RuntimeError(f"Failed to match move signature {target_sig} in slot {slot} (n_moves={n})")


class OnlineASSearchPolicy:
    """Online single-game search driver over `AfterStateRerankerPolicy` + `VecGameEnv`."""

    def __init__(
        self,
        ctx: GameContext,
        as_policy: AfterStateRerankerPolicy,
        cfg: SearchConfig,
        leaf_as_policy: AfterStateRerankerPolicy | None = None,
        cached_vleaf: Any | None = None,
        rollout_as_policy: AfterStateRerankerPolicy | None = None,
        eg0_inner: Any | None = None,
        blood_solver: Any | None = None,
        blood_peg_eg0: Any | None = None,
    ) -> None:
        valid_modes = (
            "q_ply2",
            "q_ply4",
            "as_ply2",
            "as_ply2_k1",
            "as_ply2_vleaf",
            "as_opp_de_ply2",
            "as_sym_de_ply2",
            "as_full_ply2",
            "as_full_ply4",
            "as_full_ply6",
            "as_de_ply4",
            "as_sym_de_ply4",
            "as_ply4",
            "as_ply6",
            "as_ply1",
            "as_ply1_k1",
            "cached_vleaf",
            "late_terminal",
            "late_terminal_q",
        )
        if cfg.leaf_mode not in valid_modes:
            raise ValueError(f"Unsupported leaf_mode: {cfg.leaf_mode!r}")
        if cfg.stage1_leaf_mode and cfg.stage1_leaf_mode not in valid_modes:
            raise ValueError(f"Unsupported stage1_leaf_mode: {cfg.stage1_leaf_mode!r}")
        if cfg.stage3_leaf_mode and cfg.stage3_leaf_mode not in valid_modes:
            raise ValueError(f"Unsupported stage3_leaf_mode: {cfg.stage3_leaf_mode!r}")
        if (
            any(
                m in ("cached_vleaf", "as_ply2_vleaf")
                for m in (cfg.leaf_mode, cfg.stage1_leaf_mode, cfg.stage3_leaf_mode)
            )
            and cached_vleaf is None
        ):
            raise ValueError("cached_vleaf / as_ply2_vleaf leaf mode requires a non-None cached_vleaf evaluator")
        if cfg.calibrated_tau is not None and len(cfg.calibrated_tau) != 4:
            raise ValueError(f"calibrated_tau must have length 4, got {len(cfg.calibrated_tau)}")
        if cfg.tau_curve is not None and len(cfg.tau_curve) != 3:
            raise ValueError(f"tau_curve must have length 3 (c, b0, alpha), got {len(cfg.tau_curve)}")
        if cfg.bag2_honest_1tile and (cfg.bag12_interval_bnb or cfg.late_eg_dual_fb):
            raise ValueError("bag2_honest_1tile is not supported together with bag12_interval_bnb or late_eg_dual_fb")
        if cfg.blood_peg_bag12 and (cfg.bag12_interval_bnb or cfg.late_eg_dual_fb):
            raise ValueError("blood_peg_bag12 is not supported together with bag12_interval_bnb or late_eg_dual_fb")
        if cfg.inner_exact_bag12_proposer not in ("q", "as"):
            raise ValueError(
                f"inner_exact_bag12_proposer must be 'q' or 'as', got {cfg.inner_exact_bag12_proposer!r}"
            )
        if cfg.eg_backend not in ("magpie", "magpie_v2", "blood_late", "blood"):
            raise ValueError(
                f"eg_backend must be 'magpie', 'magpie_v2', 'blood_late', or 'blood', got {cfg.eg_backend!r}"
            )
        if int(cfg.inner_eg0_max_bag) < 3:
            raise ValueError(f"inner_eg0_max_bag must be >= 3, got {cfg.inner_eg0_max_bag!r}")
        self.ctx = ctx
        self.as_policy = as_policy
        self.leaf_as_policy = leaf_as_policy
        self.rollout_as_policy = rollout_as_policy
        self.cached_vleaf = cached_vleaf
        self._blood_solver: Any | None = None
        need_blood = (
            cfg.eg_backend in ("blood", "blood_late")
            or cfg.blood_peg_bag12
            or (cfg.inner_eg0_checkpoint is not None and str(cfg.inner_eg0_mode) == "blood_eg0")
        )
        if blood_solver is not None:
            self._blood_solver = blood_solver
        elif need_blood:
            import importlib.util as _ilu
            import warnings as _warnings
            from dataclasses import replace as _dc_replace
            from pathlib import Path as _Path

            repo_root = _Path(__file__).resolve().parent.parent
            bs_path = repo_root / "solvers/blood_endgame/blood_solver.py"
            spec_bs = _ilu.spec_from_file_location("zeroberry_blood_solver", str(bs_path))
            if spec_bs is None or spec_bs.loader is None:
                raise ImportError(f"Could not load Blood solver wrapper from {bs_path}")
            mod_bs = _ilu.module_from_spec(spec_bs)
            spec_bs.loader.exec_module(mod_bs)
            from zeroberry._lib import default_kwg_path as _default_kwg_path
            kwg_p = (
                _Path(cfg.blood_kwg_path)
                if cfg.blood_kwg_path
                else getattr(ctx, "_kwg_path", _default_kwg_path())
            )
            if cfg.allow_blood_fallback and cfg.blood_lib_path is None and not mod_bs.DEFAULT_LIB_PATH.exists():
                _warnings.warn(
                    f"Blood solver shared library not found at {mod_bs.DEFAULT_LIB_PATH}; "
                    "falling back to MAGPIE endgame solver and 1-ply EG0 inner mode. "
                    "Build Blood via `bash solvers/blood_endgame/build.sh` for faster late-game search.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                cfg = _dc_replace(
                    cfg,
                    eg_backend="magpie" if cfg.eg_backend in ("blood", "blood_late") else cfg.eg_backend,
                    blood_peg_bag12=False,
                    inner_eg0_mode="1ply" if str(cfg.inner_eg0_mode) == "blood_eg0" else str(cfg.inner_eg0_mode),
                )
                self.cfg = cfg
                self._blood_solver = None
            elif cfg.eg_backend in ("blood", "blood_late") or cfg.blood_peg_bag12:
                self._blood_solver = mod_bs.BloodEndgameSolver(kwg_p, lib_path=cfg.blood_lib_path)
        self._blood_peg_eg0: Any | None = None
        if blood_peg_eg0 is not None:
            self._blood_peg_eg0 = blood_peg_eg0
        elif cfg.blood_peg_bag12 and cfg.blood_peg_eg0_checkpoint:
            from zeroberry.models.eg0 import EG0ModelConfig, ZeroBerryEG0Net

            ck_eg = torch.load(cfg.blood_peg_eg0_checkpoint, map_location="cpu", weights_only=False)
            eg_cfg = EG0ModelConfig.from_dict(ck_eg["model_config"])
            if eg_cfg.mode != "delta":
                raise ValueError(f"blood_peg_eg0_checkpoint requires mode='delta', got {eg_cfg.mode!r}")
            m_eg = ZeroBerryEG0Net(eg_cfg).to(as_policy.device)
            m_eg.load_state_dict(ck_eg["model_state_dict"], strict=True)
            m_eg.eval()
            if as_policy.device.type == "mps":
                m_eg.half()
                if m_eg.delta_head is not None:
                    m_eg.delta_head.float()
                if m_eg.wdl_head is not None:
                    m_eg.wdl_head.float()
            self._blood_peg_eg0 = m_eg
        self._owns_eg0_inner = False
        if eg0_inner is not None:
            self.eg0_inner = eg0_inner
        elif cfg.inner_eg0_checkpoint:
            from zeroberry.eg0_inner import BatchedEG0InnerEvaluator

            self.eg0_inner = BatchedEG0InnerEvaluator(
                ctx=ctx,
                ckpt_path=cfg.inner_eg0_checkpoint,
                device=as_policy.device,
                mode=str(cfg.inner_eg0_mode),
                k_short=int(cfg.inner_eg0_k),
                refine_top_r=int(cfg.inner_eg0_refine_top_r),
                k_opp=int(cfg.inner_eg0_k_opp),
                c_budget=int(cfg.inner_eg0_c_budget),
                proposer=str(cfg.inner_eg0_proposer),
                num_threads=max(2, int(cfg.num_threads)),
                blood_solver=self._blood_solver,
                blood_kwg_path=cfg.blood_kwg_path,
                blood_lib_path=cfg.blood_lib_path,
            )
            self._owns_eg0_inner = True
        else:
            self.eg0_inner = None
        self.q_policy = (
            leaf_as_policy.proposal_policy
            if (cfg.use_leaf_for_rollout_policy and leaf_as_policy is not None)
            else as_policy.proposal_policy
        )
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.seed)

        eff_m1 = max(cfg.search_m, cfg.late_search_m, 40 if cfg.late_peg_v2 else 1)
        max_slots = max(
            1,
            eff_m1 * max(1, cfg.worlds_r1),
            max(1, cfg.halve_m2) * max(1, cfg.worlds_r2),
            (cfg.late_halve_m2 * cfg.late_worlds_r2) if cfg.late_peg_v2 else 1,
            max(1, cfg.halve_m3) * max(1, cfg.worlds_r3),
            (cfg.bag2_m * 36) if cfg.use_exact_bag2 else 1,
        )
        # Keep sim_vec sized to exact worst-case batch (cap at 1024 to eliminate partial-chunk slow path)
        self.sim_batch_size = min(max_slots, 1024)
        self._sim_vec = VecGameEnv(
            ctx,
            batch_size=self.sim_batch_size,
            num_threads=max(1, int(cfg.num_threads)),
            include_diagnostics=False,
        )
        # Telemetry counters
        self.total_moves = 0
        self.eg_solved_moves = 0
        self.bag1_solved_moves = 0
        self.bag1_exact_worlds = 0
        self.bag1_fallback_worlds = 0
        self.bag1_retry_exact_worlds = 0
        self.bag1_proven_worlds = 0
        self.bag1_unproven_worlds = 0
        self.bag1_retry_proven_worlds = 0
        self.bag1_retry_unproven_worlds = 0
        self.bag1_pruned_worlds = 0
        self.bag1_bnb_total_worlds = 0
        self.bag2_solved_moves = 0
        self.bag2_exact_worlds = 0
        self.bag2_fallback_worlds = 0
        self.bag2_retry_exact_worlds = 0
        self.bag2_proven_worlds = 0
        self.bag2_unproven_worlds = 0
        self.bag2_retry_proven_worlds = 0
        self.bag2_retry_unproven_worlds = 0
        self.bag2_pruned_worlds = 0
        self.bag2_bnb_total_worlds = 0
        self.bag2_honest_rechecks = 0
        self.bag2_honest_flips = 0
        self._inner_solver: OnlineASSearchPolicy | None = None
        self._inner_root_vec: VecGameEnv | None = None
        self._inner_b12_cache: dict[tuple[str, int], tuple] | None = None
        self.interval_contradictions = 0
        self._exact_bnb_pruning = bool(cfg.bag12_branch_and_bound)
        self._overlap_eg_gpu = self.as_policy.device.type in ("mps", "cuda")
        self.early_exit_moves = 0
        self.searched_moves = 0
        self.stage2_runs = 0
        self.stage3_runs = 0
        self.flip_moves = 0
        self.draw_cv_applied = 0
        self.eoc_early_exits = 0
        self.eoc_worlds_saved = 0
        self._last_eoc_eval_worlds = 0
        self.eg_cache_hits = 0
        # Non-reentrant per-choose_move exact bag==0 cache (valid when movegen_budget > 0, no wall timers)
        self._move_eg_cache: dict[tuple[bytes, bytes, bytes, bytes, int, int, int, int], tuple[bool, int, int]] | None = None
        self._tile_weights: np.ndarray | None = (
            self._extract_zero_prior_tile_weights() if cfg.use_draw_cv else None
        )

    @torch.inference_mode()
    def _extract_zero_prior_tile_weights(self) -> np.ndarray:
        """Extract a strictly zero-prior 27-dim single-tile value vector from our own ZeroBerryASNet."""
        dev = self.as_policy.device
        n = ALPHABET_SIZE
        bt = torch.zeros((n, 225), dtype=torch.long, device=dev)
        bb = torch.zeros((n, 225), dtype=torch.uint8, device=dev)
        cs = torch.zeros((n, 225, 2), dtype=torch.int32, device=dev)
        csc = torch.zeros((n, 225, 2), dtype=torch.int16, device=dev)
        anc = torch.zeros((n, 225, 2), dtype=torch.uint8, device=dev)
        np_m = torch.zeros((n, 225), dtype=torch.uint8, device=dev)
        lv = torch.eye(n, dtype=torch.uint8, device=dev)
        # In-distribution midgame unseen pool (~57 tiles = bag 50 + opp rack 7)
        un_mid = np.round(np.asarray(self.ctx.tile_counts, dtype=np.float64) * 0.57).astype(np.int16)
        un_base = np.maximum(un_mid[None, :] - np.eye(n, dtype=np.int16), 0)
        un = torch.from_numpy(un_base.astype(np.uint8)).to(dev)
        sc = torch.tensor([[200, 200, 50, 0, 7, 10]], dtype=torch.int16, device=dev).expand(n, -1)
        mt = torch.full((n,), 2, dtype=torch.uint8, device=dev)
        ms = torch.zeros((n,), dtype=torch.int16, device=dev)
        tp = torch.zeros((n,), dtype=torch.uint8, device=dev)
        bg = torch.zeros((n,), dtype=torch.uint8, device=dev)
        _, sp_f = self.as_policy._eval_as_batch(
            bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg, fast_single=True
        )
        w = sp_f.detach().cpu().numpy().astype(np.float64)
        w = w - float(w.mean())
        return w

    @staticmethod
    def _apply_crossfit_draw_cv(out_wp: np.ndarray, luck_mat: np.ndarray) -> np.ndarray:
        """Exact zero-mean 2-fold cross-fitted control variate adjustment on `[M, R]` values."""
        M, R = out_wp.shape
        if R < 8 or M < 1:
            return out_wp
        adj = out_wp.copy()
        even = np.arange(0, R, 2)
        odd = np.arange(1, R, 2)
        for fit_idx, app_idx in ((even, odd), (odd, even)):
            x = luck_mat[:, fit_idx]
            y = out_wp[:, fit_idx] - out_wp[:, fit_idx].mean(axis=1, keepdims=True)
            denom = float(np.sum(x * x))
            if denom > 1e-12:
                beta = float(np.sum(x * y) / denom)
                # Guard against extreme noisy slopes on tiny sample sizes
                beta = float(np.clip(beta, -5.0, 5.0))
                adj[:, app_idx] = out_wp[:, app_idx] - beta * luck_mat[:, app_idx]
        return adj

    def close(self) -> None:
        try:
            if getattr(self, "_owns_eg0_inner", False) and getattr(self, "eg0_inner", None) is not None:
                self.eg0_inner.close()
                self.eg0_inner = None
                self._owns_eg0_inner = False
        finally:
            try:
                if getattr(self, "_inner_solver", None) is not None:
                    self._inner_solver.close()
                    self._inner_solver = None
            finally:
                try:
                    if getattr(self, "_inner_root_vec", None) is not None:
                        self._inner_root_vec.close()
                        self._inner_root_vec = None
                finally:
                    if getattr(self, "_sim_vec", None) is not None:
                        self._sim_vec.close()
                        self._sim_vec = None

    def _ensure_inner_b12_solver(self, eg_budget: int) -> tuple[OnlineASSearchPolicy, VecGameEnv]:
        """Lazy-allocate non-recursive helper solver for public-info-set bag ∈ {1, 2} subproblems."""
        if self._inner_solver is None or self._inner_root_vec is None:
            b = max(1, int(eg_budget))
            inner_cfg = SearchConfig(
                prop_k=int(self.cfg.prop_k),
                search_m=1,
                worlds_r1=1,
                late_max_plies=int(self.cfg.late_max_plies),
                late_rollout_as_k=int(self.cfg.late_rollout_as_k),
                rollout_as_min_bag=int(self.cfg.rollout_as_min_bag),
                use_leaf_for_rollout_policy=bool(self.cfg.use_leaf_for_rollout_policy),
                late_use_root_q=bool(self.cfg.late_use_root_q),
                use_endgame_solver=True,
                eg_backend=str(self.cfg.eg_backend),
                blood_kwg_path=self.cfg.blood_kwg_path,
                blood_lib_path=self.cfg.blood_lib_path,
                blood_late_line_cache=bool(self.cfg.blood_late_line_cache),
                blood_bag12_budget=int(self.cfg.blood_bag12_budget),
                blood_tt_bits=int(self.cfg.blood_tt_bits),
                blood_peg_bag12=bool(self.cfg.blood_peg_bag12),
                blood_peg_budget=int(self.cfg.blood_peg_honest_opp_budget),
                blood_peg_honest_opp_budget=int(self.cfg.blood_peg_honest_opp_budget),
                blood_peg_eg0_checkpoint=self.cfg.blood_peg_eg0_checkpoint,
                late_eg_solve=True,
                late_eg_max_bag=int(self.cfg.late_eg_max_bag),
                late_eg_movegen_budget=b,
                late_eg_no_trunc_fw=True,
                late_eg_retry=False,
                use_exact_bag1=True,
                bag1_m=max(1, int(self.cfg.bag2_honest_opp_k), int(self.cfg.inner_exact_bag12_k)),
                bag1_eg_movegen_budget=b,
                use_exact_bag2=True,
                bag2_m=max(1, int(self.cfg.inner_exact_bag12_k)),
                bag2_eg_movegen_budget=b,
                bag12_eg_no_trunc_fw=False,
                bag12_eg_retry=False,
                bag12_branch_and_bound=True,
                bag12_interval_bnb=False,
                bag12_no_decided_skip=True,
                bag2_honest_1tile=False,
                inner_exact_bag12=False,
                num_threads=max(1, int(self.cfg.num_threads)),
                seed=int(self.cfg.seed),
            )
            self._inner_solver = OnlineASSearchPolicy(
                ctx=self.ctx,
                as_policy=self.as_policy,
                cfg=inner_cfg,
                leaf_as_policy=self.leaf_as_policy,
                rollout_as_policy=self.rollout_as_policy,
                blood_solver=self._blood_solver,
                blood_peg_eg0=self._blood_peg_eg0,
            )
            self._inner_root_vec = VecGameEnv(
                self.ctx, batch_size=1, num_threads=1, include_diagnostics=False
            )
        else:
            b = max(1, int(eg_budget))
            self._inner_solver.cfg.bag1_eg_movegen_budget = b
            self._inner_solver.cfg.bag2_eg_movegen_budget = b
            self._inner_solver.cfg.late_eg_movegen_budget = b
            self._inner_solver.cfg.eg_backend = str(self.cfg.eg_backend)
            self._inner_solver.cfg.blood_peg_bag12 = bool(self.cfg.blood_peg_bag12)
            self._inner_solver.cfg.blood_peg_budget = int(self.cfg.blood_peg_honest_opp_budget)
            self._inner_solver.cfg.blood_bag12_budget = int(self.cfg.blood_bag12_budget)
            self._inner_solver._blood_solver = self._blood_solver
            self._inner_solver._blood_peg_eg0 = self._blood_peg_eg0
        return self._inner_solver, self._inner_root_vec

    def _solve_public_b12_move_sig(
        self,
        public_cgp: str,
        *,
        turn_number: int,
        k_short: int,
        eg_budget: int,
        proposer: str = "q",
        cache: dict[tuple[str, int], tuple] | None = None,
    ) -> tuple:
        """Solve a bag ∈ {1, 2} decision strictly from its public CGP and public turn_number (ZERO hidden-rack leak!)."""
        ckey = (public_cgp, int(turn_number))
        if cache is not None:
            hit = cache.get(ckey)
            if hit is not None:
                return hit
        inner_srch, inner_vec = self._ensure_inner_b12_solver(eg_budget)
        inner_vec.load_cgp(public_cgp, slot=0, turn_number=int(turn_number))
        obs_i, csr_i = inner_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo_i = int(csr_i.move_offsets[0])
        hi_i = int(csr_i.move_offsets[1])
        n_leg = hi_i - lo_i
        assert n_leg > 0, f"Zero legal moves generated for public CGP: {public_cgp}"
        if n_leg == 1:
            sig = _move_sig_csr(csr_i, lo_i)
            if cache is not None:
                cache[ckey] = sig
            return sig
        m_lim = min(max(1, int(k_short)), n_leg)
        if proposer == "as":
            _, cl_a, wp_a, sp_a, nc_a = self.as_policy.score_top_k(
                obs_i,
                csr_i,
                np.array([True], dtype=np.bool_),
                top_k=m_lim,
                fast_single=True,
                use_coarse_filter=False,
            )
            n_sc = min(m_lim, int(nc_a[0]))
            c_loc = cl_a[0, :n_sc].astype(np.int32)
            c_wp = wp_a[0, :n_sc].astype(np.float32)
            c_sp = sp_a[0, :n_sc].astype(np.float32)
        else:
            q_pol = self.as_policy.proposal_policy
            with torch.inference_mode():
                _, wq, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                    obs_i, csr_i, np.array([0], dtype=np.int32), use_coarse_filter=False
                )
            wq_np = wq[:n_leg].cpu().numpy()
            c_loc = np.argsort(-wq_np, kind="stable")[:m_lim].astype(np.int32)
            c_wp = wq_np[c_loc].astype(np.float32)
            c_sp = np.zeros((m_lim,), dtype=np.float32)
        bag_i = int(obs_i.bag_size[0])
        if bag_i == 1:
            best_ml = inner_srch._solve_bag1_exact(
                inner_vec,
                obs_i,
                int(obs_i.player_on_turn[0]),
                c_loc,
                c_wp,
                c_sp,
                csr=csr_i,
                all_legal=(m_lim >= n_leg),
                cand0_first=False,
            )
        elif bag_i == 2:
            best_ml = inner_srch._solve_bag2_exact(
                inner_vec,
                obs_i,
                csr_i,
                int(obs_i.player_on_turn[0]),
                c_loc,
                c_wp,
                c_sp,
                all_legal=(m_lim >= n_leg),
                cand0_first=False,
            )
        else:
            best_ml = int(c_loc[0])
        sig = _move_sig_csr(csr_i, lo_i + int(best_ml))
        if cache is not None:
            cache[ckey] = sig
        return sig

    def __enter__(self) -> OnlineASSearchPolicy:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _eval_worlds_for_cands(
        self,
        parent_vec: VecGameEnv,
        root_mover: int,
        bag_size: int,
        cand_locals: np.ndarray,
        world_seeds: np.ndarray,
        *,
        leaf_mode_override: str | None = None,
        use_spread: bool = False,
        world_opp_leaves: np.ndarray | None = None,
        world_opp_exch: np.ndarray | None = None,
        parent_obs: ObsView | None = None,
        parent_csr: CSRMovesView | None = None,
        allow_late_as: bool = True,
        retry_eg_override: bool | None = None,
        eg_budget_override: int | None = None,
        out_world_racks: dict[str, np.ndarray] | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[str, str, int, int], None] | None = None,
        progress_stage: str = "",
        progress_detail: str = "",
    ) -> np.ndarray:
        """Evaluate `M` candidates across `R` shared worlds; returns `[M, R]` root WP (or spread/100 if use_spread)."""
        eff_leaf_mode = leaf_mode_override if leaf_mode_override else self.cfg.leaf_mode
        M = int(cand_locals.size)
        R = int(world_seeds.size)
        out_wp = np.empty((M, R), dtype=np.float64)
        if out_world_racks is not None:
            out_world_racks["opp_mr"] = np.zeros((M, R, ALPHABET_SIZE), dtype=np.uint8)
            out_world_racks["my_mr"] = np.zeros((M, R, ALPHABET_SIZE), dtype=np.uint8)
        S = self.sim_batch_size

        # Build flat list of `(m_idx, w_idx)` pairs ordered by world then candidate
        total = M * R
        src_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        seed_buf = np.zeros((S,), dtype=np.uint64)
        lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_leaves is not None else None
        ex_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_exch is not None else None

        if use_spread and eff_leaf_mode in ("late_terminal", "late_terminal_q"):
            raise ValueError(f"{eff_leaf_mode!r} leaf mode supports WP only (use_spread=False)")
        if out_world_racks is not None and eff_leaf_mode == "cached_vleaf":
            raise ValueError("out_world_racks capture is not supported for cached_vleaf early-return path")
        is_late = (not use_spread) and (
            bag_size <= self.cfg.late_bag_thresh or eff_leaf_mode in ("late_terminal", "late_terminal_q")
        )
        use_leaf_here = (self.leaf_as_policy is not None) and (bag_size >= int(self.cfg.leaf_min_bag))
        eff_leaf_skv_cut = (
            int(self.cfg.leaf_static_kv_cutoff)
            if (
                self.cfg.leaf_static_kv_cutoff is not None
                and bag_size >= int(self.cfg.leaf_static_kv_min_bag)
            )
            else None
        )
        eff_leaf_skv_mode = str(self.cfg.leaf_static_kv_mode)
        use_rollout_as_here = (
            self.rollout_as_policy is not None
            and bag_size >= int(self.cfg.rollout_as_min_bag)
        )
        leaf_pol_here = self.leaf_as_policy if use_leaf_here else None
        rollout_as_here = (
            self.rollout_as_policy
            if use_rollout_as_here
            else (
                self.leaf_as_policy
                if (self.cfg.use_leaf_for_rollout_policy and use_leaf_here)
                else self.as_policy
            )
        )
        q_pol_here = (
            self.leaf_as_policy.proposal_policy
            if (self.cfg.use_leaf_for_rollout_policy and use_leaf_here)
            else self.as_policy.proposal_policy
        )
        if eff_leaf_mode == "cached_vleaf":
            if (
                (not is_late)
                and bag_size >= int(self.cfg.leaf_min_bag)
                and self.cached_vleaf is not None
                and parent_obs is not None
                and parent_csr is not None
                and int(parent_obs.consecutive_scoreless[0]) < 5
            ):
                return self.cached_vleaf.eval_worlds_for_cands(
                    parent_obs,
                    parent_csr,
                    cand_locals,
                    world_seeds,
                    use_spread=use_spread,
                    world_opp_leaves=world_opp_leaves,
                    world_opp_exch=world_opp_exch,
                )
            # Explicit fallback to 2-ply AS (never silent fallthrough to q_ply2!) when scoreless>=5 or bag<leaf_min_bag
            eff_leaf_mode = "as_ply2_k1"
        want_draw_cv = (
            self.cfg.use_draw_cv
            and self._tile_weights is not None
            and (not is_late)
            and bag_size > 14
            and R >= 8
            and world_opp_leaves is None
            and parent_obs is not None
            and parent_csr is not None
            and int(parent_obs.consecutive_scoreless[0]) <= 3
            and eff_leaf_mode in ("as_ply2", "as_ply2_k1", "as_ply2_vleaf", "as_opp_de_ply2", "as_sym_de_ply2", "as_sym_de_ply4", "as_ply4", "as_ply6", "q_ply2", "q_ply4")
        )
        cv_valid = want_draw_cv
        luck_mat: np.ndarray | None = None
        cand_leaves: np.ndarray | None = None
        cand_draw_cnt: np.ndarray | None = None
        w_bar_u = 0.0
        if want_draw_cv:
            assert parent_obs is not None and parent_csr is not None and self._tile_weights is not None
            u_pre = parent_obs.unseen_counts[0].astype(np.float64)
            u_tot = float(u_pre.sum())
            if u_tot > 0.0:
                lo0 = int(parent_csr.move_offsets[0])
                cand_leaves = parent_csr.leave_counts[lo0 + cand_locals].astype(np.int16)  # [M, 27]
                rack_sz0 = int(parent_obs.my_rack[0].sum())
                cand_draw_cnt = (rack_sz0 - cand_leaves.sum(axis=1)).astype(np.int32)
                w_bar_u = float(np.dot(u_pre, self._tile_weights) / u_tot)
                luck_mat = np.zeros((M, R), dtype=np.float64)
            else:
                cv_valid = False

        def _terminal_wp_for_mask(term_mask: np.ndarray, wp_arr: np.ndarray) -> None:
            if not np.any(term_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            t_idx = np.flatnonzero(term_mask)
            my_s = s0[t_idx] if root_mover == 0 else s1[t_idx]
            op_s = s1[t_idx] if root_mover == 0 else s0[t_idx]
            sp = my_s - op_s
            if use_spread:
                wp_arr[t_idx] = sp.astype(np.float64) / 100.0
            else:
                wp_arr[t_idx] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

        for start in range(0, total, S):
            if cancel_event is not None and cancel_event.is_set():
                raise SearchCancelledError("Search cancelled")
            if progress_cb is not None:
                progress_cb(progress_stage, progress_detail, int(start), int(total))
            end = min(start + S, total)
            n_used = end - start
            src_buf[:n_used] = 0
            if n_used < S:
                src_buf[n_used:] = -1

            flat_indices = np.arange(start, end, dtype=np.int32)
            w_ids = flat_indices // M
            m_ids = flat_indices % M
            cand_buf[:n_used] = cand_locals[m_ids]
            seed_buf[:n_used] = world_seeds[w_ids]

            # Strictly public CRN (`preserve_opp_leave=False` or publicly inferred leave posterior)
            if lv_buf is not None and world_opp_leaves is not None:
                lv_buf[:n_used] = world_opp_leaves[w_ids]
                if ex_buf is not None and world_opp_exch is not None:
                    ex_buf[:n_used] = world_opp_exch[w_ids]
                obs1, csr1 = self._sim_vec.fork_crn_opp_leave_csr(
                    parent_vec,
                    src_buf,
                    cand_buf,
                    seed_buf,
                    lv_buf,
                    ex_buf,
                    sort_by_equity=False,
                    sort_moves=False,
                )
            else:
                obs1, csr1 = self._sim_vec.fork_crn_csr(
                    parent_vec,
                    src_buf,
                    cand_buf,
                    seed_buf,
                    sort_by_equity=False,
                    sort_moves=False,
                    preserve_opp_leave=False,
                )

            if out_world_racks is not None:
                # obs1 is on opponent's turn: obs1.my_rack == opp_rack, get_opp_racks() == root mover's refilled rack!
                out_world_racks["opp_mr"][m_ids, w_ids] = obs1.my_rack[:n_used]
                out_world_racks["my_mr"][m_ids, w_ids] = self._sim_vec.get_opp_racks()[:n_used]

            wp_chunk = np.zeros((n_used,), dtype=np.float64)
            active = np.zeros((S,), dtype=bool)
            active[:n_used] = True
            term1 = active & (obs1.game_over == 1)
            live1 = active & (obs1.game_over == 0)
            if cv_valid and np.any(term1):
                cv_valid = False
            _terminal_wp_for_mask(term1, wp_chunk)

            def _capture_ply0_draw_luck(obs2_view: ObsView, term2_mask: np.ndarray) -> None:
                nonlocal cv_valid
                if not cv_valid or luck_mat is None or cand_leaves is None or cand_draw_cnt is None or self._tile_weights is None:
                    return
                if np.any(term2_mask):
                    cv_valid = False
                    return
                # obs2 is back on root_mover's turn: my_rack == leave + ply-0 drawn tiles
                if not np.all(obs2_view.player_on_turn[:n_used] == root_mover):
                    cv_valid = False
                    return
                drawn = obs2_view.my_rack[:n_used].astype(np.int16) - cand_leaves[m_ids]
                if np.any(drawn < 0) or not np.all(drawn.sum(axis=1) == cand_draw_cnt[m_ids]):
                    cv_valid = False
                    return
                luck_vals = drawn.astype(np.float64) @ self._tile_weights - cand_draw_cnt[m_ids] * w_bar_u
                luck_mat[m_ids, w_ids] = luck_vals

            if np.any(live1):
                if is_late:
                    # Late game (bag <= late_bag_thresh): roll out live worlds to terminal with fast Q/AS
                    # (and optional 1-shot exact bag==0 first_win solve in deep BestBot tier).
                    run_eg_here = bool(
                        self.cfg.late_eg_solve
                        and (
                            bag_size <= int(self.cfg.late_eg_max_bag)
                            or eff_leaf_mode in ("late_terminal", "late_terminal_q")
                        )
                    )
                    if self.cfg.eg_backend in ("blood", "blood_late"):
                        eff_eg_bud = (
                            int(eg_budget_override)
                            if eg_budget_override is not None
                            else (
                                int(self.cfg.blood_late_budget)
                                if int(self.cfg.blood_late_budget) > 0
                                else self.cfg.late_eg_movegen_budget
                            )
                        )
                    else:
                        eff_eg_bud = (
                            int(eg_budget_override)
                            if eg_budget_override is not None
                            else self.cfg.late_eg_movegen_budget
                        )
                    self._run_late_playout_loop(
                        obs_cur=obs1,
                        csr_cur=csr1,
                        live_cur=live1.copy(),
                        wp_chunk=wp_chunk,
                        root_mover=root_mover,
                        bag_ref=bag_size,
                        run_eg=run_eg_here,
                        eg_soft_sec=self.cfg.late_eg_soft_sec,
                        eg_hard_sec=self.cfg.late_eg_hard_sec,
                        eg_movegen_budget=eff_eg_bud,
                        allow_late_as=allow_late_as,
                        eff_leaf_mode=eff_leaf_mode,
                        term_wp_fn=_terminal_wp_for_mask,
                        retry_eg_override=retry_eg_override,
                    )
                elif eff_leaf_mode in ("as_ply2", "as_ply2_k1", "as_ply2_vleaf", "as_opp_de_ply2", "as_sym_de_ply2", "as_full_ply2", "as_full_ply4", "as_full_ply6", "as_de_ply4", "as_sym_de_ply4"):
                    # Even-ply AS leaf:
                    # - as_ply2_k1 / as_ply2(opp_as_k==1): Q picks ply-1 & ply-2, AS scores single ply-2 after-state.
                    # - as_opp_de_ply2: AS top-K picks strong ply-1 opponent reply, then pure double-estimator ply-2 leaf!
                    # - as_de_ply4: AS top-K picks strong plies 1..3, Q picks ply-4, AS scores ply-4 leaf!
                    # - as_sym_de_ply4: 4-ply DE rollout: rollout_as picks plies 1..3 (model 0) & ply 4 (model 1 if ensemble), disjoint AS scores ply-4 leaf!
                    # - as_ply2(opp_as_k>1): Q picks ply-1, AS scores top-K ply-2 replies.
                    # - as_full_ply2/4/6: true AS-vs-AS neural rollout for 1/3/5 steps + AS leaf!
                    if eff_leaf_mode in ("as_full_ply2", "as_full_ply4", "as_full_ply6", "as_de_ply4", "as_sym_de_ply4"):
                        n_as_steps = 1 if eff_leaf_mode == "as_full_ply2" else (3 if eff_leaf_mode in ("as_full_ply4", "as_de_ply4", "as_sym_de_ply4") else 5)
                        obs_c, csr_c, live_c = obs1, csr1, live1.copy()
                        for _step in range(n_as_steps):
                            if not np.any(live_c):
                                break
                            st_envs, st_loc, _, _, st_nc = rollout_as_here.score_top_k(
                                obs_c, csr_c, live_c, top_k=max(1, self.cfg.opp_as_k),
                                fast_single=True, use_coarse_filter=True,
                            )
                            acts_c = np.full((S,), -1, dtype=np.int32)
                            for row_i, env_i in enumerate(st_envs):
                                acts_c[int(env_i)] = int(st_loc[row_i, 0]) if int(st_nc[row_i]) > 0 else 0
                            obs_c, csr_c = self._sim_vec.step_obs_gen_csr(
                                move_indices=acts_c,
                                auto_reply_policy=Policy.NONE,
                                env_mask=live_c.astype(np.uint8),
                                sort_by_equity=False,
                                sort_moves=False,
                            )
                            term_now = live_c & (obs_c.game_over == 1)
                            if _step == 0:
                                _capture_ply0_draw_luck(obs_c, term_now)
                            _terminal_wp_for_mask(term_now, wp_chunk)
                            live_c = live_c & (obs_c.game_over == 0)
                        if np.any(live_c):
                            if eff_leaf_mode in ("as_de_ply4", "as_sym_de_ply4"):
                                if eff_leaf_mode == "as_sym_de_ply4":
                                    m4_idx = 1 if len(rollout_as_here.extra_as_models) >= 1 else 0
                                    mv4_envs, mv4_loc, _, _, mv4_nc = rollout_as_here.score_top_k(
                                        obs_c, csr_c, live_c, top_k=max(1, self.cfg.opp_as_k),
                                        fast_single=True, model_idx=m4_idx, use_coarse_filter=True,
                                    )
                                    acts4 = np.full((S,), -1, dtype=np.int32)
                                    for row_i, env_i in enumerate(mv4_envs):
                                        acts4[int(env_i)] = int(mv4_loc[row_i, 0]) if int(mv4_nc[row_i]) > 0 else 0
                                else:
                                    m4_idx = 0
                                    acts4 = q_pol_here(obs_c, csr_c, live_c, use_coarse_filter=True)
                                if leaf_pol_here is not None:
                                    or_leaf = self._sim_vec.get_opp_racks()
                                    if (
                                        eff_leaf_mode == "as_sym_de_ply4"
                                        and rollout_as_here is leaf_pol_here
                                        and len(leaf_pol_here.extra_as_models) >= 2
                                    ):
                                        l4_envs, l4_wdl, l4_sp = leaf_pol_here.score_selected_moves(
                                            obs_c, csr_c, live_c, acts4, opp_racks=or_leaf,
                                            model_idx=2, fast_single=bool(self.cfg.leaf_fast_single),
                                        )
                                    else:
                                        lf_excl = (
                                            m4_idx
                                            if (
                                                eff_leaf_mode == "as_sym_de_ply4"
                                                and rollout_as_here is leaf_pol_here
                                                and len(leaf_pol_here.extra_as_models) >= 1
                                            )
                                            else None
                                        )
                                        l4_envs, l4_wdl, l4_sp = leaf_pol_here.score_selected_moves(
                                            obs_c, csr_c, live_c, acts4, opp_racks=or_leaf,
                                            exclude_model_idx=lf_excl,
                                        )
                                elif self.cfg.leaf_fast_single and eff_leaf_mode == "as_sym_de_ply4":
                                    ro_models = [rollout_as_here.as_model, *rollout_as_here.extra_as_models]
                                    is_disjoint_ro = (rollout_as_here is not self.as_policy) and all(
                                        m is not self.as_policy.as_model for m in ro_models
                                    )
                                    lf_idx = (
                                        0
                                        if is_disjoint_ro
                                        else (2 if len(self.as_policy.extra_as_models) >= 2 else 0)
                                    )
                                    eff_skv_l4 = (
                                        eff_leaf_skv_cut
                                        if (
                                            eff_leaf_skv_cut is not None
                                            and int(obs_c.bag_size[live_c].min()) >= int(self.cfg.leaf_static_kv_min_bag)
                                        )
                                        else None
                                    )
                                    l4_envs, l4_wdl, l4_sp = self.as_policy.score_selected_moves(
                                        obs_c, csr_c, live_c, acts4, fast_single=True, model_idx=lf_idx,
                                        static_kv_cutoff=eff_skv_l4, static_kv_mode=eff_leaf_skv_mode,
                                    )
                                else:
                                    excl = (
                                        m4_idx
                                        if (
                                            eff_leaf_mode == "as_sym_de_ply4"
                                            and rollout_as_here is self.as_policy
                                            and len(self.as_policy.extra_as_models) >= 1
                                        )
                                        else None
                                    )
                                    l4_envs, l4_wdl, l4_sp = self.as_policy.score_selected_moves(
                                        obs_c, csr_c, live_c, acts4,
                                        fast_single=bool(self.cfg.leaf_fast_single),
                                        exclude_model_idx=excl,
                                    )
                                same_side = obs_c.player_on_turn[l4_envs] == root_mover
                                if use_spread:
                                    sp_mover = l4_sp.astype(np.float64) / 100.0
                                    wp_chunk[l4_envs] = np.where(same_side, sp_mover, -sp_mover)
                                else:
                                    wp_mover = l4_wdl[:, 2].astype(np.float64) + 0.5 * l4_wdl[:, 1].astype(np.float64)
                                    wp_chunk[l4_envs] = np.where(same_side, wp_mover, 1.0 - wp_mover)
                            else:
                                lf_envs, _, lf_wp, lf_sp, lf_nc = self.as_policy.score_top_k(
                                    obs_c, csr_c, live_c, top_k=max(1, self.cfg.opp_as_k)
                                )
                                wp_chunk[lf_envs] = 0.0 if use_spread else 0.5
                                for row_i, env_i in enumerate(lf_envs):
                                    nc_i = int(lf_nc[row_i])
                                    if nc_i > 0:
                                        same_side = int(obs_c.player_on_turn[int(env_i)]) == root_mover
                                        if use_spread:
                                            v = float(np.max(lf_sp[row_i, :nc_i])) / 100.0
                                            wp_chunk[env_i] = v if same_side else -v
                                        else:
                                            v = float(np.max(lf_wp[row_i, :nc_i]))
                                            wp_chunk[env_i] = v if same_side else (1.0 - v)
                    else:
                        if eff_leaf_mode in ("as_opp_de_ply2", "as_sym_de_ply2"):
                            opp_envs, opp_loc, _, _, opp_nc = rollout_as_here.score_top_k(
                                obs1, csr1, live1, top_k=max(1, self.cfg.opp_as_k),
                                fast_single=True, use_coarse_filter=True,
                            )
                            opp_acts = np.full((S,), -1, dtype=np.int32)
                            for row_i, env_i in enumerate(opp_envs):
                                opp_acts[int(env_i)] = int(opp_loc[row_i, 0]) if int(opp_nc[row_i]) > 0 else 0
                        else:
                            opp_acts = q_pol_here(obs1, csr1, live1, use_coarse_filter=True)
                        obs2, csr2 = self._sim_vec.step_obs_gen_csr(
                            move_indices=opp_acts,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live1.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term2 = live1 & (obs2.game_over == 1)
                        live2 = live1 & (obs2.game_over == 0)
                        _capture_ply0_draw_luck(obs2, term2)
                        _terminal_wp_for_mask(term2, wp_chunk)
                        if np.any(live2):
                            if eff_leaf_mode == "as_sym_de_ply2":
                                # Symmetric AS-vs-AS cross-model double-estimator:
                                # ply-1 opp picked by model 0, ply-2 mover picked by model 1 (if ensemble),
                                # then leaf evaluated by strictly disjoint model 2 when >=3 models exist
                                # (zero min-bias AND zero max-bias!), else excluding m2_idx.
                                m2_idx = 1 if len(rollout_as_here.extra_as_models) >= 1 else 0
                                mv2_envs, mv2_loc, _, _, mv2_nc = rollout_as_here.score_top_k(
                                    obs2, csr2, live2, top_k=max(1, self.cfg.opp_as_k),
                                    fast_single=True, model_idx=m2_idx, use_coarse_filter=True,
                                )
                                acts2 = np.full((S,), -1, dtype=np.int32)
                                for row_i, env_i in enumerate(mv2_envs):
                                    acts2[int(env_i)] = int(mv2_loc[row_i, 0]) if int(mv2_nc[row_i]) > 0 else 0
                                if leaf_pol_here is not None:
                                    or_leaf = self._sim_vec.get_opp_racks()
                                    if rollout_as_here is leaf_pol_here and len(leaf_pol_here.extra_as_models) >= 2:
                                        # 3-role strictly disjoint DE: model 0=opp, model 1=mover, model 2=leaf!
                                        l2_envs, l2_wdl, l2_sp = leaf_pol_here.score_selected_moves(
                                            obs2, csr2, live2, acts2, opp_racks=or_leaf,
                                            model_idx=2, fast_single=bool(self.cfg.leaf_fast_single),
                                        )
                                    else:
                                        lf_excl = (
                                            m2_idx
                                            if (rollout_as_here is leaf_pol_here and len(leaf_pol_here.extra_as_models) >= 1)
                                            else None
                                        )
                                        l2_envs, l2_wdl, l2_sp = leaf_pol_here.score_selected_moves(
                                            obs2, csr2, live2, acts2, opp_racks=or_leaf, exclude_model_idx=lf_excl
                                        )
                                elif self.cfg.leaf_fast_single:
                                    # Single model, no TTA: if rollout_as_here uses a strictly disjoint model object,
                                    # primary model 0 (strongest Gen-12 10L) is already disjoint;
                                    # otherwise use model 2 (disjoint from models 0 & 1).
                                    ro_models = [rollout_as_here.as_model, *rollout_as_here.extra_as_models]
                                    is_disjoint_ro = (rollout_as_here is not self.as_policy) and all(
                                        m is not self.as_policy.as_model for m in ro_models
                                    )
                                    lf_idx = (
                                        0
                                        if is_disjoint_ro
                                        else (2 if len(self.as_policy.extra_as_models) >= 2 else 0)
                                    )
                                    eff_skv_l2s = (
                                        eff_leaf_skv_cut
                                        if (
                                            eff_leaf_skv_cut is not None
                                            and int(obs2.bag_size[live2].min()) >= int(self.cfg.leaf_static_kv_min_bag)
                                        )
                                        else None
                                    )
                                    l2_envs, l2_wdl, l2_sp = self.as_policy.score_selected_moves(
                                        obs2, csr2, live2, acts2, fast_single=True, model_idx=lf_idx,
                                        static_kv_cutoff=eff_skv_l2s, static_kv_mode=eff_leaf_skv_mode,
                                    )
                                else:
                                    ro_models = [rollout_as_here.as_model, *rollout_as_here.extra_as_models]
                                    is_disjoint_ro = (rollout_as_here is not self.as_policy) and all(
                                        m is not self.as_policy.as_model
                                        and all(m is not em for em in self.as_policy.extra_as_models)
                                        for m in ro_models
                                    )
                                    excl = (
                                        None
                                        if is_disjoint_ro
                                        else (m2_idx if len(self.as_policy.extra_as_models) >= 1 else None)
                                    )
                                    l2_envs, l2_wdl, l2_sp = self.as_policy.score_selected_moves(
                                        obs2, csr2, live2, acts2, exclude_model_idx=excl
                                    )
                                if use_spread:
                                    wp_chunk[l2_envs] = l2_sp.astype(np.float64) / 100.0
                                else:
                                    wp_chunk[l2_envs] = (
                                        l2_wdl[:, 2].astype(np.float64) + 0.5 * l2_wdl[:, 1].astype(np.float64)
                                    )
                            elif eff_leaf_mode == "as_ply2_vleaf":
                                # Rack-conditioned double-estimator ply-2 leaf reusing AS12 trunk tokens:
                                # Q picks ply-2 move -> CachedVLeaf scores single after-state with exact
                                # simulated (opp_rack, my_rack_after) from the CRN world!
                                assert self.cached_vleaf is not None
                                q_acts2 = q_pol_here(obs2, csr2, live2, use_coarse_filter=True)
                                l2_envs = np.flatnonzero(live2).astype(np.int32)
                                L2 = int(l2_envs.size)
                                opp_rack_ply2 = self._sim_vec.get_opp_racks()[l2_envs].copy()
                                chosen_loc = q_acts2[l2_envs]
                                flat_m = csr2.move_offsets[l2_envs] + chosen_loc
                                pre_bt = obs2.board_tiles[l2_envs].reshape(L2, BOARD_SQUARES)
                                pre_bb = obs2.board_is_blank[l2_envs].reshape(L2, BOARD_SQUARES)
                                as_v = self.cached_vleaf._pool.compute(
                                    pre_board_tiles=pre_bt,
                                    pre_board_is_blank=pre_bb,
                                    parent_idx=np.arange(L2, dtype=np.int32),
                                    move_type=csr2.move_type[flat_m],
                                    row=csr2.row[flat_m],
                                    col=csr2.col[flat_m],
                                    direction=csr2.dir[flat_m],
                                    tiles_length=csr2.tiles_length[flat_m],
                                    tiles=csr2.tiles[flat_m],
                                    tile_is_blank=csr2.tile_is_blank[flat_m],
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
                                    ret = (
                                        pre_rack[ex_m].astype(np.int16)
                                        - lv_arr[ex_m].astype(np.int16)
                                    )
                                    pre_unseen[ex_m] = np.clip(
                                        pre_unseen[ex_m].astype(np.int16) + ret, 0, 255
                                    ).astype(np.uint8)

                                obs3, _ = self._sim_vec.step_obs_gen_csr(
                                    move_indices=q_acts2,
                                    auto_reply_policy=Policy.NONE,
                                    env_mask=live2.astype(np.uint8),
                                    sort_by_equity=False,
                                    sort_moves=False,
                                )
                                term3 = live2 & (obs3.game_over == 1)
                                _terminal_wp_for_mask(term3, wp_chunk)
                                live3_loc = np.flatnonzero(obs3.game_over[l2_envs] == 0)
                                if live3_loc.size > 0:
                                    my_rack_after_ply2 = self._sim_vec.get_opp_racks()[l2_envs[live3_loc]].copy()
                                    opp_rack_live = opp_rack_ply2[live3_loc]
                                    cv = self.cached_vleaf
                                    bs_cv = max(1, int(self.as_policy.as_batch_size))
                                    n_live3 = int(live3_loc.size)
                                    vals_live3 = np.empty((n_live3,), dtype=np.float64)

                                    def _to_cv(a: np.ndarray) -> torch.Tensor:
                                        if not a.flags["C_CONTIGUOUS"]:
                                            a = np.ascontiguousarray(a)
                                        return torch.from_numpy(a).to(cv.device, non_blocking=True)

                                    with torch.inference_mode(), torch.amp.autocast(
                                        device_type=cv.device.type, dtype=cv.amp_dtype, enabled=cv.use_amp
                                    ):
                                        for s_cv in range(0, n_live3, bs_cv):
                                            e_cv = min(s_cv + bs_cv, n_live3)
                                            sub = live3_loc[s_cv:e_cv]
                                            tout = cv.as_model.forward_with_tokens(
                                                board_tiles=_to_cv(as_v.board_tiles[sub]),
                                                board_is_blank=_to_cv(as_v.board_is_blank[sub]),
                                                cross_sets=_to_cv(as_v.cross_sets[sub].astype(np.int32, copy=False)),
                                                cross_scores=_to_cv(as_v.cross_scores[sub]),
                                                anchors=_to_cv(as_v.anchors[sub]),
                                                newly_placed=_to_cv(as_v.newly_placed[sub]),
                                                leave_counts=_to_cv(lv_arr[sub]),
                                                unseen_counts=_to_cv(pre_unseen[sub]),
                                                pre_scalars=_to_cv(pre_sc[sub]),
                                                move_type=_to_cv(mt_arr[sub]),
                                                move_score=_to_cv(ms_arr[sub]),
                                                tiles_played=_to_cv(tp_arr[sub]),
                                                is_bingo=_to_cv(bg_arr[sub]),
                                            )
                                            cache = cv.vleaf_model.encode_cache(tout)
                                            w_log, w_sp, _ = cv.vleaf_model.score_worlds(
                                                cache,
                                                _to_cv(opp_rack_live[s_cv:e_cv, None, :]),
                                                _to_cv(my_rack_after_ply2[s_cv:e_cv, None, :]),
                                            )
                                            if use_spread:
                                                vals_live3[s_cv:e_cv] = w_sp[:, 0].float().cpu().numpy().astype(np.float64)
                                            else:
                                                pv = torch.softmax(w_log[:, 0, :].float(), dim=-1)
                                                vals_live3[s_cv:e_cv] = (pv[:, 2] + 0.5 * pv[:, 1]).cpu().numpy().astype(np.float64)
                                    wp_chunk[l2_envs[live3_loc]] = vals_live3
                            elif eff_leaf_mode in ("as_ply2_k1", "as_opp_de_ply2") or (
                                eff_leaf_mode == "as_ply2" and self.cfg.opp_as_k == 1
                            ):
                                # Pure double-estimator leaf: Q picks 1 ply-2 move, AS (or V_leaf) scores its single after-state
                                q_acts2 = q_pol_here(obs2, csr2, live2, use_coarse_filter=True)
                                if leaf_pol_here is not None:
                                    or_leaf = self._sim_vec.get_opp_racks()
                                    l2_envs, l2_wdl, l2_sp = leaf_pol_here.score_selected_moves(
                                        obs2, csr2, live2, q_acts2, opp_racks=or_leaf,
                                        fast_single=bool(self.cfg.leaf_fast_single),
                                    )
                                else:
                                    eff_skv_l2k = (
                                        eff_leaf_skv_cut
                                        if (
                                            eff_leaf_skv_cut is not None
                                            and int(obs2.bag_size[live2].min()) >= int(self.cfg.leaf_static_kv_min_bag)
                                        )
                                        else None
                                    )
                                    l2_envs, l2_wdl, l2_sp = self.as_policy.score_selected_moves(
                                        obs2, csr2, live2, q_acts2,
                                        fast_single=bool(self.cfg.leaf_fast_single),
                                        static_kv_cutoff=eff_skv_l2k, static_kv_mode=eff_leaf_skv_mode,
                                    )
                                if use_spread:
                                    wp_chunk[l2_envs] = l2_sp.astype(np.float64) / 100.0
                                else:
                                    wp_chunk[l2_envs] = (
                                        l2_wdl[:, 2].astype(np.float64) + 0.5 * l2_wdl[:, 1].astype(np.float64)
                                    )
                            else:
                                l2_envs, _, l2_wp, l2_sp, l2_nc = self.as_policy.score_top_k(
                                    obs2, csr2, live2, top_k=max(1, self.cfg.opp_as_k)
                                )
                                wp_chunk[l2_envs] = 0.0 if use_spread else 0.5
                                for row_i, env_i in enumerate(l2_envs):
                                    nc_i = int(l2_nc[row_i])
                                    if nc_i > 0:
                                        if use_spread:
                                            wp_chunk[env_i] = float(np.max(l2_sp[row_i, :nc_i])) / 100.0
                                        else:
                                            wp_chunk[env_i] = float(np.max(l2_wp[row_i, :nc_i]))
                elif eff_leaf_mode in ("as_ply4", "as_ply6"):
                    # Even-ply fast Q rollout (3 steps for ply-4, 5 steps for ply-6) + double-estimator AS leaf!
                    n_q_steps = 3 if eff_leaf_mode == "as_ply4" else 5
                    obs_c, csr_c, live_c = obs1, csr1, live1.copy()
                    for _step in range(n_q_steps):
                        if not np.any(live_c):
                            break
                        acts_c = q_pol_here(obs_c, csr_c, live_c)
                        obs_c, csr_c = self._sim_vec.step_obs_gen_csr(
                            move_indices=acts_c,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live_c.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term_now = live_c & (obs_c.game_over == 1)
                        if _step == 0:
                            _capture_ply0_draw_luck(obs_c, term_now)
                        _terminal_wp_for_mask(term_now, wp_chunk)
                        live_c = live_c & (obs_c.game_over == 0)
                    if np.any(live_c):
                        q_acts4 = q_pol_here(obs_c, csr_c, live_c)
                        if leaf_pol_here is not None:
                            or_leaf = self._sim_vec.get_opp_racks()
                            l4_envs, l4_wdl, l4_sp = leaf_pol_here.score_selected_moves(
                                obs_c, csr_c, live_c, q_acts4, opp_racks=or_leaf
                            )
                        else:
                            l4_envs, l4_wdl, l4_sp = self.as_policy.score_selected_moves(
                                obs_c, csr_c, live_c, q_acts4,
                                fast_single=bool(self.cfg.leaf_fast_single),
                            )
                        same_side = obs_c.player_on_turn[l4_envs] == root_mover
                        if use_spread:
                            sp_mover = l4_sp.astype(np.float64) / 100.0
                            wp_chunk[l4_envs] = np.where(same_side, sp_mover, -sp_mover)
                        else:
                            wp_mover = l4_wdl[:, 2].astype(np.float64) + 0.5 * l4_wdl[:, 1].astype(np.float64)
                            wp_chunk[l4_envs] = np.where(same_side, wp_mover, 1.0 - wp_mover)
                elif eff_leaf_mode == "as_ply1_k1":
                    # Fast 1-ply double-estimator: Q picks 1 opp reply, AS (or leaf_as_policy) scores opp after-state
                    opp_acts1 = q_pol_here(obs1, csr1, live1)
                    if leaf_pol_here is not None:
                        or_leaf = self._sim_vec.get_opp_racks()
                        l1_envs, l1_wdl, l1_sp = leaf_pol_here.score_selected_moves(
                            obs1, csr1, live1, opp_acts1, opp_racks=or_leaf
                        )
                    else:
                        l1_envs, l1_wdl, l1_sp = self.as_policy.score_selected_moves(
                            obs1, csr1, live1, opp_acts1,
                            fast_single=bool(self.cfg.leaf_fast_single),
                        )
                    if use_spread:
                        wp_chunk[l1_envs] = -l1_sp.astype(np.float64) / 100.0
                    else:
                        wp_opp = l1_wdl[:, 2].astype(np.float64) + 0.5 * l1_wdl[:, 1].astype(np.float64)
                        wp_chunk[l1_envs] = 1.0 - wp_opp
                elif eff_leaf_mode == "as_ply1":
                    # Astra S2: ZeroBerry-AS evaluates opponent's top-opp_as_k replies;
                    # opponent picks max value -> root leaf value = 1 - max(opp_wp) or -max(opp_sp)/100 (Astra A03)!
                    # Leaf evaluation uses leaf_pol_here (if configured) else self.as_policy (never rollout_as_policy!).
                    eval_pol1 = leaf_pol_here if (self.cfg.use_leaf_for_rollout_policy and leaf_pol_here is not None) else self.as_policy
                    live1_envs, _, opp_wp, opp_sp, opp_nc = eval_pol1.score_top_k(
                        obs1, csr1, live1, top_k=self.cfg.opp_as_k,
                        fast_single=bool(self.cfg.leaf_fast_single),
                    )
                    wp_chunk[live1_envs] = 0.0 if use_spread else 0.5
                    for row_i, env_i in enumerate(live1_envs):
                        nc_i = int(opp_nc[row_i])
                        if nc_i > 0:
                            if use_spread:
                                wp_chunk[env_i] = -float(np.max(opp_sp[row_i, :nc_i])) / 100.0
                            else:
                                wp_chunk[env_i] = 1.0 - float(np.max(opp_wp[row_i, :nc_i]))
                else:
                    # Even-ply Q rollouts ("q_ply2" = 1 step, "q_ply4" = 3 steps):
                    # evaluates from root's perspective with refilled rack (preserves leave & bingos!).
                    n_roll_steps = 3 if eff_leaf_mode == "q_ply4" else 1
                    obs_c, csr_c, live_c = obs1, csr1, live1.copy()
                    for _step in range(n_roll_steps):
                        if not np.any(live_c):
                            break
                        acts_c = q_pol_here(obs_c, csr_c, live_c)
                        obs_c, csr_c = self._sim_vec.step_obs_gen_csr(
                            move_indices=acts_c,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live_c.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term_now = live_c & (obs_c.game_over == 1)
                        if _step == 0:
                            _capture_ply0_draw_luck(obs_c, term_now)
                        _terminal_wp_for_mask(term_now, wp_chunk)
                        live_c = live_c & (obs_c.game_over == 0)
                    if np.any(live_c):
                        _, wdl_l, sp_l = q_pol_here.best_move_values(obs_c, csr_c, live_c)
                        l_idx = np.flatnonzero(live_c)
                        same_side = obs_c.player_on_turn[l_idx] == root_mover
                        if use_spread:
                            sp_mover = sp_l[l_idx].astype(np.float64) / 100.0
                            wp_chunk[l_idx] = np.where(same_side, sp_mover, -sp_mover)
                        else:
                            wp_mover = wdl_l[l_idx, 2] + 0.5 * wdl_l[l_idx, 1]
                            wp_chunk[l_idx] = np.where(same_side, wp_mover, 1.0 - wp_mover)

            out_wp[m_ids, w_ids] = wp_chunk

        if cv_valid and luck_mat is not None:
            self.draw_cv_applied += 1
            out_wp = self._apply_crossfit_draw_cv(out_wp, luck_mat)
        return out_wp

    def _eval_late_policy_into(
        self,
        obs_cur: ObsView,
        csr_cur: CSRMovesView,
        mask: np.ndarray,
        acts_cur: np.ndarray,
        *,
        bag_ref: int,
        allow_late_as: bool,
        eff_leaf_mode: str,
        eg_cache_budget: int = 0,
    ) -> None:
        if not np.any(mask):
            return
        if (
            self.eg0_inner is not None
            and 3 <= bag_ref <= int(self.cfg.inner_eg0_max_bag)
            and (allow_late_as or not self.cfg.inner_eg0_s23_only)
        ):
            b12_m = mask & ((obs_cur.bag_size == 1) | (obs_cur.bag_size == 2))
            if np.any(b12_m):
                if self._inner_b12_cache is None:
                    self._inner_b12_cache = {}
                self.eg0_inner.pick_moves_batch(
                    self._sim_vec,
                    obs_cur,
                    csr_cur,
                    b12_m,
                    acts_cur,
                    q_policy=self.as_policy.proposal_policy,
                    rollout_as_policy=self.rollout_as_policy,
                    root_as_policy=self.as_policy,
                    cache=self._inner_b12_cache,
                    slot_to_cgp_fn=_obs_slot_to_public_cgp,
                    move_sig_fn=_move_sig_csr,
                    match_sig_fn=_match_move_sig_in_slot,
                    compute_b1_fn=_compute_bag1_probs,
                    compute_b2_fn=_compute_bag2_ordered_probs,
                    eg_cache=self._move_eg_cache,
                    eg_cache_budget=int(eg_cache_budget),
                )
                mask = mask & (~b12_m)
                if not np.any(mask):
                    return
        if self.cfg.inner_exact_bag12 and bag_ref >= 3:
            b12_m = mask & ((obs_cur.bag_size == 1) | (obs_cur.bag_size == 2))
            if np.any(b12_m):
                cache = self._inner_b12_cache
                k_sh = max(1, int(self.cfg.inner_exact_bag12_k))
                bud = max(1, int(self.cfg.inner_exact_bag12_eg_budget))
                for ei_np in np.flatnonzero(b12_m):
                    ei = int(ei_np)
                    cgp_e = _obs_slot_to_public_cgp(obs_cur, ei)
                    sig = self._solve_public_b12_move_sig(
                        cgp_e,
                        turn_number=int(obs_cur.turn_number[ei]),
                        k_short=k_sh,
                        eg_budget=bud,
                        proposer=str(self.cfg.inner_exact_bag12_proposer),
                        cache=cache,
                    )
                    acts_cur[ei] = _match_move_sig_in_slot(csr_cur, ei, sig)
                mask = mask & (~b12_m)
                if not np.any(mask):
                    return
        use_leaf_here = (
            self.cfg.use_leaf_for_rollout_policy
            and self.leaf_as_policy is not None
            and bag_ref >= int(self.cfg.leaf_min_bag)
        )
        late_q = (
            self.as_policy.proposal_policy
            if (self.cfg.late_use_root_q or not use_leaf_here)
            else self.q_policy
        )
        if (
            allow_late_as
            and eff_leaf_mode != "late_terminal_q"
            and self.cfg.late_rollout_as_k > 0
        ):
            use_rollout_here = (
                self.rollout_as_policy is not None
                and bag_ref >= int(self.cfg.rollout_as_min_bag)
            )
            rollout_pol = (
                self.rollout_as_policy
                if use_rollout_here
                else (self.leaf_as_policy if use_leaf_here else self.as_policy)
            )
            as_envs, as_loc, _, _, as_nc = rollout_pol.score_top_k(
                obs_cur,
                csr_cur,
                mask,
                top_k=int(self.cfg.late_rollout_as_k),
                fast_single=True,
                proposal_policy=(
                    late_q
                    if (
                        (rollout_pol is self.rollout_as_policy)
                        or (rollout_pol is self.leaf_as_policy and self.cfg.late_use_root_q)
                    )
                    else None
                ),
                use_coarse_filter=True,
            )
            for row_i, env_i in enumerate(as_envs):
                acts_cur[int(env_i)] = int(as_loc[row_i, 0]) if int(as_nc[row_i]) > 0 else 0
        else:
            q_acts = late_q(obs_cur, csr_cur, mask, use_coarse_filter=True)
            acts_cur[mask] = q_acts[mask]

    def _solve_eg(
        self,
        vec: VecGameEnv,
        *,
        env_mask: np.ndarray | None = None,
        plies: int = 0,
        soft_sec: float = 0.05,
        hard_sec: float = 0.15,
        movegen_budget: int = 0,
        first_win: bool = False,
        need_move_idx: bool = False,
        allow_blood: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Dispatch `solve_endgame` with deterministic `MovegenBudget` (when >0) or legacy timers."""
        b = int(movegen_budget)
        use_blood = (
            (self.cfg.eg_backend == "blood")
            if allow_blood is None
            else bool(allow_blood)
        )
        if b > 0 and first_win and (not need_move_idx) and use_blood and self._blood_solver is not None:
            bsz = int(vec.batch_size)
            best_idx = np.full((bsz,), -1, dtype=np.int32)
            spread_delta = np.zeros((bsz,), dtype=np.int32)
            depth = np.zeros((bsz,), dtype=np.int32)
            is_exact = np.zeros((bsz,), dtype=np.bool_)
            mg_spent = np.zeros((bsz,), dtype=np.uint64)
            nodes_s = np.zeros((bsz,), dtype=np.uint64)
            eff_plies = np.full((bsz,), int(plies), dtype=np.int32)

            obs_v = vec._obs_pool.view(squeeze=False)
            if env_mask is None:
                cand_slots = np.arange(bsz, dtype=np.int32)
            else:
                cand_slots = np.flatnonzero(np.asarray(env_mask) != 0).astype(np.int32)
            act_slots = cand_slots[
                (obs_v.bag_size[cand_slots] == 0) & (obs_v.game_over[cand_slots] == 0)
            ]
            if act_slots.size > 0:
                opp_r = vec.get_opp_racks()
                bt = obs_v.board_tiles[act_slots].reshape(act_slots.size, 225)
                bb = obs_v.board_is_blank[act_slots].reshape(act_slots.size, 225)
                mr = obs_v.my_rack[act_slots]
                orr = opp_r[act_slots]
                cz = obs_v.consecutive_scoreless[act_slots].astype(np.uint8)
                leads = (obs_v.my_score[act_slots] - obs_v.opp_score[act_slots]).astype(np.int32)
                use_lc = bool(self.cfg.blood_late_line_cache and b >= 500)
                res = self._blood_solver.classify_wdl_batch(
                    bt, bb, mr, orr, cz, leads,
                    movegen_budget=b,
                    tt_bits=int(self.cfg.blood_tt_bits),
                    use_line_cache=use_lc,
                    num_threads=max(1, int(self.cfg.num_threads)),
                )
                ex_arr = res["is_exact_wdl"]
                wdl_arr = res["wdl_lo"]
                mg_arr = res["movegens"]
                nd_arr = res["nodes"]
                for k in range(int(act_slots.size)):
                    ei = int(act_slots[k])
                    mg_spent[ei] = mg_arr[k]
                    nodes_s[ei] = nd_arr[k]
                    if bool(ex_arr[k]):
                        ld = int(leads[k])
                        w = int(wdl_arr[k])
                        best_idx[ei] = 0
                        spread_delta[ei] = (1 - ld) if w == 2 else ((-ld) if w == 1 else (-1 - ld))
                        depth[ei] = 15
                        is_exact[ei] = True
            stats = {
                "eff_plies": eff_plies,
                "is_exact": is_exact,
                "movegens_spent": mg_spent,
                "nodes_searched": nodes_s,
                "completed_full": is_exact.copy(),
            }
            return best_idx, spread_delta, depth, stats
        if b > 0 and first_win and self.cfg.eg_backend == "magpie_v2":
            return vec.solve_endgame(
                env_mask=env_mask,
                plies=plies,
                movegen_budget=b,
                first_win=True,
                first_win_fallback_moves=-1,
                skip_word_pruning=True,
                small_tt=True,
                return_stats=True,
            )
        if b > 0:
            return vec.solve_endgame(
                env_mask=env_mask,
                plies=plies,
                movegen_budget=b,
                first_win=first_win,
                return_stats=True,
            )
        return vec.solve_endgame(
            env_mask=env_mask,
            plies=plies,
            soft_time_limit=soft_sec,
            hard_time_limit=hard_sec,
            first_win=first_win,
            return_stats=True,
        )

    def _run_late_playout_loop(
        self,
        *,
        obs_cur: ObsView,
        csr_cur: CSRMovesView,
        live_cur: np.ndarray,
        wp_chunk: np.ndarray,
        root_mover: int,
        bag_ref: int,
        run_eg: bool,
        eg_soft_sec: float,
        eg_hard_sec: float,
        eg_movegen_budget: int = 0,
        allow_late_as: bool,
        eff_leaf_mode: str,
        term_wp_fn: Any,
        stats_bag: int = 0,
        no_trunc_fw_override: bool | None = None,
        retry_eg_override: bool | None = None,
        lo_chunk: np.ndarray | None = None,
        hi_chunk: np.ndarray | None = None,
        eg_capped_chunk: np.ndarray | None = None,
        bag_unp_chunk: np.ndarray | None = None,
        any_trunc_chunk: np.ndarray | None = None,
        ply0_trunc_move_chunk: np.ndarray | None = None,
        ply0_cached_trunc_moves: np.ndarray | None = None,
    ) -> None:
        """Roll out `live_cur` worlds to terminal with exact `bag==0` solves overlapped with GPU/ANE rollouts."""
        S = self.sim_batch_size
        tried_eg = np.zeros((S,), dtype=bool)
        root_moved_unproven = np.zeros((S,), dtype=bool)
        opp_moved_unproven = np.zeros((S,), dtype=bool)
        retry_eg = (
            bool(self.cfg.late_eg_retry)
            if retry_eg_override is None
            else bool(retry_eg_override)
        )
        no_trunc_fw = (
            bool(self.cfg.late_eg_no_trunc_fw)
            if no_trunc_fw_override is None
            else bool(no_trunc_fw_override)
        )
        for _ply in range(self.cfg.late_max_plies):
            if not np.any(live_cur):
                break
            acts_cur = np.full((S,), -1, dtype=np.int32)
            pre_acted = np.zeros((S,), dtype=bool)
            skip_eg_ply0 = np.zeros((S,), dtype=bool)
            if _ply == 0 and ply0_cached_trunc_moves is not None:
                # Phase-3a exact ply-0 cache: reuse the deterministic ply-0 EG_NODE_LIMIT result
                # instead of re-running the full base_budget C endgame solve from scratch!
                n_pc = int(ply0_cached_trunc_moves.size)
                for bi in range(n_pc):
                    if not live_cur[bi] or int(obs_cur.bag_size[bi]) != 0:
                        continue
                    cm = int(ply0_cached_trunc_moves[bi])
                    if cm != -1:
                        skip_eg_ply0[bi] = True
                        tried_eg[bi] = True
                        if eg_capped_chunk is not None:
                            eg_capped_chunk[bi] = True
                        if (not no_trunc_fw) and cm >= 0:
                            acts_cur[bi] = cm
                            pre_acted[bi] = True
            eg_m = (
                (live_cur & (obs_cur.bag_size == 0) & (~skip_eg_ply0) & (True if retry_eg else (~tried_eg)))
                if run_eg
                else None
            )
            has_eg = (eg_m is not None) and bool(np.any(eg_m))
            eg_orig_m = eg_m.copy() if has_eg else None
            cached_fb_m = np.zeros((S,), dtype=bool)
            dup_m = np.zeros((S,), dtype=bool)
            same_batch_dups: dict[int, int] = {}
            eg_keys: dict[int, tuple[bytes, bytes, bytes, bytes, int, int, int, int]] = {}
            if (
                has_eg
                and eg_m is not None
                and self._move_eg_cache is not None
                and no_trunc_fw
                and eg_movegen_budget > 0
                and stats_bag == 0
                and any_trunc_chunk is None
                and ply0_trunc_move_chunk is None
            ):
                cache = self._move_eg_cache
                opp_racks_eg = self._sim_vec.get_opp_racks()
                batch_first: dict[tuple[bytes, bytes, bytes, bytes, int, int, int, int], int] = {}
                for b_i in np.flatnonzero(eg_m):
                    bi = int(b_i)
                    lead_m = int(obs_cur.my_score[bi]) - int(obs_cur.opp_score[bi])
                    key = (
                        obs_cur.board_tiles[bi].tobytes(),
                        obs_cur.board_is_blank[bi].tobytes(),
                        obs_cur.my_rack[bi].tobytes(),
                        opp_racks_eg[bi].tobytes(),
                        lead_m,
                        int(obs_cur.player_on_turn[bi]),
                        int(obs_cur.consecutive_scoreless[bi]),
                        int(eg_movegen_budget),
                    )
                    hit = cache.get(key)
                    if hit is not None:
                        c_exact, c_sp, _c_dep = hit
                        self.eg_cache_hits += 1
                        eg_m[bi] = False
                        tried_eg[bi] = True
                        if c_exact:
                            fin_mover_sp = lead_m + c_sp
                            root_sp = (
                                fin_mover_sp
                                if int(obs_cur.player_on_turn[bi]) == root_mover
                                else -fin_mover_sp
                            )
                            wp_i = 1.0 if root_sp > 0 else (0.5 if root_sp == 0 else 0.0)
                            wp_chunk[bi] = wp_i
                            if lo_chunk is not None and hi_chunk is not None:
                                lo_chunk[bi] = 0.0 if opp_moved_unproven[bi] else wp_i
                                hi_chunk[bi] = 1.0 if root_moved_unproven[bi] else wp_i
                            live_cur[bi] = False
                        else:
                            if eg_capped_chunk is not None:
                                eg_capped_chunk[bi] = True
                            if _ply == 0 and ply0_trunc_move_chunk is not None:
                                ply0_trunc_move_chunk[bi] = -2
                            cached_fb_m[bi] = True
                    elif key in batch_first:
                        same_batch_dups[bi] = batch_first[key]
                        dup_m[bi] = True
                        self.eg_cache_hits += 1
                        eg_m[bi] = False
                        tried_eg[bi] = True
                    else:
                        batch_first[key] = bi
                        eg_keys[bi] = key
                has_eg = bool(np.any(eg_m))
            gpu_m = (live_cur & (~pre_acted) & (~eg_orig_m)) if eg_orig_m is not None else (live_cur & (~pre_acted))
            has_gpu = bool(np.any(gpu_m))

            eb_res: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]] | None = None
            first_try_m = (eg_m & (~tried_eg)) if has_eg else None
            can_overlap = (
                has_eg
                and has_gpu
                and self._overlap_eg_gpu
                and not (
                    (
                        (
                            self.eg0_inner is not None
                            and bag_ref <= int(self.cfg.inner_eg0_max_bag)
                            and (allow_late_as or not self.cfg.inner_eg0_s23_only)
                        )
                        or self.cfg.inner_exact_bag12
                    )
                    and bag_ref >= 3
                    and bool(np.any(gpu_m & ((obs_cur.bag_size == 1) | (obs_cur.bag_size == 2))))
                )
            )
            use_blood_here = (
                (self.cfg.eg_backend == "blood")
                or (self.cfg.eg_backend == "blood_late" and bag_ref >= 3)
            )
            if can_overlap:
                # Overlap C endgame solver threads on `eg_m` with GPU/ANE neural rollout on `gpu_m`!
                # `solve_endgame` releases the GIL and only touches `self._sim_vec.games[eg_m]`,
                # while `_eval_late_policy_into` only reads `obs_cur`/`csr_cur` for `gpu_m`.
                tried_eg |= eg_m
                eg_mask_u8 = eg_m.astype(np.uint8)
                eg_box: list[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = []
                eg_err: list[BaseException] = []

                def _eg_worker() -> None:
                    try:
                        eg_box.append(
                            self._solve_eg(
                                self._sim_vec,
                                env_mask=eg_mask_u8,
                                plies=0,
                                soft_sec=eg_soft_sec,
                                hard_sec=eg_hard_sec,
                                movegen_budget=eg_movegen_budget,
                                first_win=True,
                                allow_blood=use_blood_here,
                            )
                        )
                    except BaseException as exc:
                        eg_err.append(exc)

                th = threading.Thread(target=_eg_worker)
                th.start()
                try:
                    self._eval_late_policy_into(
                        obs_cur,
                        csr_cur,
                        gpu_m,
                        acts_cur,
                        bag_ref=bag_ref,
                        allow_late_as=allow_late_as,
                        eff_leaf_mode=eff_leaf_mode,
                    )
                finally:
                    th.join()
                if eg_err:
                    raise eg_err[0]
                eb_res = eg_box[0]
            elif has_eg:
                tried_eg |= eg_m
                eb_res = self._solve_eg(
                    self._sim_vec,
                    env_mask=eg_m.astype(np.uint8),
                    plies=0,
                    soft_sec=eg_soft_sec,
                    hard_sec=eg_hard_sec,
                    movegen_budget=eg_movegen_budget,
                    first_win=True,
                    allow_blood=use_blood_here,
                )

            fb_m = cached_fb_m
            if eb_res is not None:
                eb_i, eb_sp, eb_d, eb_st = eb_res
                if self._move_eg_cache is not None and eg_keys:
                    cache = self._move_eg_cache
                    for bi_k, key in eg_keys.items():
                        is_ex_k = (int(eb_i[bi_k]) >= 0) and bool(eb_st["is_exact"][bi_k])
                        cache[key] = (is_ex_k, int(eb_sp[bi_k]) if is_ex_k else 0, int(eb_d[bi_k]))
                if same_batch_dups:
                    for bi_d, src_d in same_batch_dups.items():
                        eb_i[bi_d] = eb_i[src_d]
                        eb_sp[bi_d] = eb_sp[src_d]
                        eb_d[bi_d] = eb_d[src_d]
                        eb_st["is_exact"][bi_d] = eb_st["is_exact"][src_d]
                eg_proc_m = (eg_m | dup_m) if same_batch_dups else eg_m
                for b_i in np.flatnonzero(eg_proc_m):
                    bi = int(b_i)
                    is_first = bool(first_try_m[bi]) if first_try_m is not None else True
                    if int(eb_i[bi]) < 0:
                        if is_first:
                            if stats_bag == 1:
                                self.bag1_fallback_worlds += 1
                            elif stats_bag == 2:
                                self.bag2_fallback_worlds += 1
                        if eg_capped_chunk is not None:
                            eg_capped_chunk[bi] = True
                        if _ply == 0 and ply0_trunc_move_chunk is not None:
                            ply0_trunc_move_chunk[bi] = -2
                        fb_m[bi] = True
                        continue
                    lead_m = int(obs_cur.my_score[bi]) - int(obs_cur.opp_score[bi])
                    fin_mover_sp = lead_m + int(eb_sp[bi])
                    if bool(eb_st["is_exact"][bi]):
                        root_sp = (
                            fin_mover_sp
                            if int(obs_cur.player_on_turn[bi]) == root_mover
                            else -fin_mover_sp
                        )
                        wp_i = 1.0 if root_sp > 0 else (0.5 if root_sp == 0 else 0.0)
                        wp_chunk[bi] = wp_i
                        if lo_chunk is not None and hi_chunk is not None:
                            lo_chunk[bi] = 0.0 if opp_moved_unproven[bi] else wp_i
                            hi_chunk[bi] = 1.0 if root_moved_unproven[bi] else wp_i
                        live_cur[bi] = False
                        # Game-theoretic WDL proof check across ALL prior non-exact moves (including
                        # bag==1 PASS or bag==2 1-tile plays where a heuristic move preceded first EG):
                        # - No prior unproven moves -> exact WDL (win/draw/loss)
                        # - Root win with no opponent unproven moves -> proven win
                        # - Root loss with no root unproven moves -> proven loss
                        # - Exact draw with any prior unproven move counts as unproven (one-sided bound).
                        is_proven = (
                            (not root_moved_unproven[bi] and not opp_moved_unproven[bi])
                            or (root_sp > 0 and not opp_moved_unproven[bi])
                            or (root_sp < 0 and not root_moved_unproven[bi])
                        )
                        if stats_bag == 1:
                            if is_proven:
                                self.bag1_proven_worlds += 1
                            else:
                                self.bag1_unproven_worlds += 1
                            if is_first:
                                self.bag1_exact_worlds += 1
                            else:
                                self.bag1_retry_exact_worlds += 1
                                if is_proven:
                                    self.bag1_retry_proven_worlds += 1
                                else:
                                    self.bag1_retry_unproven_worlds += 1
                        elif stats_bag == 2:
                            if is_proven:
                                self.bag2_proven_worlds += 1
                            else:
                                self.bag2_unproven_worlds += 1
                            if is_first:
                                self.bag2_exact_worlds += 1
                            else:
                                self.bag2_retry_exact_worlds += 1
                                if is_proven:
                                    self.bag2_retry_proven_worlds += 1
                                else:
                                    self.bag2_retry_unproven_worlds += 1
                    else:
                        if is_first:
                            if stats_bag == 1:
                                self.bag1_fallback_worlds += 1
                            elif stats_bag == 2:
                                self.bag2_fallback_worlds += 1
                        if eg_capped_chunk is not None:
                            eg_capped_chunk[bi] = True
                        has_trunc_mv = int(eb_d[bi]) >= 2
                        if has_trunc_mv and any_trunc_chunk is not None:
                            any_trunc_chunk[bi] = True
                        if _ply == 0 and ply0_trunc_move_chunk is not None:
                            ply0_trunc_move_chunk[bi] = int(eb_i[bi]) if has_trunc_mv else -2
                        if (not no_trunc_fw) and has_trunc_mv:
                            acts_cur[bi] = int(eb_i[bi])
                        else:
                            fb_m[bi] = True

            if not np.any(live_cur):
                break
            has_choice = (csr_cur.move_offsets[1 : S + 1] - csr_cur.move_offsets[:S]) > 1
            unp_step = live_cur & has_choice
            if bag_unp_chunk is not None:
                non_empty_step = unp_step & (obs_cur.bag_size > 0)
                if np.any(non_empty_step):
                    bag_unp_chunk[np.flatnonzero(non_empty_step)] = True
            is_root_turn = obs_cur.player_on_turn == root_mover
            root_moved_unproven |= unp_step & is_root_turn
            opp_moved_unproven |= unp_step & (~is_root_turn)
            rem_pol = (
                (fb_m)
                if can_overlap
                else ((gpu_m | fb_m) if eg_orig_m is not None else gpu_m)
            )
            if np.any(rem_pol):
                self._eval_late_policy_into(
                    obs_cur,
                    csr_cur,
                    rem_pol,
                    acts_cur,
                    bag_ref=bag_ref,
                    allow_late_as=allow_late_as,
                    eff_leaf_mode=eff_leaf_mode,
                    eg_cache_budget=(
                        int(eg_movegen_budget)
                        if (
                            self._move_eg_cache is not None
                            and no_trunc_fw
                            and eg_movegen_budget > 0
                            and stats_bag == 0
                            and any_trunc_chunk is None
                            and ply0_trunc_move_chunk is None
                        )
                        else 0
                    ),
                )

            obs_cur, csr_cur = self._sim_vec.step_obs_gen_csr(
                move_indices=acts_cur,
                auto_reply_policy=Policy.NONE,
                env_mask=live_cur.astype(np.uint8),
                sort_by_equity=False,
                sort_moves=False,
            )
            term_now = live_cur & (obs_cur.game_over == 1)
            term_wp_fn(term_now, wp_chunk)
            if lo_chunk is not None and hi_chunk is not None and np.any(term_now):
                for ti in np.flatnonzero(term_now):
                    bi = int(ti)
                    wp_i = float(wp_chunk[bi])
                    lo_chunk[bi] = 0.0 if opp_moved_unproven[bi] else wp_i
                    hi_chunk[bi] = 1.0 if root_moved_unproven[bi] else wp_i
            live_cur = live_cur & (obs_cur.game_over == 0)

        if np.any(live_cur):
            use_leaf_here = (
                self.cfg.use_leaf_for_rollout_policy
                and self.leaf_as_policy is not None
                and bag_ref >= int(self.cfg.leaf_min_bag)
            )
            late_q = (
                self.as_policy.proposal_policy
                if (self.cfg.late_use_root_q or not use_leaf_here)
                else self.q_policy
            )
            _, wdl_rem, _ = late_q.best_move_values(obs_cur, csr_cur, live_cur, use_coarse_filter=True)
            rem_idx = np.flatnonzero(live_cur)
            wp_mover = wdl_rem[rem_idx, 2] + 0.5 * wdl_rem[rem_idx, 1]
            same_side = obs_cur.player_on_turn[rem_idx] == root_mover
            wp_chunk[rem_idx] = np.clip(np.where(same_side, wp_mover, 1.0 - wp_mover), 0.0, 1.0)
            if lo_chunk is not None and hi_chunk is not None:
                lo_chunk[rem_idx] = 0.0
                hi_chunk[rem_idx] = 1.0

    def _run_certified_interval_bag12_bnb(
        self,
        *,
        M: int,
        world_weights: list[np.ndarray],
        eval_worlds_fn: Callable[[np.ndarray, np.ndarray, int, bool | None, bool], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        prior_wp: np.ndarray,
        prior_sp: np.ndarray,
        anchor_cap: int,
        base_budget: int,
        stats_bag: int,
        all_legal: bool = False,
        cand0_first: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        """Certified Interval Branch-and-Bound + Phase-3a Dual-Fallback + Phase-3b Targeted Escalation.

        Maintains exact per-world minimax WDL intervals `[lo_i, hi_i]` (and point estimate `est_i`):
          - `lb[m] = sum_i w_i * lo_i` (guaranteed lower bound on candidate m's WDL)
          - `ub[m] = sum_i w_i * hi_i + rem_weight[m]` (guaranteed upper bound)
          - Prunes `m != inc_m` ONLY when `ub[m] < lb[inc_m] - tol` (100% certified suboptimal).
          - Phase 3a (when `late_eg_dual_fb=True`): intersects the alternate fallback (`no_trunc_fw` flipped)
            ONLY on overlapping `EG_NODE_LIMIT` unproven worlds (`~bag_unp`), avoiding wasted work on pruned moves.
          - Phase 3b (when `base_budget > 0` and `bag12_escalate_budget > base_budget`): escalates remaining
            overlapping `EG_NODE_LIMIT` unproven worlds to `bag12_escalate_budget`, intersecting bounds wave by wave.
          - Unresolved selection uses zero-constant minimax worst-case regret `R_m = max(0, max_{j!=m} U_j - L_m)`
            when `bag12_minimax_select=True` (or `argmax est` otherwise for isolated ablation).
        """
        S = self.sim_batch_size
        tol = 1e-12  # unified float tolerance for probability-sum bounds
        n_worlds = np.array([int(w.size) for w in world_weights], dtype=np.int32)
        cum_ps = [np.concatenate(([0.0], np.cumsum(w))) for w in world_weights]
        total_mass = np.array([float(cp[-1]) for cp in cum_ps], dtype=np.float64)

        w_est = [np.zeros((int(n_worlds[m]),), dtype=np.float64) for m in range(M)]
        w_lo = [np.zeros((int(n_worlds[m]),), dtype=np.float64) for m in range(M)]
        w_hi = [np.ones((int(n_worlds[m]),), dtype=np.float64) for m in range(M)]
        w_eg_cap = [np.zeros((int(n_worlds[m]),), dtype=bool) for m in range(M)]
        w_bag_unp = [np.zeros((int(n_worlds[m]),), dtype=bool) for m in range(M)]
        w_any_trunc = [np.zeros((int(n_worlds[m]),), dtype=bool) for m in range(M)]
        w_ply0_trunc = [np.full((int(n_worlds[m]),), -1, dtype=np.int32) for m in range(M)]
        w_dual_done = [np.zeros((int(n_worlds[m]),), dtype=bool) for m in range(M)]
        w_esc = [np.zeros((int(n_worlds[m]),), dtype=bool) for m in range(M)]

        lb = np.zeros((M,), dtype=np.float64)
        ub = total_mass.copy()
        est = np.zeros((M,), dtype=np.float64)
        cursor = np.zeros((M,), dtype=np.int32)
        done = np.zeros((M,), dtype=bool)
        pruned = np.zeros((M,), dtype=bool)

        def _call_eval(
            bm: np.ndarray,
            bw: np.ndarray,
            bud: int,
            nt_ov: bool | None,
            c_st: bool,
            p0_cache: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
            if p0_cache is not None:
                res = eval_worlds_fn(bm, bw, bud, nt_ov, c_st, p0_cache)
            else:
                res = eval_worlds_fn(bm, bw, bud, nt_ov, c_st)
            if len(res) >= 7:
                return res[0], res[1], res[2], res[3], res[4], res[5], res[6]
            return res[0], res[1], res[2], res[3], res[4], None, None

        def _record_eval(
            bm: np.ndarray,
            bw: np.ndarray,
            wp_c: np.ndarray,
            lo_c: np.ndarray,
            hi_c: np.ndarray,
            eg_c: np.ndarray,
            bag_c: np.ndarray,
            any_t_c: np.ndarray | None = None,
            p0_t_c: np.ndarray | None = None,
            intersect: bool = False,
        ) -> None:
            touched: set[int] = set()
            for idx_i in range(int(bm.size)):
                mi = int(bm[idx_i])
                wi = int(bw[idx_i])
                touched.add(mi)
                l_new = float(lo_c[idx_i])
                h_new = float(hi_c[idx_i])
                e_new = float(wp_c[idx_i])
                if intersect:
                    l_old = float(w_lo[mi][wi])
                    h_old = float(w_hi[mi][wi])
                    l_comb = max(l_old, l_new)
                    h_comb = min(h_old, h_new)
                    if l_comb > h_comb + 1e-9:
                        # Contradiction between valid bounds: widen to conservative hull and count!
                        self.interval_contradictions += 1
                        l_comb = min(l_old, l_new)
                        h_comb = max(h_old, h_new)
                    elif l_comb > h_comb:
                        mid = 0.5 * (l_comb + h_comb)
                        l_comb = h_comb = mid
                    w_lo[mi][wi] = l_comb
                    w_hi[mi][wi] = h_comb
                    w_est[mi][wi] = l_comb if abs(h_comb - l_comb) <= tol else float(np.clip(e_new, l_comb, h_comb))
                else:
                    w_lo[mi][wi] = l_new
                    w_hi[mi][wi] = h_new
                    w_est[mi][wi] = e_new
                    w_any_trunc[mi][wi] = bool(any_t_c[idx_i]) if any_t_c is not None else bool(eg_c[idx_i])
                    if p0_t_c is not None:
                        w_ply0_trunc[mi][wi] = int(p0_t_c[idx_i])
                w_eg_cap[mi][wi] = bool(eg_c[idx_i])
                w_bag_unp[mi][wi] = bool(bag_c[idx_i])
            for mi in touched:
                c_now = int(cursor[mi])
                ww = world_weights[mi]
                if c_now > 0:
                    lb[mi] = float(np.dot(ww[:c_now], w_lo[mi][:c_now]))
                    est[mi] = float(np.dot(ww[:c_now], w_est[mi][:c_now]))
                    rem_m = float(total_mass[mi] - cum_ps[mi][c_now]) if c_now < int(n_worlds[mi]) else 0.0
                    ub[mi] = float(np.dot(ww[:c_now], w_hi[mi][:c_now])) + rem_m
                if c_now >= int(n_worlds[mi]):
                    done[mi] = True

        def _incumbent() -> int:
            lb_k = np.where(pruned, -1.0, lb)
            est_k = np.where(pruned, -1.0, est)
            return int(np.lexsort((-prior_sp, -prior_wp, -np.round(est_k, 12), -np.round(lb_k, 12)))[0])

        def _prune_against_inc(inc_m: int) -> None:
            inc_lb = float(lb[inc_m])
            inc_perfect = inc_lb >= float(total_mass[inc_m]) - tol
            inc_key = (float(prior_wp[inc_m]), float(prior_sp[inc_m]))
            for mi in range(M):
                if pruned[mi] or mi == inc_m:
                    continue
                if float(ub[mi]) < inc_lb - tol or (
                    inc_perfect
                    and float(ub[mi]) <= inc_lb + tol
                    and inc_key > (float(prior_wp[mi]), float(prior_sp[mi]))
                ):
                    pruned[mi] = True
                    rem_cnt = int(n_worlds[mi] - cursor[mi])
                    if stats_bag == 1:
                        self.bag1_pruned_worlds += rem_cnt
                    elif stats_bag == 2:
                        self.bag2_pruned_worlds += rem_cnt

        if stats_bag == 1:
            self.bag1_bnb_total_worlds += int(n_worlds.sum())
        elif stats_bag == 2:
            self.bag2_bnb_total_worlds += int(n_worlds.sum())

        if not self._exact_bnb_pruning or M <= 1:
            all_m = np.concatenate([np.full((int(n_worlds[m]),), m, dtype=np.int32) for m in range(M)])
            all_w = np.concatenate([np.arange(int(n_worlds[m]), dtype=np.int32) for m in range(M)])
            for st in range(0, all_m.size, S):
                en = min(st + S, all_m.size)
                bm_s, bw_s = all_m[st:en], all_w[st:en]
                for mi in np.unique(bm_s):
                    cursor[int(mi)] = max(int(cursor[int(mi)]), int(bw_s[bm_s == mi].max()) + 1)
                wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c = _call_eval(bm_s, bw_s, base_budget, None, True)
                _record_eval(bm_s, bw_s, wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c, intersect=False)
        else:
            # Phase 1 (Anchor): optional candidate-0-first fast path for decided_wp >= 0.99
            eff_anchor_cap = int(n_worlds[0]) if cand0_first else anchor_cap
            bm_list: list[np.ndarray] = []
            bw_list: list[np.ndarray] = []
            used = 0
            for mi in range(M):
                nw = int(n_worlds[mi])
                if used + nw > S or (used > 0 and used + nw > eff_anchor_cap):
                    break
                bm_list.append(np.full((nw,), mi, dtype=np.int32))
                bw_list.append(np.arange(nw, dtype=np.int32))
                cursor[mi] = nw
                used += nw
                if cand0_first:
                    break
                if cand0_first:
                    break
            if bm_list:
                bm = np.concatenate(bm_list)
                bw = np.concatenate(bw_list)
                wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c = _call_eval(bm, bw, base_budget, None, True)
                _record_eval(bm, bw, wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c, intersect=False)
            else:
                nw0 = int(n_worlds[0])
                for st0 in range(0, nw0, S):
                    en0 = min(st0 + S, nw0)
                    bm0 = np.zeros((en0 - st0,), dtype=np.int32)
                    bw0 = np.arange(st0, en0, dtype=np.int32)
                    cursor[0] = en0
                    wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c = _call_eval(bm0, bw0, base_budget, None, True)
                    _record_eval(bm0, bw0, wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c, intersect=False)

            # Phase 2: Certified Interval Adaptive-k_min BnB
            while True:
                inc_m = _incumbent()
                _prune_against_inc(inc_m)
                active_ms = [mi for mi in range(M) if (not done[mi]) and (not pruned[mi])]
                if not active_ms:
                    break
                inc_lb = float(lb[inc_m])
                active_ms.sort(
                    key=lambda mi: (
                        0 if mi == inc_m else 1,
                        -float(ub[mi]),
                        -float(prior_wp[mi]),
                        -float(prior_sp[mi]),
                    )
                )
                bm_list = []
                bw_list = []
                used = 0
                for mi in active_ms:
                    nw = int(n_worlds[mi])
                    c0 = int(cursor[mi])
                    rem_i = nw - c0
                    if mi == inc_m:
                        k_need = rem_i
                    else:
                        target = float(cum_ps[mi][c0]) + max(0.0, float(ub[mi]) - inc_lb) + 2e-9
                        end_j = min(nw, max(c0 + 1, int(np.searchsorted(cum_ps[mi], target, side="right"))))
                        k_need = end_j - c0
                    take = min(rem_i, k_need, S - used)
                    if take <= 0:
                        break
                    bm_list.append(np.full((take,), mi, dtype=np.int32))
                    bw_list.append(np.arange(c0, c0 + take, dtype=np.int32))
                    cursor[mi] = c0 + take
                    used += take
                    if used >= S:
                        break
                bm = np.concatenate(bm_list)
                bw = np.concatenate(bw_list)
                wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c = _call_eval(bm, bw, base_budget, None, True)
                _record_eval(bm, bw, wp_c, lo_c, hi_c, eg_c, bag_c, at_c, p0_c, intersect=False)

        # Phase 3a (targeted dual-fallback intersection) & Phase 3b (targeted EG budget escalation).
        # Compute batch size scales cleanly with thread count (pure compute knob; bounds are wave-invariant).
        dual_batch = min(S, max(32, int(self.cfg.num_threads) * 16))
        esc_batch = min(S, max(8, int(self.cfg.num_threads) * 4))
        dual_fb_worlds = 0
        if self.cfg.late_eg_dual_fb:
            base_no_trunc = (
                bool(self.cfg.late_eg_no_trunc_fw)
                if self.cfg.bag12_eg_no_trunc_fw is None
                else bool(self.cfg.bag12_eg_no_trunc_fw)
            )
            alt_no_trunc = not base_no_trunc
            while True:
                inc_m = _incumbent()
                _prune_against_inc(inc_m)
                challengers = [
                    mi for mi in range(M)
                    if (not pruned[mi]) and mi != inc_m and float(ub[mi]) > float(lb[inc_m]) + tol
                ]
                if not challengers:
                    break
                tasks_df: list[tuple[float, int, int]] = []
                for mi in [inc_m] + challengers:
                    ww = world_weights[mi]
                    c_now = int(cursor[mi])
                    for wi in range(c_now):
                        gap_w = float(w_hi[mi][wi] - w_lo[mi][wi])
                        if (
                            gap_w > tol
                            and bool(w_eg_cap[mi][wi])
                            and bool(w_any_trunc[mi][wi])
                            and (not bool(w_bag_unp[mi][wi]))
                            and (not bool(w_dual_done[mi][wi]))
                        ):
                            tasks_df.append((float(ww[wi]) * gap_w, mi, wi))
                if not tasks_df:
                    break
                tasks_df.sort(key=lambda x: -x[0])
                wave = tasks_df[:dual_batch]
                bm_d = np.array([x[1] for x in wave], dtype=np.int32)
                bw_d = np.array([x[2] for x in wave], dtype=np.int32)
                p0_d = np.array([w_ply0_trunc[x[1]][x[2]] for x in wave], dtype=np.int32)
                has_p0 = bool(np.any(p0_d != -1))
                for _, mi, wi in wave:
                    w_dual_done[mi][wi] = True
                dual_fb_worlds += len(wave)
                wp_c, lo_c, hi_c, eg_c, bag_c, _, _ = _call_eval(
                    bm_d, bw_d, base_budget, alt_no_trunc, False, p0_d if has_p0 else None
                )
                _record_eval(bm_d, bw_d, wp_c, lo_c, hi_c, eg_c, bag_c, intersect=True)

        esc_budget = int(self.cfg.bag12_escalate_budget)
        escalated_worlds = 0
        if self.cfg.bag12_interval_bnb and int(base_budget) > 0 and esc_budget > int(base_budget):
            while True:
                inc_m = _incumbent()
                _prune_against_inc(inc_m)
                challengers = [
                    mi for mi in range(M)
                    if (not pruned[mi]) and mi != inc_m and float(ub[mi]) > float(lb[inc_m]) + tol
                ]
                if not challengers:
                    break
                tasks_esc: list[tuple[float, int, int]] = []
                for mi in [inc_m] + challengers:
                    ww = world_weights[mi]
                    c_now = int(cursor[mi])
                    for wi in range(c_now):
                        gap_w = float(w_hi[mi][wi] - w_lo[mi][wi])
                        if gap_w > tol and bool(w_eg_cap[mi][wi]) and (not bool(w_bag_unp[mi][wi])) and (not bool(w_esc[mi][wi])):
                            tasks_esc.append((float(ww[wi]) * gap_w, mi, wi))
                if not tasks_esc:
                    break
                tasks_esc.sort(key=lambda x: -x[0])
                wave = tasks_esc[:esc_batch]
                bm_e = np.array([x[1] for x in wave], dtype=np.int32)
                bw_e = np.array([x[2] for x in wave], dtype=np.int32)
                for _, mi, wi in wave:
                    w_esc[mi][wi] = True
                escalated_worlds += len(wave)
                wp_c, lo_c, hi_c, eg_c, bag_c, _, _ = _call_eval(bm_e, bw_e, esc_budget, None, False)
                _record_eval(bm_e, bw_e, wp_c, lo_c, hi_c, eg_c, bag_c, intersect=True)

        # Final pruning + certified minimax worst-case decision regret R_m = max(0, max_{j!=m} U_j - L_m)
        inc_m = _incumbent()
        _prune_against_inc(inc_m)
        lb_eff = np.where(pruned, -1.0, lb)
        ub_eff = np.where(pruned, -1.0, ub)
        est_eff = np.where(pruned, -1.0, est)

        regret_arr = np.full((M,), np.inf, dtype=np.float64)
        live_ms = [mi for mi in range(M) if not pruned[mi]]
        if len(live_ms) == 1:
            regret_arr[live_ms[0]] = 0.0
        elif len(live_ms) >= 2:
            top_u_ord = sorted(live_ms, key=lambda mi: float(ub_eff[mi]), reverse=True)
            u1_m = top_u_ord[0]
            u1_val = float(ub_eff[u1_m])
            u2_val = float(ub_eff[top_u_ord[1]])
            for mi in live_ms:
                max_other_u = u2_val if mi == u1_m else u1_val
                regret_arr[mi] = max(0.0, max_other_u - float(lb_eff[mi]))

        if self.cfg.bag12_interval_bnb and self.cfg.bag12_minimax_select:
            best_m = int(
                np.lexsort(
                    (-prior_sp, -prior_wp, -np.round(est_eff, 12), np.round(regret_arr, 12))
                )[0]
            )
        else:
            best_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(est_eff, 12)))[0])

        best_reg = float(regret_arr[best_m])
        if best_reg <= tol:
            cert_status = (
                "GLOBAL_WDL_CERTIFIED"
                if (all_legal or float(lb_eff[best_m]) >= float(total_mass[best_m]) - tol)
                else "CANDIDATE_SET_WDL_CERTIFIED"
            )
        else:
            cert_status = "BUDGET_EXHAUSTED"

        meta_out = {
            "exact_wp": est_eff.copy(),
            "lb": lb_eff.copy(),
            "ub": ub_eff.copy(),
            "regret_bounds": regret_arr.copy(),
            "regret_bound": best_reg,
            "cert_status": cert_status,
            "certified": bool(best_reg <= tol),
            "dual_fb_worlds": int(dual_fb_worlds),
            "escalated_worlds": int(escalated_worlds),
        }
        return best_m, meta_out

    def _solve_blood_peg_emptying(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        cand_locals: np.ndarray,
        emp_idx: np.ndarray,
        w_t0: np.ndarray,
        w_t1: np.ndarray,
        w_probs: np.ndarray,
        bag_size: int,
        max_cell_budget: int,
        stats_bag: int,
        has_non_emp: bool = False,
    ) -> np.ndarray:
        """Evaluate bag-emptying candidates via deterministic MIT Blood `solve_peg_family_mt`
        with optional frozen `ZeroBerryEG0Net` clipped strictly to `[cell_lo, cell_hi]` on alive unproven cells."""
        assert self._blood_solver is not None
        nc = int(emp_idx.size)
        nw = int(w_probs.size)
        lo0 = int(csr.move_offsets[0])
        loc_arr = cand_locals[emp_idx].astype(np.int32)
        g_arr = lo0 + loc_arr
        env_arr = np.zeros((nc,), dtype=np.int32)
        as_v = self.as_policy._pool.compute(
            obs.board_tiles,
            obs.board_is_blank,
            env_arr,
            csr.move_type[g_arr],
            csr.row[g_arr],
            csr.col[g_arr],
            csr.dir[g_arr],
            csr.tiles_length[g_arr],
            csr.tiles[g_arr],
            csr.tile_is_blank[g_arr],
            copy_output=True,
        )
        bt = as_v.board_tiles.reshape(nc, 225).astype(np.uint8)
        bb = as_v.board_is_blank.reshape(nc, 225).astype(np.uint8)
        leaves = csr.leave_counts[g_arr].astype(np.uint8)
        cur_lead = int(obs.my_score[0]) - int(obs.opp_score[0])
        after_lead_us = (cur_lead + csr.score[g_arr].astype(np.int32)).astype(np.int32)
        consec = np.where(
            csr.move_type[g_arr] == 2,
            int(obs.consecutive_scoreless[0]) + 1,
            0,
        ).astype(np.uint8)
        unseen = obs.unseen_counts[0].astype(np.uint8)
        w_probs_f64 = np.asarray(w_probs, dtype=np.float64)
        w_sum = float(w_probs_f64.sum())
        w_norm = w_probs_f64 / max(1e-12, w_sum)

        res = self._blood_solver.solve_peg_family_mt(
            bt, bb, leaves, after_lead_us, consec,
            unseen, w_t0, w_t1, w_norm, int(bag_size),
            max_cell_budget=int(max_cell_budget),
            tt_bits=max(15, int(self.cfg.blood_tt_bits)),
            num_threads=max(1, int(self.cfg.num_threads)),
        )
        if stats_bag == 1:
            self.bag1_exact_worlds += int(res["exact_cells"])
            self.bag1_pruned_worlds += int(res["pruned_cells"])
            self.bag1_bnb_total_worlds += int(res["total_cells"])
        elif stats_bag == 2:
            self.bag2_exact_worlds += int(res["exact_cells"])
            self.bag2_pruned_worlds += int(res["pruned_cells"])
            self.bag2_bnb_total_worlds += int(res["total_cells"])

        wp_lo = res["wp_lo"] * w_sum
        wp_hi = res["wp_hi"] * w_sum
        max_lo = float(wp_lo.max())
        alive = wp_hi >= max_lo - 1e-12
        bc = int(res["best_cand"])
        if bool(res["is_exact_argmax"]) and ((not has_non_emp) or (wp_hi[bc] - wp_lo[bc] <= 1e-12)):
            wp_out = np.where(alive, 0.5 * (wp_lo + wp_hi), -1.0)
            wp_out[bc] = float(wp_lo[bc])
            return wp_out
        # If certified among bag-emptying moves ONLY, still estimate best_cand accurately vs non-emptying moves!
        if bool(res["is_exact_argmax"]):
            alive = np.zeros_like(alive)
            alive[bc] = True

        if self._blood_peg_eg0 is not None:
            from zeroberry.models.eg0 import delta_logits_to_mover_wp

            clo = res["cell_lo"].astype(np.float64) * 0.5  # [nc, nw]
            chi = res["cell_hi"].astype(np.float64) * 0.5  # [nc, nw]
            cell_wp = clo.copy()
            unp_mask = alive[:, None] & (res["cell_lo"] < res["cell_hi"])
            unp_c, unp_w = np.nonzero(unp_mask)
            n_u = int(unp_c.size)
            if n_u > 0:
                drawn = np.zeros((nw, 27), dtype=np.int16)
                for wi in range(nw):
                    drawn[wi, int(w_t0[wi])] += 1
                    if bag_size == 2:
                        drawn[wi, int(w_t1[wi])] += 1
                opp_w = (unseen.astype(np.int16)[None, :] - drawn).astype(np.uint8)
                cs_all = as_v.cross_sets.reshape(nc, 225, 2).astype(np.int32)
                csc_all = as_v.cross_scores.reshape(nc, 225, 2).astype(np.int16)
                anc_all = as_v.anchors.reshape(nc, 225, 2).astype(np.uint8)

                bt_u = bt[unp_c]
                bb_u = bb[unp_c]
                cs_u = cs_all[unp_c]
                csc_u = csc_all[unp_c]
                anc_u = anc_all[unp_c]
                mr_u = opp_w[unp_w]
                orr_u = (leaves[unp_c].astype(np.int16) + drawn[unp_w]).astype(np.uint8)
                cz_u = consec[unp_c].astype(np.int16)
                turn_u = np.full((n_u,), int(obs.turn_number[0]) + 1, dtype=np.int16)
                lead_opp_u = (-after_lead_us[unp_c]).astype(np.int32)

                dev = self.as_policy.device
                amp_dev = dev.type if dev.type in ("cuda", "cpu") else "cpu"
                wp_u = np.empty((n_u,), dtype=np.float32)
                with torch.inference_mode():
                    for off in range(0, n_u, 1024):
                        hi = min(n_u, off + 1024)
                        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=(amp_dev == "cuda")):
                            lg = self._blood_peg_eg0(
                                board_tiles=torch.from_numpy(bt_u[off:hi]).to(dev),
                                board_is_blank=torch.from_numpy(bb_u[off:hi]).to(dev),
                                cross_sets=torch.from_numpy(cs_u[off:hi]).to(dev),
                                cross_scores=torch.from_numpy(csc_u[off:hi]).to(dev),
                                anchors=torch.from_numpy(anc_u[off:hi]).to(dev),
                                mover_rack=torch.from_numpy(mr_u[off:hi]).to(dev),
                                opp_rack=torch.from_numpy(orr_u[off:hi]).to(dev),
                                consec=torch.from_numpy(cz_u[off:hi]).to(dev),
                                turn=torch.from_numpy(turn_u[off:hi]).to(dev),
                            ).float()
                        wp_opp = delta_logits_to_mover_wp(lg, torch.from_numpy(lead_opp_u[off:hi]).to(dev))
                        wp_u[off:hi] = (1.0 - wp_opp).cpu().numpy()
                cell_wp[unp_c, unp_w] = np.clip(wp_u.astype(np.float64), clo[unp_c, unp_w], chi[unp_c, unp_w])
            wp_out = np.where(alive, cell_wp @ w_probs_f64, -1.0)
            return wp_out

        return np.where(alive, 0.5 * (wp_lo + wp_hi), -1.0)

    def _solve_bag1_exact(
        self,
        parent_vec: VecGameEnv,
        obs: ObsView,
        root_mover: int,
        cand_locals: np.ndarray,
        prior_wp: np.ndarray,
        prior_sp: np.ndarray,
        csr: CSRMovesView | None = None,
        opp_posterior: RackPosterior | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[str, str, int, int], None] | None = None,
        out_exact_wp: dict[str, Any] | None = None,
        all_legal: bool = False,
        cand0_first: bool = False,
    ) -> int:
        """Exact pure-rules bag==1 pre-endgame solver: enumerates every distinct unseen tile
        in the 1-tile bag weighted by exact hypergeometric (or Bayesian rack-inferred)
        multiplicity, solves every resulting bag==0 position via exact first_win endgame
        solving, and returns the single root move maximizing expected win probability.

        Uses exact candidate-level branch-and-bound pruning: once anchor candidates finish,
        any candidate whose optimistic upper bound `win_so_far + rem_weight < best_wp - 1e-9`
        cannot tie or beat the best known move and skips its remaining worlds."""
        unseen = obs.unseen_counts[0]
        u_letters, u_probs = _compute_bag1_probs(unseen, opp_posterior=opp_posterior)
        if u_letters.size == 0:
            return int(cand_locals[0])
        # Sort bag tiles by descending probability mass so branch-and-bound tightens fastest
        u_ord = np.argsort(-u_probs, kind="stable")
        u_letters = u_letters[u_ord]
        u_probs = u_probs[u_ord]

        M = int(cand_locals.size)
        U = int(u_letters.size)
        S = self.sim_batch_size
        src_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        tile_buf = np.zeros((S,), dtype=np.uint8)

        def _term_wp(t_mask: np.ndarray, out_arr: np.ndarray) -> None:
            if not np.any(t_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            ti = np.flatnonzero(t_mask)
            my_s = s0[ti] if root_mover == 0 else s1[ti]
            op_s = s1[ti] if root_mover == 0 else s0[ti]
            sp = my_s - op_s
            out_arr[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

        eval_done = 0
        total_evals = int(M * U)

        def _eval_batch(b_m: np.ndarray, b_u: np.ndarray) -> np.ndarray:
            nonlocal eval_done
            if cancel_event is not None and cancel_event.is_set():
                raise SearchCancelledError("Search cancelled")
            n_used = int(b_m.size)
            if progress_cb is not None:
                progress_cb("Exact Bag=1", f"{M} candidates × {U} tiles", eval_done, total_evals)
            eval_done += n_used
            src_buf[:n_used] = 0
            if n_used < S:
                src_buf[n_used:] = -1
            cand_buf[:n_used] = cand_locals[b_m]
            tile_buf[:n_used] = u_letters[b_u]
            obs_cur, csr_cur = self._sim_vec.fork_bag1_exact_csr(
                parent_vec, src_buf, cand_buf, tile_buf, sort_by_equity=False, sort_moves=False
            )
            wp_chunk = np.zeros((n_used,), dtype=np.float64)
            active = np.zeros((S,), dtype=bool)
            active[:n_used] = True
            term = active & (obs_cur.game_over == 1)
            live_cur = active & (obs_cur.game_over == 0)
            _term_wp(term, wp_chunk)
            if np.any(live_cur):
                self._run_late_playout_loop(
                    obs_cur=obs_cur,
                    csr_cur=csr_cur,
                    live_cur=live_cur,
                    wp_chunk=wp_chunk,
                    root_mover=root_mover,
                    bag_ref=1,
                    run_eg=True,
                    eg_soft_sec=self.cfg.bag1_eg_soft_sec,
                    eg_hard_sec=self.cfg.bag1_eg_hard_sec,
                    eg_movegen_budget=(
                        int(self.cfg.blood_bag12_budget)
                        if (self.cfg.eg_backend == "blood" and int(self.cfg.blood_bag12_budget) > 0)
                        else self.cfg.bag1_eg_movegen_budget
                    ),
                    allow_late_as=True,
                    eff_leaf_mode="",
                    term_wp_fn=_term_wp,
                    stats_bag=1,
                    no_trunc_fw_override=self.cfg.bag12_eg_no_trunc_fw,
                    retry_eg_override=self.cfg.bag12_eg_retry,
                )
            return np.clip(wp_chunk, 0.0, 1.0)

        if self.cfg.bag12_interval_bnb or self.cfg.late_eg_dual_fb:
            def _eval_worlds_b1(
                b_m: np.ndarray,
                b_u: np.ndarray,
                eg_bud: int,
                no_trunc_ov: bool | None,
                count_stats: bool,
                p0_cache: np.ndarray | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                nonlocal eval_done
                if cancel_event is not None and cancel_event.is_set():
                    raise SearchCancelledError("Search cancelled")
                nu = int(b_m.size)
                if progress_cb is not None and count_stats:
                    progress_cb("Exact Bag=1", f"{M} candidates × {U} tiles", eval_done, total_evals)
                if count_stats:
                    eval_done += nu
                src_buf[:nu] = 0
                if nu < S:
                    src_buf[nu:] = -1
                cand_buf[:nu] = cand_locals[b_m]
                tile_buf[:nu] = u_letters[b_u]
                obs_cur, csr_cur = self._sim_vec.fork_bag1_exact_csr(
                    parent_vec, src_buf, cand_buf, tile_buf, sort_by_equity=False, sort_moves=False
                )
                wp_c = np.zeros((nu,), dtype=np.float64)
                lo_c = np.zeros((nu,), dtype=np.float64)
                hi_c = np.ones((nu,), dtype=np.float64)
                eg_c = np.zeros((nu,), dtype=bool)
                bag_c = np.zeros((nu,), dtype=bool)
                any_t_c = np.zeros((nu,), dtype=bool)
                p0_t_c = np.full((nu,), -1, dtype=np.int32)
                active = np.zeros((S,), dtype=bool)
                active[:nu] = True
                term = active & (obs_cur.game_over == 1)
                live_cur = active & (obs_cur.game_over == 0)
                _term_wp(term, wp_c)
                if np.any(term):
                    ti = np.flatnonzero(term)
                    lo_c[ti] = wp_c[ti]
                    hi_c[ti] = wp_c[ti]
                if np.any(live_cur):
                    self._run_late_playout_loop(
                        obs_cur=obs_cur, csr_cur=csr_cur, live_cur=live_cur, wp_chunk=wp_c,
                        root_mover=root_mover, bag_ref=1, run_eg=True,
                        eg_soft_sec=self.cfg.bag1_eg_soft_sec, eg_hard_sec=self.cfg.bag1_eg_hard_sec,
                        eg_movegen_budget=eg_bud, allow_late_as=True, eff_leaf_mode="",
                        term_wp_fn=_term_wp, stats_bag=(1 if count_stats else 0),
                        no_trunc_fw_override=(self.cfg.bag12_eg_no_trunc_fw if no_trunc_ov is None else no_trunc_ov),
                        retry_eg_override=self.cfg.bag12_eg_retry,
                        lo_chunk=lo_c, hi_chunk=hi_c, eg_capped_chunk=eg_c, bag_unp_chunk=bag_c,
                        any_trunc_chunk=any_t_c, ply0_trunc_move_chunk=p0_t_c,
                        ply0_cached_trunc_moves=p0_cache,
                    )
                return np.clip(wp_c, 0.0, 1.0), np.clip(lo_c, 0.0, 1.0), np.clip(hi_c, 0.0, 1.0), eg_c, bag_c, any_t_c, p0_t_c

            anchor_cap = min(S, max(U, min(48, max(24, int(self.cfg.num_threads) * 6))))
            best_m, meta_out = self._run_certified_interval_bag12_bnb(
                M=M, world_weights=[u_probs for _ in range(M)], eval_worlds_fn=_eval_worlds_b1,
                prior_wp=prior_wp, prior_sp=prior_sp, anchor_cap=anchor_cap,
                base_budget=int(self.cfg.bag1_eg_movegen_budget), stats_bag=1,
                all_legal=all_legal, cand0_first=cand0_first,
            )
            if out_exact_wp is not None:
                out_exact_wp["cand_locals"] = cand_locals.copy()
                out_exact_wp["worlds"] = int(U)
                out_exact_wp.update(meta_out)
            return int(cand_locals[best_m])

        total_w = float(u_probs.sum())
        if (
            self.cfg.blood_peg_bag12
            and self._blood_solver is not None
            and csr is not None
            and U <= 64
        ):
            lo0_b1 = int(csr.move_offsets[0])
            is_emp_b1 = np.array(
                [
                    (int(csr.move_type[lo0_b1 + int(cand_locals[mi])]) == 0)
                    and (int(csr.tiles_played[lo0_b1 + int(cand_locals[mi])]) >= 1)
                    for mi in range(M)
                ],
                dtype=bool,
            )
            emp_i1 = np.flatnonzero(is_emp_b1)
            non_emp_i1 = np.flatnonzero(~is_emp_b1)
            if 1 <= emp_i1.size <= 64:
                exact_wp = np.full((M,), -1.0, dtype=np.float64)
                exact_wp[emp_i1] = self._solve_blood_peg_emptying(
                    obs, csr, cand_locals, emp_i1,
                    u_letters, np.zeros_like(u_letters), u_probs,
                    bag_size=1,
                    max_cell_budget=int(self.cfg.blood_peg_budget),
                    stats_bag=1,
                    has_non_emp=(non_emp_i1.size > 0),
                )
                if non_emp_i1.size > 0:
                    bm_ne = np.repeat(non_emp_i1.astype(np.int32), U)
                    bu_ne = np.tile(np.arange(U, dtype=np.int32), int(non_emp_i1.size))
                    w_ne = np.zeros((M,), dtype=np.float64)
                    for st_ne in range(0, bm_ne.size, S):
                        en_ne = min(st_ne + S, bm_ne.size)
                        wp_ne = _eval_batch(bm_ne[st_ne:en_ne], bu_ne[st_ne:en_ne])
                        np.add.at(w_ne, bm_ne[st_ne:en_ne], u_probs[bu_ne[st_ne:en_ne]] * wp_ne)
                    exact_wp[non_emp_i1] = w_ne[non_emp_i1]
                if out_exact_wp is not None:
                    out_exact_wp["cand_locals"] = cand_locals.copy()
                    out_exact_wp["exact_wp"] = exact_wp.copy()
                    out_exact_wp["worlds"] = int(U)
                best_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(exact_wp, 12)))[0])
                return int(cand_locals[best_m])

        win_so_far = np.zeros((M,), dtype=np.float64)
        rem_weight = np.full((M,), total_w, dtype=np.float64)
        cursor = np.zeros((M,), dtype=np.int32)
        done = np.zeros((M,), dtype=bool)
        pruned = np.zeros((M,), dtype=bool)
        best_done_wp = -1.0
        prune_eps = 1e-9

        if not self._exact_bnb_pruning or M <= 2:
            all_m = np.repeat(np.arange(M, dtype=np.int32), U)
            all_u = np.tile(np.arange(U, dtype=np.int32), M)
            for start in range(0, all_m.size, S):
                end = min(start + S, all_m.size)
                bm = all_m[start:end]
                bu = all_u[start:end]
                wp_c = _eval_batch(bm, bu)
                np.add.at(win_so_far, bm, u_probs[bu] * wp_c)
            exact_wp = win_so_far
        else:
            cum_p = np.concatenate(([0.0], np.cumsum(u_probs)))
            total_w = float(cum_p[-1])
            self.bag1_bnb_total_worlds += M * U
            # Phase 1 (Anchor): solve top prior candidates completely in 1 parallel batch (chunked if U > S)
            anchor_cap = min(S, max(U, min(48, max(24, int(self.cfg.num_threads) * 6))))
            bm_list: list[np.ndarray] = []
            bu_list: list[np.ndarray] = []
            used = 0
            for mi in range(M):
                if used + U > S or (used > 0 and used + U > anchor_cap):
                    break
                bm_list.append(np.full((U,), mi, dtype=np.int32))
                bu_list.append(np.arange(U, dtype=np.int32))
                cursor[mi] = U
                used += U
                if cand0_first:
                    break
            if bm_list:
                bm = np.concatenate(bm_list)
                bu = np.concatenate(bu_list)
                wp_c = _eval_batch(bm, bu)
                np.add.at(win_so_far, bm, u_probs[bu] * wp_c)
            else:
                # Fallback when U > S: evaluate candidate 0 in chunks of S
                for st0 in range(0, U, S):
                    en0 = min(st0 + S, U)
                    bm0 = np.zeros((en0 - st0,), dtype=np.int32)
                    bu0 = np.arange(st0, en0, dtype=np.int32)
                    wp_c = _eval_batch(bm0, bu0)
                    win_so_far[0] += float(np.dot(u_probs[bu0], wp_c))
                cursor[0] = U
            for mi in range(M):
                if cursor[mi] >= U and not done[mi]:
                    done[mi] = True
                    rem_weight[mi] = 0.0

            # Phase 2: exact adaptive-k_min full-width batching (zero magic k_per constants)
            while True:
                inc_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(win_so_far, 12)))[0])
                inc_lb = float(win_so_far[inc_m])
                inc_perfect = inc_lb >= total_w - 1e-12
                inc_key = (float(prior_wp[inc_m]), float(prior_sp[inc_m]))

                active_ms: list[int] = []
                for mi in range(M):
                    if done[mi] or pruned[mi]:
                        continue
                    ub = float(win_so_far[mi] + rem_weight[mi])
                    if ub < inc_lb - prune_eps or (
                        inc_perfect
                        and mi != inc_m
                        and ub <= inc_lb + 1e-13
                        and inc_key > (float(prior_wp[mi]), float(prior_sp[mi]))
                    ):
                        pruned[mi] = True
                        self.bag1_pruned_worlds += int(U - cursor[mi])
                        continue
                    active_ms.append(mi)
                if not active_ms:
                    break
                active_ms.sort(
                    key=lambda mi: (
                        0 if mi == inc_m else 1,
                        -(win_so_far[mi] + rem_weight[mi]),
                        -float(prior_wp[mi]),
                        -float(prior_sp[mi]),
                    )
                )
                bm_list = []
                bu_list = []
                used = 0
                for mi in active_ms:
                    c0 = int(cursor[mi])
                    rem_i = U - c0
                    if mi == inc_m:
                        k_need = rem_i
                    else:
                        ub = float(win_so_far[mi] + rem_weight[mi])
                        target = float(cum_p[c0]) + max(0.0, ub - inc_lb) + 2e-9
                        end_j = min(U, max(c0 + 1, int(np.searchsorted(cum_p, target, side="right"))))
                        k_need = end_j - c0
                    take = min(rem_i, k_need, S - used)
                    if take <= 0:
                        break
                    bm_list.append(np.full((take,), mi, dtype=np.int32))
                    bu_list.append(np.arange(c0, c0 + take, dtype=np.int32))
                    cursor[mi] = c0 + take
                    used += take
                    if used >= S:
                        break
                bm = np.concatenate(bm_list)
                bu = np.concatenate(bu_list)
                wp_c = _eval_batch(bm, bu)
                np.add.at(win_so_far, bm, u_probs[bu] * wp_c)
                for mi in active_ms:
                    c_now = int(cursor[mi])
                    if c_now >= U:
                        done[mi] = True
                        rem_weight[mi] = 0.0
                    else:
                        rem_weight[mi] = float(total_w - cum_p[c_now])

            exact_wp = np.where(done, win_so_far, -1.0)

        if out_exact_wp is not None:
            out_exact_wp["cand_locals"] = cand_locals.copy()
            out_exact_wp["exact_wp"] = exact_wp.copy()
            out_exact_wp["worlds"] = int(U)
        # Primary: exact hypergeometric win probability; tiny tie-breaker: AS prior WP & spread
        best_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(exact_wp, 12)))[0])
        return int(cand_locals[best_m])

    def _solve_bag2_exact(
        self,
        parent_vec: VecGameEnv,
        obs: ObsView,
        csr: CSRMovesView,
        root_mover: int,
        cand_locals: np.ndarray,
        prior_wp: np.ndarray,
        prior_sp: np.ndarray,
        opp_posterior: RackPosterior | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[str, str, int, int], None] | None = None,
        out_exact_wp: dict[str, Any] | None = None,
        all_legal: bool = False,
        cand0_first: bool = False,
    ) -> int:
        """Exact pure-rules bag==2 pre-endgame solver: enumerates every distinct tile pair
        in the 2-tile bag weighted by exact hypergeometric (or Bayesian rack-inferred)
        multiplicity. Candidates playing >=2 tiles immediately enter bag==0 and use deduplicated
        unordered pairs (<=36 worlds) solved in 1 shot via exact first_win endgame solving;
        candidates playing <=1 tile (1-stick / PASS) use exact ordered pairs with information-set-
        consistent rollout until bag==0, then exact first_win solving.

        Uses exact candidate-level branch-and-bound pruning on probability-sorted worlds:
        candidates whose upper bound `win_so_far + rem_weight < best_wp - 1e-9` cannot
        tie or beat the best proven candidate and skip their remaining worlds."""
        unseen = obs.unseen_counts[0]
        u_letters, p_ord = _compute_bag2_ordered_probs(unseen, opp_posterior=opp_posterior)
        U = int(u_letters.size)
        if U == 0:
            return int(cand_locals[0])

        # Construct unordered pair list (a <= b, for tiles_played >= 2) and ordered pair list (for <= 1)
        unord_t0: list[int] = []
        unord_t1: list[int] = []
        unord_p: list[float] = []
        ord_t0: list[int] = []
        ord_t1: list[int] = []
        ord_p: list[float] = []
        for a in range(U):
            for b in range(U):
                pab = float(p_ord[a, b])
                if pab > 0.0:
                    ord_t0.append(int(u_letters[a]))
                    ord_t1.append(int(u_letters[b]))
                    ord_p.append(pab)
                if a <= b:
                    pu = pab if a == b else (pab + float(p_ord[b, a]))
                    if pu > 0.0:
                        unord_t0.append(int(u_letters[a]))
                        unord_t1.append(int(u_letters[b]))
                        unord_p.append(pu)
        if not unord_p or not ord_p:
            return int(cand_locals[0])

        unord_t0_arr = np.asarray(unord_t0, dtype=np.uint8)
        unord_t1_arr = np.asarray(unord_t1, dtype=np.uint8)
        unord_p_arr = np.asarray(unord_p, dtype=np.float64)
        uo = np.argsort(-unord_p_arr, kind="stable")
        unord_t0_arr = unord_t0_arr[uo]
        unord_t1_arr = unord_t1_arr[uo]
        unord_p_arr = unord_p_arr[uo]

        # Build ordered-pair probabilities for each unordered pair `{ta, tb}` (needed for exact
        # Bayesian weighting under `bag2_honest_1tile` when `opp_posterior` is active).
        unord_p_ab: list[float] = []
        unord_p_ba: list[float] = []
        for a in range(U):
            for b in range(a, U):
                pab = float(p_ord[a, b])
                pba = 0.0 if a == b else float(p_ord[b, a])
                if pab + pba > 0.0:
                    unord_p_ab.append(pab)
                    unord_p_ba.append(pba)
        unord_p_ab_arr = np.asarray(unord_p_ab, dtype=np.float64)[uo]
        unord_p_ba_arr = np.asarray(unord_p_ba, dtype=np.float64)[uo]

        ord_t0_arr = np.asarray(ord_t0, dtype=np.uint8)
        ord_t1_arr = np.asarray(ord_t1, dtype=np.uint8)
        ord_p_arr = np.asarray(ord_p, dtype=np.float64)
        oo = np.argsort(-ord_p_arr, kind="stable")
        ord_t0_arr = ord_t0_arr[oo]
        ord_t1_arr = ord_t1_arr[oo]
        ord_p_arr = ord_p_arr[oo]

        lo0 = int(csr.move_offsets[0])
        M = int(cand_locals.size)
        is_empty_bag = np.array(
            [
                (int(csr.move_type[lo0 + int(cand_locals[mi])]) == 0)
                and (int(csr.tiles_played[lo0 + int(cand_locals[mi])]) >= 2)
                for mi in range(M)
            ],
            dtype=bool,
        )
        n_worlds = np.where(is_empty_bag, unord_t0_arr.size, ord_t0_arr.size).astype(np.int32)
        unord_total_w = float(unord_p_arr.sum())
        ord_total_w = float(ord_p_arr.sum())

        S = self.sim_batch_size
        src_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        t0_buf = np.zeros((S,), dtype=np.uint8)
        t1_buf = np.zeros((S,), dtype=np.uint8)

        def _term_wp(t_mask: np.ndarray, out_arr: np.ndarray) -> None:
            if not np.any(t_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            ti = np.flatnonzero(t_mask)
            my_s = s0[ti] if root_mover == 0 else s1[ti]
            op_s = s1[ti] if root_mover == 0 else s0[ti]
            sp = my_s - op_s
            out_arr[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

        eval_done = 0
        total_evals = int(n_worlds.sum())

        def _eval_batch(b_m: np.ndarray, b_t0: np.ndarray, b_t1: np.ndarray) -> np.ndarray:
            nonlocal eval_done
            if cancel_event is not None and cancel_event.is_set():
                raise SearchCancelledError("Search cancelled")
            n_used = int(b_m.size)
            if progress_cb is not None:
                progress_cb("Exact Bag=2", f"{M} candidates ({total_evals} worlds)", eval_done, total_evals)
            eval_done += n_used
            src_buf[:n_used] = 0
            if n_used < S:
                src_buf[n_used:] = -1
            cand_buf[:n_used] = cand_locals[b_m]
            t0_buf[:n_used] = b_t0
            t1_buf[:n_used] = b_t1

            obs_cur, csr_cur = self._sim_vec.fork_bag2_exact_csr(
                parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
            )
            wp_chunk = np.zeros((n_used,), dtype=np.float64)
            active = np.zeros((S,), dtype=bool)
            active[:n_used] = True
            term = active & (obs_cur.game_over == 1)
            live_cur = active & (obs_cur.game_over == 0)
            _term_wp(term, wp_chunk)
            if np.any(live_cur):
                self._run_late_playout_loop(
                    obs_cur=obs_cur,
                    csr_cur=csr_cur,
                    live_cur=live_cur,
                    wp_chunk=wp_chunk,
                    root_mover=root_mover,
                    bag_ref=2,
                    run_eg=True,
                    eg_soft_sec=self.cfg.bag2_eg_soft_sec,
                    eg_hard_sec=self.cfg.bag2_eg_hard_sec,
                    eg_movegen_budget=(
                        int(self.cfg.blood_bag12_budget)
                        if (self.cfg.eg_backend == "blood" and int(self.cfg.blood_bag12_budget) > 0)
                        else self.cfg.bag2_eg_movegen_budget
                    ),
                    allow_late_as=True,
                    eff_leaf_mode="",
                    term_wp_fn=_term_wp,
                    stats_bag=2,
                    no_trunc_fw_override=self.cfg.bag12_eg_no_trunc_fw,
                    retry_eg_override=self.cfg.bag12_eg_retry,
                )
            return np.clip(wp_chunk, 0.0, 1.0)

        if self.cfg.bag12_interval_bnb or self.cfg.late_eg_dual_fb:
            world_weights_b2 = [unord_p_arr if is_empty_bag[m] else ord_p_arr for m in range(M)]

            def _eval_worlds_b2(
                b_m: np.ndarray,
                b_w: np.ndarray,
                eg_bud: int,
                no_trunc_ov: bool | None,
                count_stats: bool,
                p0_cache: np.ndarray | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                nonlocal eval_done
                if cancel_event is not None and cancel_event.is_set():
                    raise SearchCancelledError("Search cancelled")
                nu = int(b_m.size)
                if progress_cb is not None and count_stats:
                    progress_cb("Exact Bag=2", f"{M} candidates ({total_evals} worlds)", eval_done, total_evals)
                if count_stats:
                    eval_done += nu
                b_t0 = np.array([unord_t0_arr[int(b_w[i])] if is_empty_bag[int(b_m[i])] else ord_t0_arr[int(b_w[i])] for i in range(nu)], dtype=np.uint8)
                b_t1 = np.array([unord_t1_arr[int(b_w[i])] if is_empty_bag[int(b_m[i])] else ord_t1_arr[int(b_w[i])] for i in range(nu)], dtype=np.uint8)
                src_buf[:nu] = 0
                if nu < S:
                    src_buf[nu:] = -1
                cand_buf[:nu] = cand_locals[b_m]
                t0_buf[:nu] = b_t0
                t1_buf[:nu] = b_t1
                obs_cur, csr_cur = self._sim_vec.fork_bag2_exact_csr(
                    parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
                )
                wp_c = np.zeros((nu,), dtype=np.float64)
                lo_c = np.zeros((nu,), dtype=np.float64)
                hi_c = np.ones((nu,), dtype=np.float64)
                eg_c = np.zeros((nu,), dtype=bool)
                bag_c = np.zeros((nu,), dtype=bool)
                any_t_c = np.zeros((nu,), dtype=bool)
                p0_t_c = np.full((nu,), -1, dtype=np.int32)
                active = np.zeros((S,), dtype=bool)
                active[:nu] = True
                term = active & (obs_cur.game_over == 1)
                live_cur = active & (obs_cur.game_over == 0)
                _term_wp(term, wp_c)
                if np.any(term):
                    ti = np.flatnonzero(term)
                    lo_c[ti] = wp_c[ti]
                    hi_c[ti] = wp_c[ti]
                if np.any(live_cur):
                    self._run_late_playout_loop(
                        obs_cur=obs_cur, csr_cur=csr_cur, live_cur=live_cur, wp_chunk=wp_c,
                        root_mover=root_mover, bag_ref=2, run_eg=True,
                        eg_soft_sec=self.cfg.bag2_eg_soft_sec, eg_hard_sec=self.cfg.bag2_eg_hard_sec,
                        eg_movegen_budget=eg_bud, allow_late_as=True, eff_leaf_mode="",
                        term_wp_fn=_term_wp, stats_bag=(2 if count_stats else 0),
                        no_trunc_fw_override=(self.cfg.bag12_eg_no_trunc_fw if no_trunc_ov is None else no_trunc_ov),
                        retry_eg_override=self.cfg.bag12_eg_retry,
                        lo_chunk=lo_c, hi_chunk=hi_c, eg_capped_chunk=eg_c, bag_unp_chunk=bag_c,
                        any_trunc_chunk=any_t_c, ply0_trunc_move_chunk=p0_t_c,
                        ply0_cached_trunc_moves=p0_cache,
                    )
                return np.clip(wp_c, 0.0, 1.0), np.clip(lo_c, 0.0, 1.0), np.clip(hi_c, 0.0, 1.0), eg_c, bag_c, any_t_c, p0_t_c

            anchor_cap = min(S, max(int(n_worlds[0]), min(128, max(64, int(self.cfg.num_threads) * 12))))
            best_m, meta_out = self._run_certified_interval_bag12_bnb(
                M=M, world_weights=world_weights_b2, eval_worlds_fn=_eval_worlds_b2,
                prior_wp=prior_wp, prior_sp=prior_sp, anchor_cap=anchor_cap,
                base_budget=int(self.cfg.bag2_eg_movegen_budget), stats_bag=2,
                all_legal=all_legal, cand0_first=cand0_first,
            )
            if out_exact_wp is not None:
                out_exact_wp["cand_locals"] = cand_locals.copy()
                out_exact_wp["worlds"] = int(len(unord_t0))
                out_exact_wp.update(meta_out)
            return int(cand_locals[best_m])

        win_so_far = np.zeros((M,), dtype=np.float64)
        rem_weight = np.where(is_empty_bag, unord_total_w, ord_total_w).astype(np.float64)
        cursor = np.zeros((M,), dtype=np.int32)
        done = np.zeros((M,), dtype=bool)
        pruned = np.zeros((M,), dtype=bool)
        best_done_wp = -1.0
        prune_eps = 1e-9

        emp_idx_b2 = np.flatnonzero(is_empty_bag)
        non_emp_idx_b2 = np.flatnonzero(~is_empty_bag)
        if (
            self.cfg.blood_peg_bag12
            and self._blood_solver is not None
            and 1 <= emp_idx_b2.size <= 64
            and 1 <= unord_t0_arr.size <= 64
        ):
            exact_wp = np.full((M,), -1.0, dtype=np.float64)
            exact_wp[emp_idx_b2] = self._solve_blood_peg_emptying(
                obs, csr, cand_locals, emp_idx_b2,
                unord_t0_arr, unord_t1_arr, unord_p_arr,
                bag_size=2,
                max_cell_budget=int(self.cfg.blood_peg_budget),
                stats_bag=2,
                has_non_emp=(non_emp_idx_b2.size > 0),
            )
            best_emp_wp = float(exact_wp[emp_idx_b2].max())
            # Evaluate non-emptying candidates (1-tile plays / PASS) with exact BnB pruning against best_emp_wp.
            if non_emp_idx_b2.size > 0 and best_emp_wp < float(ord_total_w) - 1e-9:
                ord_cum_ne = np.concatenate(([0.0], np.cumsum(ord_p_arr)))
                nw_ord = int(ord_t0_arr.size)
                cur_ne_lb = best_emp_wp
                for mi_np in non_emp_idx_b2:
                    mi = int(mi_np)
                    w_so_far = 0.0
                    rem_w = float(ord_total_w)
                    pruned_ne = False
                    c0 = 0
                    while c0 < nw_ord:
                        if w_so_far + rem_w < cur_ne_lb - 1e-9:
                            pruned_ne = True
                            self.bag2_pruned_worlds += int(nw_ord - c0)
                            break
                        target = float(ord_cum_ne[c0]) + max(0.0, (w_so_far + rem_w) - cur_ne_lb) + 2e-9
                        end_j = min(nw_ord, max(c0 + 1, int(np.searchsorted(ord_cum_ne, target, side="right"))))
                        take = min(nw_ord - c0, max(end_j - c0, min(nw_ord - c0, max(8, int(self.cfg.num_threads) * 4))), S)
                        c1 = c0 + take
                        bm_ne = np.full((take,), mi, dtype=np.int32)
                        wp_ne = _eval_batch(bm_ne, ord_t0_arr[c0:c1], ord_t1_arr[c0:c1])
                        w_so_far += float(np.dot(ord_p_arr[c0:c1], wp_ne))
                        c0 = c1
                        rem_w = float(ord_total_w - ord_cum_ne[c0])
                    exact_wp[mi] = -1.0 if pruned_ne else w_so_far
                    if (not pruned_ne) and (not self.cfg.bag2_honest_1tile) and w_so_far > cur_ne_lb:
                        cur_ne_lb = w_so_far
            prune_eps = 1e-9
        elif not self._exact_bnb_pruning or M <= 2:
            task_m: list[np.ndarray] = []
            task_t0: list[np.ndarray] = []
            task_t1: list[np.ndarray] = []
            task_w: list[np.ndarray] = []
            for mi in range(M):
                if is_empty_bag[mi]:
                    task_m.append(np.full((unord_t0_arr.size,), mi, dtype=np.int32))
                    task_t0.append(unord_t0_arr)
                    task_t1.append(unord_t1_arr)
                    task_w.append(unord_p_arr)
                else:
                    task_m.append(np.full((ord_t0_arr.size,), mi, dtype=np.int32))
                    task_t0.append(ord_t0_arr)
                    task_t1.append(ord_t1_arr)
                    task_w.append(ord_p_arr)
            all_m = np.concatenate(task_m)
            all_t0 = np.concatenate(task_t0)
            all_t1 = np.concatenate(task_t1)
            all_w = np.concatenate(task_w)
            for start in range(0, all_m.size, S):
                end = min(start + S, all_m.size)
                wp_c = _eval_batch(all_m[start:end], all_t0[start:end], all_t1[start:end])
                np.add.at(win_so_far, all_m[start:end], all_w[start:end] * wp_c)
            exact_wp = win_so_far
        else:
            unord_cum_p = np.concatenate(([0.0], np.cumsum(unord_p_arr)))
            ord_cum_p = np.concatenate(([0.0], np.cumsum(ord_p_arr)))
            total_mass = np.where(is_empty_bag, float(unord_cum_p[-1]), float(ord_cum_p[-1]))
            self.bag2_bnb_total_worlds += int(n_worlds.sum())
            # Phase 1 (Anchor): solve top prior candidates completely to establish tight incumbent lower bound
            anchor_cap = min(S, max(int(n_worlds[0]), min(128, max(64, int(self.cfg.num_threads) * 12))))
            bm_list: list[np.ndarray] = []
            bt0_list: list[np.ndarray] = []
            bt1_list: list[np.ndarray] = []
            bw_list: list[np.ndarray] = []
            used = 0
            for mi in range(M):
                nw = int(n_worlds[mi])
                if used + nw > S or (used > 0 and used + nw > anchor_cap):
                    break
                bm_list.append(np.full((nw,), mi, dtype=np.int32))
                if is_empty_bag[mi]:
                    bt0_list.append(unord_t0_arr)
                    bt1_list.append(unord_t1_arr)
                    bw_list.append(unord_p_arr)
                else:
                    bt0_list.append(ord_t0_arr)
                    bt1_list.append(ord_t1_arr)
                    bw_list.append(ord_p_arr)
                cursor[mi] = nw
                used += nw
                if cand0_first:
                    break
            if bm_list:
                bm = np.concatenate(bm_list)
                bt0 = np.concatenate(bt0_list)
                bt1 = np.concatenate(bt1_list)
                bw = np.concatenate(bw_list)
                wp_c = _eval_batch(bm, bt0, bt1)
                np.add.at(win_so_far, bm, bw * wp_c)
            else:
                # Fallback when n_worlds[0] > S: evaluate candidate 0 in chunks of S
                nw0 = int(n_worlds[0])
                t0_0 = unord_t0_arr if is_empty_bag[0] else ord_t0_arr
                t1_0 = unord_t1_arr if is_empty_bag[0] else ord_t1_arr
                p_0 = unord_p_arr if is_empty_bag[0] else ord_p_arr
                for st0 in range(0, nw0, S):
                    en0 = min(st0 + S, nw0)
                    wp_c = _eval_batch(np.zeros((en0 - st0,), dtype=np.int32), t0_0[st0:en0], t1_0[st0:en0])
                    win_so_far[0] += float(np.dot(p_0[st0:en0], wp_c))
                cursor[0] = nw0
            for mi in range(M):
                if cursor[mi] >= n_worlds[mi] and not done[mi]:
                    done[mi] = True
                    rem_weight[mi] = 0.0

            # Phase 2: exact adaptive-k_min full-width batching (zero magic k_per constants)
            honest_guard = bool(self.cfg.bag2_honest_1tile) and bool(np.any(is_empty_bag)) and bool(np.any(~is_empty_bag))
            while True:
                inc_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(win_so_far, 12)))[0])
                inc_lb = float(win_so_far[inc_m])
                inc_perfect = inc_lb >= float(total_mass[inc_m]) - 1e-12
                inc_key = (float(prior_wp[inc_m]), float(prior_sp[inc_m]))
                if honest_guard:
                    # Unverified non-emptying (1-tile / PASS) candidates may have inflated sloppy-opponent WP;
                    # NEVER let an unverified non-emptying incumbent prune ANY candidate (emptying or non-emptying)!
                    emp_ws = np.where(is_empty_bag, win_so_far, -1.0)
                    inc_emp_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(emp_ws, 12)))[0])
                    inc_emp_lb = float(win_so_far[inc_emp_m])
                    inc_emp_perfect = inc_emp_lb >= float(total_mass[inc_emp_m]) - 1e-12
                    inc_emp_key = (float(prior_wp[inc_emp_m]), float(prior_sp[inc_emp_m]))

                active_ms: list[int] = []
                for mi in range(M):
                    if done[mi] or pruned[mi]:
                        continue
                    ub = float(win_so_far[mi] + rem_weight[mi])
                    if honest_guard:
                        eff_lb = inc_emp_lb
                        eff_perf = inc_emp_perfect
                        eff_inc_m = inc_emp_m
                        eff_key = inc_emp_key
                    else:
                        eff_lb = inc_lb
                        eff_perf = inc_perfect
                        eff_inc_m = inc_m
                        eff_key = inc_key
                    if ub < eff_lb - prune_eps or (
                        eff_perf
                        and mi != eff_inc_m
                        and ub <= eff_lb + 1e-13
                        and eff_key > (float(prior_wp[mi]), float(prior_sp[mi]))
                    ):
                        pruned[mi] = True
                        self.bag2_pruned_worlds += int(n_worlds[mi] - cursor[mi])
                        continue
                    active_ms.append(mi)
                if not active_ms:
                    break
                active_ms.sort(
                    key=lambda mi: (
                        0 if (mi == inc_emp_m if honest_guard else mi == inc_m) else 1,
                        -(win_so_far[mi] + rem_weight[mi]),
                        -float(prior_wp[mi]),
                        -float(prior_sp[mi]),
                    )
                )
                bm_list = []
                bt0_list = []
                bt1_list = []
                bw_list = []
                used = 0
                for mi in active_ms:
                    nw = int(n_worlds[mi])
                    c0 = int(cursor[mi])
                    rem_i = nw - c0
                    cum_a = unord_cum_p if is_empty_bag[mi] else ord_cum_p
                    eff_lb_k = inc_emp_lb if honest_guard else inc_lb
                    if mi == (inc_emp_m if honest_guard else inc_m):
                        k_need = rem_i
                    else:
                        ub = float(win_so_far[mi] + rem_weight[mi])
                        target = float(cum_a[c0]) + max(0.0, ub - eff_lb_k) + 2e-9
                        end_j = min(nw, max(c0 + 1, int(np.searchsorted(cum_a, target, side="right"))))
                        k_need = end_j - c0
                    take = min(rem_i, k_need, S - used)
                    if take <= 0:
                        break
                    c1 = c0 + take
                    bm_list.append(np.full((take,), mi, dtype=np.int32))
                    if is_empty_bag[mi]:
                        bt0_list.append(unord_t0_arr[c0:c1])
                        bt1_list.append(unord_t1_arr[c0:c1])
                        bw_list.append(unord_p_arr[c0:c1])
                    else:
                        bt0_list.append(ord_t0_arr[c0:c1])
                        bt1_list.append(ord_t1_arr[c0:c1])
                        bw_list.append(ord_p_arr[c0:c1])
                    cursor[mi] = c1
                    used += take
                    if used >= S:
                        break
                bm = np.concatenate(bm_list)
                bt0 = np.concatenate(bt0_list)
                bt1 = np.concatenate(bt1_list)
                bw = np.concatenate(bw_list)
                wp_c = _eval_batch(bm, bt0, bt1)
                np.add.at(win_so_far, bm, bw * wp_c)
                for mi in active_ms:
                    nw = int(n_worlds[mi])
                    c_now = int(cursor[mi])
                    if c_now >= nw:
                        done[mi] = True
                        rem_weight[mi] = 0.0
                    else:
                        cum_a = unord_cum_p if is_empty_bag[mi] else ord_cum_p
                        rem_weight[mi] = float(total_mass[mi] - cum_a[c_now])

            exact_wp = np.where(done, win_so_far, -1.0)

        # Honest re-check of neural-opponent survivors (Rung 20 Gate 2A fix):
        # Re-evaluates non-emptying candidates that survive against the best proven bag-emptying move
        # under an information-set shortlist opponent (`Q11 K=bag2_honest_opp_k, bud=bag2_honest_opp_budget`)
        # over the <=36 unordered opponent racks `R_opp = Unseen \ {ta, tb}` (invariant to swapping ta <-> tb!).
        honest_verified = is_empty_bag.copy()
        if self.cfg.bag2_honest_1tile and bool(np.any(~is_empty_bag)):
            pre_best_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(exact_wp, 12)))[0])
            if bool(np.any(is_empty_bag)):
                emp_only_wp = np.where(is_empty_bag, exact_wp, -2.0)
                best_emp_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(emp_only_wp, 12)))[0])
                best_emp_wp = float(exact_wp[best_emp_m])
                best_emp_key = (float(prior_wp[best_emp_m]), float(prior_sp[best_emp_m]))
            else:
                best_emp_wp = -1.0
                best_emp_key = (-1e9, -1e9)
            # Skip rechecks when a bag-emptying move ALREADY proves a 100% forced win (exact_wp == 1.0)
            # or when a non-emptying move wins 0% even against the sloppy neural opponent!
            if best_emp_wp >= float(unord_total_w) - prune_eps:
                threat_ne = []
            else:
                threat_ne = [
                    mi
                    for mi in range(M)
                    if (not is_empty_bag[mi])
                    and float(exact_wp[mi]) > prune_eps
                    and (
                        float(exact_wp[mi]) > best_emp_wp + prune_eps
                        or (
                            abs(float(exact_wp[mi]) - best_emp_wp) <= prune_eps
                            and (float(prior_wp[mi]), float(prior_sp[mi])) > best_emp_key
                        )
                    )
                ]
            if threat_ne:
                assert S >= 2, f"bag2_honest_1tile requires sim_batch_size >= 2, got {S}"
                threat_ne.sort(
                    key=lambda mi: (-float(exact_wp[mi]), -float(prior_wp[mi]), -float(prior_sp[mi]))
                )
                best_verified = best_emp_wp
                W_u = int(unord_t0_arr.size)
                opp_k = max(1, int(self.cfg.bag2_honest_opp_k))
                opp_bud = max(1, int(self.cfg.bag2_honest_opp_budget))
                opp_cache: dict[tuple[str, int], tuple] = {}
                for mi in threat_ne:
                    self.bag2_honest_rechecks += 1
                    hon_win = 0.0
                    hon_rem = float(unord_total_w)
                    was_pruned = False
                    # Batch unordered worlds in chunks so solve_endgame utilizes CPU threads while
                    # preserving candidate-level BnB pruning between chunks!
                    chunk_w = max(1, min(W_u, S // 2, int(self.cfg.num_threads)))
                    for w0 in range(0, W_u, chunk_w):
                        if cancel_event is not None and cancel_event.is_set():
                            raise SearchCancelledError("Search cancelled")
                        if hon_win + hon_rem < best_verified - prune_eps:
                            was_pruned = True
                            break
                        w1 = min(W_u, w0 + chunk_w)
                        nw_c = w1 - w0
                        # 1. Batch-fork the `nw_c` distinct opponent information sets (identical for (ta, tb) and (tb, ta)!)
                        src_buf[:nw_c] = 0
                        if nw_c < S:
                            src_buf[nw_c:] = -1
                        cand_buf[:nw_c] = cand_locals[mi]
                        t0_buf[:nw_c] = unord_t0_arr[w0:w1]
                        t1_buf[:nw_c] = unord_t1_arr[w0:w1]
                        obs_o0, _ = self._sim_vec.fork_bag2_exact_csr(
                            parent_vec, src_buf, cand_buf, t0_buf, t1_buf,
                            sort_by_equity=False, sort_moves=False,
                        )
                        term_o0 = np.zeros((S,), dtype=bool)
                        term_o0[:nw_c] = obs_o0.game_over[:nw_c] == 1
                        wp_t0 = np.zeros((nw_c,), dtype=np.float64)
                        _term_wp(term_o0, wp_t0)

                        pair_t0: list[int] = []
                        pair_t1: list[int] = []
                        pair_w: list[float] = []
                        pair_sig: list[tuple] = []
                        for ci in range(nw_c):
                            wi = w0 + ci
                            ta = int(unord_t0_arr[wi])
                            tb = int(unord_t1_arr[wi])
                            pab = float(unord_p_ab_arr[wi])
                            pba = float(unord_p_ba_arr[wi])
                            pu = pab + pba
                            hon_rem -= pu
                            if bool(term_o0[ci]):
                                hon_win += pu * float(wp_t0[ci])
                                continue
                            opp_cgp = _obs_slot_to_public_cgp(obs_o0, ci)
                            opp_sig = self._solve_public_b12_move_sig(
                                opp_cgp,
                                turn_number=int(obs_o0.turn_number[ci]),
                                k_short=opp_k,
                                eg_budget=opp_bud,
                                cache=opp_cache,
                            )
                            if ta == tb or pba <= 0.0:
                                pair_t0.append(ta); pair_t1.append(tb); pair_w.append(pab); pair_sig.append(opp_sig)
                            else:
                                pair_t0.append(ta); pair_t1.append(tb); pair_w.append(pab); pair_sig.append(opp_sig)
                                pair_t0.append(tb); pair_t1.append(ta); pair_w.append(pba); pair_sig.append(opp_sig)

                        # 2. Execute all information-set-consistent opponent moves in concrete ordered worlds in one batch!
                        nu_p = len(pair_t0)
                        if nu_p > 0:
                            src_buf[:nu_p] = 0
                            if nu_p < S:
                                src_buf[nu_p:] = -1
                            cand_buf[:nu_p] = cand_locals[mi]
                            t0_buf[:nu_p] = np.asarray(pair_t0, dtype=np.uint8)
                            t1_buf[:nu_p] = np.asarray(pair_t1, dtype=np.uint8)
                            obs_ex, csr_ex = self._sim_vec.fork_bag2_exact_csr(
                                parent_vec, src_buf, cand_buf, t0_buf, t1_buf,
                                sort_by_equity=False, sort_moves=False,
                            )
                            step_arr = np.zeros((S,), dtype=np.int32)
                            live_ex = np.zeros((S,), dtype=bool)
                            for pi_i in range(nu_p):
                                if int(obs_ex.game_over[pi_i]) == 0:
                                    step_arr[pi_i] = _match_move_sig_in_slot(csr_ex, pi_i, pair_sig[pi_i])
                                    live_ex[pi_i] = True
                            if np.any(live_ex):
                                obs_ao, csr_ao = self._sim_vec.step_obs_gen_csr(
                                    step_arr, Policy.NONE, env_mask=live_ex.astype(np.uint8),
                                    sort_by_equity=False, sort_moves=False,
                                )
                            else:
                                obs_ao, csr_ao = obs_ex, csr_ex
                            wp_ex = np.zeros((nu_p,), dtype=np.float64)
                            act_ex = np.zeros((S,), dtype=bool); act_ex[:nu_p] = True
                            term_ex = act_ex & (obs_ao.game_over == 1)
                            live_ao = act_ex & (obs_ao.game_over == 0)
                            _term_wp(term_ex, wp_ex)
                            if np.any(live_ao):
                                self._run_late_playout_loop(
                                    obs_cur=obs_ao, csr_cur=csr_ao, live_cur=live_ao, wp_chunk=wp_ex,
                                    root_mover=root_mover, bag_ref=1, run_eg=True,
                                    eg_soft_sec=self.cfg.bag2_eg_soft_sec, eg_hard_sec=self.cfg.bag2_eg_hard_sec,
                                    eg_movegen_budget=(
                                        int(self.cfg.blood_bag12_budget)
                                        if (self.cfg.eg_backend == "blood" and int(self.cfg.blood_bag12_budget) > 0)
                                        else self.cfg.bag2_eg_movegen_budget
                                    ),
                                    allow_late_as=True, eff_leaf_mode="", term_wp_fn=_term_wp, stats_bag=0,
                                    no_trunc_fw_override=self.cfg.bag12_eg_no_trunc_fw,
                                    retry_eg_override=self.cfg.bag12_eg_retry,
                                )
                            for pi_i, pw in enumerate(pair_w):
                                hon_win += pw * float(np.clip(wp_ex[pi_i], 0.0, 1.0))
                    exact_wp[mi] = -1.0 if was_pruned else hon_win
                    honest_verified[mi] = True
                    if not was_pruned and hon_win > best_verified:
                        best_verified = hon_win
                post_best_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(exact_wp, 12)))[0])
                if post_best_m != pre_best_m:
                    self.bag2_honest_flips += 1

        if out_exact_wp is not None:
            out_exact_wp["cand_locals"] = cand_locals.copy()
            out_exact_wp["exact_wp"] = exact_wp.copy()
            out_exact_wp["worlds"] = int(len(unord_t0))
            if self.cfg.bag2_honest_1tile:
                out_exact_wp["bag2_honest_verified"] = honest_verified.copy()
        best_m = int(np.lexsort((-prior_sp, -prior_wp, -np.round(exact_wp, 12)))[0])
        return int(cand_locals[best_m])

    def _tau_for_bag(self, bag_sz: int) -> float:
        """Return prior residual std tau(b) in WP units (continuous power-law curve > 4-bucket > scalar)."""
        if self.cfg.tau_curve is not None:
            c_tau, b0_tau, alpha_tau = (float(x) for x in self.cfg.tau_curve)
            return float(c_tau * ((max(1, int(bag_sz)) + b0_tau) ** (-alpha_tau)))
        if self.cfg.calibrated_tau is not None:
            t_ge35, t_15_34, t_8_14, t_3_7 = (float(x) for x in self.cfg.calibrated_tau)
            if bag_sz >= 35:
                return t_ge35
            if bag_sz >= 15:
                return t_15_34
            if bag_sz >= 8:
                return t_8_14
            return t_3_7
        return float(self.cfg.prior_tau_wp)

    def _shrinkage_posterior_deltas(
        self,
        prior_wp: np.ndarray,
        world_wp: np.ndarray,
        *,
        deterministic_world: bool = False,
        tau_override: float | None = None,
        world_weights: np.ndarray | None = None,
        out_stats: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Precision-weighted Empirical Bayes posterior delta vs candidate 0 (`[M]`)."""
        M, R = world_wp.shape
        eff_tau = float(self.cfg.prior_tau_wp if tau_override is None else tau_override)
        tau2 = eff_tau ** 2
        se_floor2 = float(self.cfg.se_floor_wp) ** 2
        w_norm: np.ndarray | None = None
        ess = float(R)
        if world_weights is not None and world_weights.size == R:
            ws = float(world_weights.sum())
            if ws > 0.0 and np.all(np.isfinite(world_weights)):
                w_norm = world_weights.astype(np.float64) / ws
                ess = float(1.0 / max(float(np.sum(w_norm * w_norm)), 1e-12))
        post = np.zeros((M,), dtype=np.float64)
        paired_se = np.zeros((M,), dtype=np.float64)
        raw_means = (
            (world_wp @ w_norm) if w_norm is not None else world_wp.mean(axis=1)
        )
        for k in range(1, M):
            diffs = world_wp[k] - world_wp[0]
            if w_norm is not None:
                d_bar = float(np.sum(w_norm * diffs))
            else:
                d_bar = float(diffs.mean())
            if tau2 <= 0.0:
                post[k] = d_bar
                if R > 1:
                    paired_se[k] = float(np.sqrt(max(float(diffs.var(ddof=1)) / R, se_floor2)))
                continue
            if deterministic_world:
                s2 = se_floor2
            elif w_norm is not None:
                if ess <= 1.05:
                    # Collapsed ESS fallback (Astra A05): never treat 1 effective observation as R!
                    s2 = max(0.04, se_floor2)
                else:
                    var_w = float(np.sum(w_norm * (diffs - d_bar) ** 2))
                    s2 = max(var_w / max(ess - 1.0, 1.0), 0.01 / max(ess, 1.0), se_floor2)
            elif R > 1:
                # 1/R variance floor prevents small-R zero-variance collapse on discrete 0/0.5/1 outcomes
                s2 = max(float(diffs.var(ddof=1)) / R, 0.01 / R, se_floor2)
            else:
                s2 = max(0.04, se_floor2)
            paired_se[k] = float(np.sqrt(s2))
            w_emp = tau2 / (tau2 + s2)
            mu0 = float(prior_wp[k] - prior_wp[0])
            post[k] = w_emp * d_bar + (1.0 - w_emp) * mu0
        if out_stats is not None:
            out_stats["raw_means"] = raw_means
            out_stats["paired_se"] = paired_se
        return post

    def _eval_worlds_with_eoc(
        self,
        parent_vec: VecGameEnv,
        root_mover: int,
        bag_sz: int,
        cand_locals: np.ndarray,
        cand_priors: np.ndarray,
        world_seeds: np.ndarray,
        *,
        leaf_mode_override: str | None = None,
        use_spread: bool = False,
        world_opp_leaves: np.ndarray | None = None,
        world_opp_exch: np.ndarray | None = None,
        world_weights: np.ndarray | None = None,
        parent_obs: ObsView | None = None,
        parent_csr: CSRMovesView | None = None,
        tau_override: float | None = None,
        wp_prefix: np.ndarray | None = None,
        w_prefix: np.ndarray | None = None,
        chunk_worlds_override: int | None = None,
        ref_rank: int = 1,
        prune_cands: bool = False,
        stop_on_top1_only: bool = False,
        keep_incumbent: bool = False,
        allow_late_as: bool = True,
        retry_eg_override: bool | None = None,
        eg_budget_override: int | None = None,
        return_active_idx: bool = False,
        cancel_event: Any | None = None,
        progress_cb: Any | None = None,
        progress_stage: str = "",
        progress_detail: str = "",
    ) -> tuple[np.ndarray, np.ndarray | None] | tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Evaluate `R` shared worlds in chunks, stopping early (and optionally pruning dominated
        candidates under a telescoping cumulative EOC budget <= eoc_stop_eps) when remaining
        Expected Opportunity Cost <= eoc_stop_eps.

        Uses pre-sampled `(world_seeds, world_opp_leaves, ...)` so RNG streams remain identical to fixed-R.
        """
        eps = float(self.cfg.eoc_stop_eps)
        chunk_r = max(16, int(self.cfg.eoc_chunk_worlds if chunk_worlds_override is None else chunk_worlds_override))
        R = int(world_seeds.size)
        M = int(cand_locals.size)
        eff_rank = max(1, int(ref_rank))
        all_idx = np.arange(M, dtype=np.int32)
        if eps <= 0.0 or use_spread or self.cfg.use_draw_cv or M <= eff_rank or R <= chunk_r:
            wp_all = self._eval_worlds_for_cands(
                parent_vec, root_mover, bag_sz, cand_locals, world_seeds,
                leaf_mode_override=leaf_mode_override, use_spread=use_spread,
                world_opp_leaves=world_opp_leaves, world_opp_exch=world_opp_exch,
                parent_obs=parent_obs, parent_csr=parent_csr,
                allow_late_as=allow_late_as,
                retry_eg_override=retry_eg_override,
                eg_budget_override=eg_budget_override,
                cancel_event=cancel_event, progress_cb=progress_cb,
                progress_stage=progress_stage, progress_detail=progress_detail,
            )
            self._last_eoc_eval_worlds = M * R
            return (wp_all, world_weights, all_idx) if return_active_idx else (wp_all, world_weights)

        n_p = int(wp_prefix.shape[1]) if wp_prefix is not None else 0
        se_fl2 = float(self.cfg.se_floor_wp) ** 2
        active = all_idx.copy()
        spent_eoc = 0.0
        eval_worlds_acc = 0
        wp_parts: list[np.ndarray] = []
        r_done = 0
        while r_done < R:
            r_end = min(r_done + chunk_r, R)
            eval_worlds_acc += int(active.size) * (r_end - r_done)
            wp_c = self._eval_worlds_for_cands(
                parent_vec, root_mover, bag_sz, cand_locals[active], world_seeds[r_done:r_end],
                leaf_mode_override=leaf_mode_override, use_spread=False,
                world_opp_leaves=(world_opp_leaves[r_done:r_end] if world_opp_leaves is not None else None),
                world_opp_exch=(world_opp_exch[r_done:r_end] if world_opp_exch is not None else None),
                parent_obs=parent_obs, parent_csr=parent_csr,
                allow_late_as=allow_late_as,
                retry_eg_override=retry_eg_override,
                eg_budget_override=eg_budget_override,
                cancel_event=cancel_event, progress_cb=progress_cb,
                progress_stage=progress_stage, progress_detail=progress_detail,
            )
            wp_parts.append(wp_c)
            r_done = r_end
            if r_done >= R:
                break

            wp_cur = np.concatenate(wp_parts, axis=1) if len(wp_parts) > 1 else wp_parts[0]
            w_cur = world_weights[:r_done] if world_weights is not None else None
            if wp_prefix is not None:
                wp_eval_now = np.concatenate([wp_prefix[active], wp_cur], axis=1)
                w_eval_now = (
                    np.concatenate([w_prefix, w_cur])
                    if (w_prefix is not None and w_cur is not None)
                    else None
                )
            else:
                wp_eval_now = wp_cur
                w_eval_now = w_cur

            p_cur = self._shrinkage_posterior_deltas(
                cand_priors[active], wp_eval_now, tau_override=tau_override, world_weights=w_eval_now
            )
            ord_a = np.argsort(-p_cur)
            k_idx = min(eff_rank - 1, int(ord_a.size) - 1)
            ref_pos = int(ord_a[k_idx])
            n_now = float(n_p + r_done)
            n_tot = float(n_p + R)
            diffs_vs_c = wp_eval_now - wp_eval_now[ref_pos : ref_pos + 1]
            if w_eval_now is not None and world_weights is not None and float(w_eval_now.sum()) > 0.0:
                w_now_sum = float(w_eval_now.sum())
                w_rem = world_weights[r_done:]
                w_rem_sum = float(w_rem.sum())
                w_tot_sum = w_now_sum + w_rem_sum
                if w_rem_sum <= 0.0:
                    # Remaining worlds carry zero weight -> stop cleanly without wasting solves
                    self._last_eoc_eval_worlds = eval_worlds_acc
                    self.eoc_early_exits += 1
                    self.eoc_worlds_saved += int(active.size) * (R - r_done)
                    return (wp_cur, w_cur, active) if return_active_idx else (wp_cur, w_cur)
                if w_tot_sum <= 0.0:
                    continue
                wn = w_eval_now / w_now_sum
                ess_now = float(1.0 / max(float(np.sum(wn * wn)), 1e-12))
                wr = w_rem / w_rem_sum
                ess_rem = float(1.0 / max(float(np.sum(wr * wr)), 1e-12))
                if ess_now <= 1.05:
                    continue
                rem_frac = w_rem_sum / w_tot_sum
                # Weighted Kish-ESS predictive variance scale (reduces algebraically to (R-r)/(n_now*n_tot) when uniform)
                rem_scale = (rem_frac * rem_frac) * (1.0 / ess_now + 1.0 / max(ess_rem, 1.0))
                mu_d = np.sum(diffs_vs_c * wn[None, :], axis=1, keepdims=True)
                var_d = np.sum(((diffs_vs_c - mu_d) ** 2) * wn[None, :], axis=1)
                var_eff = np.maximum(var_d * (ess_now / max(ess_now - 1.0, 1.0)), 0.01)
                se_vs_c = np.sqrt(np.maximum(var_eff * rem_scale, se_fl2 * rem_frac))
            else:
                rem_scale = float(R - r_done) / (n_now * n_tot)
                var_d = diffs_vs_c.var(axis=1, ddof=1)
                var_eff = np.maximum(var_d, 0.01)
                se_vs_c = np.sqrt(np.maximum(var_eff * rem_scale, se_fl2 * float(R - r_done) / n_tot))
            se_vs_c[ref_pos] = 0.0

            below = [int(i) for i in ord_a[k_idx + 1 :]]
            eoc_by_idx: dict[int, float] = {}
            eoc_sum = 0.0
            for k in below:
                gap = float(p_cur[ref_pos] - p_cur[k])
                sig = float(se_vs_c[k])
                if sig <= 1e-12:
                    ek = max(0.0, -gap)
                else:
                    u = -gap / sig
                    phi = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
                    Phi = 0.5 * (1.0 + math.erf(u / math.sqrt(2.0)))
                    ek = sig * (phi + u * Phi)
                eoc_by_idx[k] = ek
                eoc_sum += ek

            can_stop_whole = False
            if (not stop_on_top1_only) or (eff_rank == 1):
                can_stop_whole = (spent_eoc + eoc_sum) <= eps
            else:
                # For multi-stage pipelines (e.g. Stage 2.2 feeding pooled worlds into Stage 2.3),
                # never early-exit the whole stage merely because #3 beat #4 — only stop early
                # if #1 ALREADY dominates ALL other active contenders with top-1 EOC <= eps!
                lead_pos = int(ord_a[0])
                diffs_l = wp_eval_now - wp_eval_now[lead_pos : lead_pos + 1]
                if w_eval_now is not None and world_weights is not None and float(w_eval_now.sum()) > 0.0:
                    mu_dl = np.sum(diffs_l * wn[None, :], axis=1, keepdims=True)
                    var_dl = np.sum(((diffs_l - mu_dl) ** 2) * wn[None, :], axis=1)
                    var_eff_l = np.maximum(var_dl * (ess_now / max(ess_now - 1.0, 1.0)), 0.01)
                    se_vs_l = np.sqrt(np.maximum(var_eff_l * rem_scale, se_fl2 * rem_frac))
                else:
                    var_dl = diffs_l.var(axis=1, ddof=1)
                    var_eff_l = np.maximum(var_dl, 0.01)
                    se_vs_l = np.sqrt(np.maximum(var_eff_l * rem_scale, se_fl2 * float(R - r_done) / n_tot))
                top1_eoc = 0.0
                for k in range(int(active.size)):
                    if k == lead_pos:
                        continue
                    gap_l = float(p_cur[lead_pos] - p_cur[k])
                    sig_l = float(se_vs_l[k])
                    if sig_l <= 1e-12:
                        top1_eoc += max(0.0, -gap_l)
                    else:
                        u_l = -gap_l / sig_l
                        phi_l = math.exp(-0.5 * u_l * u_l) / math.sqrt(2.0 * math.pi)
                        Phi_l = 0.5 * (1.0 + math.erf(u_l / math.sqrt(2.0)))
                        top1_eoc += sig_l * (phi_l + u_l * Phi_l)
                can_stop_whole = (spent_eoc + top1_eoc) <= eps

            if can_stop_whole:
                self._last_eoc_eval_worlds = eval_worlds_acc
                self.eoc_early_exits += 1
                self.eoc_worlds_saved += int(active.size) * (R - r_done)
                return (wp_cur, w_cur, active) if return_active_idx else (wp_cur, w_cur)

            if prune_cands and below:
                # Telescoping budgeted candidate pruning: drop largest trailing subset keeping spent_eoc <= eps
                droppable = [
                    k for k in below if not (keep_incumbent and int(active[k]) == 0)
                ]
                droppable.sort(key=lambda k: eoc_by_idx[k])
                drop_pos: set[int] = set()
                for k in droppable:
                    ek = eoc_by_idx[k]
                    if spent_eoc + ek <= eps:
                        spent_eoc += ek
                        drop_pos.add(k)
                    else:
                        break
                if drop_pos:
                    self.eoc_worlds_saved += len(drop_pos) * (R - r_done)
                    keep_m = np.array([j not in drop_pos for j in range(active.size)], dtype=bool)
                    active = active[keep_m]
                    wp_parts = [p[keep_m] for p in wp_parts]
                    if active.size <= eff_rank and ((not stop_on_top1_only) or (eff_rank == 1)):
                        wp_fin = np.concatenate(wp_parts, axis=1) if len(wp_parts) > 1 else wp_parts[0]
                        self._last_eoc_eval_worlds = eval_worlds_acc
                        self.eoc_early_exits += 1
                        self.eoc_worlds_saved += int(active.size) * (R - r_done)
                        return (wp_fin, w_cur, active) if return_active_idx else (wp_fin, w_cur)

        self._last_eoc_eval_worlds = eval_worlds_acc
        wp_all = np.concatenate(wp_parts, axis=1) if len(wp_parts) > 1 else wp_parts[0]
        return (wp_all, world_weights, active) if return_active_idx else (wp_all, world_weights)

    def choose_move(
        self,
        parent_vec: VecGameEnv,
        obs: ObsView,
        csr: CSRMovesView,
        *,
        det_seed: int | None = None,
        opp_posterior: RackPosterior | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[str, str, int, int], None] | None = None,
        skip_early_gap_exit: bool = False,
        force_include_move_idx: int | None = None,
        out_details: dict[str, Any] | None = None,
    ) -> int:
        """Select a local move index for env 0 of `parent_vec` (batch_size must be 1)."""
        self._move_eg_cache = {}
        self._inner_b12_cache = {}
        try:
            return self._choose_move_inner(
                parent_vec,
                obs,
                csr,
                det_seed=det_seed,
                opp_posterior=opp_posterior,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                skip_early_gap_exit=skip_early_gap_exit,
                force_include_move_idx=force_include_move_idx,
                out_details=out_details,
            )
        finally:
            self._move_eg_cache = None
            self._inner_b12_cache = None

    def _choose_move_inner(
        self,
        parent_vec: VecGameEnv,
        obs: ObsView,
        csr: CSRMovesView,
        *,
        det_seed: int | None = None,
        opp_posterior: RackPosterior | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[str, str, int, int], None] | None = None,
        skip_early_gap_exit: bool = False,
        force_include_move_idx: int | None = None,
        out_details: dict[str, Any] | None = None,
    ) -> int:
        if parent_vec.batch_size != 1:
            raise ValueError(f"OnlineASSearchPolicy requires batch_size==1, got {parent_vec.batch_size}")
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")
        self.total_moves += 1
        lo = int(csr.move_offsets[0])
        hi = int(csr.move_offsets[1])
        n_moves = hi - lo
        if n_moves <= 1:
            self.early_exit_moves += 1
            if out_details is not None:
                out_details["mode"] = "early_exit"
            return 0

        bag_sz = int(obs.bag_size[0])
        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
        # Apply infer_max_bag consistently BEFORE exact bag-1/bag-2 solvers (Astra A15)
        eff_opp_post = (
            opp_posterior
            if (opp_posterior is not None and 1 <= bag_sz <= int(self.cfg.infer_max_bag))
            else None
        )

        # 1. Exact pure-rules bag==0 endgame solver (with optional close-game first_win fallback)
        if (
            self.cfg.use_endgame_solver
            and bag_sz == 0
            and (self.cfg.eg_margin <= 0 or abs(lead_now) <= self.cfg.eg_margin)
        ):
            if progress_cb is not None:
                progress_cb("Exact Bag=0 Endgame", "Running MAGPIE alpha-beta solver…", 0, 1)
            b_idx, b_sp, b_dep, b_st = self._solve_eg(
                parent_vec,
                plies=self.cfg.eg_plies,
                soft_sec=self.cfg.eg_soft_sec,
                hard_sec=self.cfg.eg_hard_sec,
                movegen_budget=self.cfg.eg_movegen_budget,
                first_win=self.cfg.eg_first_win,
                need_move_idx=True,
            )
            if (
                (not self.cfg.eg_first_win)
                and self.cfg.eg_close_fw_margin > 0
                and abs(lead_now) <= self.cfg.eg_close_fw_margin
                and (int(b_idx[0]) < 0 or not bool(b_st["is_exact"][0]))
            ):
                fw_idx, fw_sp, fw_dep, fw_st = self._solve_eg(
                    parent_vec,
                    plies=self.cfg.eg_plies,
                    soft_sec=self.cfg.eg_soft_sec,
                    hard_sec=self.cfg.eg_hard_sec,
                    movegen_budget=self.cfg.eg_movegen_budget,
                    first_win=True,
                    need_move_idx=True,
                )
                fw_exact = bool(fw_st["is_exact"][0])
                fw_not_loss = (lead_now + int(fw_sp[0])) >= 0
                # Adopt an exact first_win move only if it proves a win/draw (never overwrite a deeper
                # spread-maximizing move with an arbitrary proven-loss fail-low move!). When
                # `eg_close_fw_exact_only=True`, also forbid adopting non-exact first_win depth cutoffs.
                adopt_fw = (fw_exact and fw_not_loss) or (
                    (not self.cfg.eg_close_fw_exact_only)
                    and (not fw_exact)
                    and int(fw_dep[0]) > int(b_dep[0])
                )
                if int(fw_idx[0]) >= 0 and adopt_fw:
                    b_idx, b_sp, b_dep, b_st = fw_idx, fw_sp, fw_dep, fw_st
            if int(b_idx[0]) >= 0 and int(b_dep[0]) >= self.cfg.eg_min_depth:
                self.eg_solved_moves += 1
                is_exact0 = bool(b_st["is_exact"][0])
                if out_details is not None:
                    out_details["mode"] = "exact_bag0" if is_exact0 else "depth_bag0"
                    out_details["exact_solve"] = {
                        "move_idx": int(b_idx[0]),
                        "spread_delta": int(b_sp[0]),
                        "final_spread": int(lead_now + int(b_sp[0])),
                        "depth": int(b_dep[0]),
                        "is_exact": bool(is_exact0),
                    }
                return int(b_idx[0])

        # 2. Root Stage 1: Q proposals -> ZeroBerry-AS prior ranking (with optional fast Q early exit)
        live1 = np.array([True], dtype=np.bool_)
        force_inc = None
        if (
            self.cfg.late_diverse_peg_cands
            or self.cfg.late_include_stick
            or (self.cfg.use_exact_bag1 and bag_sz == 1)
            or (self.cfg.use_exact_bag2 and bag_sz == 2)
        ) and 1 <= bag_sz <= self.cfg.late_bag_thresh:
            extras_set: set[int] = set()
            mtypes = csr.move_type[lo:hi]
            tplays = csr.tiles_played[lo:hi]
            scores_loc = csr.score[lo:hi]
            pass_idx = np.flatnonzero(mtypes == 2)
            if pass_idx.size > 0:
                extras_set.add(int(pass_idx[0]))
            if self.cfg.late_diverse_peg_cands or (self.cfg.use_exact_bag2 and bag_sz == 2):
                # Force-include best-scoring placement for each critical PEG parity class:
                # bag-emptying (>= bag_sz), 1-stick (bag_sz - 1), 2-stick (bag_sz - 2), and 1-tile play
                place_mask = mtypes == 0
                for cond in (
                    place_mask & (tplays >= bag_sz),
                    place_mask & (tplays == (bag_sz - 1)) if bag_sz >= 2 else None,
                    place_mask & (tplays == (bag_sz - 2)) if bag_sz >= 3 else None,
                    place_mask & (tplays == 1) if bag_sz >= 2 else None,
                ):
                    if cond is not None:
                        idxs = np.flatnonzero(cond)
                        if idxs.size > 0:
                            extras_set.add(int(idxs[int(np.argmax(scores_loc[idxs]))]))
            elif bag_sz >= 2:
                # Include highest-scoring move that leaves exactly 1 tile in the bag (classic PEG sticking move!)
                stick_mask = (mtypes == 0) & (tplays == (bag_sz - 1))
                stick_idx = np.flatnonzero(stick_mask)
                if stick_idx.size > 0:
                    best_stick = int(stick_idx[int(np.argmax(scores_loc[stick_idx]))])
                    extras_set.add(best_stick)
            if extras_set:
                force_inc = np.asarray(sorted(extras_set), dtype=np.int32)

        q_exit_gap = self.cfg.q_early_exit_wp_gap if bag_sz > self.cfg.late_bag_thresh else 0.0
        all_legal_peg = self.cfg.late_peg_all_legal and (1 <= bag_sz <= min(7, self.cfg.late_bag_thresh))
        peg_v2_active = self.cfg.late_peg_v2 and (1 <= bag_sz <= min(7, self.cfg.late_bag_thresh))
        if all_legal_peg:
            eff_prop_k = n_moves
            eff_per_tp_k = 0
            # Keep PASS force-included in Stage 2a since static AS can underrank PASS on bag<=7
            pass_i_al = np.flatnonzero(csr.move_type[lo:hi] == 2)
            force_inc = np.array([int(pass_i_al[0])], dtype=np.int32) if pass_i_al.size > 0 else None
        elif peg_v2_active:
            peg_floor = int(self.cfg.late_peg_prop_k) if int(self.cfg.late_peg_prop_k) > 0 else (32 if bag_sz <= 2 else 24)
            eff_prop_k = max(int(self.cfg.prop_k), peg_floor)
            eff_per_tp_k = 2
        else:
            eff_prop_k = int(self.cfg.prop_k)
            eff_per_tp_k = 0
        if force_include_move_idx is not None and 0 <= int(force_include_move_idx) < n_moves and not all_legal_peg:
            fi_arr = np.array([int(force_include_move_idx)], dtype=np.int32)
            force_inc = fi_arr if force_inc is None else np.unique(np.concatenate([force_inc, fi_arr]))
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")
        if progress_cb is not None:
            s1_desc = f"Scoring all {n_moves} legal moves (AS ens3 + 2×TTA)" if all_legal_peg else f"Scoring top-{eff_prop_k} candidates (AS ens3 + 2×TTA)"
            progress_cb("Stage 1: Root Prior", s1_desc, 0, 1)
        s1_chunk_cb = None
        if cancel_event is not None or progress_cb is not None:
            s1_tag = "All-legal AS ens3 + 2×TTA" if all_legal_peg else f"Top-{eff_prop_k} AS ens3 + 2×TTA"
            def _s1_cb(done_n: int, total_n: int) -> None:
                if cancel_event is not None and cancel_event.is_set():
                    raise SearchCancelledError("Search cancelled")
                if progress_cb is not None:
                    progress_cb("Stage 1: Root Prior", f"{s1_tag} ({done_n}/{total_n})", done_n, total_n)
            s1_chunk_cb = _s1_cb

        t_s1_root = time.perf_counter()
        eff_s0_skv_cut = (
            int(self.cfg.s0_static_kv_cutoff)
            if (
                self.cfg.s0_static_kv_cutoff is not None
                and bag_sz >= int(self.cfg.leaf_static_kv_min_bag)
            )
            else None
        )
        _, cand_local_2d, cand_wp_2d, cand_sp_2d, num_cands = self.as_policy.score_top_k(
            obs,
            csr,
            live1,
            top_k=eff_prop_k,
            q_early_exit_wp_gap=q_exit_gap,
            q_decided_wp_thresh=self.cfg.decided_wp_thresh,
            force_include_local=force_inc,
            include_per_tp_k=eff_per_tp_k,
            chunk_cb=s1_chunk_cb,
            static_kv_cutoff=eff_s0_skv_cut,
            static_kv_mode=str(self.cfg.leaf_static_kv_mode),
        )
        s1_root_ms = (time.perf_counter() - t_s1_root) * 1000.0
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelledError("Search cancelled")
        nc = int(num_cands[0])
        if nc <= 1:
            self.early_exit_moves += 1
            return int(cand_local_2d[0, 0]) if nc == 1 else 0

        c_loc = cand_local_2d[0, :nc]
        c_wp = cand_wp_2d[0, :nc]
        c_sp = cand_sp_2d[0, :nc]

        # Re-sort Stage 1 by spread (if hybrid midgame) or pure WP + decided spread tie-break
        use_spread = (self.cfg.hybrid_bag_thresh > 0) and (bag_sz > self.cfg.hybrid_bag_thresh)
        if use_spread:
            ord0 = np.argsort(-c_sp)
        else:
            rank_sc = compute_rank_score_from_wp(
                torch.from_numpy(c_wp), torch.from_numpy(c_sp / 100.0)
            ).numpy()
            ord0 = np.argsort(-rank_sc)
        c_loc = c_loc[ord0]
        c_wp = c_wp[ord0]
        c_sp = c_sp[ord0]
        c_val = (c_sp / 100.0) if use_spread else c_wp

        best_as_local = int(c_loc[0])
        stage_timings_ms: dict[str, float] = {"stage1_root": s1_root_ms}
        if out_details is not None:
            out_details["stage1_locs"] = c_loc.copy()
            out_details["stage1_wp"] = c_wp.copy()
            out_details["stage1_sp"] = c_sp.copy()
            out_details["all_legal_peg"] = bool(all_legal_peg)
            out_details["use_spread"] = bool(use_spread)
            out_details["used_belief"] = bool(eff_opp_post is not None)
            out_details["stage_timings_ms"] = stage_timings_ms

        # 2b. Exact pure-rules bag==1 hypergeometric enumeration (zero-prior PEG!)
        if (
            self.cfg.use_exact_bag1
            and bag_sz == 1
            and (
                self.cfg.bag12_no_decided_skip
                or (
                    (float(c_wp[0]) < self.cfg.decided_wp_thresh or self.cfg.bag12_cand0_first)
                    and float(c_wp[0]) > (1.0 - self.cfg.decided_wp_thresh)
                )
            )
            and (self.cfg.eg_margin <= 0 or abs(lead_now) <= self.cfg.eg_margin)
        ):
            m_b1 = min(int(self.cfg.bag1_m), nc)
            keep_b1 = np.arange(m_b1, dtype=np.int64)
            if force_inc is not None and force_inc.size > 0:
                f_set = set(int(x) for x in force_inc)
                keep_b1_set = set(keep_b1.tolist())
                f_pos = [i for i in range(nc) if int(c_loc[i]) in f_set and i not in keep_b1_set]
                if f_pos:
                    keep_b1 = np.concatenate([keep_b1, np.asarray(f_pos, dtype=np.int64)])
            self.bag1_solved_moves += 1
            b1_out: dict[str, Any] = {}
            t_b1 = time.perf_counter()
            chosen = self._solve_bag1_exact(
                parent_vec, obs, int(obs.player_on_turn[0]),
                c_loc[keep_b1], c_wp[keep_b1], c_sp[keep_b1],
                csr=csr,
                opp_posterior=eff_opp_post,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                out_exact_wp=b1_out if out_details is not None else None,
                all_legal=(all_legal_peg and int(keep_b1.size) >= n_moves),
                cand0_first=(
                    (self.cfg.bag12_cand0_first or self.cfg.bag12_no_decided_skip)
                    and float(c_wp[0]) >= self.cfg.decided_wp_thresh
                ),
            )
            stage_timings_ms["exact_bag1"] = (time.perf_counter() - t_b1) * 1000.0
            if out_details is not None:
                out_details["mode"] = "exact_bag1"
                out_details["exact_bag_out"] = b1_out
                out_details["stages_run"] = 2
            if chosen != best_as_local:
                self.flip_moves += 1
            return chosen

        # 2c. Exact pure-rules bag==2 hypergeometric/Bayesian enumeration (zero-prior PEG!)
        if (
            self.cfg.use_exact_bag2
            and bag_sz == 2
            and (
                self.cfg.bag12_no_decided_skip
                or (
                    (float(c_wp[0]) < self.cfg.decided_wp_thresh or self.cfg.bag12_cand0_first)
                    and float(c_wp[0]) > (1.0 - self.cfg.decided_wp_thresh)
                )
            )
            and (self.cfg.eg_margin <= 0 or abs(lead_now) <= self.cfg.eg_margin)
        ):
            m_b2 = min(int(self.cfg.bag2_m), nc)
            keep_b2 = np.arange(m_b2, dtype=np.int64)
            if force_inc is not None and force_inc.size > 0:
                f_set = set(int(x) for x in force_inc)
                keep_b2_set = set(keep_b2.tolist())
                f_pos = [i for i in range(nc) if int(c_loc[i]) in f_set and i not in keep_b2_set]
                if f_pos:
                    keep_b2 = np.concatenate([keep_b2, np.asarray(f_pos, dtype=np.int64)])
            self.bag2_solved_moves += 1
            b2_out: dict[str, Any] = {}
            t_b2 = time.perf_counter()
            chosen = self._solve_bag2_exact(
                parent_vec, obs, csr, int(obs.player_on_turn[0]),
                c_loc[keep_b2], c_wp[keep_b2], c_sp[keep_b2],
                opp_posterior=eff_opp_post,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                out_exact_wp=b2_out if out_details is not None else None,
                all_legal=(all_legal_peg and int(keep_b2.size) >= n_moves),
                cand0_first=(
                    (self.cfg.bag12_cand0_first or self.cfg.bag12_no_decided_skip)
                    and float(c_wp[0]) >= self.cfg.decided_wp_thresh
                ),
            )
            stage_timings_ms["exact_bag2"] = (time.perf_counter() - t_b2) * 1000.0
            if out_details is not None:
                out_details["mode"] = "exact_bag2"
                out_details["exact_bag_out"] = b2_out
                out_details["stages_run"] = 2
            if chosen != best_as_local:
                self.flip_moves += 1
            return chosen

        # Smart early exit on decided games or clear Stage-1 winners
        # (Skip early-gap exit on bag <= 5 when late_include_stick, or bag <= 7 when PEG v2 enabled)
        is_late_root = (not use_spread) and (bag_sz > 0) and (bag_sz <= self.cfg.late_bag_thresh)
        use_peg_v2_late = is_late_root and self.cfg.late_peg_v2 and (bag_sz <= 7)
        skip_gap_exit = (
            bool(skip_early_gap_exit)
            or use_peg_v2_late
            or (is_late_root and (self.cfg.late_diverse_peg_cands or self.cfg.late_prior_tau_wp >= 0.0))
            or (self.cfg.late_include_stick and (1 <= bag_sz <= min(5, self.cfg.late_bag_thresh)))
        )
        if use_peg_v2_late:
            eff_search_m = max(int(self.cfg.late_search_m), 40 if int(self.cfg.late_peg_prop_k) >= 40 else 32)
        elif is_late_root and self.cfg.late_search_m > 0:
            eff_search_m = int(self.cfg.late_search_m)
        else:
            eff_search_m = int(self.cfg.search_m)
        tau_bag = self._tau_for_bag(bag_sz)
        eff_early_exit_wp = (
            float(self.cfg.early_exit_tau_mult) * tau_bag
            if float(self.cfg.early_exit_tau_mult) > 0.0
            else float(self.cfg.early_exit_wp_gap)
        )
        # Always evaluate WP early-exit gap against c_wp (never overloaded spread c_val!)
        if (
            eff_search_m <= 1
            or self.cfg.worlds_r1 <= 0
            or float(c_wp[0]) >= self.cfg.decided_wp_thresh
            or float(c_wp[0]) <= (1.0 - self.cfg.decided_wp_thresh)
            or (
                not skip_gap_exit
                and eff_early_exit_wp > 0.0
                and float(c_wp[0] - c_wp[1]) >= eff_early_exit_wp
            )
        ):
            self.early_exit_moves += 1
            if out_details is not None:
                out_details["mode"] = "early_exit"
                out_details["stages_run"] = 1
            return best_as_local

        # Prune contenders far below AS #1 (always keeping anchor 0 and at least 2 candidates).
        # Always measure WP gap against c_wp (fixes spread/100 unit overload when hybrid_bag_thresh > 0!).
        if float(self.cfg.prune_tau_mult) > 0.0:
            eff_prune_gap = float(self.cfg.prune_tau_mult) * tau_bag
        elif use_peg_v2_late:
            eff_prune_gap = 0.40
        elif is_late_root and (self.cfg.late_diverse_peg_cands or self.cfg.late_prior_tau_wp >= 0.0):
            eff_prune_gap = max(float(self.cfg.prune_wp_gap), 0.25)
        else:
            eff_prune_gap = float(self.cfg.prune_wp_gap)
        keep_idx = np.flatnonzero((c_wp[0] - c_wp) <= eff_prune_gap)
        if keep_idx.size < 2:
            keep_idx = np.arange(min(2, nc), dtype=np.int64)
        keep_idx = keep_idx[:eff_search_m]
        if force_inc is not None and force_inc.size > 0:
            forced_set = set(int(x) for x in force_inc)
            keep_idx_set = set(keep_idx.tolist())
            forced_pos = [i for i in range(nc) if int(c_loc[i]) in forced_set and i not in keep_idx_set]
            if forced_pos:
                keep_idx = np.concatenate([keep_idx, np.asarray(forced_pos, dtype=np.int64)])
        M = int(keep_idx.size)
        if M <= 1:
            self.early_exit_moves += 1
            return best_as_local

        c_loc_m = c_loc[keep_idx]
        c_val_m = c_val[keep_idx]
        root_mover = int(obs.player_on_turn[0])

        rng = np.random.default_rng(det_seed) if det_seed is not None else self._rng
        opp_rng = (
            np.random.default_rng((int(det_seed) ^ 0x4F505049) & 0x7FFFFFFF)
            if det_seed is not None
            else self._rng
        )
        if is_late_root and self.cfg.late_prior_tau_wp >= 0.0:
            # Explicit late_prior_tau_wp override always takes precedence on bag <= late_bag_thresh
            eff_tau_s1 = float(self.cfg.late_stage1_tau_wp) if use_peg_v2_late else float(self.cfg.late_prior_tau_wp)
            eff_tau_s2 = float(self.cfg.late_prior_tau_wp)
        elif self.cfg.tau_curve is not None or self.cfg.calibrated_tau is not None:
            eff_tau_s1 = tau_bag
            eff_tau_s2 = tau_bag
        elif use_peg_v2_late:
            eff_tau_s1 = float(self.cfg.late_stage1_tau_wp)
            eff_tau_s2 = 0.0
        else:
            eff_tau_s1 = None
            eff_tau_s2 = None
        R1 = 1 if bag_sz == 0 else int(self.cfg.worlds_r1)
        if use_peg_v2_late:
            # Stage 1 in PEG v2 is a wide (M<=32) coarse screen; cap at 64 worlds (Stage 2 confirms on 256 fresh worlds)
            R1 = min(R1, 64)
        elif is_late_root and self.cfg.late_worlds_cap > 0:
            R1 = min(R1, min(64, int(self.cfg.late_worlds_cap)))
        seeds_r1 = rng.integers(1, (1 << 63) - 1, size=R1, dtype=np.uint64)

        # Without-replacement permutation walk for uniform-weight neural belief draws (Fable P2-1),
        # eliminating cross-stage double-resampling collapse while keeping Stage 1/2/3 leaves disjoint!
        perm_pool: np.ndarray | None = None
        perm_cursor = 0
        perm_return_weights = False
        if (
            eff_opp_post is not None
            and eff_opp_post.weights.size > 0
            and np.all(np.isfinite(eff_opp_post.weights))
        ):
            w_arr = eff_opp_post.weights
            is_unif_w = float(np.max(w_arr) - np.min(w_arr)) <= 1e-12 * max(1.0, float(np.max(w_arr)))
            if is_unif_w:
                perm_pool = opp_rng.permutation(w_arr.size)
                perm_return_weights = False
            elif self.cfg.infer_importance_weight:
                perm_pool = opp_rng.permutation(w_arr.size)
                perm_return_weights = True

        def _sample_opp_for_worlds(
            n_w: int,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            nonlocal perm_pool, perm_cursor
            if eff_opp_post is None or bag_sz <= 0:
                return None, None, None
            w = eff_opp_post.weights
            if w.size == 0 or not np.all(np.isfinite(w)):
                return None, None, None
            if perm_pool is not None:
                n_p = int(perm_pool.size)
                if perm_cursor >= n_p:
                    perm_pool = opp_rng.permutation(n_p)
                    perm_cursor = 0
                if perm_cursor + n_w <= n_p:
                    p_idx = perm_pool[perm_cursor : perm_cursor + n_w].copy()
                    perm_cursor += n_w
                else:
                    # Copy slices before rebinding perm_pool (Astra A02!)
                    idx_list = []
                    rem_w = n_w
                    while rem_w > 0:
                        take = min(rem_w, n_p - perm_cursor)
                        idx_list.append(perm_pool[perm_cursor : perm_cursor + take].copy())
                        perm_cursor += take
                        rem_w -= take
                        if perm_cursor >= n_p and rem_w > 0:
                            perm_pool = opp_rng.permutation(n_p)
                            perm_cursor = 0
                    p_idx = np.concatenate(idx_list)
                lv_w = eff_opp_post.opp_leaves[p_idx]
                ex_w = (
                    eff_opp_post.opp_exchanged[p_idx]
                    if eff_opp_post.opp_exchanged is not None
                    else None
                )
                return lv_w, ex_w, (w[p_idx].copy() if perm_return_weights else None)
            if self.cfg.stratified_belief_resample:
                p_idx = _stratified_resample_indices(w, n_w, opp_rng)
            else:
                p_idx = opp_rng.choice(w.size, size=n_w, replace=True, p=w)
            lv_w = eff_opp_post.opp_leaves[p_idx]
            ex_w = (
                eff_opp_post.opp_exchanged[p_idx]
                if eff_opp_post.opp_exchanged is not None
                else None
            )
            return lv_w, ex_w, None

        lv_r1, ex_r1, w_r1 = _sample_opp_for_worlds(R1)
        self.searched_moves += 1
        s1_mode = self.cfg.stage1_leaf_mode if self.cfg.stage1_leaf_mode else self.cfg.leaf_mode
        s1_allow_late_as = (not is_late_root) or (M <= 8)
        used_cached_vleaf_now = (
            s1_mode == "cached_vleaf"
            and (not is_late_root)
            and bag_sz >= int(self.cfg.leaf_min_bag)
            and self.cached_vleaf is not None
            and int(obs.consecutive_scoreless[0]) < 5
        )
        if progress_cb is not None:
            s21_label = "Stage 2.1: CachedVLeaf-10L" if used_cached_vleaf_now else ("Stage 2.1: Late PEG Screen" if is_late_root else "Stage 2.1: CRN Screen")
            progress_cb(s21_label, f"{M} candidates × {R1} worlds", 0, M * R1)
        eff_halve_m2 = int(self.cfg.late_halve_m2) if use_peg_v2_late else int(self.cfg.halve_m2)
        eff_worlds_r2 = int(self.cfg.late_worlds_r2) if use_peg_v2_late else int(self.cfg.worlds_r2)
        s1_will_run_s2 = bag_sz > 0 and eff_halve_m2 >= 2 and eff_worlds_r2 > 0 and M >= 2
        # Only apply cheaper Stage-1 EG screening overrides / Stage-1 EOC when Stage 2 WILL run AND Stage-1 worlds are DISCARDED!
        s1_is_discarded_screen = is_late_root and s1_will_run_s2 and (use_peg_v2_late or (not s1_allow_late_as))
        s1_retry_ov = self.cfg.late_s1_eg_retry if s1_is_discarded_screen else None
        if self.cfg.eg_backend in ("blood", "blood_late") and s1_is_discarded_screen and int(self.cfg.blood_late_s1_budget) > 0:
            s1_bud_ov: int | None = int(self.cfg.blood_late_s1_budget)
        else:
            s1_bud_ov = (
                int(self.cfg.late_s1_eg_movegen_budget)
                if (s1_is_discarded_screen and int(self.cfg.late_s1_eg_movegen_budget) > 0)
                else None
            )
        t_s21 = time.perf_counter()
        if (
            s1_is_discarded_screen
            and self.cfg.late_s1_eoc
            and self.cfg.eoc_stop_eps > 0.0
            and M > eff_halve_m2
        ):
            wp_r1, w_r1, s1_active = self._eval_worlds_with_eoc(
                parent_vec, root_mover, bag_sz, c_loc_m, c_val_m, seeds_r1,
                leaf_mode_override=s1_mode, use_spread=use_spread,
                world_opp_leaves=lv_r1, world_opp_exch=ex_r1, world_weights=w_r1,
                parent_obs=obs, parent_csr=csr, tau_override=eff_tau_s1,
                chunk_worlds_override=int(self.cfg.late_s1_eoc_chunk_worlds),
                ref_rank=eff_halve_m2,
                prune_cands=True,
                keep_incumbent=bool(use_peg_v2_late),
                allow_late_as=s1_allow_late_as,
                retry_eg_override=s1_retry_ov,
                eg_budget_override=s1_bud_ov,
                return_active_idx=True,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                progress_stage="Stage 2.1: Late PEG Screen",
                progress_detail=f"{M} candidates × {R1} worlds",
            )
            s1_eval_worlds = int(self._last_eoc_eval_worlds)
        else:
            s1_active = np.arange(M, dtype=np.int32)
            wp_r1 = self._eval_worlds_for_cands(
                parent_vec, root_mover, bag_sz, c_loc_m, seeds_r1,
                leaf_mode_override=s1_mode, use_spread=use_spread,
                world_opp_leaves=lv_r1, world_opp_exch=ex_r1,
                parent_obs=obs, parent_csr=csr,
                allow_late_as=s1_allow_late_as,
                retry_eg_override=s1_retry_ov,
                eg_budget_override=s1_bud_ov,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                progress_stage="Stage 2.1: Late PEG Screen" if is_late_root else "Stage 2.1: CRN Screen",
                progress_detail=f"{M} candidates × {R1} worlds",
            )
            s1_eval_worlds = M * int(wp_r1.shape[1])
        stage_timings_ms["stage2_1"] = (time.perf_counter() - t_s21) * 1000.0
        stats1: dict[str, np.ndarray] = {}
        post1_act = self._shrinkage_posterior_deltas(
            c_val_m[s1_active], wp_r1, deterministic_world=(bag_sz == 0),
            tau_override=eff_tau_s1, world_weights=w_r1,
            out_stats=stats1 if out_details is not None else None,
        )
        post1 = np.full((M,), -1e9, dtype=np.float64)
        post1[s1_active] = post1_act
        if out_details is not None:
            final_post_val = np.full((M,), np.nan, dtype=np.float64)
            final_se = np.full((M,), np.nan, dtype=np.float64)
            final_worlds = np.zeros((M,), dtype=np.int32)
            cand_stage_tier = np.zeros((M,), dtype=np.int32)
            anchor1 = float(stats1["raw_means"][0])
            for j_i, orig_i in enumerate(s1_active):
                final_post_val[orig_i] = anchor1 + float(post1_act[j_i])
                final_se[orig_i] = float(stats1["paired_se"][j_i])
                final_worlds[orig_i] = int(wp_r1.shape[1])
                cand_stage_tier[orig_i] = 1
        else:
            final_post_val = None
            final_se = None
            final_worlds = None
            cand_stage_tier = None
        actual_worlds = s1_eval_worlds
        finalist_worlds = int(wp_r1.shape[1])
        stages_run = 1
        adaptive_halved = False
        did_use_rollout_as = bool(
            is_late_root and s1_allow_late_as and self.rollout_as_policy is not None and bag_sz >= int(self.cfg.rollout_as_min_bag)
        )

        # Optional adaptive early stop before Stage 2b if Stage 2a leader is clearly separated
        run_stage2 = s1_will_run_s2
        n1_cur = int(wp_r1.shape[1])
        if (
            run_stage2
            and (not use_peg_v2_late)
            and (s1_active.size == M)
            and ((not is_late_root) or s1_allow_late_as)
            and (s1_mode == self.cfg.leaf_mode)
            and self.cfg.adaptive_halve_z > 0.0
            and n1_cur > 1
            and M >= 2
        ):
            ord1 = np.argsort(-post1)
            b0, b1 = int(ord1[0]), int(ord1[1])
            d01 = wp_r1[b0] - wp_r1[b1]
            se_fl2 = float(self.cfg.se_floor_wp) ** 2
            if w_r1 is not None and float(w_r1.sum()) > 0.0:
                wn1 = w_r1 / float(w_r1.sum())
                m01 = float(np.sum(wn1 * d01))
                ess1 = float(1.0 / max(float(np.sum(wn1 * wn1)), 1e-12))
                if ess1 <= 1.05:
                    se01 = float(np.sqrt(max(0.04, se_fl2)))
                else:
                    var01 = float(np.sum(wn1 * (d01 - m01) ** 2))
                    se01 = float(np.sqrt(max(var01 / max(ess1 - 1.0, 1.0), 0.01 / max(ess1, 1.0), se_fl2)))
            else:
                m01 = float(d01.mean())
                se01 = float(np.sqrt(max(float(d01.var(ddof=1)) / n1_cur, 0.01 / n1_cur, se_fl2)))
            thresh = float(self.cfg.adaptive_halve_z) * se01
            if m01 >= thresh and float(post1[b0] - post1[b1]) >= thresh:
                run_stage2 = False
                adaptive_halved = True

        # Optional Stage 2b sequential halving on surviving contenders
        if run_stage2:
            self.stage2_runs += 1
            stages_run = 2
            M2 = min(eff_halve_m2, M)
            # True top-M2 ordered by Stage 2a posterior (leader at index 0 is paired reference)
            sub_idx = np.argsort(-post1)[:M2].astype(np.int32)
            # In late_peg_v2 or cached_vleaf Stage 1, ALWAYS retain incumbent AS #1 (index 0) into Stage 2!
            if (use_peg_v2_late or s1_mode == "cached_vleaf") and 0 not in sub_idx:
                sub_idx[-1] = 0

            R2 = eff_worlds_r2
            if is_late_root and (not use_peg_v2_late) and self.cfg.late_worlds_cap > 0:
                R2 = min(R2, int(self.cfg.late_worlds_cap))
            seeds_r2 = rng.integers(1, (1 << 63) - 1, size=R2, dtype=np.uint64)
            lv_r2, ex_r2, w_r2 = _sample_opp_for_worlds(R2)
            t_s22 = time.perf_counter()
            pool_s1_into_s2 = (
                (not use_peg_v2_late)
                and (s1_active.size == M)
                and (
                    (not is_late_root and s1_mode == self.cfg.leaf_mode)
                    or (is_late_root and s1_allow_late_as)
                )
            )
            s22_stage = "Stage 2.2: Late PEG Confirmation" if is_late_root else "Stage 2.2: CRN Halving"
            s22_detail = f"{M2} finalists × {R2} worlds"
            use_eoc_s2 = ((not is_late_root) or self.cfg.late_eoc) and (self.cfg.eoc_stop_eps > 0.0)
            s2_will_run_s3 = (
                bag_sz > 0
                and (not use_peg_v2_late)
                and self.cfg.halve_m3 >= 2
                and self.cfg.worlds_r3 > 0
                and M2 > int(self.cfg.halve_m3)
            )
            s2_ref_rank = int(self.cfg.halve_m3) if (s2_will_run_s3 and (is_late_root or self.cfg.eoc_prune_cands)) else 1
            if use_eoc_s2:
                wp_r2, w_r2, s2_act = self._eval_worlds_with_eoc(
                    parent_vec, root_mover, bag_sz, c_loc_m[sub_idx], c_val_m[sub_idx], seeds_r2,
                    leaf_mode_override=self.cfg.leaf_mode, use_spread=use_spread,
                    world_opp_leaves=lv_r2, world_opp_exch=ex_r2, world_weights=w_r2,
                    parent_obs=obs, parent_csr=csr, tau_override=eff_tau_s2,
                    wp_prefix=(wp_r1[sub_idx] if pool_s1_into_s2 else None),
                    w_prefix=(w_r1 if pool_s1_into_s2 else None),
                    chunk_worlds_override=(int(self.cfg.late_eoc_chunk_worlds) if is_late_root else None),
                    ref_rank=s2_ref_rank,
                    prune_cands=bool(self.cfg.eoc_prune_cands),
                    stop_on_top1_only=bool(s2_will_run_s3),
                    return_active_idx=True,
                    cancel_event=cancel_event, progress_cb=progress_cb,
                    progress_stage=s22_stage, progress_detail=s22_detail,
                )
                sub_idx = sub_idx[s2_act]
                s2_eval_worlds = int(self._last_eoc_eval_worlds)
            else:
                wp_r2 = self._eval_worlds_for_cands(
                    parent_vec, root_mover, bag_sz, c_loc_m[sub_idx], seeds_r2,
                    leaf_mode_override=self.cfg.leaf_mode, use_spread=use_spread,
                    world_opp_leaves=lv_r2, world_opp_exch=ex_r2,
                    parent_obs=obs, parent_csr=csr,
                    cancel_event=cancel_event, progress_cb=progress_cb,
                    progress_stage=s22_stage, progress_detail=s22_detail,
                )
                s2_eval_worlds = M2 * int(wp_r2.shape[1])
            stage_timings_ms["stage2_2"] = (time.perf_counter() - t_s22) * 1000.0
            actual_worlds += s2_eval_worlds
            if is_late_root and self.rollout_as_policy is not None and bag_sz >= int(self.cfg.rollout_as_min_bag):
                did_use_rollout_as = True
            # In late_peg_v2, decide SOLELY on fresh independent R2 worlds (zero Stage-1 selection bias!)
            # For bag 8..14 (is_late_root & not use_peg_v2_late), NEVER pool Stage-1 Q-rollout worlds
            # into Stage-2 AS-rollout worlds (only pool if Stage 1 also used AS rollouts).
            if pool_s1_into_s2:
                wp_eval = np.concatenate([wp_r1[sub_idx], wp_r2], axis=1)
                w_eval = np.concatenate([w_r1, w_r2]) if (w_r1 is not None and w_r2 is not None) else None
            else:
                wp_eval = wp_r2
                w_eval = w_r2
            stats2: dict[str, np.ndarray] = {}
            post2 = self._shrinkage_posterior_deltas(
                c_val_m[sub_idx], wp_eval, tau_override=eff_tau_s2, world_weights=w_eval,
                out_stats=stats2 if out_details is not None else None,
            )
            finalist_worlds = int(wp_eval.shape[1])
            if out_details is not None and final_post_val is not None and final_se is not None and final_worlds is not None and cand_stage_tier is not None:
                anchor2 = float(stats2["raw_means"][0])
                for j_i, orig_i in enumerate(sub_idx):
                    final_post_val[orig_i] = anchor2 + float(post2[j_i])
                    final_se[orig_i] = float(stats2["paired_se"][j_i])
                    final_worlds[orig_i] = int(wp_eval.shape[1])
                    cand_stage_tier[orig_i] = 2

            # Optional Stage 2c final shootout on top halve_m3 contenders
            run_stage3 = (
                bag_sz > 0
                and (not use_peg_v2_late)
                and self.cfg.halve_m3 >= 2
                and self.cfg.worlds_r3 > 0
                and sub_idx.size >= 2
            )
            R_cur = int(wp_eval.shape[1])
            if run_stage3 and self.cfg.adaptive_halve_z > 0.0 and R_cur > 1:
                ord2 = np.argsort(-post2)
                b0, b1 = int(ord2[0]), int(ord2[1])
                d01 = wp_eval[b0] - wp_eval[b1]
                se_fl2 = float(self.cfg.se_floor_wp) ** 2
                if w_eval is not None and float(w_eval.sum()) > 0.0:
                    wn2 = w_eval / float(w_eval.sum())
                    m01 = float(np.sum(wn2 * d01))
                    ess2 = float(1.0 / max(float(np.sum(wn2 * wn2)), 1e-12))
                    if ess2 <= 1.05:
                        se01 = float(np.sqrt(max(0.04, se_fl2)))
                    else:
                        var01 = float(np.sum(wn2 * (d01 - m01) ** 2))
                        se01 = float(np.sqrt(max(var01 / max(ess2 - 1.0, 1.0), 0.01 / max(ess2, 1.0), se_fl2)))
                else:
                    m01 = float(d01.mean())
                    se01 = float(np.sqrt(max(float(d01.var(ddof=1)) / R_cur, 0.01 / R_cur, se_fl2)))
                thresh = float(self.cfg.adaptive_halve_z) * se01
                if m01 >= thresh and float(post2[b0] - post2[b1]) >= thresh:
                    run_stage3 = False
                    adaptive_halved = True

            if run_stage3:
                self.stage3_runs += 1
                stages_run = 3
                M3 = min(int(self.cfg.halve_m3), int(sub_idx.size))
                # True top-M3 ordered by Stage 2b posterior (leader at index 0 is paired reference)
                sub3 = np.argsort(-post2)[:M3].astype(np.int32)
                final_idx = sub_idx[sub3]

                R3 = int(self.cfg.worlds_r3)
                if is_late_root and self.cfg.late_worlds_cap > 0:
                    R3 = min(R3, int(self.cfg.late_worlds_cap))
                seeds_r3 = rng.integers(1, (1 << 63) - 1, size=R3, dtype=np.uint64)
                lv_r3, ex_r3, w_r3 = _sample_opp_for_worlds(R3)
                s3_mode = self.cfg.stage3_leaf_mode if self.cfg.stage3_leaf_mode else self.cfg.leaf_mode
                t_s23 = time.perf_counter()
                pool_s2_into_s3 = (s3_mode == self.cfg.leaf_mode) or is_late_root
                s23_detail = f"{M3} finalists × {R3} worlds ({s3_mode})"
                use_eoc_s3 = ((not is_late_root) or self.cfg.late_eoc) and (self.cfg.eoc_stop_eps > 0.0)
                if use_eoc_s3:
                    wp_r3, w_r3, s3_act = self._eval_worlds_with_eoc(
                        parent_vec, root_mover, bag_sz, c_loc_m[final_idx], c_val_m[final_idx], seeds_r3,
                        leaf_mode_override=s3_mode, use_spread=use_spread,
                        world_opp_leaves=lv_r3, world_opp_exch=ex_r3, world_weights=w_r3,
                        parent_obs=obs, parent_csr=csr, tau_override=eff_tau_s2,
                        wp_prefix=(wp_eval[sub3] if pool_s2_into_s3 else None),
                        w_prefix=(w_eval if pool_s2_into_s3 else None),
                        chunk_worlds_override=(int(self.cfg.late_eoc_chunk_worlds) if is_late_root else None),
                        ref_rank=1,
                        prune_cands=bool(self.cfg.eoc_prune_cands),
                        return_active_idx=True,
                        cancel_event=cancel_event, progress_cb=progress_cb,
                        progress_stage="Stage 2.3: Final Shootout", progress_detail=s23_detail,
                    )
                    sub3 = sub3[s3_act]
                    final_idx = sub_idx[sub3]
                    s3_eval_worlds = int(self._last_eoc_eval_worlds)
                else:
                    wp_r3 = self._eval_worlds_for_cands(
                        parent_vec, root_mover, bag_sz, c_loc_m[final_idx], seeds_r3,
                        leaf_mode_override=s3_mode, use_spread=use_spread,
                        world_opp_leaves=lv_r3, world_opp_exch=ex_r3,
                        parent_obs=obs, parent_csr=csr,
                        cancel_event=cancel_event, progress_cb=progress_cb,
                        progress_stage="Stage 2.3: Final Shootout", progress_detail=s23_detail,
                    )
                    s3_eval_worlds = M3 * int(wp_r3.shape[1])
                stage_timings_ms["stage2_3"] = (time.perf_counter() - t_s23) * 1000.0
                actual_worlds += s3_eval_worlds
                if self.rollout_as_policy is not None and bag_sz >= int(self.cfg.rollout_as_min_bag):
                    did_use_rollout_as = True
                if pool_s2_into_s3:
                    wp_eval3 = np.concatenate([wp_eval[sub3], wp_r3], axis=1)
                    w_eval3 = np.concatenate([w_eval, w_r3]) if (w_eval is not None and w_r3 is not None) else None
                else:
                    wp_eval3 = wp_r3
                    w_eval3 = w_r3
                stats3: dict[str, np.ndarray] = {}
                post3 = self._shrinkage_posterior_deltas(
                    c_val_m[final_idx], wp_eval3, tau_override=eff_tau_s2, world_weights=w_eval3,
                    out_stats=stats3 if out_details is not None else None,
                )
                finalist_worlds = int(wp_eval3.shape[1])
                if out_details is not None and final_post_val is not None and final_se is not None and final_worlds is not None and cand_stage_tier is not None:
                    anchor3 = float(stats3["raw_means"][0])
                    for j_i, orig_i in enumerate(final_idx):
                        final_post_val[orig_i] = anchor3 + float(post3[j_i])
                        final_se[orig_i] = float(stats3["paired_se"][j_i])
                        final_worlds[orig_i] = int(wp_eval3.shape[1])
                        cand_stage_tier[orig_i] = 3
                win_sub3 = int(np.lexsort((-c_val_m[final_idx], -np.round(post3, 12)))[0])
                chosen = int(c_loc_m[final_idx[win_sub3]])
            else:
                win_sub = int(np.lexsort((-c_val_m[sub_idx], -np.round(post2, 12)))[0])
                chosen = int(c_loc_m[sub_idx[win_sub]])
        else:
            win_idx = int(np.lexsort((-c_val_m, -np.round(post1, 12)))[0])
            chosen = int(c_loc_m[win_idx])

        if out_details is not None:
            out_details["mode"] = "late_peg" if is_late_root else "midgame_crn"
            out_details["searched_locs"] = c_loc_m.copy()
            out_details["final_post_val"] = final_post_val
            out_details["final_se"] = final_se
            out_details["final_worlds"] = final_worlds
            out_details["cand_stage_tier"] = cand_stage_tier
            out_details["worlds_evaluated"] = int(actual_worlds)
            out_details["finalist_worlds"] = int(finalist_worlds)
            out_details["stages_run"] = int(stages_run)
            out_details["used_cached_vleaf"] = bool(used_cached_vleaf_now)
            out_details["used_rollout_as"] = bool(did_use_rollout_as)
            out_details["adaptive_halved"] = bool(adaptive_halved)

        if chosen != best_as_local:
            self.flip_moves += 1
        return chosen
