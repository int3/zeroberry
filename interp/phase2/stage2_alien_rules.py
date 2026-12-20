#!/usr/bin/env python3
"""Phase 2 Stage 2: Distill, Test, and Policy-Ladder Verify Bottom-Up "Alien" Candidate Rules.

Every candidate alien rule below emerged directly from Stage 0C/0D + Stage 1A/1B latent analysis:
  - a01_exchange_lock_cliff:   bag_pre in [8..15] crossing the exact bag_after<=6 vs >=7 exchange-lock cliff
                               (modulated by pre-move lead_z & retained blank/bingo leave)
  - a02_private_bingo_lane:    private bingo-lane key (open 7-cell & TW/DW windows unlocked by a hook
                               where YOUR leave fits and opponent probably does not — POS 15608 SQUINT!)
  - a03_monopoly_power_setup:  monopolized power-tile (pts>=4, especially Q/J/X/Z with unseen==0) private
                               premium spot score (POS 13476 J/Z, POS 18004 QI!)
  - a04_board_leave_synergy:   dynamic board-conditioned per-letter leave value (blanks x open lanes,
                               S x board S-hooks, heavy/kept letters x premium hook outlets)
  - a05_variance_comeback:     trailing WP-variance expansion vs leading variance suppression (blank/bingo-stem
                               retention & bag preservation when trailing vs cash-in/lock when leading)

All 5 rules are strictly coordinate-free (verified exact under all 8 D4 dihedral symmetries),
dictionary-free beyond public MAGPIE cross_sets/cross_scores, and <= 15 lines each.
Strictly trained on TRAIN and evaluated on VAL / VAL_SEED = 100_000 (NEVER touches TEST_SEED = 42!).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from zeroberry._lib import BOARD_DIM, BOARD_SQUARES, Policy
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED, summarize_paired_scores
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import DEFAULT_TILE_SCORES, ModelConfig, ZeroBerryQNet, default_bonus_types, encode_bonus_types
from interp.primitives import (
    ALL_LETTERS_MASK,
    BLANK_ID,
    POWER_IDS,
    S_BITMASK,
    S_ID,
    _adj4,
    _hypergeom_at_least_one,
    _popcount_u32,
)
from interp.rollout_verify import build_cgp_from_state, find_matching_move_idx
from interp.rules import RULES as BASE_RULES, RuleContext, build_rule_context, eval_rule_set
from interp.slices_and_baseline import _pos_offsets

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")
_TILE_SCORES_F32 = DEFAULT_TILE_SCORES.astype(np.float32)


@dataclass(frozen=True)
class AlienContext:
    """Coordinate-free D4-symmetric extension context for Phase 2 alien candidate rules."""

    base: RuleContext
    # Private bingo-lane unlocking (a02)
    priv_lane_all: np.ndarray        # [N] sum of (1 - opp_p_fit) * perp open 7-cell windows through my-fit hook sqs
    priv_lane_prem: np.ndarray       # [N] same restricted to TW/DW-touching 7-cell windows
    # Monopolized power-tile private premium spots (a03)
    mono_pwr_prem_max: np.ndarray    # [N] max single private premium spot using a heavy (pts>=4) tile in leave
    mono_pwr_prem_sum: np.ndarray    # [N] sum of private premium spots >= 18 pts using heavy leave tiles
    strict_mono_jqxz: np.ndarray     # [N] max private premium spot where YOU hold Q/J/X/Z & unseen[l]==0!
    # Dynamic board-conditioned per-letter leave synergy (a04)
    s_hook_all: np.ndarray           # [N] total empty S-hooks on board
    s_hook_tw_dw: np.ndarray         # [N] empty S-hooks on TW/DW squares
    lv_prem_outlets: np.ndarray      # [N] leave-weighted log1p(premium hook outlets per letter)


def _window_cover_counts_1d(empty_2d: np.ndarray, is_prem_2d: np.ndarray, valid_sq_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each square (r, c), count how many 7-cell horizontal windows covering (r, c) are
    100% empty & dead-free (`valid_sq_2d`), and how many of those also touch a TW/DW square.
    Strictly 1D sliding window along axis=2 (D4-symmetric when paired with transpose)."""
    n, H, W = empty_2d.shape
    # A 7-cell window [c..c+6] is open if all 7 cells are in valid_sq_2d (empty and not dead in that dir)
    v_i = valid_sq_2d.astype(np.int32)
    # Prefix sum along width
    cs = np.zeros((n, H, W + 1), dtype=np.int32)
    cs[:, :, 1:] = np.cumsum(v_i, axis=2)
    win_open = (cs[:, :, 7:] - cs[:, :, :-7]) == 7  # [n, H, 9]

    p_i = is_prem_2d.astype(np.int32)
    cp = np.zeros((n, H, W + 1), dtype=np.int32)
    cp[:, :, 1:] = np.cumsum(p_i, axis=2)
    win_prem = win_open & ((cp[:, :, 7:] - cp[:, :, :-7]) > 0)  # [n, H, 9]

    # Accumulate how many open windows cover each square (r, c) via difference array!
    cov_all = np.zeros((n, H, W), dtype=np.float32)
    cov_prem = np.zeros((n, H, W), dtype=np.float32)
    for k in range(7):
        cov_all[:, :, k : k + 9] += win_open
        cov_prem[:, :, k : k + 9] += win_prem
    return cov_all, cov_prem


def build_alien_context(
    board_tiles: np.ndarray,
    cross_sets: np.ndarray,
    cross_scores: np.ndarray,
    anchors: np.ndarray,
    newly_placed: np.ndarray,
    leave_counts: np.ndarray,
    unseen_counts: np.ndarray,
    lead_pre: np.ndarray,
    bag_pre: np.ndarray,
    move_type: np.ndarray,
    move_score: np.ndarray,
    tiles_played: np.ndarray,
    is_bingo: np.ndarray,
    klv2_leave: np.ndarray | None = None,
    bonus_types: np.ndarray | None = None,
) -> AlienContext:
    """Build strictly coordinate-free, D4-symmetric AlienContext extending RuleContext."""
    base = build_rule_context(
        board_tiles, cross_sets, cross_scores, anchors, newly_placed,
        leave_counts, unseen_counts, lead_pre, bag_pre, move_type,
        move_score, tiles_played, is_bingo, klv2_leave=klv2_leave, bonus_types=bonus_types,
    )
    n = base.n
    cs = cross_sets.reshape(n, BOARD_DIM, BOARD_DIM, 2).astype(np.uint32, copy=False)
    csc = cross_scores.reshape(n, BOARD_DIM, BOARD_DIM, 2).astype(np.float32, copy=False)
    lm = np.where(base.is_tl, 3.0, np.where(base.is_dl, 2.0, 1.0)).astype(np.float32)
    wm = np.where(base.is_tw, 3.0, np.where(base.is_dw, 2.0, 1.0)).astype(np.float32)
    is_prem_2d = base.is_tw | base.is_dw
    is_any_prem = base.is_tw | base.is_dw | base.is_tl | base.is_dl

    cs_letters = cs & ALL_LETTERS_MASK
    cs_pop = _popcount_u32(cs_letters)
    is_hook = base.empty[:, :, :, None] & (cs_pop < 26)
    hook_cs = np.where(is_hook, cs_letters, np.uint32(0))

    # 1) Open 7-cell windows covering each empty square horizontally (dir 0) and vertically (dir 1)
    # Note: cross_sets[..., 0] constrains HORIZONTAL plays at (r,c); cross_sets[..., 1] constrains VERTICAL plays!
    # A square is usable in a horizontal 7-cell window if it is empty and either not a hook or has >=1 legal letter (cs_pop>0).
    usable_h = base.empty & ((~is_hook[:, :, :, 0]) | (cs_pop[:, :, :, 0] > 0))
    usable_v = base.empty & ((~is_hook[:, :, :, 1]) | (cs_pop[:, :, :, 1] > 0))
    cov_h_all, cov_h_prem = _window_cover_counts_1d(base.empty, is_prem_2d, usable_h)
    cov_v_all_t, cov_v_prem_t = _window_cover_counts_1d(
        np.swapaxes(base.empty, 1, 2), np.swapaxes(is_prem_2d, 1, 2), np.swapaxes(usable_v, 1, 2)
    )
    cov_v_all = np.swapaxes(cov_v_all_t, 1, 2)
    cov_v_prem = np.swapaxes(cov_v_prem_t, 1, 2)

    # A hook square (r, c, d) where YOUR kept leave fits & opp probably doesn't unlocks the 7-cell windows in dir d!
    my_has = (base.my_fit_cnt >= 0.5).astype(np.float32)  # [N, 15, 15, 2]
    priv_prob = my_has * (1.0 - base.opp_p_fit) * is_hook.astype(np.float32)
    cov_all_4d = np.stack([cov_h_all, cov_v_all], axis=-1)
    cov_prem_4d = np.stack([cov_h_prem, cov_v_prem], axis=-1)
    priv_lane_all = (priv_prob * cov_all_4d).sum(axis=(1, 2, 3)).astype(np.float32)
    priv_lane_prem = (priv_prob * cov_prem_4d).sum(axis=(1, 2, 3)).astype(np.float32)

    # 2) Monopolized power-tile private premium spots (pts >= 4, and strict monopoly Q/J/X/Z with unseen==0!)
    lv_f = base.leave
    un_f = base.unseen
    my_heavy_max_pts = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    strict_mono_pts = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    prem_outlets = np.zeros((n, 26), dtype=np.float32)

    for l_idx in range(1, 27):
        bit = ((hook_cs >> np.uint32(l_idx)) & np.uint32(1)) > 0
        if not np.any(bit):
            continue
        prem_hit = (bit[:, :, :, 0] | bit[:, :, :, 1]) & is_any_prem
        prem_outlets[:, l_idx - 1] = prem_hit.sum(axis=(1, 2)).astype(np.float32)
        pts_l = float(_TILE_SCORES_F32[l_idx])
        if pts_l >= 4.0:
            lc = lv_f[:, l_idx][:, None, None, None]
            has_l = bit & (lc > 0.5)
            if np.any(has_l):
                spot = (csc + pts_l * lm[:, :, :, None]) * wm[:, :, :, None] + pts_l * lm[:, :, :, None] * wm[:, :, :, None] * 0.5
                my_heavy_max_pts = np.where(has_l & (spot > my_heavy_max_pts), spot, my_heavy_max_pts)
                if l_idx in (10, 17, 24, 26):  # J, Q, X, Z
                    mono = has_l & (un_f[:, l_idx][:, None, None, None] < 0.5)
                    strict_mono_pts = np.where(mono & (spot > strict_mono_pts), spot, strict_mono_pts)

    prem_4d = is_any_prem[:, :, :, None]
    priv_heavy = np.where(prem_4d, my_heavy_max_pts * (1.0 - base.opp_p_fit), 0.0)
    mono_pwr_prem_max = priv_heavy.reshape(n, -1).max(axis=1).astype(np.float32)
    mono_pwr_prem_sum = np.maximum(priv_heavy - 15.0, 0.0).sum(axis=(1, 2, 3)).astype(np.float32)
    strict_mono_jqxz = np.where(prem_4d, strict_mono_pts * (1.0 - base.opp_p_fit), 0.0).reshape(n, -1).max(axis=1).astype(np.float32)

    # 3) Dynamic board-conditioned per-letter leave synergy
    s_fits = (hook_cs & S_BITMASK) > 0
    s_hook_all = s_fits.sum(axis=(1, 2, 3)).astype(np.float32)
    s_hook_tw_dw = (s_fits & is_prem_2d[:, :, :, None]).sum(axis=(1, 2, 3)).astype(np.float32)
    lv_prem_outlets = (lv_f[:, 1:] * _TILE_SCORES_F32[None, 1:] * np.log1p(prem_outlets)).sum(axis=1).astype(np.float32) / 10.0

    return AlienContext(
        base=base,
        priv_lane_all=priv_lane_all,
        priv_lane_prem=priv_lane_prem,
        mono_pwr_prem_max=mono_pwr_prem_max,
        mono_pwr_prem_sum=mono_pwr_prem_sum,
        strict_mono_jqxz=strict_mono_jqxz,
        s_hook_all=s_hook_all,
        s_hook_tw_dw=s_hook_tw_dw,
        lv_prem_outlets=lv_prem_outlets,
    )


# ==============================================================================
# 5 COORDINATE-FREE ALIEN CANDIDATE RULES (EVERY RULE <= 15 LINES!)
# ==============================================================================

def alien_01_exchange_lock_cliff(a: AlienContext) -> np.ndarray:
    """In pre-pre-endgame (bag 8..15), lock bag<=6 ahead (blocking opp exchange); keep bag>=7 trailing."""
    c = a.base
    pre_peg = ((c.bag_pre >= 8.0) & (c.bag_pre <= 15.0)).astype(np.float32)
    locks_exch = ((c.bag_after <= 6.0) & (c.move_type == 0)).astype(np.float32)
    has_bl = (c.leave[:, BLANK_ID] > 0.5).astype(np.float32)
    return pre_peg * locks_exch * (1.0 * c.lead_z - 0.5 * has_bl * np.maximum(0.0, -c.lead_z))


def alien_02_private_bingo_lane_key(a: AlienContext) -> np.ndarray:
    """Reward hooks YOUR kept tiles unlock into open 7-cell/TW/DW bingo lanes (e.g. SQUINT)."""
    c = a.base
    bingo_stem = np.clip((c.leave[:, BLANK_ID] * 1.5 + c.leave[:, S_ID] * 0.6 + np.maximum(c.klv2, 0.0) / 20.0), 0.3, 3.0)
    return (c.bag_pre >= 1.0) * bingo_stem * (0.15 * np.log1p(a.priv_lane_all) + 0.35 * np.log1p(a.priv_lane_prem))


def alien_03_monopolized_power_setup(a: AlienContext) -> np.ndarray:
    """Create private high-scoring premium spots for heavy/monopolized (Q/J/X/Z, unseen=0) kept tiles."""
    return 0.05 * a.mono_pwr_prem_max + 0.025 * a.mono_pwr_prem_sum + 0.08 * a.strict_mono_jqxz


def alien_04_board_conditioned_leave_synergy(a: AlienContext) -> np.ndarray:
    """Scale blank, S, and heavy kept-tile values by live board openness, S-hooks, and premium outlets."""
    c = a.base
    bl = c.leave[:, BLANK_ID]
    s_lv = c.leave[:, S_ID]
    return (c.bag_pre >= 1.0) * (
        0.50 * bl * np.log1p(c.all_win + 2.0 * c.tw_win)
        + 0.40 * s_lv * np.log1p(a.s_hook_all + 2.0 * a.s_hook_tw_dw)
        + 0.25 * a.lv_prem_outlets
    )


def alien_05_trailing_variance_comeback(a: AlienContext) -> np.ndarray:
    """When trailing at bag 8..35, preserve high-variance blank/bingo comeback leaves & open lanes."""
    c = a.base
    zone = ((c.bag_pre >= 8.0) & (c.bag_pre <= 35.0)).astype(np.float32)
    trail = np.maximum(0.0, -c.lead_z)
    upside = c.leave[:, BLANK_ID] * 1.5 + np.clip(c.klv2 / 25.0, 0.0, 2.0) * (c.bag_after >= 7.0)
    return zone * trail * upside


ALIEN_RULES: dict[str, Callable[[AlienContext], np.ndarray]] = {
    "a01_exch_lock_cliff": alien_01_exchange_lock_cliff,
    "a02_priv_bingo_lane": alien_02_private_bingo_lane_key,
    "a03_mono_pwr_setup": alien_03_monopolized_power_setup,
    "a04_board_lv_synergy": alien_04_board_conditioned_leave_synergy,
    "a05_trail_var_comeback": alien_05_trailing_variance_comeback,
}


def verify_alien_d4_invariance(ctx: GameContext) -> None:
    """Unit check: verify ALL 5 alien candidate rules are exact under all 8 D4 board symmetries!"""
    from interp.test_interp_invariants import _apply_d4, _sample_afterstates
    bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv = _sample_afterstates(seed=2_999_777, n_envs=16, plies=14)
    # Inject bag in [8..15] with bag_after <= 6, Q/J/Z monopoly, blanks, S, and trailing/leading leads
    bag = np.linspace(8.0, 20.0, len(bag)).astype(np.float32)
    bag[:16] = 9.0
    tp = tp.copy()
    tp[:16] = 4.0
    lead = np.linspace(-60.0, 60.0, len(lead)).astype(np.float32)
    lv[:, 17] = 1; un[:, 17] = 0; lv[:, 0] = 1; lv[:, 19] = 1
    a0 = build_alien_context(bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv)
    r0 = {k: fn(a0) for k, fn in ALIEN_RULES.items()}
    for k, v in r0.items():
        assert np.any(np.abs(v) > 1e-4), f"Alien rule {k} identically zero on D4 test batch!"
    for do_t in (False, True):
        for rot_k in range(4):
            bt_s, cs_s, csc_s, anc_s, np_s = _apply_d4(bt, cs, csc, anc, npm, do_t, rot_k)
            as_ = build_alien_context(bt_s, cs_s, csc_s, anc_s, np_s, lv, un, lead, bag, mt, ms, tp, bg, klv)
            for k, fn in ALIEN_RULES.items():
                np.testing.assert_allclose(fn(as_), r0[k], atol=1e-4, rtol=1e-4, err_msg=f"Alien rule {k} violated D4 ({do_t},{rot_k})")
    print("D4 dihedral symmetry check PASSED for all 5 alien candidate rules (exact to 1e-4)!", flush=True)


def extract_alien_matrix(ctx: GameContext, ds: dict[str, np.ndarray], max_pos: int | None = None, batch_moves: int = 8192) -> np.ndarray:
    """Compute [M, 5] alien rule matrix over midgame dataset (or first `max_pos` positions)."""
    n_pos = int(ds["pos_scalars"].shape[0]) if max_pos is None else min(max_pos, int(ds["pos_scalars"].shape[0]))
    offs = _pos_offsets(ds["mv_pos_idx"], int(ds["pos_scalars"].shape[0]))
    n_mv = int(offs[n_pos])
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    anames = list(ALIEN_RULES.keys())
    A = np.zeros((n_mv, len(anames)), dtype=np.float32)

    with AfterstatePool(ctx, num_threads=16, initial_capacity=batch_moves) as pool:
        for s in range(0, n_mv, batch_moves):
            e = min(s + batch_moves, n_mv)
            p_idx = ds["mv_pos_idx"][s:e]
            mt = ds["mv_type"][s:e]
            lv = ds["mv_leave"][s:e]
            asv = pool.compute(
                ds["pos_board_tiles"], ds["pos_board_is_blank"], p_idx,
                mt, ds["mv_row"][s:e], ds["mv_col"][s:e], ds["mv_dir"][s:e],
                ds["mv_tlen"][s:e], ds["mv_tiles"][s:e], ds["mv_tblank"][s:e], copy_output=True,
            )
            un_after = ds["pos_unseen"][p_idx].copy()
            exm = mt == 1
            if np.any(exm):
                ret = ds["pos_my_rack"][p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
                un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)
            sc = ds["pos_scalars"][p_idx]
            actx = build_alien_context(
                asv.board_tiles, asv.cross_sets, asv.cross_scores, asv.anchors, asv.newly_placed,
                lv, un_after,
                (sc[:, 0] - sc[:, 1]).astype(np.float32), sc[:, 2].astype(np.float32),
                mt, ds["mv_score"][s:e].astype(np.float32), ds["mv_tplay"][s:e].astype(np.float32),
                ds["mv_bingo"][s:e], klv2_leave=ds["mv_klv2"][s:e], bonus_types=bonus_types,
            )
            for j, an in enumerate(anames):
                A[s:e, j] = ALIEN_RULES[an](actx)
    return A


def eval_arena_h2h(
    ctx: GameContext,
    p0_cfg: tuple[list[str], list[float], list[str], list[float]],
    p1_cfg: tuple[list[str], list[float], list[str], list[float]] | None,
    num_pairs: int = 2000,
    batch_size: int = 128,
    top_k: int = 32,
) -> dict[str, object]:
    """Paired VAL_SEED=100k closed-loop arena: P0 (Cyborg-16 + Alien) vs P1 (Cyborg-16 OR Vanilla HastyBot)."""
    t0 = time.perf_counter()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    seeds = ctx.xoshiro_seeds(VAL_SEED, num_pairs)
    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    eff_batch = min(batch_size, num_pairs)

    def _choose_moves(vec, pool, obs, csr, envs: np.ndarray, cfg):
        rnames, rw, anames, aw = cfg
        actions = np.full((eff_batch,), -1, dtype=np.int32)
        offsets = csr.move_offsets
        eq_all = csr.static_equity
        c_flat, c_loc, c_par, counts = [], [], [], []
        pe = []
        for env_i in envs:
            lo, hi = int(offsets[env_i]), int(offsets[env_i + 1])
            n = hi - lo
            if n <= 1:
                actions[env_i] = 0
                continue
            eq_s = eq_all[lo:hi]
            if n <= top_k:
                tloc = np.arange(n, dtype=np.int32)
            else:
                tloc = np.argpartition(eq_s, n - top_k)[n - top_k :].astype(np.int32)
            fin = tloc[np.isfinite(eq_s[tloc])]
            if fin.size > 0:
                tloc = fin
            pe.append(int(env_i))
            c_flat.append(lo + tloc)
            c_loc.append(tloc)
            c_par.append(np.full(tloc.size, env_i, dtype=np.int32))
            counts.append(int(tloc.size))
        if pe:
            flat = np.concatenate(c_flat)
            loc = np.concatenate(c_loc)
            par = np.concatenate(c_par)
            asv = pool.compute(
                obs.board_tiles.reshape(eff_batch, BOARD_SQUARES),
                obs.board_is_blank.reshape(eff_batch, BOARD_SQUARES),
                par, csr.move_type[flat], csr.row[flat], csr.col[flat], csr.dir[flat],
                csr.tiles_length[flat], csr.tiles[flat], csr.tile_is_blank[flat], copy_output=True,
            )
            un_after = obs.unseen_counts[par].copy()
            exm = csr.move_type[flat] == 1
            if np.any(exm):
                ret = obs.my_rack[par[exm]].astype(np.int16) - csr.leave_counts[flat[exm]].astype(np.int16)
                un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)
            actx = build_alien_context(
                asv.board_tiles, asv.cross_sets, asv.cross_scores, asv.anchors, asv.newly_placed,
                csr.leave_counts[flat], un_after,
                (obs.my_score[par] - obs.opp_score[par]).astype(np.float32),
                obs.bag_size[par].astype(np.float32),
                csr.move_type[flat], csr.score[flat].astype(np.float32),
                csr.tiles_played[flat].astype(np.float32), csr.is_bingo[flat],
                klv2_leave=csr.klv_leave_value[flat], bonus_types=bonus_types,
            )
            patch = np.zeros((flat.size,), dtype=np.float32)
            for rn, w in zip(rnames, rw):
                if w != 0.0:
                    patch += float(w) * BASE_RULES[rn](actx.base)
            for an, w in zip(anames, aw):
                if w != 0.0:
                    patch += float(w) * ALIEN_RULES[an](actx)
            tot = eq_all[flat] + patch
            pos = 0
            for ci, env_i in enumerate(pe):
                cnt = counts[ci]
                actions[env_i] = int(loc[pos + int(np.argmax(tot[pos : pos + cnt]))])
                pos += cnt
        return actions

    with (
        VecGameEnv(ctx, batch_size=eff_batch, num_threads=16, include_diagnostics=True) as vec,
        AfterstatePool(ctx, num_threads=16, initial_capacity=eff_batch * top_k) as pool,
    ):
        for start_p in (0, 1):
            for offset in range(0, num_pairs, eff_batch):
                chunk = min(eff_batch, num_pairs - offset)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1
                cs = np.zeros((eff_batch,), dtype=np.uint64)
                cs[:chunk] = seeds[offset : offset + chunk]
                vec.reset_paired(cs, np.full((eff_batch,), start_p, dtype=np.int32), env_mask=active)
                if p1_cfg is None:
                    if start_p == 1:
                        vec.play_policy(Policy.HASTY, env_mask=active)
                    obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=True, sort_moves=False)
                    while True:
                        live = (active == 1) & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        acts = _choose_moves(vec, pool, obs, csr, np.flatnonzero(live), p0_cfg)
                        obs, csr = vec.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.HASTY, env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=False)
                else:
                    obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=True, sort_moves=False)
                    while True:
                        live = (active == 1) & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        live_e = np.flatnonzero(live)
                        # Seat 0 is always P0; Seat 1 is always P1!
                        e_p0 = live_e[obs.player_on_turn[live_e] == 0]
                        e_p1 = live_e[obs.player_on_turn[live_e] == 1]
                        acts = np.full((eff_batch,), -1, dtype=np.int32)
                        if e_p0.size > 0:
                            a0 = _choose_moves(vec, pool, obs, csr, e_p0, p0_cfg)
                            acts[e_p0] = a0[e_p0]
                        if e_p1.size > 0:
                            a1 = _choose_moves(vec, pool, obs, csr, e_p1, p1_cfg)
                            acts[e_p1] = a1[e_p1]
                        obs, csr = vec.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=False)
                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    return summarize_paired_scores(p0_scores, p1_scores, elapsed_sec=time.perf_counter() - t0, total_turns=total_turns).to_dict(split="val", seed=VAL_SEED)


def policy_ladder_verify_rule(
    ctx: GameContext,
    qpol: NeuralQPolicy,
    va_ds: dict[str, np.ndarray],
    c16_va: np.ndarray,
    A_va: np.ndarray,
    rule_idx: int,
    rule_weight: float,
    rule_name: str,
    max_pos: int = 80,
    worlds: int = 64,
    min_dr: float = 1.0,
) -> dict[str, object]:
    """Rule-level verification on VAL triggers where adding ONLY `rule_idx` on top of Cyborg-16
    flips Cyborg-16's #1 move! Evaluates BOTH Hasty-vs-Hasty (H/H) AND ZB-Q-vs-ZB-Q (Q/Q) CRN outcomes."""
    n_pos = int(va_ds["pos_scalars"].shape[0])
    offs = _pos_offsets(va_ds["mv_pos_idx"], n_pos)
    eq = va_ds["mv_eq"]
    valid = (va_ds["mv_type"] != 2) & np.isfinite(eq) & (va_ds["mv_in_hasty"] > 0)
    base_sc = eq + c16_va
    delta_sc = rule_weight * A_va[:, rule_idx]

    cands = []
    for p in range(n_pos):
        lo, hi = int(offs[p]), int(offs[p + 1])
        v = valid[lo:hi]
        if not np.any(v):
            continue
        ib = int(np.argmax(np.where(v, base_sc[lo:hi], -1e9)))
        ia = int(np.argmax(np.where(v, base_sc[lo:hi] + delta_sc[lo:hi], -1e9)))
        if ia != ib:
            dr = float(delta_sc[lo + ia] - delta_sc[lo + ib])
            if dr >= min_dr:
                cands.append((dr, p, lo + ia, lo + ib))
    cands.sort(reverse=True)
    n_total_flips = len(cands)
    if len(cands) > max_pos:
        pool_n = min(len(cands), max_pos * 4)
        pick = np.linspace(0, pool_n - 1, max_pos, dtype=int)
        cands = [cands[int(i)] for i in pick]

    if len(cands) < 10:
        return {"rule": rule_name, "total_flips_val20k": n_total_flips, "tested": len(cands), "note": "too few flips"}

    R = int(worlds)
    src = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=True)
    sim = VecGameEnv(ctx, batch_size=2 * R, num_threads=20, include_diagnostics=True)
    res_arms = {}
    zb_dwp = np.mean([float(va_ds["mv_as_wp"][ma] - va_ds["mv_as_wp"][mb]) for _, _, ma, mb in cands])
    zb_dsp = np.mean([float(va_ds["mv_as_sp"][ma] - va_ds["mv_as_sp"][mb]) for _, _, ma, mb in cands])

    try:
        for arm_name, pol in [("H/H", "hasty"), ("Q/Q", "zbq")]:
            pos_dwp, pos_dsp = [], []
            for _, p, ma, mb in cands:
                sc = va_ds["pos_scalars"][p]
                cgp = build_cgp_from_state(
                    va_ds["pos_board_tiles"][p], va_ds["pos_board_is_blank"][p],
                    va_ds["pos_my_rack"][p], va_ds["pos_unseen"][p], int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4])
                )
                src.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr0 = src.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
                la = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][ma]), int(va_ds["mv_row"][ma]), int(va_ds["mv_col"][ma]), int(va_ds["mv_dir"][ma]), int(va_ds["mv_tlen"][ma]), va_ds["mv_tiles"][ma], va_ds["mv_tblank"][ma])
                lb = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][mb]), int(va_ds["mv_row"][mb]), int(va_ds["mv_col"][mb]), int(va_ds["mv_dir"][mb]), int(va_ds["mv_tlen"][mb]), va_ds["mv_tiles"][mb], va_ds["mv_tblank"][mb])
                if la < 0 or lb < 0:
                    continue
                ws = ctx.xoshiro_seeds(980000 + rule_idx * 50000 + p, R)
                obs, csr = sim.fork_crn_csr(src, np.zeros(2 * R, dtype=np.int32), np.array([la] * R + [lb] * R, dtype=np.int32), np.concatenate([ws, ws]), sort_by_equity=(pol == "hasty"), sort_moves=False, preserve_opp_leave=False)
                for _ in range(80):
                    live = obs.game_over == 0
                    if not np.any(live):
                        break
                    if pol == "hasty":
                        sim.play_policy(Policy.HASTY, env_mask=live.astype(np.uint8))
                        obs, _ = sim.observe_and_gen_csr(env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
                    else:
                        acts = qpol(obs, csr, live)
                        obs, csr = sim.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
                s0, s1 = sim.get_scores()
                sp = (s0 - s1).astype(np.float64)
                wp = (s0 > s1).astype(np.float64) + 0.5 * (s0 == s1).astype(np.float64)
                pos_dwp.append(float(np.mean(wp[:R] - wp[R:])))
                pos_dsp.append(float(np.mean(sp[:R] - sp[R:])))
            dw = np.asarray(pos_dwp)
            ds_ = np.asarray(pos_dsp)
            se_w = float(dw.std(ddof=1) / np.sqrt(len(dw)))
            se_s = float(ds_.std(ddof=1) / np.sqrt(len(ds_)))
            res_arms[arm_name] = {
                "n_pos": int(len(dw)),
                "dwp_pp": round(float(dw.mean() * 100.0), 3),
                "ci95_wp_pp": round(1.96 * se_w * 100.0, 3),
                "z_wp": round(float(dw.mean() / max(se_w, 1e-9)), 2),
                "dsp_pts": round(float(ds_.mean()), 3),
                "ci95_sp_pts": round(1.96 * se_s, 3),
                "z_sp": round(float(ds_.mean() / max(se_s, 1e-9)), 2),
            }
    finally:
        src.close()
        sim.close()

    return {
        "rule": rule_name,
        "weight": round(rule_weight, 4),
        "total_flips_val20k": n_total_flips,
        "zb_mean_dwp_pp": round(zb_dwp * 100.0, 3),
        "zb_mean_dsp_pts": round(zb_dsp, 3),
        "arms": res_arms,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_TMP.mkdir(parents=True, exist_ok=True)

    with GameContext() as ctx:
        verify_alien_d4_invariance(ctx)

        print("Loading TRAIN (25k pos) & VAL (20k pos) midgame datasets + Cyborg-16...", flush=True)
        tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
        va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
        tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
        va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
        frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

        rnames = [str(x) for x in va_rm["rule_names"]]
        w16 = np.zeros(len(rnames), dtype=np.float64)
        for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
            w16[rnames.index(rn)] = float(w)

        c16_tr_all = (tr_rm["R_mid"] @ w16).astype(np.float64)
        c16_va = (va_rm["R_mid"] @ w16).astype(np.float64)

        cache_a = PHASE2_TMP / "alien_mat_tr25k_va20k.npz"
        if cache_a.exists():
            print(f"Loading cached alien matrices from {cache_a}...", flush=True)
            ca = dict(np.load(cache_a))
            A_tr, A_va = ca["A_tr"], ca["A_va"]
        else:
            print("Extracting 5 coordinate-free alien rule matrices on TRAIN (25k pos) & VAL (20k pos)...", flush=True)
            A_tr = extract_alien_matrix(ctx, tr_ds, max_pos=25000)
            A_va = extract_alien_matrix(ctx, va_ds, max_pos=20000)
            np.savez_compressed(cache_a, A_tr=A_tr, A_va=A_va, names=np.asarray(list(ALIEN_RULES.keys())))

        # Fit weights `w_alien` strictly on TRAIN (25k positions) via smooth H24 WP-regret optimization ON TOP OF FROZEN CYBORG-16!
        n_tr_p = 25000
        n_va_p = int(va_ds["pos_scalars"].shape[0])
        offs_tr = _pos_offsets(tr_ds["mv_pos_idx"], int(tr_ds["pos_scalars"].shape[0]))[: n_tr_p + 1]
        offs_va = _pos_offsets(va_ds["mv_pos_idx"], n_va_p)
        n_tr_mv = int(offs_tr[-1])
        c16_tr = c16_tr_all[:n_tr_mv]

        val_tr = (tr_ds["mv_type"][:n_tr_mv] != 2) & np.isfinite(tr_ds["mv_eq"][:n_tr_mv]) & (tr_ds["mv_in_hasty"][:n_tr_mv] > 0)
        val_va = (va_ds["mv_type"] != 2) & np.isfinite(va_ds["mv_eq"]) & (va_ds["mv_in_hasty"] > 0)

        # Build padded [N_pos, K_max] tensors on GPU for super-fast exact smooth WP-regret optimization of w_alien!
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        anames = list(ALIEN_RULES.keys())
        K_max = 24
        base_pad = np.full((n_tr_p, K_max), -1e4, dtype=np.float32)
        wp_pad = np.zeros((n_tr_p, K_max), dtype=np.float32)
        A_pad = np.zeros((n_tr_p, K_max, len(anames)), dtype=np.float32)
        m_pad = np.zeros((n_tr_p, K_max), dtype=bool)
        for p in range(n_tr_p):
            lo, hi = int(offs_tr[p]), int(offs_tr[p + 1])
            idx = lo + np.flatnonzero(val_tr[lo:hi])[:K_max]
            k = len(idx)
            if k < 2:
                continue
            base_pad[p, :k] = (tr_ds["mv_eq"][idx] + c16_tr[idx]).astype(np.float32)
            wp_pad[p, :k] = tr_ds["mv_as_wp"][idx]
            A_pad[p, :k] = A_tr[idx]
            m_pad[p, :k] = True

        bt_t = torch.from_numpy(base_pad).to(device)
        wt_t = torch.from_numpy(wp_pad).to(device)
        At_t = torch.from_numpy(A_pad).to(device)
        mt_t = torch.from_numpy(m_pad).to(device)
        w_param = torch.zeros(len(anames), device=device, requires_grad=True)
        opt = torch.optim.Adam([w_param], lr=0.05)
        for step in range(400):
            tau = 2.0 if step < 150 else (1.0 if step < 300 else 0.5)
            scores = bt_t + (At_t @ w_param)
            scores = scores.masked_fill(~mt_t, -1e9)
            probs = torch.softmax(scores / tau, dim=-1)
            exp_wp = (probs * wt_t).sum(dim=-1)
            loss = -exp_wp.mean() + 1e-4 * (w_param ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        w_alien = w_param.detach().cpu().numpy().astype(np.float64)
        print("\n=== TRAIN-FIT ALIEN RULE WEIGHTS (ON TOP OF FROZEN CYBORG-16) ===", flush=True)
        for an, w in zip(anames, w_alien):
            print(f"  {an:24s}: w = {w:+.4f}", flush=True)

        # Evaluate offline VAL H24 WP-regret recovery (individually + jointly over Cyborg-16!)
        def _val_wpr(patch_va):
            reg_h = reg_m = 0.0
            for p in range(n_va_p):
                lo, hi = int(offs_va[p]), int(offs_va[p + 1])
                v = val_va[lo:hi]
                if not np.any(v): continue
                bw = float(np.max(np.where(v, va_ds["mv_as_wp"][lo:hi], -1e9)))
                ih = int(np.argmax(np.where(v, va_ds["mv_eq"][lo:hi], -1e9)))
                im = int(np.argmax(np.where(v, va_ds["mv_eq"][lo:hi] + patch_va[lo:hi], -1e9)))
                reg_h += bw - float(va_ds["mv_as_wp"][lo + ih])
                reg_m += bw - float(va_ds["mv_as_wp"][lo + im])
            return round(1.0 - reg_m / max(reg_h, 1e-12), 4)

        wpr_base = _val_wpr(c16_va)
        offline_wpr = {"cyborg16_base": wpr_base}
        print(f"\n=== VAL 20k H24 OFFLINE WP-REGRET RECOVERY (base Cyborg-16 = {wpr_base*100:.2f}%) ===", flush=True)
        positive_idx = []
        for j, an in enumerate(anames):
            rec_j = _val_wpr(c16_va + w_alien[j] * A_va[:, j])
            delta_j = rec_j - wpr_base
            offline_wpr[f"plus_{an}"] = {"rec": rec_j, "delta_pp": round(delta_j * 100.0, 2)}
            print(f"  + {an:24s} (w={w_alien[j]:+6.3f}): rec={rec_j*100:5.2f}% ({delta_j*100:+5.2f} pp)", flush=True)
            if delta_j > 0.0005:
                positive_idx.append(j)
        rec_all = _val_wpr(c16_va + A_va @ w_alien)
        offline_wpr["plus_all5_alien"] = {"rec": rec_all, "delta_pp": round((rec_all - wpr_base) * 100.0, 2)}
        print(f"  + ALL 5 ALIEN RULES       : rec={rec_all*100:5.2f}% ({(rec_all - wpr_base)*100:+5.2f} pp)", flush=True)

        # Also check incremental R2 on Stage 1A's post-lexical residual `r_post_lex`!
        lex = dict(np.load(PHASE2_TMP / "stage1a_lexical_oracle_cache.npz"))
        dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
        dl_va_i, dl_va_j = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
        # Compute correlation of each alien rule diff with ZB's VAL diff_leave residual!
        y_dl_va = (va_ds["mv_as_sp"][dl_va_i] - va_ds["mv_as_sp"][dl_va_j]).astype(np.float64) - (va_ds["mv_eq"][dl_va_i] - va_ds["mv_eq"][dl_va_j]).astype(np.float64)
        r16_dl_va = y_dl_va - (c16_va[dl_va_i] - c16_va[dl_va_j])
        dA_va = A_va[dl_va_i] - A_va[dl_va_j]
        corr_r16 = {an: round(float(np.corrcoef(dA_va[:, j], r16_dl_va)[0, 1]), 4) for j, an in enumerate(anames)}
        print("  Corr with diff-leave r_16 (VAL):", corr_r16, flush=True)

        # Rule-level Policy-Ladder CRN Verification (H/H AND Q/Q) for each rule with w != 0!
        plq = torch.load("artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", map_location="cpu", weights_only=False)
        qnet = ZeroBerryQNet(ModelConfig.from_dict(plq["model_config"]), encode_bonus_types(ctx.letter_mult, ctx.word_mult), ctx.tile_counts, ctx.tile_scores).to(device).eval()
        qnet.load_state_dict(plq["model_state_dict"])
        qpol = NeuralQPolicy(qnet, device=device)

        print("\n=== RULE-LEVEL POLICY-LADDER CRN VERIFICATION (80 VAL triggers x 64 worlds, H/H vs Q/Q) ===", flush=True)
        ladder_verif = {}
        for j, an in enumerate(anames):
            if abs(w_alien[j]) < 0.05:
                continue
            rv = policy_ladder_verify_rule(ctx, qpol, va_ds, c16_va, A_va, j, float(w_alien[j]), an, max_pos=80, worlds=64)
            ladder_verif[an] = rv
            if "arms" in rv:
                hh = rv["arms"]["H/H"]
                qq = rv["arms"]["Q/Q"]
                print(
                    f"  {an:24s} (flips={rv['total_flips_val20k']:4d}) | ZB={rv['zb_mean_dwp_pp']:+5.2f}pp | "
                    f"H/H: {hh['dwp_pp']:+5.2f}%({hh['z_wp']:+4.2f}z) {hh['dsp_pts']:+5.2f}pt({hh['z_sp']:+4.2f}z) | "
                    f"Q/Q: {qq['dwp_pp']:+5.2f}%({qq['z_wp']:+4.2f}z) {qq['dsp_pts']:+5.2f}pt({qq['z_sp']:+4.2f}z)",
                    flush=True,
                )

        # Closed-Loop Arena on VAL_SEED = 100_000 (2,000 pairs = 4,000 games):
        # 1) Cyborg-16 + All-5 Alien vs Cyborg-16 (head-to-head!)
        # 2) Cyborg-16 + All-5 Alien vs Vanilla HastyBot!
        print("\n=== CLOSED-LOOP ARENA ON VAL_SEED=100,000 (2,000 pairs = 4,000 games) ===", flush=True)
        cfg_c16 = (frozen16["rule_names"], frozen16["rule_weights"], [], [])
        cfg_c21 = (frozen16["rule_names"], frozen16["rule_weights"], anames, [float(x) for x in w_alien])
        # Also test ONLY positive-verified subset (positive_idx) if different
        ar_vs_c16 = eval_arena_h2h(ctx, cfg_c21, cfg_c16, num_pairs=2000, batch_size=128)
        print(
            f"  [Cyborg-16 + 5 Alien  vs  Cyborg-16 ] WR={ar_vs_c16['win_rate']*100:.2f}% +- {ar_vs_c16['ci95']*100:.2f}% | "
            f"spread={ar_vs_c16['mean_spread']:+.2f} +- {ar_vs_c16['spread_ci95']:.2f} ({ar_vs_c16['elapsed_sec']:.1f}s)",
            flush=True,
        )
        ar_vs_hasty = eval_arena_h2h(ctx, cfg_c21, None, num_pairs=2000, batch_size=128)
        print(
            f"  [Cyborg-16 + 5 Alien  vs  HastyBot  ] WR={ar_vs_hasty['win_rate']*100:.2f}% +- {ar_vs_hasty['ci95']*100:.2f}% | "
            f"spread={ar_vs_hasty['mean_spread']:+.2f} +- {ar_vs_hasty['spread_ci95']:.2f} ({ar_vs_hasty['elapsed_sec']:.1f}s)",
            flush=True,
        )

    out = {
        "alien_rule_names": anames,
        "w_alien_train_fit": [round(float(x), 4) for x in w_alien],
        "offline_val20k_wpr": offline_wpr,
        "corr_with_diff_leave_r16": corr_r16,
        "policy_ladder_verification": ladder_verif,
        "arena_val2000p_c21_vs_c16": ar_vs_c16,
        "arena_val2000p_c21_vs_hasty": ar_vs_hasty,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage2_alien_rules.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
