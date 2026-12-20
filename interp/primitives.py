"""Step 2-3: Strictly coordinate-free, dictionary-free board/pool/tempo/endgame primitives (v3).

Anti-cheating invariants (verified by unit test under all 8 D4 board symmetries):
  - ZERO (row, col) coordinate tables or square-specific weights.
  - ZERO word-identity lookups or dictionary tables beyond public MAGPIE cross_sets/cross_scores.
  - ZERO neural sub-nets; every primitive is elementary arithmetic on board-graph adjacency,
    rule-defined bonus square types (DL/TL/DW/TW), cross_sets, cross_scores, leave, unseen pool,
    and public game scalars.
  - Strictly uses `lead_pre` (never `lead_after`) in strategic lead interactions to prevent
    move_score confounding.
"""

from __future__ import annotations

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM
from zeroberry.models.qnet import DEFAULT_TILE_SCORES, default_bonus_types

# Official English Scrabble tile sets (1..26 = A..Z, 0 = blank)
VOWEL_IDS = np.array([1, 5, 9, 15, 21], dtype=np.int32)  # A, E, I, O, U
POWER_IDS = np.array([10, 17, 24, 26], dtype=np.int32)   # J, Q, X, Z
S_ID = 19
Q_ID = 17
U_ID = 21
BLANK_ID = 0

VOWEL_LUT = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
VOWEL_LUT[VOWEL_IDS] = 1
CONS_LUT = np.ones((ALPHABET_SIZE,), dtype=np.uint8)
CONS_LUT[0] = 0
CONS_LUT[VOWEL_IDS] = 0
HIGH_LUT = (DEFAULT_TILE_SCORES >= 4).astype(np.uint8)

POWER_BITMASK = np.uint32(sum(1 << int(i) for i in POWER_IDS))
S_BITMASK = np.uint32(1 << S_ID)
ALL_LETTERS_MASK = np.uint32((1 << 27) - 2)  # bits 1..26

# Face-value tiers for exact hypergeometric expected best hook value
_TIER_VALS = (10.0, 8.0, 4.2, 2.5, 1.0)
_TIER_IDS = (
    [i for i in range(1, 27) if DEFAULT_TILE_SCORES[i] == 10],
    [i for i in range(1, 27) if DEFAULT_TILE_SCORES[i] == 8],
    [i for i in range(1, 27) if 4 <= DEFAULT_TILE_SCORES[i] <= 5],
    [i for i in range(1, 27) if 2 <= DEFAULT_TILE_SCORES[i] <= 3],
    [i for i in range(1, 27) if DEFAULT_TILE_SCORES[i] == 1],
)

_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_TILE_SCORES_F32 = DEFAULT_TILE_SCORES.astype(np.float32)


def _popcount_u32(x: np.ndarray) -> np.ndarray:
    """Fast vectorized popcount of uint32 array (bits 0..26)."""
    return (
        _POPCNT_LUT[x & 0xFF].astype(np.int16)
        + _POPCNT_LUT[(x >> 8) & 0xFF].astype(np.int16)
        + _POPCNT_LUT[(x >> 16) & 0xFF].astype(np.int16)
        + _POPCNT_LUT[(x >> 24) & 0xFF].astype(np.int16)
    )


def _hypergeom_at_least_one(count: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Exact P(draw >= 1 from `count` copies in `total` unseen tiles when drawing r = min(7, total))."""
    # Exact without-replacement product: 1 - prod_{k=0}^{6} (total - count - k) / (total - k)
    # Handles total <= 7 cleanly (where any count >= 1 gives probability 1.0!).
    tot = np.maximum(total, 1.0)
    miss = np.ones_like(count, dtype=np.float32)
    for k in range(7):
        num = np.maximum(tot - count - float(k), 0.0)
        den = np.maximum(tot - float(k), 1.0)
        # Only multiply factors where k < total
        factor = np.where(tot > float(k) + 0.5, num / den, 1.0)
        miss *= factor
    return np.where(count > 0.5, np.clip(1.0 - miss, 0.0, 1.0), 0.0).astype(np.float32)


def _adj4(mask: np.ndarray) -> np.ndarray:
    """4-neighbor orthogonal adjacency on a `[N, 15, 15]` boolean grid (pure graph op)."""
    out = np.zeros_like(mask, dtype=bool)
    out[:, 1:, :] |= mask[:, :-1, :]
    out[:, :-1, :] |= mask[:, 1:, :]
    out[:, :, 1:] |= mask[:, :, :-1]
    out[:, :, :-1] |= mask[:, :, 1:]
    return out


def _reachable_steps(empty: np.ndarray, occ: np.ndarray, min_step: int, max_step: int) -> np.ndarray:
    """Empty squares within `min_step..max_step` unobstructed empty steps along a line from an occupied tile."""
    n = empty.shape[0]
    reach = np.zeros((n, BOARD_DIM, BOARD_DIM), dtype=bool)
    for axis, direction in ((2, 1), (2, -1), (1, 1), (1, -1)):
        cur = np.zeros_like(empty)
        if axis == 2 and direction == 1:
            cur[:, :, 1:] = empty[:, :, 1:] & occ[:, :, :-1]
        elif axis == 2 and direction == -1:
            cur[:, :, :-1] = empty[:, :, :-1] & occ[:, :, 1:]
        elif axis == 1 and direction == 1:
            cur[:, 1:, :] = empty[:, 1:, :] & occ[:, :-1, :]
        else:
            cur[:, :-1, :] = empty[:, :-1, :] & occ[:, 1:, :]
        if min_step <= 1 <= max_step:
            reach |= cur
        for step in range(2, max_step + 1):
            nxt = np.zeros_like(empty)
            if axis == 2 and direction == 1:
                nxt[:, :, 1:] = empty[:, :, 1:] & cur[:, :, :-1]
            elif axis == 2 and direction == -1:
                nxt[:, :, :-1] = empty[:, :, :-1] & cur[:, :, 1:]
            elif axis == 1 and direction == 1:
                nxt[:, 1:, :] = empty[:, 1:, :] & cur[:, :-1, :]
            else:
                nxt[:, :-1, :] = empty[:, :-1, :] & cur[:, 1:, :]
            if step >= min_step:
                reach |= nxt
            cur = nxt
    return reach


def _count_open_lanes_full(
    occ: np.ndarray,
    empty: np.ndarray,
    is_tw: np.ndarray,
    is_dw: np.ndarray,
    cs_dead_h: np.ndarray,
    cs_dead_v: np.ndarray,
    live_anc_h: np.ndarray,
    live_anc_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Count open 7-square bingo windows, open lines, TW bingo windows, DW bingo windows,
    and multi-bonus (DW-DW / TW-DW / TW-TW) bingo windows. Strictly D4-symmetric."""
    n = occ.shape[0]
    occ_i = occ.astype(np.int16)
    e_tw = (empty & is_tw).astype(np.int16)
    e_dw = (empty & is_dw).astype(np.int16)
    e_wm = e_tw + e_dw

    def _win7_axis2(arr: np.ndarray) -> np.ndarray:
        csum = np.zeros((n, BOARD_DIM, BOARD_DIM + 1), dtype=np.int16)
        np.cumsum(arr, axis=2, out=csum[:, :, 1:])
        return csum[:, :, 7:] - csum[:, :, :-7]

    def _win7_axis1(arr: np.ndarray) -> np.ndarray:
        csum = np.zeros((n, BOARD_DIM + 1, BOARD_DIM), dtype=np.int16)
        np.cumsum(arr, axis=1, out=csum[:, 1:, :])
        return csum[:, 7:, :] - csum[:, :-7, :]

    h_ok = (_win7_axis2(occ_i) <= 1) & (_win7_axis2(cs_dead_h.astype(np.int16)) == 0) & (_win7_axis2(live_anc_h.astype(np.int16)) >= 1)
    v_ok = (_win7_axis1(occ_i) <= 1) & (_win7_axis1(cs_dead_v.astype(np.int16)) == 0) & (_win7_axis1(live_anc_v.astype(np.int16)) >= 1)

    n_windows = (h_ok.sum(axis=(1, 2)) + v_ok.sum(axis=(1, 2))).astype(np.float32)
    n_lines = (h_ok.any(axis=2).sum(axis=1) + v_ok.any(axis=1).sum(axis=1)).astype(np.float32)
    tw_win = ((h_ok & (_win7_axis2(e_tw) >= 1)).sum(axis=(1, 2)) + (v_ok & (_win7_axis1(e_tw) >= 1)).sum(axis=(1, 2))).astype(np.float32)
    dw_win = ((h_ok & (_win7_axis2(e_dw) >= 1)).sum(axis=(1, 2)) + (v_ok & (_win7_axis1(e_dw) >= 1)).sum(axis=(1, 2))).astype(np.float32)
    multi_win = ((h_ok & (_win7_axis2(e_wm) >= 2)).sum(axis=(1, 2)) + (v_ok & (_win7_axis1(e_wm) >= 2)).sum(axis=(1, 2))).astype(np.float32)
    return n_windows, n_lines, tw_win, dw_win, multi_win


# Classic textbook human heuristics (for Step 2 Control Baseline)
TEXTBOOK_FEATURES = [
    "open_tw_adj",
    "open_dw_adj",
    "open_tl_adj",
    "open_dl_adj",
    "vowel_adj_tw",
    "vowel_adj_dw",
    "vowel_adj_tl",
    "vowel_adj_dl",
    "tw_reach_2_4",
    "dw_reach_2_4",
    "unused_tw",
    "unused_dw",
    "anchor_count",
    "open_bingo_lines",
]


def extract_primitives(
    board_tiles: np.ndarray,       # uint8  [N, 225] or [N, 15, 15] post-move
    cross_sets: np.ndarray,        # uint32 [N, 225, 2] or [N, 15, 15, 2] post-move
    cross_scores: np.ndarray,      # int16  [N, 225, 2] or [N, 15, 15, 2] post-move
    anchors: np.ndarray,           # uint8  [N, 225, 2] or [N, 15, 15, 2] post-move
    newly_placed: np.ndarray,      # uint8  [N, 225] or [N, 15, 15]
    leave_counts: np.ndarray,      # uint8  [N, 27]
    unseen_counts: np.ndarray,     # uint8  [N, 27] (post-move unseen pool)
    lead_pre: np.ndarray,          # float32 [N] (my_score_pre - opp_score_pre)
    bag_pre: np.ndarray,           # float32 [N]
    move_type: np.ndarray,         # uint8  [N] (0=place, 1=exch, 2=pass)
    move_score: np.ndarray,        # float32 [N]
    tiles_played: np.ndarray,      # float32 [N]
    is_bingo: np.ndarray,          # uint8  [N]
    klv2_leave: np.ndarray | None = None,  # float32 [N] optional
    bonus_types: np.ndarray | None = None, # int64 [225] optional
) -> dict[str, np.ndarray]:
    """Extract strictly coordinate-free, D4-symmetric primitives `[N]`."""
    n = int(board_tiles.shape[0])
    bt = board_tiles.reshape(n, BOARD_DIM, BOARD_DIM)
    cs = cross_sets.reshape(n, BOARD_DIM, BOARD_DIM, 2).astype(np.uint32, copy=False)
    csc = cross_scores.reshape(n, BOARD_DIM, BOARD_DIM, 2).astype(np.float32, copy=False)
    np_m = newly_placed.reshape(n, BOARD_DIM, BOARD_DIM) > 0

    b_grid = (
        default_bonus_types().reshape(BOARD_DIM, BOARD_DIM)
        if bonus_types is None
        else np.asarray(bonus_types, dtype=np.int64).reshape(BOARD_DIM, BOARD_DIM)
    )
    is_dl = (b_grid == 1)[None, :, :]
    is_tl = (b_grid == 2)[None, :, :]
    is_dw = (b_grid == 3)[None, :, :]
    is_tw = (b_grid == 4)[None, :, :]
    lm = np.where(is_tl, 3.0, np.where(is_dl, 2.0, 1.0)).astype(np.float32)
    wm = np.where(is_tw, 3.0, np.where(is_dw, 2.0, 1.0)).astype(np.float32)

    occ = bt > 0
    empty = ~occ
    is_vowel_sq = VOWEL_LUT[bt] > 0
    is_high_sq = HIGH_LUT[bt] > 0
    adj_tile = _adj4(occ)
    adj_vowel = _adj4(is_vowel_sq)
    adj_high = _adj4(is_high_sq)
    adj_new = _adj4(np_m)
    adj_new_vowel = _adj4(np_m & is_vowel_sq)

    # ---- Cross-set playable statistics & exact hypergeometric order statistics ----
    cs_letters_u32 = cs & ALL_LETTERS_MASK  # [N, 15, 15, 2] bits 1..26 only
    cs_pop = _popcount_u32(cs_letters_u32)  # [N, 15, 15, 2] in 0..26
    cs_any = cs_pop > 0
    is_hook = empty[:, :, :, None] & (cs_pop < 26)
    is_two_way = is_hook[:, :, :, 0] & is_hook[:, :, :, 1]
    two_way_cs = np.where(is_two_way, cs_letters_u32[:, :, :, 0] & cs_letters_u32[:, :, :, 1], np.uint32(0))

    un_f = unseen_counts.astype(np.float32)
    lv_f = leave_counts.astype(np.float32)
    un_total = np.maximum(un_f.sum(axis=1), 1.0)
    un_tot_4d = un_total[:, None, None, None]
    un_bl = un_f[:, BLANK_ID]
    un_s = un_f[:, S_ID]
    un_power = un_f[:, POWER_IDS].sum(axis=1)
    lv_total = lv_f.sum(axis=1)
    lv_bl = lv_f[:, BLANK_ID]
    lv_s = lv_f[:, S_ID]

    opp_fit_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    my_fit_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    my_max_lpts = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    opp_power_fit_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    tier_cnts = [np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32) for _ in range(5)]
    two_way_opp_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM), dtype=np.float32)
    two_way_opp_val = np.zeros((n, BOARD_DIM, BOARD_DIM), dtype=np.float32)

    # Track exact per-letter hook outlets on the board (for leave disposal scarcity & bag==0 stranding!)
    letter_outlets = np.zeros((n, ALPHABET_SIZE), dtype=np.float32)
    # Any empty anchor with unrestricted cs_pop==26 accepts every letter; restrict to live anchors!
    unrestricted_anc = (empty & adj_tile & ((cs_pop[:, :, :, 0] == 26) | (cs_pop[:, :, :, 1] == 26)))
    unrestricted_cnt = unrestricted_anc.sum(axis=(1, 2)).astype(np.float32)

    hook_cs = np.where(is_hook, cs_letters_u32, np.uint32(0))
    # Map letter -> tier index
    l_to_tier = {}
    for ti, ids in enumerate(_TIER_IDS):
        for lid in ids:
            l_to_tier[lid] = ti

    for l_idx in range(1, 27):
        bit = ((hook_cs >> np.uint32(l_idx)) & np.uint32(1)) > 0
        # Count restricted-hook outlets for letter l_idx (distinct squares where l_idx fits a hook)
        bit_sq = bit[:, :, :, 0] | bit[:, :, :, 1]
        letter_outlets[:, l_idx] = bit_sq.sum(axis=(1, 2)).astype(np.float32)
        if not np.any(bit):
            continue
        pts_l = _TILE_SCORES_F32[l_idx]
        uc = un_f[:, l_idx][:, None, None, None]
        lc = lv_f[:, l_idx][:, None, None, None]
        opp_fit_cnt += bit * uc
        my_fit_cnt += bit * lc
        tier_cnts[l_to_tier[l_idx]] += bit * uc
        my_has_l = bit & (lc > 0.5)
        my_max_lpts = np.where(my_has_l & (pts_l > my_max_lpts), pts_l, my_max_lpts)
        if l_idx in (10, 17, 24, 26):
            opp_power_fit_cnt += bit * uc
        # Two-way intersection check
        tw_bit = ((two_way_cs >> np.uint32(l_idx)) & np.uint32(1)) > 0
        if np.any(tw_bit):
            u2 = un_f[:, l_idx][:, None, None]
            two_way_opp_cnt += tw_bit * u2
            two_way_opp_val = np.where(tw_bit & (u2 > 0.5) & (pts_l > two_way_opp_val), pts_l, two_way_opp_val)

    # Blank fits any non-empty hook
    hook_nonempty = is_hook & cs_any
    opp_fit_cnt += hook_nonempty * un_bl[:, None, None, None]
    my_fit_cnt += hook_nonempty * lv_bl[:, None, None, None]
    letter_outlets[:, 0] = (hook_nonempty[:, :, :, 0] | hook_nonempty[:, :, :, 1]).sum(axis=(1, 2)).astype(np.float32) + unrestricted_cnt

    # Exact hypergeometric expected best letter score on each restricted hook (Astra B!)
    # E[best_letter_pts] = sum_t val_t * [P(hold >=1 in tier <= t) - P(hold >=1 in tier < t)]
    cum_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    prev_p = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    opp_exp_lpts = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    for t_val, t_cnt in zip(_TIER_VALS, tier_cnts):
        cum_cnt = cum_cnt + t_cnt
        cur_p = _hypergeom_at_least_one(cum_cnt, un_tot_4d)
        opp_exp_lpts += (cur_p - prev_p) * float(t_val)
        prev_p = cur_p
    # Exact probability opponent holds ANY fitting tile (including blank)
    opp_p_fit = _hypergeom_at_least_one(opp_fit_cnt, un_tot_4d)
    opp_p_pwr = _hypergeom_at_least_one(opp_power_fit_cnt, un_tot_4d)

    # Expected 1-tile cross-word + main-word contribution (true order-statistic expectation!)
    opp_exp_spot = np.where(
        is_hook,
        opp_p_fit * csc * wm[:, :, :, None] + opp_exp_lpts * lm[:, :, :, None] * wm[:, :, :, None] * 1.5,
        0.0,
    ).astype(np.float32)

    # Exact two-way double-scoring hotspot threat (scores in BOTH directions at once!)
    two_way_p = _hypergeom_at_least_one(two_way_opp_cnt + np.where(two_way_cs > 0, un_bl[:, None, None], 0.0), un_total[:, None, None])
    two_way_pts = two_way_p * (
        (csc[:, :, :, 0] + csc[:, :, :, 1] + 2.0 * two_way_opp_val * lm) * wm
    )
    two_way_hotspot_max = two_way_pts.reshape(n, -1).max(axis=1).astype(np.float32)
    two_way_hotspot_sum = np.maximum(two_way_pts - 8.0, 0.0).sum(axis=(1, 2)).astype(np.float32)

    # My playable spot value
    my_spot_pts = np.where(
        my_fit_cnt > 0.5,
        (csc + my_max_lpts * lm[:, :, :, None]) * wm[:, :, :, None]
        + my_max_lpts * lm[:, :, :, None] * wm[:, :, :, None] * 0.5,
        0.0,
    )

    # Top-1, Top-2 independent squares, and sum of expected hook threats
    sq_exp_threat = np.maximum(opp_exp_spot[:, :, :, 0], opp_exp_spot[:, :, :, 1]).reshape(n, -1)
    # Also fold two-way threat into per-square threat
    sq_exp_threat = np.maximum(sq_exp_threat, two_way_pts.reshape(n, -1))
    top2_part = np.partition(sq_exp_threat, sq_exp_threat.shape[1] - 2, axis=1)[:, -2:]
    opp_exp_hook_max = top2_part[:, 1].astype(np.float32)
    opp_exp_hook_top2 = (top2_part[:, 0] + top2_part[:, 1]).astype(np.float32)
    opp_exp_hook_sum = np.maximum(sq_exp_threat - 8.0, 0.0).sum(axis=1).astype(np.float32)

    is_prem_4d = (is_tw | is_dw | is_tl | is_dl)[:, :, :, None]
    prem_exp_spot = np.where(is_prem_4d, opp_exp_spot, 0.0)
    prem_hotspot_max = prem_exp_spot.reshape(n, -1).max(axis=1).astype(np.float32)
    prem_hotspot_threat = prem_exp_spot.sum(axis=(1, 2, 3)).astype(np.float32)

    # Dead / live hooks & squares
    opp_hook_dead = is_hook & (opp_fit_cnt < 0.5)
    opp_hook_live = is_hook & (opp_fit_cnt >= 0.5)
    sq_dead_h = opp_hook_dead[:, :, :, 0]
    sq_dead_v = opp_hook_dead[:, :, :, 1]
    sq_live_h = empty & adj_tile & (~sq_dead_h)
    sq_live_v = empty & adj_tile & (~sq_dead_v)
    sq_live_any = sq_live_h | sq_live_v
    sq_dead_both = empty & adj_tile & (~sq_live_any)

    # ---- Group 1: Direct Premium Exposure & Reachability ----
    open_tw_adj = (empty & is_tw & adj_tile).sum(axis=(1, 2)).astype(np.float32)
    open_dw_adj = (empty & is_dw & adj_tile).sum(axis=(1, 2)).astype(np.float32)
    open_tl_adj = (empty & is_tl & adj_tile).sum(axis=(1, 2)).astype(np.float32)
    open_dl_adj = (empty & is_dl & adj_tile).sum(axis=(1, 2)).astype(np.float32)

    live_tw_adj = (sq_live_any & is_tw).sum(axis=(1, 2)).astype(np.float32)
    live_dw_adj = (sq_live_any & is_dw).sum(axis=(1, 2)).astype(np.float32)
    live_tl_adj = (sq_live_any & is_tl).sum(axis=(1, 2)).astype(np.float32)
    live_dl_adj = (sq_live_any & is_dl).sum(axis=(1, 2)).astype(np.float32)
    dead_prem_adj = (sq_dead_both & (is_tw | is_dw | is_tl)).sum(axis=(1, 2)).astype(np.float32)

    p_live_sq = np.maximum(
        np.where(is_hook[:, :, :, 0], opp_p_fit[:, :, :, 0], (empty & adj_tile).astype(np.float32)),
        np.where(is_hook[:, :, :, 1], opp_p_fit[:, :, :, 1], (empty & adj_tile).astype(np.float32)),
    )
    live_tw_prob_adj = (p_live_sq * is_tw).sum(axis=(1, 2)).astype(np.float32)
    live_dw_prob_adj = (p_live_sq * is_dw).sum(axis=(1, 2)).astype(np.float32)

    vowel_adj_tw = (empty & is_tw & adj_vowel).sum(axis=(1, 2)).astype(np.float32)
    vowel_adj_dw = (empty & is_dw & adj_vowel).sum(axis=(1, 2)).astype(np.float32)
    vowel_adj_tl = (empty & is_tl & adj_vowel).sum(axis=(1, 2)).astype(np.float32)
    vowel_adj_dl = (empty & is_dl & adj_vowel).sum(axis=(1, 2)).astype(np.float32)
    high_adj_prem = (empty & adj_high & (is_tw | is_dw | is_tl | is_dl)).sum(axis=(1, 2)).astype(np.float32)

    new_vowel_adj_prem = (empty & adj_new_vowel & (is_tw | is_dw | is_tl)).sum(axis=(1, 2)).astype(np.float32)
    new_adj_tw = (empty & is_tw & adj_new).sum(axis=(1, 2)).astype(np.float32)
    new_adj_dw = (empty & is_dw & adj_new).sum(axis=(1, 2)).astype(np.float32)

    reach24 = _reachable_steps(empty, occ, 2, 4)
    reach16 = _reachable_steps(empty, occ, 1, 6)
    tw_reach_2_4 = (reach24 & is_tw).sum(axis=(1, 2)).astype(np.float32)
    dw_reach_2_4 = (reach24 & is_dw).sum(axis=(1, 2)).astype(np.float32)
    tw_reach_1_6 = (reach16 & is_tw).sum(axis=(1, 2)).astype(np.float32)
    dw_reach_1_6 = (reach16 & is_dw).sum(axis=(1, 2)).astype(np.float32)

    unused_tw = (empty & is_tw).sum(axis=(1, 2)).astype(np.float32)
    unused_dw = (empty & is_dw).sum(axis=(1, 2)).astype(np.float32)
    unused_tl = (empty & is_tl).sum(axis=(1, 2)).astype(np.float32)
    used_tw_now = (np_m & is_tw).sum(axis=(1, 2)).astype(np.float32)
    used_dw_now = (np_m & is_dw).sum(axis=(1, 2)).astype(np.float32)

    # ---- Group 2: Tactical Hotspots, S-hooks, Power-Tile Hooks & Private Setups ----
    jqxz_prem_danger = (opp_p_pwr * np.where(is_prem_4d, lm[:, :, :, None] * wm[:, :, :, None], 0.0)).sum(axis=(1, 2, 3)).astype(np.float32)
    jqxz_all_danger = (opp_p_pwr * (lm[:, :, :, None] * wm[:, :, :, None])).sum(axis=(1, 2, 3)).astype(np.float32)

    s_fits = (hook_cs & S_BITMASK) > 0
    p_opp_s = _hypergeom_at_least_one(un_s, un_total)
    s_hook_count = s_fits.sum(axis=(1, 2, 3)).astype(np.float32)
    s_hook_weighted_score = (s_fits * wm[:, :, :, None] * (csc + 1.0)).sum(axis=(1, 2, 3)).astype(np.float32)
    s_hook_danger = (s_hook_weighted_score * p_opp_s).astype(np.float32)
    s_hook_on_prem = (s_fits & (is_tw | is_dw)[:, :, :, None]).sum(axis=(1, 2, 3)).astype(np.float32)
    s_hook_prem_danger = (s_hook_on_prem * p_opp_s).astype(np.float32)

    my_has_fit = (my_fit_cnt >= 0.5).astype(np.float32)
    private_setup = (my_has_fit * (1.0 - opp_p_fit) * my_spot_pts).sum(axis=(1, 2, 3)).astype(np.float32)
    private_setup_max = (my_has_fit * (1.0 - opp_p_fit) * my_spot_pts).reshape(n, -1).max(axis=1).astype(np.float32)
    asym_hook_edge = (my_has_fit * my_spot_pts - opp_exp_spot).sum(axis=(1, 2, 3)).astype(np.float32)

    # ---- Group 3: Board Openness, Concave Openness & Multi-Bonus Lanes ----
    anchor_count = (empty & adj_tile).sum(axis=(1, 2)).astype(np.float32)
    live_anchor_count = sq_live_any.sum(axis=(1, 2)).astype(np.float32)
    playable_hooks = opp_hook_live.sum(axis=(1, 2, 3)).astype(np.float32)
    dead_hooks = opp_hook_dead.sum(axis=(1, 2, 3)).astype(np.float32)
    open_bingo_windows, open_bingo_lines, open_tw_windows, open_dw_windows, open_multi_wm_windows = _count_open_lanes_full(
        occ, empty, is_tw, is_dw, sq_dead_h, sq_dead_v, sq_live_h, sq_live_v
    )
    log_bingo_windows = np.log1p(open_bingo_windows).astype(np.float32)
    log_bingo_lines = np.log1p(open_bingo_lines).astype(np.float32)
    log_playable_hooks = np.log1p(playable_hooks).astype(np.float32)
    log_live_anchors = np.log1p(live_anchor_count).astype(np.float32)
    log_tw_windows = np.log1p(open_tw_windows).astype(np.float32)
    log_dw_windows = np.log1p(open_dw_windows).astype(np.float32)
    log_multi_wm_windows = np.log1p(open_multi_wm_windows).astype(np.float32)

    # ---- Group 4: Strictly Pre-Move Lead (NO move_score leakage!), Bag Phase, Pool & Endgame ----
    mt_i = move_type.astype(np.int32)
    is_place = (mt_i == 0).astype(np.float32)
    is_exch = (mt_i == 1).astype(np.float32)
    is_pass = (mt_i == 2).astype(np.float32)
    tp_f = tiles_played.astype(np.float32)
    ms_f = move_score.astype(np.float32)
    bp_f = bag_pre.astype(np.float32)

    # CRITICAL P0 FIX: use lead_pre normalized by remaining-margin volatility sigma_0(bag_pre)!
    sigma_bag = np.clip(30.83 + 0.9105 * bp_f - 0.00190 * bp_f * bp_f, 22.0, 95.0).astype(np.float32)
    lead_z = np.tanh(lead_pre.astype(np.float32) / sigma_bag).astype(np.float32)

    bag_after = np.where(mt_i == 0, np.maximum(bp_f - tp_f, 0.0), bp_f).astype(np.float32)
    inv_bag_pre = (30.0 / (bp_f + 10.0)).astype(np.float32)
    late_phase_pre = np.clip((25.0 - bp_f) / 18.0, 0.0, 1.0).astype(np.float32)
    is_mid = (bp_f >= 8.0).astype(np.float32)
    is_peg = ((bp_f >= 1.0) & (bp_f <= 7.0)).astype(np.float32)
    is_eg = (bp_f == 0.0).astype(np.float32)
    not_eg = (bp_f >= 1.0).astype(np.float32)

    # Pool composition & power-tile draw density (Fable #8)
    un_vowels = un_f[:, VOWEL_IDS].sum(axis=1)
    un_vowel_frac = un_vowels / un_total
    un_vowel_excess = (un_vowel_frac - 0.42).astype(np.float32)
    tiles_drawn = np.where(mt_i == 0, np.minimum(bp_f, tp_f), np.where(mt_i == 1, tp_f, 0.0)).astype(np.float32)
    power_density = ((3.0 * un_bl + un_s) / un_total).astype(np.float32)
    turnover_x_power_density = (tiles_drawn * power_density * not_eg).astype(np.float32)
    pool_q_draw_risk = (tiles_drawn * (un_f[:, Q_ID] / un_total) * (un_f[:, U_ID] < 0.5).astype(np.float32) * not_eg).astype(np.float32)

    lv_vowels = lv_f[:, VOWEL_IDS].sum(axis=1)
    lv_cons = lv_f[:, CONS_LUT > 0].sum(axis=1)
    lv_pts = (lv_f * _TILE_SCORES_F32[None, :]).sum(axis=1)
    lv_q_no_u = ((lv_f[:, Q_ID] > 0.5) & (lv_f[:, U_ID] < 0.5)).astype(np.float32)
    lv_power_cnt = lv_f[:, POWER_IDS].sum(axis=1)
    lv_dups = np.maximum(lv_f[:, 1:] - 1.0, 0.0).sum(axis=1)

    pool_vc_synergy = (un_vowel_excess * (lv_cons - lv_vowels) * not_eg).astype(np.float32)
    pool_q_u_scarcity = (lv_q_no_u * (1.0 / (un_f[:, U_ID] + 1.0)) * not_eg).astype(np.float32)

    # Disposal scarcity & stranded tile values (Fable #2 + Astra C/D)
    # Restricted-hook outlets per letter (excluding generic open anchors to measure real hook scarcity,
    # AND exact total outlets including unrestricted anchors for true stranding!)
    hook_only_outlets = letter_outlets[:, 1:]  # [N, 26]
    inv_scarcity_w = 1.0 / (1.0 + hook_only_outlets)
    my_disposal_scarcity = (lv_f[:, 1:] * _TILE_SCORES_F32[None, 1:] * inv_scarcity_w).sum(axis=1).astype(np.float32)
    my_stranded_pts = (lv_f[:, 1:] * _TILE_SCORES_F32[None, 1:] * (hook_only_outlets < 0.5)).sum(axis=1).astype(np.float32)
    opp_disposal_scarcity = (un_f[:, 1:] * _TILE_SCORES_F32[None, 1:] * inv_scarcity_w).sum(axis=1).astype(np.float32)
    opp_stranded_pts = (un_f[:, 1:] * _TILE_SCORES_F32[None, 1:] * (hook_only_outlets < 0.5)).sum(axis=1).astype(np.float32)

    # Explicit static KLV2 baseline calibration across phases (Astra P0!)
    klv_f = klv2_leave.astype(np.float32) if klv2_leave is not None else np.zeros((n,), dtype=np.float32)
    klv_global = (klv_f * not_eg).astype(np.float32)
    klv_x_bag_early = (klv_f * np.clip((bp_f - 35.0) / 45.0, 0.0, 1.0)).astype(np.float32)
    klv_x_bag_late = (klv_f * np.clip((30.0 - bp_f) / 30.0, 0.0, 1.0) * not_eg).astype(np.float32)
    klv_x_peg = (klv_f * is_peg).astype(np.float32)

    # Pre-endgame (bag 1..7) & Endgame (bag 0) specific rules
    bag_after_eq_1 = ((bp_f >= 2.0) & (bag_after == 1.0)).astype(np.float32)
    bag_after_eq_0 = ((bp_f >= 1.0) & (bag_after == 0.0)).astype(np.float32)
    late_bag_1_6 = ((bp_f >= 1.0) & (bag_after >= 1.0) & (bag_after <= 6.0)).astype(np.float32)
    peg_stick_1 = (is_peg * (bag_after == 1.0)).astype(np.float32)
    peg_empty = (is_peg * (bag_after == 0.0)).astype(np.float32)

    feats: dict[str, np.ndarray] = {
        # Textbook board geometry (14)
        "open_tw_adj": open_tw_adj,
        "open_dw_adj": open_dw_adj,
        "open_tl_adj": open_tl_adj,
        "open_dl_adj": open_dl_adj,
        "vowel_adj_tw": vowel_adj_tw,
        "vowel_adj_dw": vowel_adj_dw,
        "vowel_adj_tl": vowel_adj_tl,
        "vowel_adj_dl": vowel_adj_dl,
        "tw_reach_2_4": tw_reach_2_4,
        "dw_reach_2_4": dw_reach_2_4,
        "unused_tw": unused_tw,
        "unused_dw": unused_dw,
        "anchor_count": anchor_count,
        "open_bingo_lines": open_bingo_lines,
        # Refined live/dead premium, straight-through & 1..6 reachability
        "live_tw_adj": live_tw_adj,
        "live_dw_adj": live_dw_adj,
        "live_tl_adj": live_tl_adj,
        "live_dl_adj": live_dl_adj,
        "live_tw_prob_adj": live_tw_prob_adj,
        "live_dw_prob_adj": live_dw_prob_adj,
        "dead_prem_adj": dead_prem_adj,
        "high_adj_prem": high_adj_prem,
        "tw_reach_1_6": tw_reach_1_6,
        "dw_reach_1_6": dw_reach_1_6,
        "unused_tl": unused_tl,
        "used_tw_now": used_tw_now,
        "used_dw_now": used_dw_now,
        "new_adj_tw": new_adj_tw,
        "new_adj_dw": new_adj_dw,
        "new_vowel_adj_prem": new_vowel_adj_prem,
        "live_anchor_count": live_anchor_count,
        "playable_hooks": playable_hooks,
        "dead_hooks": dead_hooks,
        # Concave openness & multi-bonus TW/DW bingo lanes
        "open_bingo_windows": open_bingo_windows,
        "log_bingo_windows": log_bingo_windows,
        "log_bingo_lines": log_bingo_lines,
        "log_playable_hooks": log_playable_hooks,
        "log_live_anchors": log_live_anchors,
        "open_tw_windows": open_tw_windows,
        "open_dw_windows": open_dw_windows,
        "open_multi_wm_windows": open_multi_wm_windows,
        "log_tw_windows": log_tw_windows,
        "log_dw_windows": log_dw_windows,
        "log_multi_wm_windows": log_multi_wm_windows,
        # Exact hypergeometric expected best hook & two-way double-scoring hotspots
        "opp_exp_hook_max": opp_exp_hook_max,
        "opp_exp_hook_top2": opp_exp_hook_top2,
        "opp_exp_hook_sum": opp_exp_hook_sum,
        "two_way_hotspot_max": two_way_hotspot_max,
        "two_way_hotspot_sum": two_way_hotspot_sum,
        "prem_hotspot_threat": prem_hotspot_threat,
        "prem_hotspot_max": prem_hotspot_max,
        "jqxz_prem_danger": jqxz_prem_danger,
        "jqxz_all_danger": jqxz_all_danger,
        "s_hook_count": s_hook_count,
        "s_hook_danger": s_hook_danger,
        "s_hook_prem_danger": s_hook_prem_danger,
        "private_setup": private_setup,
        "private_setup_max": private_setup_max,
        "asym_hook_edge": asym_hook_edge,
        # Unseen power tile x board geometry interactions
        "unseen_blanks_x_log_bingo": (un_bl * log_bingo_windows).astype(np.float32),
        "unseen_blanks_x_tw_windows": (un_bl * log_tw_windows).astype(np.float32),
        "unseen_s_x_tw_dw": (un_s * (live_tw_adj + 0.5 * live_dw_adj)).astype(np.float32),
        "unseen_pwr_x_vowel_tl_dl": (un_power * (vowel_adj_tl + 0.5 * vowel_adj_dl)).astype(np.float32),
        # PURE pre-move lead_z x openness / tempo / variance control (ZERO move_score leakage!)
        "leadz_x_log_bingo_win": (lead_z * log_bingo_windows).astype(np.float32),
        "leadz_x_open_bingo_win": (lead_z * open_bingo_windows).astype(np.float32),
        "leadz_x_open_tw_win": (lead_z * open_tw_windows).astype(np.float32),
        "leadz_x_open_dw_win": (lead_z * open_dw_windows).astype(np.float32),
        "leadz_x_log_tw_win": (lead_z * log_tw_windows).astype(np.float32),
        "leadz_x_unused_tw": (lead_z * unused_tw).astype(np.float32),
        "leadz_x_unused_dw": (lead_z * unused_dw).astype(np.float32),
        "leadz_x_live_tw_adj": (lead_z * live_tw_adj).astype(np.float32),
        "leadz_x_anchors": (lead_z * live_anchor_count).astype(np.float32),
        "leadz_x_opp_exp_max": (lead_z * opp_exp_hook_max).astype(np.float32),
        "leadz_x_tiles_played": (lead_z * tp_f * is_place * not_eg).astype(np.float32),
        "leadz_x_tiles_invbag": (lead_z * tp_f * is_place * inv_bag_pre * not_eg).astype(np.float32),
        "leadz_x_is_exchange": (lead_z * is_exch).astype(np.float32),
        "leadz_x_klv": (lead_z * klv_f * not_eg).astype(np.float32),
        "leadz_x_bag_1_6": (lead_z * late_bag_1_6).astype(np.float32),
        "leadz_x_empty_bag": (lead_z * bag_after_eq_0).astype(np.float32),
        # Explicit KLV2 calibration, turnover, replenishment & pool tracking
        "klv_global": klv_global,
        "klv_x_bag_early": klv_x_bag_early,
        "klv_x_bag_late": klv_x_bag_late,
        "klv_x_peg": klv_x_peg,
        "klv_x_log_bingo": (np.clip(klv_f, -20.0, 40.0) * log_bingo_windows * not_eg).astype(np.float32),
        "my_blank_x_log_bingo": (lv_bl * log_bingo_windows * not_eg).astype(np.float32),
        "my_s_x_s_hooks": (lv_s * s_hook_count).astype(np.float32),
        "is_exchange": is_exch,
        "is_exch_x_closed": (is_exch * np.maximum(0.0, 3.5 - log_bingo_windows)).astype(np.float32),
        "late_is_exchange": (late_phase_pre * is_exch).astype(np.float32),
        "is_bingo": (is_bingo.astype(np.float32) * not_eg).astype(np.float32),
        "tiles_played": (tp_f * is_place * not_eg).astype(np.float32),
        "tiles_drawn": (tiles_drawn * not_eg).astype(np.float32),
        "late_tiles_played": (late_phase_pre * tp_f * is_place * not_eg).astype(np.float32),
        "turnover_x_power_density": turnover_x_power_density,
        "pool_vc_synergy": pool_vc_synergy,
        "pool_q_u_scarcity": pool_q_u_scarcity,
        "pool_q_draw_risk": pool_q_draw_risk,
        "late_heavy_leave": (late_phase_pre * lv_pts * not_eg).astype(np.float32),
        "late_q_no_u": (late_phase_pre * lv_q_no_u * not_eg).astype(np.float32),
        "late_lv_power": (late_phase_pre * lv_power_cnt * not_eg).astype(np.float32),
        "late_blank_x_trailing": ((lv_bl > 0.5).astype(np.float32) * late_phase_pre * np.maximum(-lead_z, 0.0)).astype(np.float32),
        # Disposal scarcity & stranded tiles (midgame + PEG + EG!)
        "my_disposal_scarcity": (my_disposal_scarcity * not_eg).astype(np.float32),
        "late_my_disposal_scarcity": (my_disposal_scarcity * late_phase_pre * not_eg).astype(np.float32),
        "my_stranded_pts": (my_stranded_pts * not_eg).astype(np.float32),
        # Pre-endgame (bag 1..7) rules
        "late_bag_1_6": late_bag_1_6,
        "bag_after_eq_1": bag_after_eq_1,
        "bag_after_eq_0": bag_after_eq_0,
        "peg_stick_1": peg_stick_1,
        "peg_stick_1_x_leadz": (peg_stick_1 * lead_z).astype(np.float32),
        "peg_empty": peg_empty,
        "peg_empty_x_leadz": (peg_empty * lead_z).astype(np.float32),
        "peg_empty_x_lv_pts": (peg_empty * lv_pts).astype(np.float32),
        "peg_empty_x_lv_size": (peg_empty * lv_total).astype(np.float32),
        "peg_empty_x_stranded": (peg_empty * my_stranded_pts).astype(np.float32),
        "peg_leave_pts": (is_peg * lv_pts).astype(np.float32),
        "peg_leave_size": (is_peg * lv_total).astype(np.float32),
        "peg_tiles_played": (is_peg * tp_f * is_place).astype(np.float32),
        "peg_leadz_x_tiles": (is_peg * lead_z * tp_f * is_place).astype(np.float32),
        "peg_opp_exp_max": (is_peg * opp_exp_hook_max).astype(np.float32),
        # Endgame (bag == 0, exact opponent rack known!)
        "eg_go_out": (is_eg * (lv_total < 0.5) * is_place).astype(np.float32),
        "eg_leave_pts": (is_eg * (lv_total > 0.5) * lv_pts).astype(np.float32),
        "eg_leave_size": (is_eg * lv_total).astype(np.float32),
        "eg_my_stranded_pts": (is_eg * my_stranded_pts).astype(np.float32),
        "eg_my_scarcity": (is_eg * my_disposal_scarcity).astype(np.float32),
        "eg_opp_stranded_pts": (is_eg * opp_stranded_pts).astype(np.float32),
        "eg_opp_scarcity": (is_eg * opp_disposal_scarcity).astype(np.float32),
        "eg_opp_exp_max": (is_eg * opp_exp_hook_max).astype(np.float32),
        "eg_opp_hooks": (is_eg * playable_hooks).astype(np.float32),
        "eg_leadz_x_log_bingo": (is_eg * lead_z * log_bingo_windows).astype(np.float32),
    }
    return feats
