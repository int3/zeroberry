"""Step 3-4: 18 Coordinate-Free, Dictionary-Free Human-Readable Scrabble Rules ("Cyborg HastyBot").

Every rule function below is:
  - Strictly <= 15 lines of pure, readable Python (no torch/sklearn/ML imports).
  - Strictly coordinate-free (zero (row, col) tables; mathematically invariant under all 8 D4
    dihedral symmetries of the 15x15 board, verified by `interp/test_interp_invariants.py`).
  - Strictly dictionary-free beyond public MAGPIE `cross_sets` and `cross_scores`.
  - Uses strictly pre-move `lead_pre` (never `lead_after`) in lead interactions to prevent
    immediate move-score confounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM
from zeroberry.models.qnet import DEFAULT_TILE_SCORES, default_bonus_types
from interp.primitives import (
    ALL_LETTERS_MASK,
    BLANK_ID,
    CONS_LUT,
    POWER_IDS,
    Q_ID,
    S_BITMASK,
    S_ID,
    U_ID,
    VOWEL_IDS,
    VOWEL_LUT,
    _TIER_IDS,
    _TIER_VALS,
    _adj4,
    _count_open_lanes_full,
    _hypergeom_at_least_one,
    _popcount_u32,
    _reachable_steps,
)

_TILE_SCORES_F32 = DEFAULT_TILE_SCORES.astype(np.float32)


@dataclass(frozen=True)
class RuleContext:
    """Coordinate-free post-move state summary passed to each <=15-line rule function."""

    # Basic board & move scalars
    n: int
    bag_pre: np.ndarray
    bag_after: np.ndarray
    lead_z: np.ndarray
    move_type: np.ndarray
    tiles_played: np.ndarray
    tiles_drawn: np.ndarray
    is_bingo: np.ndarray
    klv2: np.ndarray
    leave: np.ndarray          # float32 [N, 27]
    unseen: np.ndarray         # float32 [N, 27]
    unseen_total: np.ndarray   # float32 [N]
    # Elementary board-graph geometry (D4-symmetric)
    empty: np.ndarray
    adj_tile: np.ndarray
    adj_vowel: np.ndarray
    adj_new: np.ndarray
    adj_new_vowel: np.ndarray
    newly_placed: np.ndarray
    is_tw: np.ndarray
    is_dw: np.ndarray
    is_tl: np.ndarray
    is_dl: np.ndarray
    tw_reach_2_4: np.ndarray
    dw_reach_2_4: np.ndarray
    all_win: np.ndarray
    tw_win: np.ndarray
    dw_win: np.ndarray
    playable_hooks: np.ndarray
    # Exact hypergeometric cross-set statistics
    opp_p_fit: np.ndarray
    opp_p_pwr: np.ndarray
    opp_exp_spot: np.ndarray
    opp_exp_top2: np.ndarray
    opp_exp_sum: np.ndarray
    prem_hotspot_max: np.ndarray
    prem_hotspot_sum: np.ndarray
    s_hook_prem: np.ndarray
    jqxz_prem_danger: np.ndarray
    my_fit_cnt: np.ndarray
    my_spot_pts: np.ndarray
    letter_outlets: np.ndarray  # float32 [N, 26] restricted-hook outlets for A..Z


def build_rule_context(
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
) -> RuleContext:
    """Build strictly coordinate-free, D4-symmetric board/pool context from post-move arrays."""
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
    adj_tile = _adj4(occ)
    adj_vowel = _adj4(is_vowel_sq)
    adj_new = _adj4(np_m)
    adj_new_vowel = _adj4(np_m & is_vowel_sq)

    cs_letters = cs & ALL_LETTERS_MASK
    cs_pop = _popcount_u32(cs_letters)
    is_hook = empty[:, :, :, None] & (cs_pop < 26)
    hook_cs = np.where(is_hook, cs_letters, np.uint32(0))

    un_f = unseen_counts.astype(np.float32)
    lv_f = leave_counts.astype(np.float32)
    un_total = np.maximum(un_f.sum(axis=1), 1.0)
    un_tot_4d = un_total[:, None, None, None]

    opp_fit_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    my_fit_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    my_max_lpts = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    opp_pwr_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    tier_cnts = [np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32) for _ in range(5)]
    letter_outlets = np.zeros((n, 26), dtype=np.float32)
    l_to_tier = {lid: ti for ti, ids in enumerate(_TIER_IDS) for lid in ids}

    for l_idx in range(1, 27):
        bit = ((hook_cs >> np.uint32(l_idx)) & np.uint32(1)) > 0
        letter_outlets[:, l_idx - 1] = (bit[:, :, :, 0] | bit[:, :, :, 1]).sum(axis=(1, 2)).astype(np.float32)
        if not np.any(bit):
            continue
        pts_l = _TILE_SCORES_F32[l_idx]
        uc = un_f[:, l_idx][:, None, None, None]
        lc = lv_f[:, l_idx][:, None, None, None]
        opp_fit_cnt += bit * uc
        my_fit_cnt += bit * lc
        tier_cnts[l_to_tier[l_idx]] += bit * uc
        my_max_lpts = np.where(bit & (lc > 0.5) & (pts_l > my_max_lpts), pts_l, my_max_lpts)
        if l_idx in (10, 17, 24, 26):
            opp_pwr_cnt += bit * uc

    hook_nonempty = is_hook & (cs_pop > 0)
    opp_fit_cnt += hook_nonempty * un_f[:, BLANK_ID][:, None, None, None]
    my_fit_cnt += hook_nonempty * lv_f[:, BLANK_ID][:, None, None, None]

    cum_cnt = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    prev_p = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    opp_exp_lpts = np.zeros((n, BOARD_DIM, BOARD_DIM, 2), dtype=np.float32)
    for t_val, t_cnt in zip(_TIER_VALS, tier_cnts):
        cum_cnt = cum_cnt + t_cnt
        cur_p = _hypergeom_at_least_one(cum_cnt, un_tot_4d)
        opp_exp_lpts += (cur_p - prev_p) * float(t_val)
        prev_p = cur_p

    opp_p_fit = _hypergeom_at_least_one(opp_fit_cnt, un_tot_4d)
    opp_p_pwr = _hypergeom_at_least_one(opp_pwr_cnt, un_tot_4d)
    opp_exp_spot = np.where(
        is_hook,
        opp_p_fit * csc * wm[:, :, :, None] + opp_exp_lpts * lm[:, :, :, None] * wm[:, :, :, None] * 1.5,
        0.0,
    ).astype(np.float32)
    my_spot_pts = np.where(
        my_fit_cnt > 0.5,
        (csc + my_max_lpts * lm[:, :, :, None]) * wm[:, :, :, None]
        + my_max_lpts * lm[:, :, :, None] * wm[:, :, :, None] * 0.5,
        0.0,
    ).astype(np.float32)

    sq_threat = np.maximum(opp_exp_spot[:, :, :, 0], opp_exp_spot[:, :, :, 1]).reshape(n, -1)
    top2 = np.partition(sq_threat, sq_threat.shape[1] - 2, axis=1)[:, -2:]
    opp_exp_top2 = (top2[:, 0] + top2[:, 1]).astype(np.float32)
    opp_exp_sum = np.maximum(sq_threat - 8.0, 0.0).sum(axis=1).astype(np.float32)

    is_prem_4d = (is_tw | is_dw | is_tl | is_dl)[:, :, :, None]
    prem_exp = np.where(is_prem_4d, opp_exp_spot, 0.0)
    prem_hotspot_max = prem_exp.reshape(n, -1).max(axis=1).astype(np.float32)
    prem_hotspot_sum = prem_exp.sum(axis=(1, 2, 3)).astype(np.float32)

    s_fits = (hook_cs & S_BITMASK) > 0
    p_opp_s = _hypergeom_at_least_one(un_f[:, S_ID], un_total)
    s_hook_prem = ((s_fits & (is_tw | is_dw)[:, :, :, None]).sum(axis=(1, 2, 3)) * p_opp_s).astype(np.float32)
    jqxz_prem_danger = (opp_p_pwr * np.where(is_prem_4d, lm[:, :, :, None] * wm[:, :, :, None], 0.0)).sum(axis=(1, 2, 3)).astype(np.float32)

    opp_hook_dead = is_hook & (opp_fit_cnt < 0.5)
    playable_hooks = (is_hook & (opp_fit_cnt >= 0.5)).sum(axis=(1, 2, 3)).astype(np.float32)
    sq_dead_h, sq_dead_v = opp_hook_dead[:, :, :, 0], opp_hook_dead[:, :, :, 1]
    sq_live_h, sq_live_v = empty & adj_tile & (~sq_dead_h), empty & adj_tile & (~sq_dead_v)
    all_win, _, tw_win, dw_win, _ = _count_open_lanes_full(occ, empty, is_tw, is_dw, sq_dead_h, sq_dead_v, sq_live_h, sq_live_v)

    reach24 = _reachable_steps(empty, occ, 2, 4)
    tw_reach_2_4 = (reach24 & is_tw).sum(axis=(1, 2)).astype(np.float32)
    dw_reach_2_4 = (reach24 & is_dw).sum(axis=(1, 2)).astype(np.float32)

    mt_i = move_type.astype(np.int32)
    tp_f = tiles_played.astype(np.float32)
    bp_f = bag_pre.astype(np.float32)
    sigma_bag = np.clip(30.83 + 0.9105 * bp_f - 0.00190 * bp_f * bp_f, 22.0, 95.0).astype(np.float32)
    lead_z = np.tanh(lead_pre.astype(np.float32) / sigma_bag).astype(np.float32)
    bag_after = np.where(mt_i == 0, np.maximum(bp_f - tp_f, 0.0), bp_f).astype(np.float32)
    tiles_drawn = np.where(mt_i == 0, np.minimum(bp_f, tp_f), np.where(mt_i == 1, tp_f, 0.0)).astype(np.float32)
    klv_f = klv2_leave.astype(np.float32) if klv2_leave is not None else np.zeros((n,), dtype=np.float32)

    return RuleContext(
        n=n, bag_pre=bp_f, bag_after=bag_after, lead_z=lead_z, move_type=mt_i,
        tiles_played=tp_f, tiles_drawn=tiles_drawn, is_bingo=is_bingo.astype(np.float32),
        klv2=klv_f, leave=lv_f, unseen=un_f, unseen_total=un_total,
        empty=empty, adj_tile=adj_tile, adj_vowel=adj_vowel, adj_new=adj_new,
        adj_new_vowel=adj_new_vowel, newly_placed=np_m, is_tw=is_tw, is_dw=is_dw,
        is_tl=is_tl, is_dl=is_dl, tw_reach_2_4=tw_reach_2_4, dw_reach_2_4=dw_reach_2_4,
        all_win=all_win, tw_win=tw_win, dw_win=dw_win, playable_hooks=playable_hooks,
        opp_p_fit=opp_p_fit, opp_p_pwr=opp_p_pwr, opp_exp_spot=opp_exp_spot,
        opp_exp_top2=opp_exp_top2, opp_exp_sum=opp_exp_sum,
        prem_hotspot_max=prem_hotspot_max, prem_hotspot_sum=prem_hotspot_sum,
        s_hook_prem=s_hook_prem, jqxz_prem_danger=jqxz_prem_danger,
        my_fit_cnt=my_fit_cnt, my_spot_pts=my_spot_pts, letter_outlets=letter_outlets,
    )


# ==============================================================================
# THE 18 EXTRACTED COORDINATE-FREE SCRABBLE RULES (EVERY RULE <= 15 LINES!)
# ==============================================================================

def rule_01_pool_vowel_consonant_balance(c: RuleContext) -> np.ndarray:
    """Keep consonants when the unseen pool is vowel-rich (>42%), vowels when consonant-rich."""
    un_vowel_excess = c.unseen[:, VOWEL_IDS].sum(axis=1) / c.unseen_total - 0.42
    lv_vowels = c.leave[:, VOWEL_IDS].sum(axis=1)
    lv_cons = c.leave[:, CONS_LUT > 0].sum(axis=1)
    return (c.bag_pre >= 1.0) * un_vowel_excess * (lv_cons - lv_vowels)


def rule_02_power_tile_draw_density(c: RuleContext) -> np.ndarray:
    """Turn over more tiles when the unseen bag is dense in blanks and S tiles."""
    power_density = (3.0 * c.unseen[:, BLANK_ID] + c.unseen[:, S_ID]) / c.unseen_total
    return (c.bag_pre >= 1.0) * c.tiles_drawn * (power_density + 0.14)


def rule_03_bag_phase_klv_rescaling(c: RuleContext) -> np.ndarray:
    """Boost static KLV2 leave value early (bag>35) and decay it as the bag empties."""
    early = np.clip((c.bag_pre - 35.0) / 45.0, 0.0, 1.0)
    late = np.clip((30.0 - c.bag_pre) / 30.0, 0.0, 1.0)
    peg = (c.bag_pre >= 1.0) & (c.bag_pre <= 7.0)
    return (c.bag_pre >= 1.0) * c.klv2 * (0.13 * early - 0.17 * late - 0.10 * peg - 0.03)


def rule_04_tw_lane_control(c: RuleContext) -> np.ndarray:
    """Penalize opening Triple-Word bingo lanes (with concave shock) and reward consuming TWs."""
    used_tw = (c.newly_placed & c.is_tw).sum(axis=(1, 2)).astype(np.float32)
    return -0.28 * c.tw_win - 1.20 * np.log1p(c.tw_win) + 1.25 * used_tw


def rule_05_dw_lane_and_concave_openness(c: RuleContext) -> np.ndarray:
    """Punish cracking open a tight board (concave log openness, DW lanes & playable hooks)."""
    return (
        -0.05 * c.dw_win - 0.62 * np.log1p(c.dw_win)
        - 0.025 * c.all_win - 0.65 * np.log1p(c.all_win)
        - 0.18 * c.dw_reach_2_4 - 0.45 * np.log1p(c.playable_hooks)
    )


def rule_06_direct_premium_adjacency(c: RuleContext) -> np.ndarray:
    """Avoid placing vowels or new tiles directly adjacent to or 2-4 steps from open premiums."""
    new_tw = (c.empty & c.is_tw & c.adj_new).sum(axis=(1, 2)).astype(np.float32)
    vow_tw = (c.empty & c.is_tw & c.adj_vowel).sum(axis=(1, 2)).astype(np.float32)
    vow_tl = (c.empty & c.is_tl & c.adj_vowel).sum(axis=(1, 2)).astype(np.float32)
    return -0.37 * new_tw - 0.25 * vow_tw - 0.15 * vow_tl - 0.19 * c.tw_reach_2_4


def rule_07_hypergeom_hotspot_defense(c: RuleContext) -> np.ndarray:
    """Defend against highest exact-hypergeometric expected 1-tile opponent reply hotspots."""
    return (
        -0.115 * c.prem_hotspot_max
        - 0.022 * c.prem_hotspot_sum
        - 0.048 * c.opp_exp_top2
        - 0.030 * c.opp_exp_sum
    )


def rule_08_unseen_s_and_power_hooks(c: RuleContext) -> np.ndarray:
    """Guard S-hooks and J/Q/X/Z premium hooks scaled by exact unseen opponent draw probability."""
    un_bl = c.unseen[:, BLANK_ID]
    return -0.14 * c.s_hook_prem - 0.60 * c.jqxz_prem_danger - 0.11 * un_bl * np.log1p(c.tw_win)


def rule_09_asymmetric_private_setup(c: RuleContext) -> np.ndarray:
    """Reward hooks YOU can play onto that opponent probably cannot (asymmetric setups)."""
    my_has = (c.my_fit_cnt >= 0.5).astype(np.float32)
    priv = my_has * (1.0 - c.opp_p_fit) * c.my_spot_pts
    priv_sum = priv.sum(axis=(1, 2, 3))
    priv_max = priv.reshape(c.n, -1).max(axis=1)
    asym = (my_has * c.my_spot_pts - c.opp_exp_spot).sum(axis=(1, 2, 3))
    return 0.021 * priv_sum + 0.088 * priv_max + 0.008 * asym


def rule_10_lead_adaptive_openness(c: RuleContext) -> np.ndarray:
    """Close TW/bingo lanes when leading; reverse conventional defense to keep lanes open trailing."""
    live_tw = (c.empty & c.is_tw & c.adj_tile).sum(axis=(1, 2)).astype(np.float32)
    return c.lead_z * (-0.25 * c.tw_win - 0.44 * np.log1p(c.tw_win) - 0.35 * live_tw - 0.08 * np.log1p(c.all_win))


def rule_11_lead_adaptive_bag_burn(c: RuleContext) -> np.ndarray:
    """Burn tiles & cash score over leave when leading; slow the bag & preserve leave when trailing."""
    is_place = (c.move_type == 0) & (c.bag_pre >= 1.0)
    inv_bag = 30.0 / (c.bag_pre + 10.0)
    return c.lead_z * (is_place * c.tiles_played * (0.24 + 0.29 * inv_bag) - 0.065 * (c.bag_pre >= 1.0) * c.klv2)


def rule_12_bingo_exposure_offset(c: RuleContext) -> np.ndarray:
    """Offset board-exposure overcharging when landing a 7-tile bingo."""
    return (c.bag_pre >= 1.0) * c.is_bingo


def rule_13_context_aware_exchange(c: RuleContext) -> np.ndarray:
    """Exchange poor racks more readily when late/trailing on open boards; avoid on closed boards."""
    is_exch = (c.move_type == 1).astype(np.float32)
    late = np.clip((25.0 - c.bag_pre) / 18.0, 0.0, 1.0)
    closed = np.maximum(0.0, 3.5 - np.log1p(c.all_win))
    return is_exch * (0.30 + 3.74 * late - 1.25 * closed - 0.35 * c.lead_z)


def rule_14_q_scarcity_and_late_disposal(c: RuleContext) -> np.ndarray:
    """Avoid U-less Q risk, drawing into an unseen Q without U, and scarce heavy tiles late."""
    late = np.clip((25.0 - c.bag_pre) / 18.0, 0.0, 1.0) * (c.bag_pre >= 1.0)
    q_no_u = ((c.leave[:, Q_ID] > 0.5) & (c.leave[:, U_ID] < 0.5)).astype(np.float32)
    q_u_scarcity = q_no_u / (c.unseen[:, U_ID] + 1.0)
    q_draw_risk = c.tiles_drawn * (c.unseen[:, Q_ID] / c.unseen_total) * (c.unseen[:, U_ID] < 0.5)
    scarcity = (c.leave[:, 1:] * _TILE_SCORES_F32[None, 1:] / (1.0 + c.letter_outlets)).sum(axis=1)
    pwr_cnt = c.leave[:, POWER_IDS].sum(axis=1)
    return (c.bag_pre >= 1.0) * (-3.16 * q_u_scarcity - 5.48 * q_draw_risk) - late * (0.40 * scarcity + 1.77 * pwr_cnt + 2.0 * q_no_u)


def rule_15_peg_bag_emptying_defense(c: RuleContext) -> np.ndarray:
    """When emptying the bag (bag 1..7 -> 0), heavily penalize keeping heavy or hook-stranded tiles."""
    peg_empty = ((c.bag_pre >= 1.0) & (c.bag_pre <= 7.0) & (c.bag_after == 0.0)).astype(np.float32)
    lv_pts = (c.leave * _TILE_SCORES_F32[None, :]).sum(axis=1)
    lv_sz = c.leave.sum(axis=1)
    stranded = (c.leave[:, 1:] * _TILE_SCORES_F32[None, 1:] * (c.letter_outlets < 0.5)).sum(axis=1)
    return peg_empty * (-2.50 + 1.43 * c.lead_z - 0.68 * lv_pts - 0.93 * lv_sz - 2.08 * stranded)


def rule_16_peg_stick_one_in_bag(c: RuleContext) -> np.ndarray:
    """In pre-endgame (bag 1..7), sticking 1 tile in the bag is strong ahead and bad trailing."""
    stick_1 = ((c.bag_pre >= 2.0) & (c.bag_pre <= 7.0) & (c.bag_after == 1.0)).astype(np.float32)
    return stick_1 * (0.62 + 3.30 * c.lead_z)


def rule_17_peg_lead_tempo_and_shedding(c: RuleContext) -> np.ndarray:
    """In pre-endgame (bag 1..7), shed tiles/points faster when leading instead of fishing."""
    is_peg = ((c.bag_pre >= 1.0) & (c.bag_pre <= 7.0)).astype(np.float32)
    lv_pts = (c.leave * _TILE_SCORES_F32[None, :]).sum(axis=1)
    lv_sz = c.leave.sum(axis=1)
    return is_peg * (0.91 * c.lead_z * c.tiles_played * (c.move_type == 0) - 0.26 * lv_pts - 0.24 * lv_sz)


def rule_18_endgame_out_and_stranding(c: RuleContext) -> np.ndarray:
    """At bag==0 (exact opponent rack known), favor going out, avoid own scarcity, strand opponent."""
    is_eg = (c.bag_pre == 0.0).astype(np.float32)
    go_out = ((c.leave.sum(axis=1) < 0.5) & (c.move_type == 0)).astype(np.float32)
    my_scarcity = (c.leave[:, 1:] * _TILE_SCORES_F32[None, 1:] / (1.0 + c.letter_outlets)).sum(axis=1)
    opp_stranded = (c.unseen[:, 1:] * _TILE_SCORES_F32[None, 1:] * (c.letter_outlets < 0.5)).sum(axis=1)
    return is_eg * (3.59 * go_out - 1.23 * my_scarcity + 0.39 * opp_stranded)


RULES: dict[str, Callable[[RuleContext], np.ndarray]] = {
    "r01_pool_vc": rule_01_pool_vowel_consonant_balance,
    "r02_power_draw": rule_02_power_tile_draw_density,
    "r03_bag_klv": rule_03_bag_phase_klv_rescaling,
    "r04_tw_lanes": rule_04_tw_lane_control,
    "r05_dw_openness": rule_05_dw_lane_and_concave_openness,
    "r06_direct_prem": rule_06_direct_premium_adjacency,
    "r07_hotspots": rule_07_hypergeom_hotspot_defense,
    "r08_s_pwr_hooks": rule_08_unseen_s_and_power_hooks,
    "r09_private_setup": rule_09_asymmetric_private_setup,
    "r10_lead_openness": rule_10_lead_adaptive_openness,
    "r11_lead_tempo": rule_11_lead_adaptive_bag_burn,
    "r12_bingo_offset": rule_12_bingo_exposure_offset,
    "r13_exchange": rule_13_context_aware_exchange,
    "r14_q_scarcity": rule_14_q_scarcity_and_late_disposal,
    "r15_peg_empty": rule_15_peg_bag_emptying_defense,
    "r16_peg_stick1": rule_16_peg_stick_one_in_bag,
    "r17_peg_tempo": rule_17_peg_lead_tempo_and_shedding,
    "r18_eg_stranding": rule_18_endgame_out_and_stranding,
}


def eval_rule_set(
    *,
    rule_names: list[str],
    rule_weights: list[float],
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
) -> np.ndarray:
    """Evaluate weighted sum `sum_i w_i * rule_i(ctx)` for a batch of candidate after-states."""
    ctx = build_rule_context(
        board_tiles, cross_sets, cross_scores, anchors, newly_placed,
        leave_counts, unseen_counts, lead_pre, bag_pre, move_type,
        move_score, tiles_played, is_bingo, klv2_leave=klv2_leave, bonus_types=bonus_types,
    )
    out = np.zeros((ctx.n,), dtype=np.float32)
    for name, w in zip(rule_names, rule_weights):
        if w != 0.0:
            out += float(w) * RULES[name](ctx)
    return out
