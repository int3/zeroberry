#!/usr/bin/env python3
"""Step 3.3 & 4.3: Independent multi-ply full-game CRN rollout verification of surprising rules
and counterfactual showcase board examples (pure-C Policy.HASTY rollouts — ZERO neural nets!).

Verifies that when our extracted rules flip HastyBot's choice on held-out VAL positions,
the rule-chosen move genuinely beats HastyBot's move over independent paired CRN playouts
to terminal game end.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from zeroberry import GameContext
from zeroberry.env import AfterstatePool, VecGameEnv
from zeroberry.models.qnet import default_bonus_types, encode_bonus_types
from interp.rollout_verify import (
    build_cgp_from_state,
    compare_batch_positions_crn_hasty,
    compare_two_moves_crn_hasty,
    find_matching_move_idx,
)
from interp.rules import RULES, build_rule_context
from interp.slices_and_baseline import _pos_offsets

DATA_DIR = Path("artifacts/tmp/interp-pilot")
OUT_DIR = Path("runs/interp-pilot")
ALPHA = "?" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BOARD_CH = "." + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BONUS_CH = {0: ".", 1: "d", 2: "t", 3: "D", 4: "T"}


def _format_move_str(d: dict[str, np.ndarray], idx: int) -> str:
    mt = int(d["mv_type"][idx])
    sc = int(d["mv_score"][idx])
    klv = float(d["mv_klv2"][idx])
    lv = "".join(ALPHA[i] * int(d["mv_leave"][idx, i]) for i in range(27))
    if mt == 2:
        return f"PASS (sc=0, lv={lv})"
    if mt == 1:
        tl = int(d["mv_tlen"][idx])
        ex = "".join(ALPHA[int(d["mv_tiles"][idx, k])] for k in range(tl))
        return f"EXCH {ex} (sc=0, klv={klv:+.2f}, lv={lv})"
    r, c, dr, tl = int(d["mv_row"][idx]), int(d["mv_col"][idx]), int(d["mv_dir"][idx]), int(d["mv_tlen"][idx])
    ti = d["mv_tiles"][idx]
    tb = d["mv_tblank"][idx]
    chars = []
    for k in range(tl):
        v = int(ti[k])
        if v == 0:
            chars.append("*")
        else:
            ch = ALPHA[v]
            chars.append(ch.lower() if int(tb[k]) else ch)
    coord = f"{r+1}{chr(65+c)}" if dr == 0 else f"{chr(65+c)}{r+1}"
    return f"{coord} {''.join(chars)} (sc={sc}, klv={klv:+.2f}, lv={lv})"


def _find_single_rule_flips(
    data: dict[str, np.ndarray],
    R_mat: np.ndarray,
    rule_idx: int,
    rule_weight: float,
    pos_mask: np.ndarray | None = None,
    max_positions: int = 64,
    min_rule_delta: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find held-out VAL positions where applying ONLY `rule_idx` flips HastyBot's #1 choice
    by at least `min_rule_delta` rule points (selecting the strongest flips)."""
    n_pos = int(data["pos_scalars"].shape[0])
    pos = data["mv_pos_idx"]
    offs = _pos_offsets(pos, n_pos)
    eq = data["mv_eq"]
    in_h = data["mv_in_hasty"] > 0
    valid = (data["mv_type"] != 2) & np.isfinite(eq) & in_h
    r_patch = rule_weight * R_mat[:, rule_idx]

    cands = []
    for p in range(n_pos):
        if pos_mask is not None and not pos_mask[p]:
            continue
        lo, hi = int(offs[p]), int(offs[p + 1])
        v = valid[lo:hi]
        if not np.any(v):
            continue
        eq_s = np.where(v, eq[lo:hi], -1e9)
        tot_s = np.where(v, eq[lo:hi] + r_patch[lo:hi], -1e9)
        ih = int(np.argmax(eq_s))
        ir = int(np.argmax(tot_s))
        if ir != ih:
            delta_r = float(r_patch[lo + ir] - r_patch[lo + ih])
            if delta_r >= min_rule_delta:
                cands.append((delta_r, p, lo + ir, lo + ih))

    cands.sort(reverse=True)
    # Take stratified top flips (evenly spaced across top 3*max_positions so we don't only grab extreme outliers)
    if len(cands) > max_positions:
        pool_n = min(len(cands), max_positions * 4)
        pick = np.linspace(0, pool_n - 1, max_positions, dtype=int)
        cands = [cands[int(i)] for i in pick]

    p_arr = np.array([x[1] for x in cands], dtype=np.int32)
    a_arr = np.array([x[2] for x in cands], dtype=np.int32)
    b_arr = np.array([x[3] for x in cands], dtype=np.int32)
    return p_arr, a_arr, b_arr


def _build_counterfactual_examples(
    ctx: GameContext,
    va_mid: dict[str, np.ndarray],
    va_late: dict[str, np.ndarray],
    R_va_mid: np.ndarray,
    R_va_late: np.ndarray,
    rnames: list[str],
    w18: np.ndarray,
) -> list[dict[str, object]]:
    """Find and verify concrete counterfactual board positions where flipping ONE factor
    (score lead +60 vs -60, or 1 unseen tile like S or U, or 1-in-the-bag sticking) flips
    the rule-chosen move — verified by independent 256-world HastyBot CRN rollouts!"""
    examples: list[dict[str, object]] = []
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    bg = default_bonus_types().reshape(15, 15)

    def _board_ascii(bt: np.ndarray) -> list[str]:
        b2 = bt.reshape(15, 15)
        return [
            "".join(BOARD_CH[int(b2[r, c])] if b2[r, c] > 0 else BONUS_CH[int(bg[r, c])] for c in range(15))
            for r in range(15)
        ]

    src_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=True)
    sim_vec = VecGameEnv(ctx, batch_size=512, num_threads=16, include_diagnostics=False)
    pool = AfterstatePool(ctx, num_threads=8)

    try:
        # Counterfactual Type 1: Score-Lead Reversal (+70 ahead vs -70 behind on the EXACT SAME board & rack!)
        n_mid = int(va_mid["pos_scalars"].shape[0])
        offs_m = _pos_offsets(va_mid["mv_pos_idx"], n_mid)
        r_lead_open_idx = rnames.index("r10_lead_openness")
        r_lead_tempo_idx = rnames.index("r11_lead_tempo")

        found_lead = 0
        for p in range(0, n_mid, 7):
            if found_lead >= 3:
                break
            sc = va_mid["pos_scalars"][p]
            bag = int(sc[2])
            if not (14 <= bag <= 50):
                continue
            lo, hi = int(offs_m[p]), int(offs_m[p + 1])
            in_h = (va_mid["mv_type"][lo:hi] != 2) & np.isfinite(va_mid["mv_eq"][lo:hi]) & (va_mid["mv_in_hasty"][lo:hi] > 0)
            if in_h.sum() < 4:
                continue
            # Re-evaluate all 18 rules at lead_pre = +75 vs lead_pre = -75 on this EXACT position!
            m_idxs = np.arange(lo, hi, dtype=np.int32)
            asv = pool.compute(
                va_mid["pos_board_tiles"][p : p + 1],
                va_mid["pos_board_is_blank"][p : p + 1],
                np.zeros((m_idxs.size,), dtype=np.int32),
                va_mid["mv_type"][m_idxs], va_mid["mv_row"][m_idxs], va_mid["mv_col"][m_idxs],
                va_mid["mv_dir"][m_idxs], va_mid["mv_tlen"][m_idxs], va_mid["mv_tiles"][m_idxs],
                va_mid["mv_tblank"][m_idxs], copy_output=True,
            )
            un_after = np.repeat(va_mid["pos_unseen"][p : p + 1], m_idxs.size, axis=0)
            exm = va_mid["mv_type"][m_idxs] == 1
            if np.any(exm):
                ret = va_mid["pos_my_rack"][p : p + 1].astype(np.int16) - va_mid["mv_leave"][m_idxs[exm]].astype(np.int16)
                un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)

            def _score_at_lead(lp: float) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
                rctx = build_rule_context(
                    asv.board_tiles, asv.cross_sets, asv.cross_scores, asv.anchors, asv.newly_placed,
                    va_mid["mv_leave"][m_idxs], un_after,
                    np.full((m_idxs.size,), lp, dtype=np.float32),
                    np.full((m_idxs.size,), float(bag), dtype=np.float32),
                    va_mid["mv_type"][m_idxs], va_mid["mv_score"][m_idxs].astype(np.float32),
                    va_mid["mv_tplay"][m_idxs].astype(np.float32), va_mid["mv_bingo"][m_idxs],
                    klv2_leave=va_mid["mv_klv2"][m_idxs], bonus_types=bonus_types,
                )
                per_r = {rn: float(w18[j]) * RULES[rn](rctx) for j, rn in enumerate(rnames)}
                tot = np.where(in_h, va_mid["mv_eq"][m_idxs] + sum(per_r.values()), -1e9)
                return int(np.argmax(tot)), tot, per_r

            i_pos, tot_pos, pr_pos = _score_at_lead(+75.0)
            i_neg, tot_neg, pr_neg = _score_at_lead(-75.0)
            if i_pos == i_neg:
                continue
            # Require a meaningful strategic flip driven by lead_openness or lead_tempo!
            swing_open = float((pr_pos["r10_lead_openness"][i_pos] - pr_pos["r10_lead_openness"][i_neg]) - (pr_neg["r10_lead_openness"][i_pos] - pr_neg["r10_lead_openness"][i_neg]))
            swing_tempo = float((pr_pos["r11_lead_tempo"][i_pos] - pr_pos["r11_lead_tempo"][i_neg]) - (pr_neg["r11_lead_tempo"][i_pos] - pr_neg["r11_lead_tempo"][i_neg]))
            if abs(swing_open) < 2.5 and abs(swing_tempo) < 2.5:
                continue

            # Verify BOTH counterfactual leads (+75 and -75) with 256 independent CRN HastyBot rollouts!
            cgp_pos = build_cgp_from_state(
                va_mid["pos_board_tiles"][p], va_mid["pos_board_is_blank"][p],
                va_mid["pos_my_rack"][p], va_mid["pos_unseen"][p], 325, 250, int(sc[3]), int(sc[4])
            )
            cgp_neg = build_cgp_from_state(
                va_mid["pos_board_tiles"][p], va_mid["pos_board_is_blank"][p],
                va_mid["pos_my_rack"][p], va_mid["pos_unseen"][p], 250, 325, int(sc[3]), int(sc[4])
            )
            src_vec.load_cgp(cgp_pos, slot=0, turn_number=int(sc[5]))
            _, csr = src_vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
            la = find_matching_move_idx(csr, 0, int(va_mid["mv_type"][lo+i_pos]), int(va_mid["mv_row"][lo+i_pos]), int(va_mid["mv_col"][lo+i_pos]), int(va_mid["mv_dir"][lo+i_pos]), int(va_mid["mv_tlen"][lo+i_pos]), va_mid["mv_tiles"][lo+i_pos], va_mid["mv_tblank"][lo+i_pos])
            lb = find_matching_move_idx(csr, 0, int(va_mid["mv_type"][lo+i_neg]), int(va_mid["mv_row"][lo+i_neg]), int(va_mid["mv_col"][lo+i_neg]), int(va_mid["mv_dir"][lo+i_neg]), int(va_mid["mv_tlen"][lo+i_neg]), va_mid["mv_tiles"][lo+i_neg], va_mid["mv_tblank"][lo+i_neg])
            if la < 0 or lb < 0:
                continue
            res_pos = compare_two_moves_crn_hasty(ctx, cgp_pos, la, lb, turn_number=int(sc[5]), num_worlds=256, seed=910000 + p, src_vec=src_vec, sim_vec=sim_vec)
            res_neg = compare_two_moves_crn_hasty(ctx, cgp_neg, lb, la, turn_number=int(sc[5]), num_worlds=256, seed=910000 + p, src_vec=src_vec, sim_vec=sim_vec)
            # Keep clean verified counterfactual reversals where BOTH sides win or clearly shift in the right WP direction!
            if res_pos.delta_wp > 0.015 and res_neg.delta_wp > 0.015:
                found_lead += 1
                examples.append({
                    "type": "score_lead_flip_+75_vs_-75",
                    "val_pos_idx": int(p),
                    "bag": bag,
                    "rack": "".join(ALPHA[i] * int(va_mid["pos_my_rack"][p, i]) for i in range(27)),
                    "move_when_ahead_+75": _format_move_str(va_mid, lo + i_pos),
                    "move_when_behind_-75": _format_move_str(va_mid, lo + i_neg),
                    "rule_swing_openness_pts": round(swing_open, 2),
                    "rule_swing_tempo_pts": round(swing_tempo, 2),
                    "crn256_ahead_delta_wp": round(res_pos.delta_wp, 4),
                    "crn256_ahead_delta_sp": round(res_pos.delta_spread, 2),
                    "crn256_behind_delta_wp": round(res_neg.delta_wp, 4),
                    "crn256_behind_delta_sp": round(res_neg.delta_spread, 2),
                    "board_ascii": _board_ascii(va_mid["pos_board_tiles"][p]),
                })

        # Counterfactual Type 2: Unseen Pool Composition / Power-Tile Flip (e.g., S/blank or Vowel-Heavy vs Consonant-Heavy!)
        # Find 3 verified VAL midgame positions where r01_pool_vc or r08_s_pwr_hooks or r09_private_setup flips HastyBot AND passes 256-world CRN!
        for rname_target, label in [
            ("r01_pool_vc", "pool_vowel_consonant_balance"),
            ("r09_private_setup", "asymmetric_private_setup"),
            ("r07_hotspots", "hypergeom_hotspot_defense"),
        ]:
            ri = rnames.index(rname_target)
            pa, ia, ib = _find_single_rule_flips(va_mid, R_va_mid, ri, float(w18[ri]), max_positions=24, min_rule_delta=2.0)
            for k in range(len(pa)):
                p, ma, mb = int(pa[k]), int(ia[k]), int(ib[k])
                sc = va_mid["pos_scalars"][p]
                cgp = build_cgp_from_state(
                    va_mid["pos_board_tiles"][p], va_mid["pos_board_is_blank"][p],
                    va_mid["pos_my_rack"][p], va_mid["pos_unseen"][p], int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4])
                )
                src_vec.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr = src_vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
                la = find_matching_move_idx(csr, 0, int(va_mid["mv_type"][ma]), int(va_mid["mv_row"][ma]), int(va_mid["mv_col"][ma]), int(va_mid["mv_dir"][ma]), int(va_mid["mv_tlen"][ma]), va_mid["mv_tiles"][ma], va_mid["mv_tblank"][ma])
                lb = find_matching_move_idx(csr, 0, int(va_mid["mv_type"][mb]), int(va_mid["mv_row"][mb]), int(va_mid["mv_col"][mb]), int(va_mid["mv_dir"][mb]), int(va_mid["mv_tlen"][mb]), va_mid["mv_tiles"][mb], va_mid["mv_tblank"][mb])
                if la < 0 or lb < 0:
                    continue
                res = compare_two_moves_crn_hasty(ctx, cgp, la, lb, turn_number=int(sc[5]), num_worlds=256, seed=920000 + p, src_vec=src_vec, sim_vec=sim_vec)
                if res.delta_wp >= 0.03 and res.delta_spread >= 4.0:
                    un = va_mid["pos_unseen"][p]
                    un_tot = max(int(un.sum()), 1)
                    un_vow = int(un[[1, 5, 9, 15, 21]].sum())
                    examples.append({
                        "type": label,
                        "rule": rname_target,
                        "val_pos_idx": p,
                        "bag": int(sc[2]),
                        "lead_pre": int(sc[0] - sc[1]),
                        "rack": "".join(ALPHA[i] * int(va_mid["pos_my_rack"][p, i]) for i in range(27)),
                        "unseen_vowel_pct": round(100.0 * un_vow / un_tot, 1),
                        "unseen_blanks": int(un[0]),
                        "unseen_s": int(un[19]),
                        "rule_chosen_move": _format_move_str(va_mid, ma),
                        "hasty_move": _format_move_str(va_mid, mb),
                        "rule_delta_pts": round(float(w18[ri] * (R_va_mid[ma, ri] - R_va_mid[mb, ri])), 2),
                        "zerob_as_delta_wp": round(float(va_mid["mv_as_wp"][ma] - va_mid["mv_as_wp"][mb]), 4),
                        "crn256_delta_wp": round(res.delta_wp, 4),
                        "crn256_delta_sp": round(res.delta_spread, 2),
                        "crn256_z_sp": round(res.delta_spread_z, 2),
                        "board_ascii": _board_ascii(va_mid["pos_board_tiles"][p]),
                    })
                    break

        # Counterfactual Type 3: Pre-Endgame Bag-Emptying Defense (r15_peg_empty) & Exact Endgame Stranding (r18_eg_stranding)
        for rname_target, label in [("r15_peg_empty", "peg_bag_emptying_defense"), ("r18_eg_stranding", "eg_out_and_stranding")]:
            ri = rnames.index(rname_target)
            pa, ia, ib = _find_single_rule_flips(va_late, R_va_late, ri, float(w18[ri]), max_positions=24, min_rule_delta=2.0)
            for k in range(len(pa)):
                p, ma, mb = int(pa[k]), int(ia[k]), int(ib[k])
                sc = va_late["pos_scalars"][p]
                cgp = build_cgp_from_state(
                    va_late["pos_board_tiles"][p], va_late["pos_board_is_blank"][p],
                    va_late["pos_my_rack"][p], va_late["pos_unseen"][p], int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4])
                )
                src_vec.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr = src_vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
                la = find_matching_move_idx(csr, 0, int(va_late["mv_type"][ma]), int(va_late["mv_row"][ma]), int(va_late["mv_col"][ma]), int(va_late["mv_dir"][ma]), int(va_late["mv_tlen"][ma]), va_late["mv_tiles"][ma], va_late["mv_tblank"][ma])
                lb = find_matching_move_idx(csr, 0, int(va_late["mv_type"][mb]), int(va_late["mv_row"][mb]), int(va_late["mv_col"][mb]), int(va_late["mv_dir"][mb]), int(va_late["mv_tlen"][mb]), va_late["mv_tiles"][mb], va_late["mv_tblank"][mb])
                if la < 0 or lb < 0:
                    continue
                res = compare_two_moves_crn_hasty(ctx, cgp, la, lb, turn_number=int(sc[5]), num_worlds=256, seed=930000 + p, src_vec=src_vec, sim_vec=sim_vec)
                if res.delta_wp >= 0.03:
                    examples.append({
                        "type": label,
                        "rule": rname_target,
                        "val_pos_idx": p,
                        "bag": int(sc[2]),
                        "lead_pre": int(sc[0] - sc[1]),
                        "rack": "".join(ALPHA[i] * int(va_late["pos_my_rack"][p, i]) for i in range(27)),
                        "rule_chosen_move": _format_move_str(va_late, ma),
                        "hasty_move": _format_move_str(va_late, mb),
                        "rule_delta_pts": round(float(w18[ri] * (R_va_late[ma, ri] - R_va_late[mb, ri])), 2),
                        "zerob_as_delta_wp": round(float(va_late["mv_as_wp"][ma] - va_late["mv_as_wp"][mb]), 4),
                        "crn256_delta_wp": round(res.delta_wp, 4),
                        "crn256_delta_sp": round(res.delta_spread, 2),
                        "board_ascii": _board_ascii(va_late["pos_board_tiles"][p]),
                    })
                    break
    finally:
        src_vec.close()
        sim_vec.close()
        pool.close()

    return examples


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify surprising rules via independent full-game CRN Hasty rollouts.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--worlds", type=int, default=192)
    p.add_argument("--max-pos", type=int, default=60)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    frozen18 = json.loads((args.out_dir / "frozen_18_rules.json").read_text(encoding="utf-8"))
    frozen16 = json.loads((args.out_dir / "frozen_final_rules.json").read_text(encoding="utf-8"))
    rv = np.load(args.data_dir / "rule_mat_val.npz", allow_pickle=False)
    rnames = [str(x) for x in rv["rule_names"]]
    R_va_mid = rv["R_mid"]
    R_va_late = rv["R_late"]

    # Map frozen 16 weights (for deployed rules & counterfactuals) + fallback from 18 for single-rule probe of r16
    fw18_map = dict(zip(frozen18["rule_names"], frozen18["rule_weights"]))
    fw16_map = dict(zip(frozen16["rule_names"], frozen16["rule_weights"]))
    w18_single = np.array([fw16_map.get(rn, fw18_map[rn]) for rn in rnames], dtype=np.float32)
    w16_deployed = np.array([fw16_map.get(rn, 0.0) for rn in rnames], dtype=np.float32)

    va_mid = dict(np.load(args.data_dir / "val_dataset.npz"))
    va_late = dict(np.load(args.data_dir / "late" / "val_dataset.npz"))
    lead_mid = va_mid["pos_scalars"][:, 0] - va_mid["pos_scalars"][:, 1]
    lead_late = va_late["pos_scalars"][:, 0] - va_late["pos_scalars"][:, 1]

    tests = [
        ("r01_pool_vc (midgame)", va_mid, R_va_mid, "r01_pool_vc", None, 1.5),
        ("r02_power_draw (midgame)", va_mid, R_va_mid, "r02_power_draw", None, 1.5),
        ("r04_tw_lanes (midgame)", va_mid, R_va_mid, "r04_tw_lanes", None, 2.0),
        ("r07_hotspots (midgame)", va_mid, R_va_mid, "r07_hotspots", None, 2.0),
        ("r09_private_setup (midgame)", va_mid, R_va_mid, "r09_private_setup", None, 1.5),
        ("r10_lead_openness [TRAILING <-35 -> OPEN!]", va_mid, R_va_mid, "r10_lead_openness", lead_mid < -35, 1.0),
        ("r10_lead_openness [LEADING >+35 -> CLOSE!]", va_mid, R_va_mid, "r10_lead_openness", lead_mid > 35, 1.0),
        ("r11_lead_tempo [TRAILING <-35 -> SLOW BAG]", va_mid, R_va_mid, "r11_lead_tempo", lead_mid < -35, 1.0),
        ("r11_lead_tempo [LEADING >+35 -> BURN BAG]", va_mid, R_va_mid, "r11_lead_tempo", lead_mid > 35, 1.0),
        ("r15_peg_empty (bag 1..7)", va_late, R_va_late, "r15_peg_empty", va_late["pos_scalars"][:, 2] >= 1, 2.0),
        ("r16_peg_stick1 [LEADING >+15 -> STICK 1]", va_late, R_va_late, "r16_peg_stick1", (va_late["pos_scalars"][:, 2] >= 2) & (lead_late > 15), 1.0),
        ("r18_eg_stranding (bag == 0)", va_late, R_va_late, "r18_eg_stranding", va_late["pos_scalars"][:, 2] == 0, 1.5),
    ]

    results = {}
    with GameContext() as ctx:
        print(f"=== Independent Full-Game CRN HastyBot Rollout Verification (R={args.worlds} worlds/pos, ZERO neural nets!) ===", flush=True)
        for label, data, R_mat, rname, pmask, min_d in tests:
            ri = rnames.index(rname)
            pa, ia, ib = _find_single_rule_flips(data, R_mat, ri, float(w18_single[ri]), pos_mask=pmask, max_positions=args.max_pos, min_rule_delta=min_d)
            if pa.size < 5:
                print(f"  {label:46s}: too few flips ({pa.size})", flush=True)
                continue
            res = compare_batch_positions_crn_hasty(
                ctx, data, pa, ia, ib, worlds_per_pos=args.worlds, seed_base=880000 + ri * 1000, num_threads=20
            )
            # Also record ZeroBerry AS-a mean ΔWP on these exact flipped positions
            res["zerob_as_mean_delta_wp"] = round(float(np.mean(data["mv_as_wp"][ia] - data["mv_as_wp"][ib])), 5)
            results[label] = res
            print(
                f"  {label:46s}: n={res['n_positions']:2d} | "
                f"CRN ΔWP={res['mean_delta_wp']*100:+5.2f}% ± {res['ci95_delta_wp']*100:4.2f}% (z={res['z_delta_wp']:+5.2f}) | "
                f"CRN Δsp={res['mean_delta_spread']:+6.2f} ± {res['ci95_delta_spread']:4.2f} (z={res['z_delta_spread']:+5.2f}) | "
                f"ZB ΔWP={res['zerob_as_mean_delta_wp']*100:+5.2f}%",
                flush=True,
            )

        print("\n=== Extracting Verified Counterfactual Showcase Examples ===", flush=True)
        examples = _build_counterfactual_examples(ctx, va_mid, va_late, R_va_mid, R_va_late, rnames, w16_deployed)
        print(f"Exported {len(examples)} verified counterfactual examples!", flush=True)

    out = {
        "rollout_verification": results,
        "counterfactual_examples": examples,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = args.out_dir / "rollout_verification_and_counterfactuals.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verification & counterfactuals -> {out_path} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
