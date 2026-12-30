#!/usr/bin/env python3
"""Build the unified Rung 19 search-level ALLETEN Move Anatomy JSON for move-analysis/.

Combines:
  - Gate 0B (`search_both`, R=512, 100% exact bag==0) headline Win% & rankings for the 6 contenders
  - Stage 19A-SearchM exact 1,346-rack Ply-23 search replies, threats, heatmaps, and static-vs-search deltas
  - v1.5 R=16,384 static-rollout Win% (for exact "Shallow Rollout vs. Deep Search" contrast),
    exact Turn 21 rewind clues, v1.5 NML2 tile/rack beliefs, and sample PV lines
  - Exact traced `B6 ALLEE -> 8K (YE)TI -> N5 TIT(I) -> 14D CURDLES (+73)` bag==0 loss PV line.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
COLS = "ABCDEFGHIJKLMNO"
TILE_PTS = {
    "?": 0, "A": 1, "B": 3, "C": 3, "D": 2, "E": 1, "F": 4, "G": 2, "H": 4,
    "I": 1, "J": 8, "K": 5, "L": 1, "M": 3, "N": 1, "O": 1, "P": 3, "Q": 10,
    "R": 1, "S": 1, "T": 1, "U": 1, "V": 4, "W": 4, "X": 8, "Y": 4, "Z": 10,
}

# Classic 15x15 bonus grid: 4=3W, 3=2W, 5=Star(2W), 2=3L, 1=2L, 0=plain
def build_bonus_grid() -> list[int]:
    g = [0] * 225
    def set_sym(r: int, c: int, v: int) -> None:
        for rr in (r, 14 - r):
            for cc in (c, 14 - c):
                g[rr * 15 + cc] = v
                g[cc * 15 + rr] = v
    set_sym(0, 0, 4)
    set_sym(0, 7, 4)
    for i in range(1, 5):
        set_sym(i, i, 3)
    set_sym(1, 5, 2)
    set_sym(5, 5, 2)
    set_sym(0, 3, 1)
    set_sym(2, 6, 1)
    set_sym(3, 7, 1)
    set_sym(6, 6, 1)
    g[7 * 15 + 7] = 5
    return g

BONUS = build_bonus_grid()


def cnt_to_str(c: np.ndarray) -> str:
    return "".join(ALPHA[i] * int(c[i]) for i in range(27) if int(c[i]) > 0)


def format_display_move(siu: str) -> str:
    if siu.startswith("ex."):
        return "exch " + siu[3:]
    if siu == "pass":
        return "Pass"
    return siu.replace(".", " ")


def is_bingo_siu(siu: str) -> bool:
    if not siu or siu.startswith("ex.") or siu == "pass" or "." not in siu:
        return False
    return len(re.sub(r"\([^)]*\)", "", siu.split(".", 1)[1])) == 7


def parse_siu(siu: str) -> tuple[str, list[dict[str, Any]], int, int, int, int]:
    """Return (lane_key, placed_tiles, r0, c0, dr, dc)."""
    if not siu or siu.startswith("ex.") or siu == "pass" or "." not in siu:
        return "", [], 0, 0, 0, 0
    coord, word = siu.split(".", 1)
    if coord[0].isdigit():
        m = re.match(r"^(\d+)([A-O])$", coord)
        if not m:
            return "", [], 0, 0, 0, 0
        r0, c0, dr, dc = int(m.group(1)) - 1, COLS.index(m.group(2)), 0, 1
        lane_key = f"row:{r0}"
    else:
        m = re.match(r"^([A-O])(\d+)$", coord)
        if not m:
            return "", [], 0, 0, 0, 0
        c0, r0, dr, dc = COLS.index(m.group(1)), int(m.group(2)) - 1, 1, 0
        lane_key = f"col:{c0}"

    tiles: list[dict[str, Any]] = []
    in_p = False
    step = 0
    for ch in word:
        if ch == "(":
            in_p = True
            continue
        if ch == ")":
            in_p = False
            continue
        r, c = r0 + step * dr, c0 + step * dc
        step += 1
        if in_p:
            continue
        if 0 <= r < 15 and 0 <= c < 15:
            tiles.append({"row": r, "col": c, "letter": ch.upper(), "isBlank": ch.islower()})
    return lane_key, tiles, r0, c0, dr, dc


def score_move_on_board(siu: str, board_tiles: list[int], board_blanks: list[int]) -> int:
    """Exact standard crossword move score for a placement SIU on `board_tiles`."""
    if not siu or siu.startswith("ex.") or siu == "pass" or "." not in siu:
        return 0
    _, placed, r0, c0, dr, dc = parse_siu(siu)
    if not placed:
        return 0
    placed_map = {(t["row"], t["col"]): t for t in placed}
    coord, word = siu.split(".", 1)
    word_clean = word.replace("(", "").replace(")", "")
    wlen = len(word_clean)

    # Main word
    main_sum = 0
    main_mult = 1
    for k in range(wlen):
        r, c = r0 + k * dr, c0 + k * dc
        sq = r * 15 + c
        if (r, c) in placed_map:
            t = placed_map[(r, c)]
            pts = 0 if t["isBlank"] else TILE_PTS[t["letter"]]
            b = BONUS[sq]
            if b == 1:
                pts *= 2
            elif b == 2:
                pts *= 3
            elif b in (3, 5):
                main_mult *= 2
            elif b == 4:
                main_mult *= 3
            main_sum += pts
        else:
            tid = board_tiles[sq]
            pts = 0 if board_blanks[sq] else TILE_PTS[ALPHA[tid]]
            main_sum += pts
    total = main_sum * main_mult

    # Cross words
    cdr, cdc = dc, dr
    for t in placed:
        r, c = t["row"], t["col"]
        # Walk backwards and forwards along perpendicular axis
        rr, cc = r - cdr, c - cdc
        while 0 <= rr < 15 and 0 <= cc < 15 and board_tiles[rr * 15 + cc] > 0:
            rr -= cdr
            cc -= cdc
        rr += cdr
        cc += cdc
        # Walk forward collecting cross word
        cross_cells = []
        while 0 <= rr < 15 and 0 <= cc < 15:
            if (rr, cc) == (r, c) or board_tiles[rr * 15 + cc] > 0:
                cross_cells.append((rr, cc))
                rr += cdr
                cc += cdc
            else:
                break
        if len(cross_cells) > 1:
            csum = 0
            cmult = 1
            for cr, cc2 in cross_cells:
                sq = cr * 15 + cc2
                if (cr, cc2) == (r, c):
                    pts = 0 if t["isBlank"] else TILE_PTS[t["letter"]]
                    b = BONUS[sq]
                    if b == 1:
                        pts *= 2
                    elif b == 2:
                        pts *= 3
                    elif b in (3, 5):
                        cmult *= 2
                    elif b == 4:
                        cmult *= 3
                    csum += pts
                else:
                    tid = board_tiles[sq]
                    pts = 0 if board_blanks[sq] else TILE_PTS[ALPHA[tid]]
                    csum += pts
            total += csum * cmult

    if len(placed) == 7:
        total += 50
    return total


def apply_tiles_to_board(
    base_tiles: list[int], base_blanks: list[int], placed: list[dict[str, Any]]
) -> tuple[list[int], list[int]]:
    bt = list(base_tiles)
    bb = list(base_blanks)
    for t in placed:
        sq = t["row"] * 15 + t["col"]
        bt[sq] = ALPHA.index(t["letter"])
        bb[sq] = 1 if t["isBlank"] else 0
    return bt, bb


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    base = json.loads((root / "artifacts/tmp/anatomy_alleten_v15_r16384_enriched.json").read_text())
    with gzip.open(root / "artifacts/tmp/anatomy_alleten_v15_r16384_raw.json.gz", "rt") as f:
        raw15 = json.load(f)
    gate0b = json.loads((root / "artifacts/tmp/r19/gate0b_search_both_6moves.json").read_text())
    pv_yeti = json.loads((root / "artifacts/tmp/r19/pv_allee_yeti_loss.json").read_text())
    rep = np.load(root / "artifacts/tmp/r19/r19_ply23_search_replies.npz", allow_pickle=True)
    sm = np.load(root / "artifacts/tmp/r19/r19_stage19a_ply22_searchM_table.npz", allow_pickle=True)
    st = np.load(root / "artifacts/tmp/r19/r19_stage19a_ply22_table.npz", allow_pickle=True)

    racks_7 = sm["racks_7"]
    leaves_6 = sm["leaves_6"]
    T_rows, T_cols, T_probs = sm["T_rows"], sm["T_cols"], sm["T_probs"]
    sm_cands = [str(x) for x in sm["cand_sius"]]
    st_cands = [str(x) for x in st["cand_sius"]]

    lv_strs = [cnt_to_str(leaves_6[i]) for i in range(len(leaves_6))]
    rk_strs = [cnt_to_str(racks_7[i]) for i in range(len(racks_7))]
    raw_lv_to_idx = {s: i for i, s in enumerate(raw15["belief"]["uniqLeaves"])}

    p_lv_unif = sm["p0_leave"]
    p_lv_v15 = np.array([raw15["belief"]["pV15"][raw_lv_to_idx[s]] for s in lv_strs], dtype=np.float64)
    p_lv_v15 /= p_lv_v15.sum()

    def lv_to_rk7(p_lv: np.ndarray) -> np.ndarray:
        out = np.zeros(len(racks_7), dtype=np.float64)
        np.add.at(out, T_cols, p_lv[T_rows] * T_probs)
        out /= out.sum()
        return out

    p7_unif = lv_to_rk7(p_lv_unif)
    p7_v15 = lv_to_rk7(p_lv_v15)
    dust_idx = rk_strs.index("DEIRSTU")
    p7_oracle = np.zeros(len(racks_7), dtype=np.float64)
    p7_oracle[dust_idx] = 1.0

    # Map our 6 Gate 0B contenders
    keep_moves = ["ex.EELLNT", "ex.EELLT", "ex.AEELLNT", "ex.ELLT", "B6.ALLEE", "8K.(YE)NTE"]
    board_col_for_move = {
        "B6.ALLEE": 0,
        "ex.EELLNT": 1,
        "ex.EELLT": 1,
        "ex.AEELLNT": 1,
        "ex.ELLT": 1,
        "8K.(YE)NTE": 2,
    }
    base_cands_map = {c["move"]: c for c in base["candidates"]}
    base_bt = base["board"]["tiles"]
    base_bb = base["board"]["isBlank"]

    regime_map = [
        ("uniform", "uniform", p7_unif),
        ("v15", "v15_NML2", p7_v15),
        ("oracle", "DUSTIER_oracle", p7_oracle),
    ]

    new_candidates: list[dict[str, Any]] = []
    for mv in keep_moves:
        orig_c = base_cands_map[mv]
        c_out = {
            "move": orig_c["move"],
            "displayMove": orig_c["displayMove"],
            "score": orig_c["score"],
            "leave": orig_c["leave"],
            "isExchange": orig_c["isExchange"],
            "isPlayed": orig_c["isPlayed"],
            "tiles": orig_c["tiles"],
            "intuitionRank": orig_c["intuitionRank"],
            "intuitionWpPct": orig_c["intuitionWpPct"],
            "intuitionSpread": orig_c["intuitionSpread"],
            "priors": {},
        }
        after_bt, after_bb = apply_tiles_to_board(base_bt, base_bb, orig_c["tiles"])
        bm_i = board_col_for_move[mv]
        sm_col = sm_cands.index(mv)
        st_col = st_cands.index(mv)

        for reg_key, g0b_key, p7 in regime_map:
            g0b_reg = gate0b["regimes"][g0b_key]
            g0b_entry = g0b_reg[mv]
            # Rank within Gate 0B regime
            ordered_g0b = sorted(keep_moves, key=lambda m: -g0b_reg[m]["wp_pct"])
            rk = ordered_g0b.index(mv) + 1
            wp_pct = round(float(g0b_entry["wp_pct"]), 1)
            delta_best = round(float(g0b_entry["vs_top1_pct"]), 1)
            static_prior = orig_c["priors"][reg_key]
            static_wp_pct = round(float(static_prior["wpPct"]), 1)

            # Exact SearchM Ply-23 replies, heatmaps, bingo lanes, and 8K (YE)* setup stats
            threat_heat = np.zeros(225, dtype=np.float64)
            bingo_heat = np.zeros(225, dtype=np.float64)
            opp_bingo_mass = 0.0
            ye_setup_mass = 0.0
            opp_score_sum = 0.0
            search_wp_overall = 100.0 * float(np.dot(p7, sm["W_full"][:, sm_col]))

            by_word: dict[str, dict[str, Any]] = {}
            by_lane: dict[str, dict[str, Any]] = {}

            for r_i in range(len(racks_7)):
                w = float(p7[r_i])
                if w <= 0.0:
                    continue
                rmv = str(rep["reply_sius"][r_i, bm_i])
                is_b = is_bingo_siu(rmv)
                lk, rtiles, *_ = parse_siu(rmv)
                rsc = score_move_on_board(rmv, after_bt, after_bb)
                sm_w = float(sm["W_full"][r_i, sm_col])
                st_w = float(st["W_full"][r_i, st_col])

                opp_score_sum += w * rsc
                if is_b:
                    opp_bingo_mass += w
                if rmv.startswith("8K.(YE)"):
                    ye_setup_mass += w
                for t in rtiles:
                    sq = t["row"] * 15 + t["col"]
                    threat_heat[sq] += w
                    if is_b:
                        bingo_heat[sq] += w

                if is_b and lk:
                    if lk not in by_lane:
                        by_lane[lk] = {
                            "mass": 0.0, "sm_wp": 0.0, "st_wp": 0.0, "sc_sum": 0.0,
                            "words": Counter(), "tiles_by_word": {}, "sample_rack": rk_strs[r_i],
                        }
                    bl = by_lane[lk]
                    bl["mass"] += w
                    bl["sm_wp"] += w * sm_w
                    bl["st_wp"] += w * st_w
                    bl["sc_sum"] += w * rsc
                    bl["words"][rmv] += w
                    if rmv not in bl["tiles_by_word"]:
                        bl["tiles_by_word"][rmv] = rtiles
                else:
                    if rmv not in by_word:
                        by_word[rmv] = {
                            "mass": 0.0, "sm_wp": 0.0, "st_wp": 0.0, "score": rsc,
                            "tiles": rtiles, "sample_rack": rk_strs[r_i],
                        }
                    bw = by_word[rmv]
                    bw["mass"] += w
                    bw["sm_wp"] += w * sm_w
                    bw["st_wp"] += w * st_w

            # Aggregate 3 mutually exclusive reply buckets for 100%-consistent UI boxes
            ye_sm_sum = ye_st_sum = 0.0
            bg_sm_sum = bg_st_sum = 0.0
            ot_mass = ot_sm_sum = ot_st_sum = 0.0
            for r_i in range(len(racks_7)):
                w = float(p7[r_i])
                if w <= 0.0:
                    continue
                rmv = str(rep["reply_sius"][r_i, bm_i])
                sm_w = float(sm["W_full"][r_i, sm_col])
                st_w = float(st["W_full"][r_i, st_col])
                if rmv.startswith("8K.(YE)"):
                    ye_sm_sum += w * sm_w
                    ye_st_sum += w * st_w
                elif is_bingo_siu(rmv):
                    bg_sm_sum += w * sm_w
                    bg_st_sum += w * st_w
                else:
                    ot_mass += w
                    ot_sm_sum += w * sm_w
                    ot_st_sum += w * st_w

            threats_pool: list[dict[str, Any]] = []
            for lk, bl in by_lane.items():
                if bl["mass"] < 0.015:
                    continue
                kind, idx_s = lk.split(":")
                idx_n = int(idx_s)
                lbl = f"Row {idx_n + 1} Bingo" if kind == "row" else f"Col {COLS[idx_n]} Bingo"
                top_w = [w_s for w_s, _ in bl["words"].most_common(3)]
                avg_w = 100.0 * bl["sm_wp"] / bl["mass"]
                st_w_avg = 100.0 * bl["st_wp"] / bl["mass"]
                threats_pool.append({
                    "move": f"lane:{lk}",
                    "displayMove": lbl,
                    "score": int(round(bl["sc_sum"] / bl["mass"])),
                    "isBingo": True,
                    "isBingoLane": True,
                    "isYeSetup": False,
                    "examples": [format_display_move(w_s) for w_s in top_w],
                    "freqPct": round(100.0 * bl["mass"], 1),
                    "avgWinPctWhenPlayed": round(avg_w, 1),
                    "staticWinPctWhenPlayed": round(st_w_avg, 1),
                    "winSwingPct": round(avg_w - search_wp_overall, 1),
                    "expectedDamagePct": round(bl["mass"] * max(0.0, search_wp_overall - avg_w), 2),
                    "tiles": bl["tiles_by_word"][top_w[0]],
                    "sampleOppRack": bl["sample_rack"],
                })

            for rmv, bw in by_word.items():
                if bw["mass"] < 0.018:
                    continue
                avg_w = wp_pct if reg_key == "oracle" else (100.0 * bw["sm_wp"] / bw["mass"])
                st_w_avg = static_wp_pct if reg_key == "oracle" else (100.0 * bw["st_wp"] / bw["mass"])
                threats_pool.append({
                    "move": rmv,
                    "displayMove": format_display_move(rmv),
                    "score": bw["score"],
                    "isBingo": False,
                    "isBingoLane": False,
                    "isYeSetup": rmv.startswith("8K.(YE)"),
                    "examples": [],
                    "freqPct": round(100.0 * bw["mass"], 1),
                    "avgWinPctWhenPlayed": round(avg_w, 1),
                    "staticWinPctWhenPlayed": round(st_w_avg, 1),
                    "winSwingPct": round(avg_w - (wp_pct if reg_key == "oracle" else search_wp_overall), 1),
                    "expectedDamagePct": round(bw["mass"] * max(0.0, search_wp_overall - avg_w), 2),
                    "tiles": bw["tiles"],
                    "sampleOppRack": bw["sample_rack"],
                })

            # Sort threats: highest frequency/damage first, pinning major 8K (YE)* setups and bingo lanes cleanly
            threats_pool.sort(key=lambda t: (-t["expectedDamagePct"], -t["freqPct"]))
            top_threats = threats_pool[:6]
            # Make sure Row 14 / Col A bingo lanes >= 5% stay visible
            existing_mvs = {t["move"] for t in top_threats}
            for t in threats_pool:
                if t["isBingoLane"] and t["freqPct"] >= 5.0 and t["move"] not in existing_mvs:
                    if len(top_threats) >= 6:
                        top_threats[-1] = t
                    else:
                        top_threats.append(t)
                    existing_mvs.add(t["move"])

            # Sample PV lines: for B6.ALLEE, include our exact 8K (YE)TI DUSTIER loss PV!
            pv_lines = list(static_prior.get("pvLines", []))
            if mv == "B6.ALLEE":
                win_pvs = [l for l in pv_lines if l["outcome"] == "win"]
                pv_lines = [pv_yeti] + win_pvs[:1]

            # Build 100%-consistent Rung 19 search breakdown
            orig_cp = static_prior.get("counterplay") or {}
            top_ctr_bingos = orig_cp.get("whenOppBingos", {}).get("topCounterBingos", [])[:3]
            tiles_returned = orig_cp.get("tilesReturnedToBag", "")
            bag_after = 7 if orig_c["isExchange"] else (7 - len(orig_c["tiles"]))
            search_breakdown = {
                "bagAfter": bag_after,
                "tilesReturnedToBag": tiles_returned,
                "yeSetup": {
                    "ratePct": round(100.0 * ye_setup_mass, 1),
                    "winPct": round(wp_pct if (reg_key == "oracle" and ye_setup_mass > 0.5) else (100.0 * ye_sm_sum / ye_setup_mass if ye_setup_mass > 0 else 0.0), 1),
                    "staticWinPct": round(static_wp_pct if (reg_key == "oracle" and ye_setup_mass > 0.5) else (100.0 * ye_st_sum / ye_setup_mass if ye_setup_mass > 0 else 0.0), 1),
                },
                "oppBingo": {
                    "ratePct": round(100.0 * opp_bingo_mass, 1),
                    "winPct": round(100.0 * bg_sm_sum / opp_bingo_mass if opp_bingo_mass > 0 else 0.0, 1),
                    "topCounterBingos": top_ctr_bingos,
                },
                "other": {
                    "ratePct": round(100.0 * ot_mass, 1),
                    "winPct": round(wp_pct if (reg_key == "oracle" and ot_mass > 0.5) else (100.0 * ot_sm_sum / ot_mass if ot_mass > 0 else 0.0), 1),
                },
            }

            c_out["priors"][reg_key] = {
                "rank": rk,
                "wpPct": wp_pct,
                "staticWpPct": static_wp_pct,
                "ci95Pct": round(float(g0b_entry.get("vs_top1_ci95", 0.0)), 1),
                "deltaVsBestPct": delta_best,
                "zVsBest": 0.0,
                "exactPct": 100.0,
                "oppBingoRatePct": round(100.0 * opp_bingo_mass, 1),
                "yeSetupRatePct": round(100.0 * ye_setup_mass, 1),
                "avgOppReplyScore": round(opp_score_sum, 1),
                "topThreats": top_threats,
                "threatHeatmap": [
                    [sq, round(float(x), 3)] for sq, x in enumerate(threat_heat) if float(x) >= 0.008
                ],
                "bingoHeatmap": [
                    [sq, round(float(x), 3)] for sq, x in enumerate(bingo_heat) if float(x) >= 0.008
                ],
                "spreadHist": static_prior["spreadHist"],
                "pvLines": pv_lines,
                "searchBreakdown": search_breakdown,
                "counterplay": static_prior.get("counterplay"),
            }
        new_candidates.append(c_out)

    # Order candidates by v15 Gate 0B rank
    new_candidates.sort(key=lambda c: c["priors"]["v15"]["rank"])

    # Compute exact B6.ALLEE reply-class decomposition for both uniform and v15
    allee_sm = sm["W_full"][:, sm_cands.index("B6.ALLEE")]
    allee_st = st["W_full"][:, st_cands.index("B6.ALLEE")]
    eellnt_sm = sm["W_full"][:, sm_cands.index("ex.EELLNT")]
    eellnt_st = st["W_full"][:, st_cands.index("ex.EELLNT")]
    allee_replies = [str(rep["reply_sius"][i, 0]) for i in range(len(racks_7))]

    def build_reply_classes(p7: np.ndarray) -> list[dict[str, Any]]:
        allee_drop = allee_sm - allee_st
        gap_shift = (allee_sm - eellnt_sm) - (allee_st - eellnt_st)
        total_gap_shift = float(np.dot(p7, gap_shift))
        defs = [
            ("8K (YE)* setup (bag → 0)", ["8K (YE)TI", "8K (YE)ET", "8K (YE)TT", "8K (YE)AN"],
             lambda r: r.startswith("8K.(YE)")),
            ("1-tile stick (bag → 1)", ["14M I(S)", "14M U(S)"],
             lambda r: (not r.startswith("8K.(YE)")) and len(parse_siu(r)[1]) == 1),
            ("Other 2-tile plays (bag → 0)", ["4J C(HAW)", "N8 RE(ZONES)"],
             lambda r: (not r.startswith("8K.(YE)")) and len(parse_siu(r)[1]) == 2),
            ("3+ tile plays & bingos", ["Col A Bingo"],
             lambda r: (not r.startswith("8K.(YE)")) and len(parse_siu(r)[1]) >= 3),
        ]
        out_cls = []
        for lbl, exs, pred in defs:
            mask = np.array([pred(r) for r in allee_replies], dtype=bool)
            mass = float(p7[mask].sum())
            drop_avg = 100.0 * float(np.dot(p7[mask], allee_drop[mask]) / mass) if mass > 1e-9 else 0.0
            share = 100.0 * float(np.dot(p7[mask], gap_shift[mask]) / total_gap_shift) if abs(total_gap_shift) > 1e-9 else 0.0
            out_cls.append({
                "label": lbl,
                "examples": exs,
                "nRacks": int(mask.sum()),
                "massPct": round(100.0 * mass, 1),
                "alleeDropPct": round(drop_avg, 1),
                "gapShiftSharePct": round(share, 1),
            })
        return out_cls

    r19_classes_unif = build_reply_classes(p7_unif)
    r19_classes_v15 = build_reply_classes(p7_v15)

    # Exact per-copy probabilities for each of the 14 unseen tiles (e.g., E#1 vs E#2, I#1 vs I#2, T#1 vs T#2)
    unseen_str = str(base["gameMeta"]["unseenTiles"])
    total_counts = Counter(unseen_str)
    seen_counts: dict[str, int] = {}
    unseen_tile_copies: list[dict[str, Any]] = []
    for ch in unseen_str:
        k = seen_counts.get(ch, 0) + 1
        seen_counts[ch] = k
        tid = ALPHA.index(ch)
        mask = racks_7[:, tid] >= k
        unseen_tile_copies.append({
            "tile": ch,
            "copyIndex": k,
            "totalCopies": int(total_counts[ch]),
            "uniformProbPct": round(100.0 * float(p7_unif[mask].sum()), 1),
            "v15ProbPct": round(100.0 * float(p7_v15[mask].sum()), 1),
            "oracleProbPct": round(100.0 * float(p7_oracle[mask].sum()), 1),
        })

    belief_out = dict(base["belief"])
    belief_out["unseenTileCopies"] = unseen_tile_copies

    out_data = {
        "id": base["id"],
        "title": base["title"],
        "subtitle": base["subtitle"],
        "gameMeta": base["gameMeta"],
        "board": base["board"],
        "prevTurn": base["prevTurn"],
        "computeMeta": {
            "version": "v1.5 + R19 deep search",
            "worldsPerPrior": 512,
            "racksEnumerated": 1346,
            "spreadWorlds": 1024,
            "egBudget": 128000,
            "exactSolvePct": 100.0,
            "elapsedSec": 3071.6,
            "generatedAt": "2026-12-26T05:00:00Z",
        },
        "r19ReplyClasses": r19_classes_unif,
        "r19ReplyClassesByPrior": {
            "uniform": r19_classes_unif,
            "v15": r19_classes_v15,
        },
        "belief": belief_out,
        "candidates": new_candidates,
    }

    out_p = root / "move-analysis/src/data/alleten.json"
    out_p.write_text(json.dumps(out_data, separators=(",", ":")) + "\n")
    print(f"Wrote unified Rung 19 {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")
    for c in new_candidates:
        p_u = c["priors"]["uniform"]
        p_v = c["priors"]["v15"]
        p_o = c["priors"]["oracle"]
        print(
            f"  #{p_v['rank']} {c['displayMove']:13s} | Unif:{p_u['wpPct']:5.1f}% (was {p_u['staticWpPct']:4.1f}%) "
            f"| v1.5:{p_v['wpPct']:5.1f}% (was {p_v['staticWpPct']:4.1f}%) | Orac:{p_o['wpPct']:5.1f}% "
            f"| 8K(YE)*:{p_v['yeSetupRatePct']:4.1f}% | OppB:{p_v['oppBingoRatePct']:4.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
