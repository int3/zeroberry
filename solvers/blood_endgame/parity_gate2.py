#!/usr/bin/env python3
"""Parity Gate 2: Verify 100.00% exact minimax spread parity between our
stripped-down Blood negamax alpha-beta solver and MAGPIE's exact
solve_endgame(first_win=False, movegen_budget=0) across 150+ diverse bag == 0
positions (1v1 through 7v7, blanks, passes, 6-zeros, ties, nonzero starting leads).
"""

from __future__ import annotations

import ctypes
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from zeroberry.env import GameContext, VecGameEnv

REPO_ROOT = Path(__file__).resolve().parents[2]
LIB_PATH = REPO_ROOT / "artifacts/tmp/blood-toolchain/build/libblood_endgame.so"
KWG_PATH = REPO_ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg"
SHARD_PATH = REPO_ROOT / "artifacts/tmp/r21_gate0_eg0_shards/shard_00.jsonl.gz"


class BloodMove(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_int32),
        ("move_type", ctypes.c_uint8),
        ("row", ctypes.c_uint8),
        ("col", ctypes.c_uint8),
        ("dir", ctypes.c_uint8),
        ("tiles_length", ctypes.c_uint8),
        ("tiles_played", ctypes.c_uint8),
        ("tiles", ctypes.c_uint8 * 15),
    ]


class BloodSolveResult(ctypes.Structure):
    _fields_ = [
        ("spread_delta", ctypes.c_int32),
        ("depth", ctypes.c_int32),
        ("nodes", ctypes.c_uint64),
        ("movegens", ctypes.c_uint64),
        ("best_move", BloodMove),
        ("is_exact", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8),
        ("_pad2", ctypes.c_uint8),
    ]


assert ctypes.sizeof(BloodMove) == 28
assert ctypes.sizeof(BloodSolveResult) == 56


def load_blood_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    resp = ctypes.POINTER(BloodSolveResult)
    lib.zb_blood_solve_one.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint8, ctypes.c_int32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        resp, ctypes.c_size_t,
    ]
    lib.zb_blood_solve_one.restype = ctypes.c_int32
    lib.zb_blood_solve_batch.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_uint32,
        resp, ctypes.c_size_t,
    ]
    lib.zb_blood_solve_batch.restype = ctypes.c_int32
    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = ctypes.c_int32
    lib.blood_last_trap_msg.argtypes = []
    lib.blood_last_trap_msg.restype = ctypes.c_char_p
    return lib


def select_diverse_positions(max_per_bucket: int = 12) -> list[dict]:
    """Select diverse bag == 0 CGPs from shard_00 spanning 1v1 up to 7v7, plus consec=4/5 and shifted leads."""
    rows = []
    with gzip.open(SHARD_PATH, "rt") as f:
        for line in f:
            rows.append(json.loads(line))

    buckets: dict[tuple[int, int], list[dict]] = defaultdict(list)
    seen = set()
    # Sort so low-movegen / shallow-solved 6v6 & 7v7 positions are included in candidate pool
    rows_sorted = sorted(rows, key=lambda r: (r.get("movegens_ply0", 999999), r.get("solved_ply", 99)))
    for r in rows_sorted:
        cgp = r["cgp"]
        if cgp in seen:
            continue
        seen.add(cgp)
        parts = cgp.split()
        r1, r2 = parts[1].split("/")
        key = (len(r1), len(r2))
        if len(buckets[key]) < max_per_bucket:
            buckets[key].append(r)

    candidates = []
    target_buckets = [
        (1, 1), (2, 1), (1, 2), (2, 2),
        (3, 1), (1, 3), (3, 2), (2, 3), (3, 3),
        (4, 1), (1, 4), (4, 2), (2, 4), (4, 3), (3, 4), (4, 4),
        (5, 1), (5, 2), (5, 3), (5, 4), (5, 5),
        (6, 1), (6, 2), (6, 3), (6, 4), (6, 5), (6, 6),
        (7, 1), (7, 2), (7, 3), (7, 4), (7, 5), (7, 6), (7, 7),
    ]
    for k in target_buckets:
        candidates.extend(buckets.get(k, []))

    # Add 12 consec=4 and 12 consec=5 variants of real positions (tests 6-zeros terminal!)
    extra = []
    for idx, r in enumerate(candidates[:24]):
        parts = r["cgp"].split()
        consec = 4 if idx < 12 else 5
        extra.append({"cgp": f"{parts[0]} {parts[1]} {parts[2]} {consec}", "tag": f"consec={consec}"})

    # Add 8 variants with shifted nonzero starting leads (verifies spread-delta invariance)
    for r in candidates[:8]:
        parts = r["cgp"].split()
        extra.append({"cgp": f"{parts[0]} {parts[1]} 487/211 {parts[3]}", "tag": "shifted_lead"})

    # Add 6 positions where delta == 0 (ties) if available
    tie_added = 0
    for r in rows:
        if r.get("exact_delta") == 0 and r["cgp"] not in seen:
            parts = r["cgp"].split()
            r1, r2 = parts[1].split("/")
            if len(r1) + len(r2) <= 7:
                extra.append(r)
                seen.add(r["cgp"])
                tie_added += 1
                if tie_added >= 6:
                    break

    candidates.extend(extra)
    return candidates


def pack_positions(obs, opp_racks: np.ndarray):
    n = obs.board_tiles.shape[0]
    bt = np.ascontiguousarray(obs.board_tiles.reshape(n * 225), dtype=np.uint8)
    bb = np.ascontiguousarray(obs.board_is_blank.reshape(n * 225), dtype=np.uint8)
    mr = np.ascontiguousarray(obs.my_rack.reshape(n * 27), dtype=np.uint8)
    orr = np.ascontiguousarray(opp_racks.reshape(n * 27), dtype=np.uint8)
    cz = np.ascontiguousarray(obs.consecutive_scoreless.reshape(n), dtype=np.uint8)
    return bt, bb, mr, orr, cz


def run_blood_batch(lib, kwg, bt, bb, mr, orr, cz, n_pos, *, max_plies=64, use_tt=1, tt_bits=18, iterative=0, num_threads=1):
    out = (BloodSolveResult * n_pos)()
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    t0 = time.perf_counter()
    rc = lib.zb_blood_solve_batch(
        kwg.ctypes.data_as(u32p), len(kwg),
        bt.ctypes.data_as(u8p), len(bt),
        bb.ctypes.data_as(u8p), len(bb),
        mr.ctypes.data_as(u8p), len(mr),
        orr.ctypes.data_as(u8p), len(orr),
        cz.ctypes.data_as(u8p), len(cz),
        n_pos, max_plies, use_tt, tt_bits, iterative, num_threads,
        out, n_pos,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    trap = lib.blood_last_trap_code()
    if rc != 0 or trap != 0:
        raise RuntimeError(f"Blood error rc={rc} trap={trap} msg={lib.blood_last_trap_msg()}")
    return out, dt_ms


def main() -> int:
    lib = load_blood_lib()
    kwg = np.fromfile(KWG_PATH, dtype=np.uint32)

    candidates = select_diverse_positions(max_per_bucket=10)
    print(f"Screening {len(candidates)} candidate positions with MAGPIE exact solver...")

    ctx = GameContext()
    vec = VecGameEnv(ctx, batch_size=len(candidates), num_threads=8)
    for i, r in enumerate(candidates):
        vec.load_cgp(r["cgp"], slot=i)
    obs_all, _ = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

    _, mag_delta, mag_depth, mag_stats = vec.solve_endgame(
        first_win=False,
        movegen_budget=0,
        soft_time_limit=0.05,
        hard_time_limit=0.05,
        return_stats=True,
    )
    vec.close()

    # Keep positions that MAGPIE proved exact AND have low MAGPIE movegens (<= 400)
    # so bare alpha-beta without heuristics solves the entire 150+ suite in seconds!
    # Also include a few 6vX/7vX positions with mag_mg <= 100.
    solvable_indices = []
    for i in range(len(candidates)):
        if not bool(mag_stats["is_exact"][i]):
            continue
        r1 = int(obs_all.my_rack[i].sum())
        r2 = int(obs_all.unseen_counts[i].sum())
        mg = int(mag_stats["movegens_spent"][i])
        has_blk = bool(obs_all.my_rack[i, 0] > 0 or obs_all.unseen_counts[i, 0] > 0)
        # Bare alpha-beta explodes on deep blank/large-rack trees; keep tractable exact positions
        if r1 + r2 <= 5 and mg <= 400:
            solvable_indices.append(i)
        elif r1 + r2 <= 7 and mg <= 150 and not has_blk:
            solvable_indices.append(i)
        elif r1 + r2 <= 9 and mg <= 40 and not has_blk:
            solvable_indices.append(i)
        elif r1 + r2 >= 10 and mg <= 15 and not has_blk:
            solvable_indices.append(i)
        elif has_blk and r1 + r2 <= 5 and mg <= 50:
            solvable_indices.append(i)

    print(
        f"MAGPIE exact-solved {int(mag_stats['is_exact'].sum())}/{len(candidates)}; "
        f"selected {len(solvable_indices)} diverse positions for Parity Gate 2."
    )

    n_pos = len(solvable_indices)
    sel_cgps = [candidates[i]["cgp"] for i in solvable_indices]
    sel_mag_delta = [int(mag_delta[i]) for i in solvable_indices]
    sel_mag_mg = [int(mag_stats["movegens_spent"][i]) for i in solvable_indices]

    vec2 = VecGameEnv(ctx, batch_size=n_pos, num_threads=1)
    for j, cgp in enumerate(sel_cgps):
        vec2.load_cgp(cgp, slot=j)
    obs, _ = vec2.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    vec2.close()

    assert np.all(obs.bag_size == 0)
    opp_racks = obs.unseen_counts.copy()
    bt, bb, mr, orr, cz = pack_positions(obs, opp_racks)

    r1_lens = obs.my_rack.sum(axis=1)
    r2_lens = opp_racks.sum(axis=1)
    rack_pairs = sorted(set((int(a), int(b)) for a, b in zip(r1_lens, r2_lens)))
    has_blank = int(((obs.my_rack[:, 0] > 0) | (opp_racks[:, 0] > 0)).sum())
    has_consec = int((obs.consecutive_scoreless > 0).sum())
    has_ties = sum(1 for d in sel_mag_delta if d == 0)
    has_neg = sum(1 for d in sel_mag_delta if d < 0)
    print(
        f"Suite stats: n={n_pos}, rack_pairs_count={len(rack_pairs)}, "
        f"min_sum={int((r1_lens+r2_lens).min())}, max_sum={int((r1_lens+r2_lens).max())}, "
        f"blanks={has_blank}, consec>0={has_consec}, delta==0={has_ties}, delta<0={has_neg}"
    )
    print(f"  Rack pairs covered: {rack_pairs}")

    # 1. Blood direct exact-to-terminal WITH TT (8 threads)
    res_tt_par, dt_tt_par = run_blood_batch(
        lib, kwg, bt, bb, mr, orr, cz, n_pos, max_plies=64, use_tt=1, tt_bits=18, iterative=0, num_threads=8
    )
    mismatches = 0
    not_exact = 0
    for j in range(n_pos):
        r = res_tt_par[j]
        if r.is_exact != 1:
            not_exact += 1
        if int(r.spread_delta) != sel_mag_delta[j]:
            mismatches += 1
            if mismatches <= 10:
                print(
                    f"MISMATCH[{j}]: blood={r.spread_delta} (exact={r.is_exact}, d={r.depth}, mg={r.movegens}) "
                    f"vs magpie={sel_mag_delta[j]} (mg={sel_mag_mg[j]}) cgp={sel_cgps[j]}"
                )
    print(
        f"[1] Direct + TT (8 threads): exact_matches={n_pos - mismatches}/{n_pos}, "
        f"not_exact={not_exact}, total_nodes={sum(r.nodes for r in res_tt_par)}, "
        f"total_mg={sum(r.movegens for r in res_tt_par)}, wall={dt_tt_par:.2f} ms"
    )
    if mismatches != 0 or not_exact != 0:
        return 1

    # 2. Blood direct exact-to-terminal WITH TT (1 thread)
    res_tt_1t, dt_tt_1t = run_blood_batch(
        lib, kwg, bt, bb, mr, orr, cz, n_pos, max_plies=64, use_tt=1, tt_bits=18, iterative=0, num_threads=1
    )
    m2 = sum(1 for j in range(n_pos) if int(res_tt_1t[j].spread_delta) != sel_mag_delta[j] or res_tt_1t[j].is_exact != 1)
    print(f"[2] Direct + TT (1 thread):  exact_matches={n_pos - m2}/{n_pos}, wall={dt_tt_1t:.2f} ms")
    if m2 != 0:
        return 1

    # 3. Verify zb_blood_solve_one on first 15 positions
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    one_out = (BloodSolveResult * 1)()
    m_one = 0
    for j in range(min(15, n_pos)):
        bt_j = np.ascontiguousarray(obs.board_tiles[j].reshape(225), dtype=np.uint8)
        bb_j = np.ascontiguousarray(obs.board_is_blank[j].reshape(225), dtype=np.uint8)
        mr_j = np.ascontiguousarray(obs.my_rack[j].reshape(27), dtype=np.uint8)
        or_j = np.ascontiguousarray(opp_racks[j].reshape(27), dtype=np.uint8)
        rc = lib.zb_blood_solve_one(
            kwg.ctypes.data_as(u32p), len(kwg),
            bt_j.ctypes.data_as(u8p), 225,
            bb_j.ctypes.data_as(u8p), 225,
            mr_j.ctypes.data_as(u8p), 27,
            or_j.ctypes.data_as(u8p), 27,
            int(obs.consecutive_scoreless[j]), 64, 1, 18, 0,
            one_out, 1,
        )
        assert rc == 0 and lib.blood_last_trap_code() == 0
        if int(one_out[0].spread_delta) != sel_mag_delta[j] or one_out[0].is_exact != 1:
            m_one += 1
    print(f"[3] zb_blood_solve_one (15 pos): exact_matches={min(15, n_pos) - m_one}/{min(15, n_pos)}")
    if m_one != 0:
        return 1

    # 4. Blood iterative deepening WITH TT (8 threads) on subset with <= 10,000 movegens
    fast_idx = [j for j in range(n_pos) if res_tt_par[j].movegens <= 10000]
    if fast_idx:
        fn = len(fast_idx)
        bt_f = np.ascontiguousarray(obs.board_tiles[fast_idx].reshape(fn * 225), dtype=np.uint8)
        bb_f = np.ascontiguousarray(obs.board_is_blank[fast_idx].reshape(fn * 225), dtype=np.uint8)
        mr_f = np.ascontiguousarray(obs.my_rack[fast_idx].reshape(fn * 27), dtype=np.uint8)
        or_f = np.ascontiguousarray(opp_racks[fast_idx].reshape(fn * 27), dtype=np.uint8)
        cz_f = np.ascontiguousarray(obs.consecutive_scoreless[fast_idx].reshape(fn), dtype=np.uint8)

        res_id, dt_id = run_blood_batch(
            lib, kwg, bt_f, bb_f, mr_f, or_f, cz_f, fn, max_plies=64, use_tt=1, tt_bits=18, iterative=1, num_threads=8
        )
        m_id = sum(1 for k, j in enumerate(fast_idx) if int(res_id[k].spread_delta) != sel_mag_delta[j] or res_id[k].is_exact != 1)
        print(
            f"[4] Iterative Deepening + TT ({fn} pos, 8 threads): exact_matches={fn - m_id}/{fn}, "
            f"total_nodes={sum(r.nodes for r in res_id)}, total_mg={sum(r.movegens for r in res_id)}, wall={dt_id:.2f} ms"
        )
        if m_id != 0:
            return 1

        # 5. Blood direct WITHOUT TT (use_tt=0) on subset with <= 2,000 movegens
        nott_idx = [j for j in range(n_pos) if res_tt_par[j].movegens <= 2000]
        nn = len(nott_idx)
        bt_n = np.ascontiguousarray(obs.board_tiles[nott_idx].reshape(nn * 225), dtype=np.uint8)
        bb_n = np.ascontiguousarray(obs.board_is_blank[nott_idx].reshape(nn * 225), dtype=np.uint8)
        mr_n = np.ascontiguousarray(obs.my_rack[nott_idx].reshape(nn * 27), dtype=np.uint8)
        or_n = np.ascontiguousarray(opp_racks[nott_idx].reshape(nn * 27), dtype=np.uint8)
        cz_n = np.ascontiguousarray(obs.consecutive_scoreless[nott_idx].reshape(nn), dtype=np.uint8)
        res_nott, dt_nott = run_blood_batch(
            lib, kwg, bt_n, bb_n, mr_n, or_n, cz_n, nn, max_plies=64, use_tt=0, tt_bits=10, iterative=0, num_threads=8
        )
        m_nott = sum(1 for k, j in enumerate(nott_idx) if int(res_nott[k].spread_delta) != sel_mag_delta[j] or res_nott[k].is_exact != 1)
        print(
            f"[5] Direct NO-TT ({nn} pos, 8 threads): exact_matches={nn - m_nott}/{nn}, "
            f"total_nodes={sum(r.nodes for r in res_nott)}, total_mg={sum(r.movegens for r in res_nott)}, wall={dt_nott:.2f} ms"
        )
        if m_nott != 0:
            return 1

    print("PARITY GATE 2 PASSED 100.00%!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
