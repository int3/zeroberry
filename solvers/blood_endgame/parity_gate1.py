#!/usr/bin/env python3
"""Parity Gate 1: Verify 100.00% exact move count, move set, and move scores
between our clean-room Blood GADDAG move generator and MAGPIE across 200+
real bag == 0 positions (covering blanks, bingos, parallel plays, 1-tile hooks, passes).
"""

from __future__ import annotations

import ctypes
import gzip
import json
import sys
import time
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


assert ctypes.sizeof(BloodMove) == 28, ctypes.sizeof(BloodMove)


def load_blood_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.zb_blood_gen_moves.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(BloodMove),
        ctypes.c_size_t,
    ]
    lib.zb_blood_gen_moves.restype = ctypes.c_uint64
    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = ctypes.c_int32
    lib.blood_last_trap_msg.argtypes = []
    lib.blood_last_trap_msg.restype = ctypes.c_char_p
    return lib


def main() -> int:
    lib = load_blood_lib()
    kwg = np.fromfile(KWG_PATH, dtype=np.uint32)
    kwg_ptr = kwg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    # Load rows and pick a rich 250-position set: first 150 + 50 with blanks in rack + 50 with bingos/diverse racks
    all_rows = []
    with gzip.open(SHARD_PATH, "rt") as f:
        for line in f:
            all_rows.append(json.loads(line))

    selected = []
    seen_cgp = set()
    # First 150 unique CGPs
    for r in all_rows:
        if r["cgp"] not in seen_cgp:
            selected.append(r)
            seen_cgp.add(r["cgp"])
            if len(selected) >= 150:
                break
    # Add 50 positions where mover rack has a blank ('?')
    for r in all_rows:
        r1 = r["cgp"].split()[1].split("/")[0]
        if "?" in r1 and r["cgp"] not in seen_cgp:
            selected.append(r)
            seen_cgp.add(r["cgp"])
            if len(selected) >= 200:
                break
    # Add 50 positions with bingos or small racks
    for r in all_rows:
        if r.get("is_bingo") and r["cgp"] not in seen_cgp:
            selected.append(r)
            seen_cgp.add(r["cgp"])
            if len(selected) >= 250:
                break

    n_pos = len(selected)
    ctx = GameContext()
    vec = VecGameEnv(ctx, batch_size=n_pos, num_threads=4)
    for i, r in enumerate(selected):
        vec.load_cgp(r["cgp"], slot=i)

    obs, mag_moves = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

    cap = 16384
    out_buf = (BloodMove * cap)()

    total_moves = 0
    total_blanks = 0
    total_bingos = 0
    total_single = 0
    total_passes = 0
    mismatches = 0

    t0 = time.perf_counter()
    for b in range(n_pos):
        bt = np.ascontiguousarray(obs.board_tiles[b].reshape(225), dtype=np.uint8)
        bb = np.ascontiguousarray(obs.board_is_blank[b].reshape(225), dtype=np.uint8)
        rk = np.ascontiguousarray(obs.my_rack[b].reshape(27), dtype=np.uint8)

        cnt = int(
            lib.zb_blood_gen_moves(
                kwg_ptr,
                len(kwg),
                bt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                225,
                bb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                225,
                rk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                27,
                out_buf,
                cap,
            )
        )
        trap = lib.blood_last_trap_code()
        if trap != 0:
            msg = lib.blood_last_trap_msg()
            print(f"TRAP on pos {b}: code={trap} msg={msg}")
            return 1

        # Build Blood move set (and check for duplicates!)
        blood_list = []
        for i in range(cnt):
            m = out_buf[i]
            ln = int(m.tiles_length)
            t_tuple = tuple(int(m.tiles[k]) for k in range(ln))
            key = (
                int(m.move_type),
                int(m.row),
                int(m.col),
                int(m.dir),
                ln,
                int(m.tiles_played),
                int(m.score),
                t_tuple,
            )
            blood_list.append(key)

        blood_set = set(blood_list)
        if len(blood_set) != len(blood_list):
            print(f"DUPLICATE MOVE in Blood on pos {b}: list={len(blood_list)} set={len(blood_set)}")
            mismatches += 1

        # Build MAGPIE move set
        s, e = int(mag_moves.move_offsets[b]), int(mag_moves.move_offsets[b + 1])
        mag_list = []
        for idx in range(s, e):
            mt = int(mag_moves.move_type[idx])
            ln = int(mag_moves.tiles_length[idx])
            t_tuple = tuple(
                (int(mag_moves.tiles[idx, k]) | (0x80 if mag_moves.tile_is_blank[idx, k] else 0))
                if mag_moves.tiles[idx, k] != 0
                else 0
                for k in range(ln)
            )
            key = (
                mt,
                int(mag_moves.row[idx]),
                int(mag_moves.col[idx]),
                int(mag_moves.dir[idx]),
                ln,
                int(mag_moves.tiles_played[idx]),
                int(mag_moves.score[idx]),
                t_tuple,
            )
            mag_list.append(key)
            if mt == 2:
                total_passes += 1
            else:
                if mag_moves.tiles_played[idx] == 7:
                    total_bingos += 1
                if mag_moves.tiles_played[idx] == 1:
                    total_single += 1
                if any(x & 0x80 for x in t_tuple):
                    total_blanks += 1

        mag_set = set(mag_list)
        total_moves += len(mag_set)

        if blood_set != mag_set:
            mismatches += 1
            only_blood = sorted(blood_set - mag_set)
            only_mag = sorted(mag_set - blood_set)
            print(f"MISMATCH pos {b}: cgp={selected[b]['cgp']}")
            print(f"  counts: blood={len(blood_list)} (uniq={len(blood_set)}) magpie={len(mag_list)} (uniq={len(mag_set)})")
            print(f"  only_blood ({len(only_blood)}): {only_blood[:5]}")
            print(f"  only_mag   ({len(only_mag)}): {only_mag[:5]}")
            if mismatches >= 5:
                break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    vec.close()
    print(
        f"Parity Gate 1 summary: positions={n_pos}, exact_matches={n_pos - mismatches}/{n_pos}, "
        f"total_moves={total_moves} (blanks={total_blanks}, bingos={total_bingos}, "
        f"1-tile={total_single}, passes={total_passes}), time={dt_ms:.2f} ms"
    )
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
