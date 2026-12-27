#!/usr/bin/env python3
"""Stage 3 Apples-to-Apples Benchmark Suite:
  1. Pure single-threaded movegen throughput (Blood vs Ref C11 vs MAGPIE)
  2. Stripped-down baseline solver (Blood vs Ref C11 vs Stock MAGPIE):
     - Suite A: 183-position Parity Gate 2 suite (with-TT, no-TT, iterative)
     - Suite B: 40-position medium-depth stress suite (~1M+ nodes)
  3. Multi-threaded batch scaling via Blood PoolTasks (1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 threads)
Saves structured JSON to solvers/blood_endgame/benchmark_results.json.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from zeroberry.env import GameContext, VecGameEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_gate2 import (
    KWG_PATH,
    SHARD_PATH,
    BloodMove,
    BloodSolveResult,
    pack_positions,
    select_diverse_positions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "artifacts/tmp/blood-toolchain/build"
OUT_JSON = Path(__file__).resolve().parent / "benchmark_results.json"


def bind_blood(path: Path):
    lib = ctypes.CDLL(str(path))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    resp = ctypes.POINTER(BloodSolveResult)
    lib.zb_blood_bench_movegen_batch.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.zb_blood_bench_movegen_batch.restype = ctypes.c_uint64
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


def bind_c(path: Path):
    lib = ctypes.CDLL(str(path))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    resp = ctypes.POINTER(BloodSolveResult)
    lib.zb_c_bench_movegen_batch.argtypes = [
        u32p, ctypes.c_size_t, u8p, u8p, u8p, ctypes.c_size_t, ctypes.c_size_t
    ]
    lib.zb_c_bench_movegen_batch.restype = ctypes.c_uint64
    lib.zb_c_solve_batch.argtypes = [
        u32p, ctypes.c_size_t, u8p, u8p, u8p, u8p, u8p,
        ctypes.c_size_t, ctypes.c_int32, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, resp
    ]
    lib.zb_c_solve_batch.restype = ctypes.c_int32
    return lib


def run_blood_solve(lib, kwg, bt, bb, mr, orr, cz, n, *, max_plies=64, use_tt=1, tt_bits=18, iterative=0, num_threads=1):
    out = (BloodSolveResult * n)()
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
        n, max_plies, use_tt, tt_bits, iterative, num_threads,
        out, n,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    trap = lib.blood_last_trap_code()
    if rc != 0 or trap != 0:
        raise RuntimeError(f"Blood error rc={rc} trap={trap} msg={lib.blood_last_trap_msg()}")
    return out, dt_ms


def run_c_solve(lib, kwg, bt, bb, mr, orr, cz, n, *, max_plies=64, use_tt=1, tt_bits=18, iterative=0):
    out = (BloodSolveResult * n)()
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    t0 = time.perf_counter()
    rc = lib.zb_c_solve_batch(
        kwg.ctypes.data_as(u32p), len(kwg),
        bt.ctypes.data_as(u8p), bb.ctypes.data_as(u8p),
        mr.ctypes.data_as(u8p), orr.ctypes.data_as(u8p), cz.ctypes.data_as(u8p),
        n, max_plies, use_tt, tt_bits, iterative, out,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        raise RuntimeError(f"C error rc={rc}")
    return out, dt_ms


def bench_movegen(blib_v3, blib_nat, clib_v3, clib_trapv, clib_nat, kwg, ctx):
    print("\n=== Benchmark 1: Pure Single-Threaded Move Generation (200 positions x 20 reps = 4,000 calls) ===")
    rows = []
    seen = set()
    with gzip.open(SHARD_PATH, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["cgp"] not in seen:
                rows.append(r)
                seen.add(r["cgp"])
                if len(rows) >= 200:
                    break
    n = len(rows)
    reps = 20
    vec = VecGameEnv(ctx, batch_size=n, num_threads=1)
    for i, r in enumerate(rows):
        vec.load_cgp(r["cgp"], slot=i)
    obs, mv0 = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    bt = np.ascontiguousarray(obs.board_tiles.reshape(n * 225), dtype=np.uint8)
    bb = np.ascontiguousarray(obs.board_is_blank.reshape(n * 225), dtype=np.uint8)
    mr = np.ascontiguousarray(obs.my_rack.reshape(n * 27), dtype=np.uint8)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)

    # Warmup
    blib_v3.zb_blood_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), len(bt), bb.ctypes.data_as(u8p), len(bb), mr.ctypes.data_as(u8p), len(mr), n, 2)
    clib_v3.zb_c_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), bb.ctypes.data_as(u8p), mr.ctypes.data_as(u8p), n, 2)

    results = {}

    def measure(name, fn):
        times = []
        tot_moves = 0
        for _ in range(3):
            t0 = time.perf_counter()
            tot_moves = int(fn())
            times.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times))
        calls = n * reps
        us_per_call = (med_ms * 1000.0) / calls
        mg_per_s = calls / (med_ms / 1000.0)
        results[name] = {
            "median_ms": round(med_ms, 2),
            "us_per_call": round(us_per_call, 2),
            "movegens_per_sec": round(mg_per_s, 1),
            "total_moves": tot_moves,
            "runs_ms": [round(x, 2) for x in times],
        }
        print(f"  {name:34s}: {med_ms:7.2f} ms | {us_per_call:6.2f} us/call | {mg_per_s:9.1f} mg/s | moves={tot_moves}")

    measure("blood_opt3_v3", lambda: blib_v3.zb_blood_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), len(bt), bb.ctypes.data_as(u8p), len(bb), mr.ctypes.data_as(u8p), len(mr), n, reps))
    measure("blood_opt3_lto_native", lambda: blib_nat.zb_blood_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), len(bt), bb.ctypes.data_as(u8p), len(bb), mr.ctypes.data_as(u8p), len(mr), n, reps))
    measure("ref_c11_O3_v3", lambda: clib_v3.zb_c_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), bb.ctypes.data_as(u8p), mr.ctypes.data_as(u8p), n, reps))
    measure("ref_c11_O3_v3_ftrapv", lambda: clib_trapv.zb_c_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), bb.ctypes.data_as(u8p), mr.ctypes.data_as(u8p), n, reps))
    measure("ref_c11_O3_native", lambda: clib_nat.zb_c_bench_movegen_batch(kwg.ctypes.data_as(u32p), len(kwg), bt.ctypes.data_as(u8p), bb.ctypes.data_as(u8p), mr.ctypes.data_as(u8p), n, reps))

    # MAGPIE single-threaded observe_and_gen_csr on the exact same 200 positions x 20 reps
    def magpie_run():
        tot = 0
        for _ in range(reps):
            _, mv = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            tot += int(mv.total_moves)
        return tot

    measure("magpie_1t_observe_and_gen_csr", magpie_run)
    vec.close()

    # Assert exact move count parity across every single engine!
    expected = results["magpie_1t_observe_and_gen_csr"]["total_moves"]
    for k, v in results.items():
        assert v["total_moves"] == expected, f"Move count mismatch in {k}: {v['total_moves']} != {expected}"
    return results


def build_parity_suite(ctx):
    candidates = select_diverse_positions(max_per_bucket=10)
    vec = VecGameEnv(ctx, batch_size=len(candidates), num_threads=8)
    for i, r in enumerate(candidates):
        vec.load_cgp(r["cgp"], slot=i)
    obs_all, _ = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    _, mag_delta, mag_depth, mag_stats = vec.solve_endgame(
        first_win=False, movegen_budget=0, soft_time_limit=0.05, hard_time_limit=0.05, return_stats=True
    )
    vec.close()

    sel = []
    for i in range(len(candidates)):
        if not bool(mag_stats["is_exact"][i]):
            continue
        r1 = int(obs_all.my_rack[i].sum())
        r2 = int(obs_all.unseen_counts[i].sum())
        mg = int(mag_stats["movegens_spent"][i])
        has_blk = bool(obs_all.my_rack[i, 0] > 0 or obs_all.unseen_counts[i, 0] > 0)
        if r1 + r2 <= 5 and mg <= 400:
            sel.append(i)
        elif r1 + r2 <= 7 and mg <= 150 and not has_blk:
            sel.append(i)
        elif r1 + r2 <= 9 and mg <= 40 and not has_blk:
            sel.append(i)
        elif r1 + r2 >= 10 and mg <= 15 and not has_blk:
            sel.append(i)
        elif has_blk and r1 + r2 <= 5 and mg <= 50:
            sel.append(i)

    cgps = [candidates[i]["cgp"] for i in sel]
    deltas = [int(mag_delta[i]) for i in sel]
    return cgps, deltas


def bench_solver_suite(name, cgps, expected_deltas, blib_v3, blib_nat, clib_v3, clib_trapv, clib_nat, kwg, ctx, *, run_nott_and_id=True):
    n = len(cgps)
    print(f"\n=== Benchmark 2 ({name}): Single-Threaded Exact Endgame Solve ({n} positions) ===")
    vec = VecGameEnv(ctx, batch_size=n, num_threads=1)
    for i, cgp in enumerate(cgps):
        vec.load_cgp(cgp, slot=i)
    obs, _ = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    opp = obs.unseen_counts.copy()
    bt, bb, mr, orr, cz = pack_positions(obs, opp)

    # Measure MAGPIE single-threaded (3 runs median, reloading CGP or re-solving cleanly)
    mag_times = []
    mag_nodes = 0
    mag_mg = 0
    for _ in range(3):
        for i, cgp in enumerate(cgps):
            vec.load_cgp(cgp, slot=i)
        vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        t0 = time.perf_counter()
        _, md, _, mst = vec.solve_endgame(
            first_win=False, movegen_budget=0, soft_time_limit=1.0, hard_time_limit=2.0, return_stats=True
        )
        mag_times.append((time.perf_counter() - t0) * 1000.0)
        assert all(bool(x) for x in mst["is_exact"])
        assert [int(x) for x in md] == expected_deltas
        mag_nodes = int(mst["nodes_searched"].sum())
        mag_mg = int(mst["movegens_spent"].sum())
    vec.close()

    results = {}

    def record(key, dt_list, nodes, mg, exact_cnt, match_cnt):
        med = float(np.median(dt_list))
        nps = nodes / (med / 1000.0) if med > 0 else 0.0
        mgps = mg / (med / 1000.0) if med > 0 else 0.0
        us_per_mg = (med * 1000.0) / mg if mg > 0 else 0.0
        results[key] = {
            "median_ms": round(med, 2),
            "runs_ms": [round(x, 2) for x in dt_list],
            "nodes": int(nodes),
            "movegens": int(mg),
            "nodes_per_sec": round(nps, 1),
            "movegens_per_sec": round(mgps, 1),
            "us_per_movegen": round(us_per_mg, 2),
            "exact": int(exact_cnt),
            "parity_matches": int(match_cnt),
            "n_pos": n,
        }
        print(
            f"  {key:32s}: {med:8.2f} ms | nodes={nodes:8d} ({nps:10.0f}/s) | "
            f"mg={mg:7d} ({mgps:8.0f}/s, {us_per_mg:5.1f} us/mg) | match={match_cnt}/{n}"
        )

    record("magpie_1t_stock", mag_times, mag_nodes, mag_mg, n, n)

    configs = [
        ("blood_v3_direct_tt", lambda: run_blood_solve(blib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0, num_threads=1)),
        ("blood_native_lto_direct_tt", lambda: run_blood_solve(blib_nat, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0, num_threads=1)),
        ("ref_c11_v3_direct_tt", lambda: run_c_solve(clib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0)),
        ("ref_c11_v3_ftrapv_direct_tt", lambda: run_c_solve(clib_trapv, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0)),
        ("ref_c11_native_direct_tt", lambda: run_c_solve(clib_nat, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0)),
    ]
    if run_nott_and_id:
        configs.extend([
            ("blood_v3_direct_nott", lambda: run_blood_solve(blib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=0, iterative=0, num_threads=1)),
            ("ref_c11_v3_direct_nott", lambda: run_c_solve(clib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=0, iterative=0)),
            ("blood_v3_iter_tt", lambda: run_blood_solve(blib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=1, num_threads=1)),
            ("ref_c11_v3_iter_tt", lambda: run_c_solve(clib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=1)),
        ])

    for key, fn in configs:
        times = []
        nodes = 0
        mg = 0
        exact_cnt = 0
        match_cnt = 0
        reps_s = 3
        for _ in range(reps_s):
            out, dt = fn()
            times.append(dt)
            nodes = sum(int(r.nodes) for r in out)
            mg = sum(int(r.movegens) for r in out)
            exact_cnt = sum(1 for r in out if r.is_exact == 1)
            match_cnt = sum(1 for j, r in enumerate(out) if int(r.spread_delta) == expected_deltas[j])
            assert exact_cnt == n and match_cnt == n, f"{key}: exact={exact_cnt}/{n}, match={match_cnt}/{n}"
        record(key, times, nodes, mg, exact_cnt, match_cnt)

    return results


def bench_scaling(blib_v3, blib_nat, kwg, ctx, base_cgps, base_deltas):
    print("\n=== Benchmark 3: Multi-Threaded Batch Scaling via Blood PoolTasks (1 -> 64 threads) ===")
    # Select positions from base_cgps with non-trivial work, replicate cleanly to 256 positions
    # so 64 threads stay saturated with dynamic atomic work-stealing (~10s @ 1T -> ~0.2s @ 64T).
    vec0 = VecGameEnv(ctx, batch_size=len(base_cgps), num_threads=1)
    for i, cgp in enumerate(base_cgps):
        vec0.load_cgp(cgp, slot=i)
    obs0, _ = vec0.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    opp0 = obs0.unseen_counts.copy()
    vec0.close()
    bt0, bb0, mr0, orr0, cz0 = pack_positions(obs0, opp0)
    res0, _ = run_blood_solve(blib_v3, kwg, bt0, bb0, mr0, orr0, cz0, len(base_cgps), use_tt=1, iterative=0, num_threads=8)

    # Pick balanced medium positions (movegens in [150, 2500]) so no single straggler dominates 64T!
    med_idx = [i for i in range(len(base_cgps)) if 150 <= res0[i].movegens <= 2500]
    med_idx.sort(key=lambda i: res0[i].movegens, reverse=True)
    # Build a 256-position batch by cycling through med_idx
    batch_idx = [med_idx[k % len(med_idx)] for k in range(256)]
    n = len(batch_idx)
    cgps = [base_cgps[i] for i in batch_idx]
    deltas = [base_deltas[i] for i in batch_idx]

    vec = VecGameEnv(ctx, batch_size=n, num_threads=1)
    for i, cgp in enumerate(cgps):
        vec.load_cgp(cgp, slot=i)
    obs, _ = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    opp = obs.unseen_counts.copy()
    vec.close()
    bt, bb, mr, orr, cz = pack_positions(obs, opp)

    # Warmup pool once
    run_blood_solve(blib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0, num_threads=8)

    thread_counts = [1, 2, 4, 8, 16, 32, 64]
    scaling = {}
    t1_ms = None
    ref_nodes = None
    for t in thread_counts:
        times = []
        nodes = 0
        mg = 0
        reps = 1 if t == 1 else 3
        for _ in range(reps):
            out, dt = run_blood_solve(blib_v3, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0, num_threads=t)
            times.append(dt)
            nodes = sum(int(r.nodes) for r in out)
            mg = sum(int(r.movegens) for r in out)
            assert all(r.is_exact == 1 and int(r.spread_delta) == deltas[j] for j, r in enumerate(out))
        med = float(np.median(times))
        if t == 1:
            t1_ms = med
            ref_nodes = nodes
        else:
            assert nodes == ref_nodes, f"Non-deterministic node count at {t}T: {nodes} != {ref_nodes}"
        speedup = t1_ms / med
        eff = (speedup / t) * 100.0
        mgps = mg / (med / 1000.0)
        scaling[str(t)] = {
            "threads": t,
            "median_ms": round(med, 2),
            "speedup": round(speedup, 2),
            "efficiency_pct": round(eff, 1),
            "movegens_per_sec": round(mgps, 1),
            "nodes": int(nodes),
            "movegens": int(mg),
        }
        print(
            f"  Blood PoolTasks {t:2d}T: {med:8.2f} ms | speedup={speedup:5.2f}x | "
            f"eff={eff:5.1f}% | {mgps:10.0f} mg/s | det_nodes={nodes}"
        )

    # Also test native+LTO at 1T and 64T for completeness
    out1, dt1_nat = run_blood_solve(blib_nat, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0, num_threads=1)
    t64_nat = []
    for _ in range(3):
        out64, dt = run_blood_solve(blib_nat, kwg, bt, bb, mr, orr, cz, n, use_tt=1, iterative=0, num_threads=64)
        t64_nat.append(dt)
    med64_nat = float(np.median(t64_nat))
    mg_tot = sum(int(r.movegens) for r in out1)
    scaling["native_lto_1T_vs_64T"] = {
        "ms_1T": round(dt1_nat, 2),
        "ms_64T": round(med64_nat, 2),
        "speedup": round(dt1_nat / med64_nat, 2),
        "mg_per_sec_64T": round(mg_tot / (med64_nat / 1000.0), 1),
    }
    print(
        f"  Blood native+LTO:  1T={dt1_nat:.2f} ms -> 64T={med64_nat:.2f} ms "
        f"(speedup={dt1_nat/med64_nat:.2f}x, {mg_tot/(med64_nat/1000.0):.0f} mg/s)"
    )

    return {
        "n_pos": n,
        "unique_medium_positions": len(med_idx),
        "per_position_mg_range": [int(min(res0[i].movegens for i in med_idx)), int(max(res0[i].movegens for i in med_idx))],
        "scaling": scaling,
    }


def main() -> int:
    blib_v3 = bind_blood(BUILD_DIR / "libblood_endgame.so")
    blib_nat = bind_blood(BUILD_DIR / "libblood_endgame_native.so")
    clib_v3 = bind_c(BUILD_DIR / "libref_c_solver.so")
    clib_trapv = bind_c(BUILD_DIR / "libref_c_solver_trapv.so")
    clib_nat = bind_c(BUILD_DIR / "libref_c_solver_native.so")

    kwg = np.fromfile(KWG_PATH, dtype=np.uint32)
    ctx = GameContext()

    blood_ver = subprocess.check_output(
        [str(REPO_ROOT / "artifacts/tmp/blood-toolchain/blood"), "--version"], text=True
    ).strip()
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    out_data = {
        "env": {
            "platform": platform.platform(),
            "cpus": os.cpu_count(),
            "blood_version": blood_ver,
            "clang_version": clang_ver,
        }
    }

    out_data["movegen_bench"] = bench_movegen(blib_v3, blib_nat, clib_v3, clib_trapv, clib_nat, kwg, ctx)

    cgps_183, deltas_183 = build_parity_suite(ctx)
    # Note: 1 position in 183 has ~36k movegens which explodes in NO-TT; run NO-TT & ID on the 182 fast subset,
    # and run Direct+TT on ALL 183 positions!
    out_data["solver_suite_183"] = bench_solver_suite(
        "Suite A: 183 Diverse Parity Positions",
        cgps_183,
        deltas_183,
        blib_v3,
        blib_nat,
        clib_v3,
        clib_trapv,
        clib_nat,
        kwg,
        ctx,
        run_nott_and_id=False,
    )

    # Also measure TT vs NO-TT vs Iterative Deepening on the 182-position fast subset (<= 10k movegens with TT)
    vec_tmp = VecGameEnv(ctx, batch_size=len(cgps_183), num_threads=1)
    for i, cgp in enumerate(cgps_183):
        vec_tmp.load_cgp(cgp, slot=i)
    obs_tmp, _ = vec_tmp.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    opp_tmp = obs_tmp.unseen_counts.copy()
    vec_tmp.close()
    bt_t, bb_t, mr_t, orr_t, cz_t = pack_positions(obs_tmp, opp_tmp)
    res_t, _ = run_blood_solve(blib_v3, kwg, bt_t, bb_t, mr_t, orr_t, cz_t, len(cgps_183), use_tt=1, iterative=0, num_threads=8)
    fast_idx = [i for i in range(len(cgps_183)) if res_t[i].movegens <= 10000]
    out_data["solver_suite_182_ablation"] = bench_solver_suite(
        f"Suite B: {len(fast_idx)}-Pos TT vs NO-TT vs Iterative Ablation",
        [cgps_183[i] for i in fast_idx],
        [deltas_183[i] for i in fast_idx],
        blib_v3,
        blib_nat,
        clib_v3,
        clib_trapv,
        clib_nat,
        kwg,
        ctx,
        run_nott_and_id=True,
    )

    out_data["scaling_bench"] = bench_scaling(blib_v3, blib_nat, kwg, ctx, cgps_183, deltas_183)

    OUT_JSON.write_text(json.dumps(out_data, indent=2) + "\n")
    print(f"\nSaved benchmark results to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
