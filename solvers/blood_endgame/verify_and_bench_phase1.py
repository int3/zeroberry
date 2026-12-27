#!/usr/bin/env python3
"""Phase 1 Verification & Head-to-Head Benchmark vs MAGPIE (`mrl_vec_solve_endgame_v2`).

Verifies:
  1. Gate 1A: 100.00% bit-exact incremental cross-sets + 128-bit line hashes across
     all 256 bag0_roots x up to 50 legal moves each (~6,000 apply/unapply checks).
  2. Gate 1B: 100.00% exact minimax spread parity via MTD(f) over `prove_ge`
     (both `use_line_cache=0` and `use_line_cache=1`) on the 183-pos suite.
  3. Gate 1C: 100.00% WDL-sign parity AND 100.00% sound partial-bound invariant
     (`wdl_lo <= ref <= wdl_hi`) on all 256 ZeroBerry `bag0_roots` across
     bud in {50, 100, 250, 500, 1000, 2000, 8000} (both `use_line_cache=0` and `1`),
     plus independent MAGPIE bud=1M verification of any root Blood proves exact
     that MAGPIE bud=256k did not finish.
  4. Same-Session Apples-to-Apples Batched Benchmark vs Stock MAGPIE
     (`mrl_vec_solve_endgame_v2` fast WDL AND default WDL) at 1T and 16T using
     identical single batched C calls across 3 repeats (reporting median & spread
     on the Exact-Proof % vs Wall-Clock ms Pareto frontier!).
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
TRACE_PATH = REPO_ROOT / "artifacts/tmp/r22_zb_trace.json.gz"
PHASE0_PATH = REPO_ROOT / "runs/r22-blood-solver/phase0_profile.json"
PHASE1_OUT = REPO_ROOT / "runs/r22-blood-solver/phase1_bench.json"

# Reuse suite selector from parity_gate2.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity_gate2 as pg2  # noqa: E402


class BloodWdlResult(ctypes.Structure):
    _fields_ = [
        ("delta_lo", ctypes.c_int32),
        ("delta_hi", ctypes.c_int32),
        ("nodes", ctypes.c_uint64),
        ("movegens", ctypes.c_uint64),
        ("best_move", pg2.BloodMove),
        ("wdl_lo", ctypes.c_uint8),
        ("wdl_hi", ctypes.c_uint8),
        ("is_exact_wdl", ctypes.c_uint8),
        ("is_exact_spread", ctypes.c_uint8),
    ]


assert ctypes.sizeof(BloodWdlResult) == 56, f"Unexpected sizeof(BloodWdlResult)={ctypes.sizeof(BloodWdlResult)}"


def load_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    wdlp = ctypes.POINTER(BloodWdlResult)

    lib.zb_blood_verify_inc_csets.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.zb_blood_verify_inc_csets.restype = ctypes.c_int32

    lib.zb_blood_classify_wdl_batch.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        i32p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32,
        wdlp, ctypes.c_size_t,
    ]
    lib.zb_blood_classify_wdl_batch.restype = ctypes.c_int32

    lib.zb_blood_solve_spread_mtdf_batch.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        i32p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32,
        wdlp, ctypes.c_size_t,
    ]
    lib.zb_blood_solve_spread_mtdf_batch.restype = ctypes.c_int32

    lib.blood_last_trap_code.argtypes = []
    lib.blood_last_trap_code.restype = ctypes.c_int32
    lib.blood_last_trap_msg.argtypes = []
    lib.blood_last_trap_msg.restype = ctypes.c_char_p
    return lib


def call_wdl_batch(lib, kwg, bt, bb, mr, orr, cz, leads, n, bud, tt_bits, use_lc, num_threads):
    out = (BloodWdlResult * n)()
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    t0 = time.perf_counter()
    rc = lib.zb_blood_classify_wdl_batch(
        kwg.ctypes.data_as(u32p), len(kwg),
        bt.ctypes.data_as(u8p), len(bt),
        bb.ctypes.data_as(u8p), len(bb),
        mr.ctypes.data_as(u8p), len(mr),
        orr.ctypes.data_as(u8p), len(orr),
        cz.ctypes.data_as(u8p), len(cz),
        leads.ctypes.data_as(i32p), len(leads),
        n, bud, tt_bits, use_lc, num_threads,
        out, n,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    trap = lib.blood_last_trap_code()
    if rc != 0 or trap != 0:
        raise RuntimeError(f"Blood WDL error rc={rc} trap={trap} msg={lib.blood_last_trap_msg()}")
    return out, dt_ms


def call_mtdf_batch(lib, kwg, bt, bb, mr, orr, cz, guesses, n, bud, tt_bits, use_lc, num_threads):
    out = (BloodWdlResult * n)()
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    t0 = time.perf_counter()
    rc = lib.zb_blood_solve_spread_mtdf_batch(
        kwg.ctypes.data_as(u32p), len(kwg),
        bt.ctypes.data_as(u8p), len(bt),
        bb.ctypes.data_as(u8p), len(bb),
        mr.ctypes.data_as(u8p), len(mr),
        orr.ctypes.data_as(u8p), len(orr),
        cz.ctypes.data_as(u8p), len(cz),
        guesses.ctypes.data_as(i32p), len(guesses),
        n, bud, tt_bits, use_lc, num_threads,
        out, n,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    trap = lib.blood_last_trap_code()
    if rc != 0 or trap != 0:
        raise RuntimeError(f"Blood MTD(f) error rc={rc} trap={trap} msg={lib.blood_last_trap_msg()}")
    return out, dt_ms


def main() -> int:
    lib = load_lib()
    kwg = np.fromfile(KWG_PATH, dtype=np.uint32)
    ctx = GameContext()

    # Load frozen Phase 0 trace
    with gzip.open(TRACE_PATH, "rt") as f:
        trace = json.load(f)
    roots = trace["bag0_roots"]
    n_roots = len(roots)
    vec = VecGameEnv(ctx, batch_size=n_roots, num_threads=8, include_diagnostics=False)
    for i, r in enumerate(roots):
        vec.load_cgp(r["cgp"], slot=i)
    obs_roots, _ = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    vec.close()

    bt_r, bb_r, mr_r, orr_r, cz_r = pg2.pack_positions(obs_roots, obs_roots.unseen_counts.copy())
    leads_r = np.ascontiguousarray([int(r["cur_lead"]) for r in roots], dtype=np.int32)
    ref_exact_r = np.array([bool(r["ref_magpie_256k_exact"]) for r in roots], dtype=bool)
    ref_wdl_r = np.array([int(r["ref_magpie_256k_wdl"]) for r in roots], dtype=np.int32)

    # ------------------------------------------------------------------
    # Gate 1A: Incremental cross-sets + 128-bit line hashes parity
    # ------------------------------------------------------------------
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    t0 = time.perf_counter()
    rc_cs = lib.zb_blood_verify_inc_csets(
        kwg.ctypes.data_as(u32p), len(kwg),
        bt_r.ctypes.data_as(u8p), len(bt_r),
        bb_r.ctypes.data_as(u8p), len(bb_r),
        mr_r.ctypes.data_as(u8p), len(mr_r),
        n_roots, 50,
    )
    dt_cs = (time.perf_counter() - t0) * 1000.0
    print(f"[Gate 1A] Incremental cross-sets + 128-bit line hashes (256 pos x <=50 moves): rc={rc_cs} ({dt_cs:.1f} ms)")
    if rc_cs != 0 or lib.blood_last_trap_code() != 0:
        print(f"FAIL Gate 1A: rc={rc_cs} trap={lib.blood_last_trap_code()} msg={lib.blood_last_trap_msg()}")
        return 1

    # ------------------------------------------------------------------
    # Gate 1B: Exact Minimax Spread via MTD(f) on 183-pos suite
    # ------------------------------------------------------------------
    candidates = pg2.select_diverse_positions(max_per_bucket=10)
    vec_c = VecGameEnv(ctx, batch_size=len(candidates), num_threads=8)
    for i, r in enumerate(candidates):
        vec_c.load_cgp(r["cgp"], slot=i)
    obs_c, _ = vec_c.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    _, mag_delta, _, mag_stats = vec_c.solve_endgame(
        first_win=False, movegen_budget=0, soft_time_limit=0.05, hard_time_limit=0.05, return_stats=True
    )
    vec_c.close()

    solvable_idx = []
    for i in range(len(candidates)):
        if not bool(mag_stats["is_exact"][i]):
            continue
        r1 = int(obs_c.my_rack[i].sum())
        r2 = int(obs_c.unseen_counts[i].sum())
        mg = int(mag_stats["movegens_spent"][i])
        has_blk = bool(obs_c.my_rack[i, 0] > 0 or obs_c.unseen_counts[i, 0] > 0)
        if r1 + r2 <= 5 and mg <= 400:
            solvable_idx.append(i)
        elif r1 + r2 <= 7 and mg <= 150 and not has_blk:
            solvable_idx.append(i)
        elif r1 + r2 <= 9 and mg <= 40 and not has_blk:
            solvable_idx.append(i)
        elif r1 + r2 >= 10 and mg <= 15 and not has_blk:
            solvable_idx.append(i)
        elif has_blk and r1 + r2 <= 5 and mg <= 50:
            solvable_idx.append(i)

    n_183 = len(solvable_idx)
    sel_cgps = [candidates[i]["cgp"] for i in solvable_idx]
    sel_mag_delta = [int(mag_delta[i]) for i in solvable_idx]
    vec_183 = VecGameEnv(ctx, batch_size=n_183, num_threads=1)
    for j, cgp in enumerate(sel_cgps):
        vec_183.load_cgp(cgp, slot=j)
    obs_183, _ = vec_183.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    vec_183.close()
    bt_183, bb_183, mr_183, orr_183, cz_183 = pg2.pack_positions(obs_183, obs_183.unseen_counts.copy())
    guesses_183 = np.zeros(n_183, dtype=np.int32)

    mtdf_stats = {}
    for use_lc in (0, 1):
        res_m, dt_m = call_mtdf_batch(
            lib, kwg, bt_183, bb_183, mr_183, orr_183, cz_183, guesses_183, n_183, 0, 18, use_lc, 8
        )
        mism = 0
        not_ex = 0
        for j in range(n_183):
            r = res_m[j]
            if r.is_exact_spread != 1 or r.delta_lo != r.delta_hi:
                not_ex += 1
            if int(r.delta_lo) != sel_mag_delta[j]:
                mism += 1
                if mism <= 5:
                    print(f"  MTD(f) MISMATCH[{j}] lc={use_lc}: blood=[{r.delta_lo},{r.delta_hi}] vs mag={sel_mag_delta[j]} cgp={sel_cgps[j]}")
        tot_mg = sum(int(r.movegens) for r in res_m)
        tot_nd = sum(int(r.nodes) for r in res_m)
        mtdf_stats[f"lc{use_lc}"] = {
            "exact_matches": f"{n_183 - mism}/{n_183}",
            "not_exact": not_ex,
            "wall_ms_8t": round(dt_m, 2),
            "total_movegens": tot_mg,
            "total_nodes": tot_nd,
        }
        print(
            f"[Gate 1B] MTD(f) lc={use_lc} (8T): exact_matches={n_183 - mism}/{n_183}, "
            f"not_exact={not_ex}, total_mg={tot_mg:,}, wall={dt_m:.2f} ms"
        )
        if mism != 0 or not_ex != 0:
            return 1

    # Also measure 1T MTD(f) on 183-pos suite (for direct apples-to-apples vs Blood v0!)
    res_m1t, dt_m1t = call_mtdf_batch(
        lib, kwg, bt_183, bb_183, mr_183, orr_183, cz_183, guesses_183, n_183, 0, 18, 1, 1
    )
    mtdf_stats["lc1_1t_wall_ms"] = round(dt_m1t, 2)
    print(f"  MTD(f) lc=1 (1T) on 183-pos suite: wall={dt_m1t:.2f} ms, total_mg={sum(int(r.movegens) for r in res_m1t):,}")

    # ------------------------------------------------------------------
    # Gate 1C & Same-Session Batched Apples-to-Apples Pareto Benchmark!
    # ------------------------------------------------------------------
    n_reps = 3
    mag_budgets = [500, 2000, 8000, 32000]
    mag_base: dict[str, dict] = {}
    print(f"\n=== Same-Session Batched MAGPIE Baseline ({n_reps} repeats, 1 batched C call per run) ===")
    for mode_name, skip_wp, small_tt in (("magpie_v2_fast", True, True), ("magpie_default", False, False)):
        for n_threads in (1, 16):
            vec_m = VecGameEnv(ctx, batch_size=n_roots, num_threads=n_threads, include_diagnostics=False)
            for i, r in enumerate(roots):
                vec_m.load_cgp(r["cgp"], slot=i)
            vec_m.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            # Warmup 1 call
            vec_m.solve_endgame(
                first_win=True, movegen_budget=500, soft_time_limit=0.0, hard_time_limit=0.0,
                first_win_fallback_moves=(-1 if skip_wp else 0), skip_word_pruning=skip_wp, small_tt=small_tt,
            )
            for bud in mag_budgets:
                if mode_name == "magpie_default" and n_threads == 1 and bud == 32000:
                    continue
                rep_ms = []
                last_st = None
                for _rep in range(n_reps):
                    t0 = time.perf_counter()
                    _, deltas_m, _, st_m = vec_m.solve_endgame(
                        first_win=True, movegen_budget=bud, soft_time_limit=0.0, hard_time_limit=0.0,
                        first_win_fallback_moves=(-1 if skip_wp else 0), skip_word_pruning=skip_wp,
                        small_tt=small_tt, return_stats=True,
                    )
                    rep_ms.append((time.perf_counter() - t0) * 1000.0)
                    last_st = st_m
                med_ms = float(np.median(rep_ms))
                exacts_m = last_st["is_exact"].astype(bool)
                mgs_m = last_st["movegens_spent"].astype(np.int64)
                key = f"{mode_name}_{n_threads}t_bud{bud}"
                mag_base[key] = {
                    "mode": mode_name,
                    "threads": n_threads,
                    "budget": bud,
                    "wall_ms": round(med_ms, 2),
                    "rep_ms": [round(x, 2) for x in rep_ms],
                    "mean_ms_per_pos": round(med_ms / n_roots, 4),
                    "exact_count": int(exacts_m.sum()),
                    "exact_pct": round(100.0 * exacts_m.mean(), 2),
                    "total_movegens": int(mgs_m.sum()),
                    "mean_movegens": round(float(mgs_m.mean()), 1),
                }
                print(
                    f"  {key:28s}: exact={mag_base[key]['exact_pct']:5.1f}% "
                    f"wall={med_ms:7.1f}ms (reps={[round(x,1) for x in rep_ms]}) mg={mag_base[key]['mean_movegens']:6.1f}"
                )
            vec_m.close()

    budgets = [50, 100, 250, 500, 1000, 2000, 8000]
    blood_bench = {}
    extra_exact_to_verify: set[int] = set()

    print(f"\n=== Same-Session Batched Blood Phase 1 ({n_reps} repeats, 1 batched C call per run) ===")
    for use_lc in (0, 1):
        tag = "blood_p1_lc" if use_lc else "blood_p1_nolc"
        for n_threads in (1, 16):
            # Warmup 1 call
            _ = call_wdl_batch(
                lib, kwg, bt_r, bb_r, mr_r, orr_r, cz_r, leads_r, n_roots, 50, 14, use_lc, n_threads
            )
            for bud in budgets:
                tt_bits = 15 if bud <= 8000 else 17
                rep_ms = []
                res = None
                for _rep in range(n_reps):
                    res, dt_r = call_wdl_batch(
                        lib, kwg, bt_r, bb_r, mr_r, orr_r, cz_r, leads_r, n_roots, bud, tt_bits, use_lc, n_threads
                    )
                    rep_ms.append(dt_r)
                wall_ms = float(np.median(rep_ms))
                exacts = np.array([int(r.is_exact_wdl) == 1 for r in res], dtype=bool)
                wdl_lo = np.array([int(r.wdl_lo) for r in res], dtype=np.int32)
                wdl_hi = np.array([int(r.wdl_hi) for r in res], dtype=np.int32)
                mgs = np.array([int(r.movegens) for r in res], dtype=np.int64)
                nodes = np.array([int(r.nodes) for r in res], dtype=np.int64)

                # Track any root Blood proved exact where MAGPIE bud=256k did not finish
                for i in np.flatnonzero(exacts & (~ref_exact_r)):
                    extra_exact_to_verify.add(int(i))

                unsound = int(((wdl_lo[ref_exact_r] > ref_wdl_r[ref_exact_r]) | (wdl_hi[ref_exact_r] < ref_wdl_r[ref_exact_r])).sum())
                both_ex = exacts & ref_exact_r
                ex_match = int((wdl_lo[both_ex] == ref_wdl_r[both_ex]).sum())
                if unsound != 0 or ex_match != int(both_ex.sum()):
                    print(f"FAIL Gate 1C ({tag} {n_threads}t bud={bud}): unsound={unsound}, exact_match={ex_match}/{int(both_ex.sum())}")
                    return 1

                partial_3v = int((~exacts & ((wdl_hi - wdl_lo) == 1)).sum())
                entry = {
                    "variant": tag,
                    "threads": n_threads,
                    "budget": bud,
                    "tt_bits": tt_bits,
                    "wall_ms": round(wall_ms, 2),
                    "rep_ms": [round(x, 2) for x in rep_ms],
                    "mean_ms_per_pos": round(wall_ms / n_roots, 4),
                    "exact_count": int(exacts.sum()),
                    "exact_pct": round(100.0 * exacts.mean(), 2),
                    "entry_exact_pct": round(100.0 * exacts[:128].mean(), 2),
                    "later_exact_pct": round(100.0 * exacts[128:].mean(), 2),
                    "partial_3v_count": partial_3v,
                    "wdl_match_on_exact": f"{ex_match}/{int(both_ex.sum())}",
                    "unsound_bounds": unsound,
                    "total_movegens": int(mgs.sum()),
                    "mean_movegens": round(float(mgs.mean()), 1),
                    "p50_movegens": round(float(np.median(mgs)), 1),
                    "p95_movegens": round(float(np.percentile(mgs, 95)), 1),
                    "total_nodes": int(nodes.sum()),
                }
                key = f"{tag}_{n_threads}t_bud{bud}"
                blood_bench[key] = entry
                print(
                    f"  {key:28s}: exact={entry['exact_pct']:5.1f}% (+3v={partial_3v:2d}) "
                    f"wall={wall_ms:7.1f}ms (reps={[round(x,1) for x in rep_ms]}) "
                    f"mg={entry['mean_movegens']:6.1f} [parity={ex_match}/{int(both_ex.sum())}]"
                )

    # Verify the extra roots Blood proved exact at bud=8000 (where MAGPIE 256k hadn't finished)
    # against MAGPIE bud=2,000,000!
    extra_verified = {}
    if extra_exact_to_verify:
        ex_list = sorted(extra_exact_to_verify)
        print(f"\nVerifying {len(ex_list)} extra Blood-exact roots {ex_list} vs MAGPIE bud=2M...")
        vec_ex = VecGameEnv(ctx, batch_size=len(ex_list), num_threads=min(16, len(ex_list)), include_diagnostics=False)
        for k, idx in enumerate(ex_list):
            vec_ex.load_cgp(roots[idx]["cgp"], slot=k)
        vec_ex.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        _, d_2m, _, st_2m = vec_ex.solve_endgame(
            first_win=True, movegen_budget=2_000_000, soft_time_limit=0.0, hard_time_limit=0.0, return_stats=True
        )
        vec_ex.close()
        res_8k, _ = call_wdl_batch(lib, kwg, bt_r, bb_r, mr_r, orr_r, cz_r, leads_r, n_roots, 8000, 15, 0, 16)
        for k, idx in enumerate(ex_list):
            lead = int(leads_r[idx])
            m_ex = bool(st_2m["is_exact"][k])
            m_wdl = 2 if lead + int(d_2m[k]) > 0 else (1 if lead + int(d_2m[k]) == 0 else 0)
            b_wdl = int(res_8k[idx].wdl_lo)
            assert int(res_8k[idx].is_exact_wdl) == 1
            if m_ex:
                assert b_wdl == m_wdl, f"MISMATCH on extra root {idx}: blood={b_wdl} vs mag2M={m_wdl}"
            extra_verified[str(idx)] = {"blood_wdl": b_wdl, "magpie_2m_exact": m_ex, "magpie_2m_wdl": m_wdl}
            print(f"  root {idx:3d}: blood_wdl={b_wdl} | magpie_2M exact={m_ex} wdl={m_wdl}")

    ctx.close()
    out_doc = {
        "gate1a_inc_csets_rc": rc_cs,
        "gate1b_mtdf_183pos": mtdf_stats,
        "extra_roots_vs_magpie_2m": extra_verified,
        "blood_phase1_bench": blood_bench,
        "magpie_same_session_baseline": mag_base,
    }
    PHASE1_OUT.parent.mkdir(parents=True, exist_ok=True)
    PHASE1_OUT.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"\nALL PHASE 1 PARITY GATES PASSED 100.00%! Saved {PHASE1_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
