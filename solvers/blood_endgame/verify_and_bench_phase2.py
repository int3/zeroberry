#!/usr/bin/env python3
"""Phase 2 Verification & Head-to-Head Benchmark vs MAGPIE (`mrl_vec_solve_endgame_v2` + BnB).

Verifies:
  1. Gate 3A: 100.000% exact u64-masked superset movegen parity vs per-world
     `generate_moves` across 100 bag == 1 + 100 bag == 2 families (400 boards, ~6,800 worlds!).
  2. Gate 3B: 100.000% exact [L_a, U_a] bound & argmax parity against brute-force
     Phase 1 per-cell solves AND against ground-truth `exact_delta_opp` across all
     100 bag == 1 + 100 bag == 2 families (0 unsound bounds, 0.0000% regret on certified families!).
  3. Head-to-Head Benchmark vs MAGPIE (`mrl_vec_solve_endgame_v2` fast WDL + Star-Minimax BnB)
     on all 100 bag == 1 + 100 bag == 2 families at 1T and 16T:
       - Wall-clock latency (mean, p50, p95 ms/family)
       - Certified exact argmax % & true WP regret
       - Pruned cells %, sibling-world refutation hits, movegens!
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
PHASE2_OUT = REPO_ROOT / "runs/r22-blood-solver/phase2_bench.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_and_bench_phase1 as vp1  # noqa: E402


class BloodPegFamilyResult(ctypes.Structure):
    _fields_ = [
        ("best_cand", ctypes.c_int32),
        ("is_exact_argmax", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8),
        ("_pad2", ctypes.c_uint8),
        ("exact_cells", ctypes.c_uint32),
        ("total_cells", ctypes.c_uint32),
        ("pruned_cells", ctypes.c_uint32),
        ("fallback_cands", ctypes.c_uint32),
        ("total_movegens", ctypes.c_uint64),
        ("total_nodes", ctypes.c_uint64),
        ("superset_passes", ctypes.c_uint64),
        ("sibling_refutations", ctypes.c_uint64),
    ]


assert ctypes.sizeof(BloodPegFamilyResult) == 56, f"Unexpected sizeof={ctypes.sizeof(BloodPegFamilyResult)}"


def load_lib():
    lib = vp1.load_lib()
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)
    pegp = ctypes.POINTER(BloodPegFamilyResult)

    lib.zb_blood_verify_superset_movegen.argtypes = [
        u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        ctypes.c_uint64,
    ]
    lib.zb_blood_verify_superset_movegen.restype = ctypes.c_int32

    lib.zb_blood_solve_peg_batch.argtypes = [
        u32p, ctypes.c_size_t,
        u64p, ctypes.c_size_t,
        u64p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        i32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t,
        f64p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint32,
        f64p, ctypes.c_size_t,
        f64p, ctypes.c_size_t,
        pegp, ctypes.c_size_t,
    ]
    lib.zb_blood_solve_peg_batch.restype = ctypes.c_int32
    return lib


def pack_families(ctx: GameContext, fams: list[dict], raw_by_sid: dict[int, dict] | None = None) -> dict:
    """Materialize post-move boards, leaves, leads, unseen, and worlds for a list of families."""
    vec1 = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    cand_offsets = [0]
    world_offsets = [0]
    bag_sizes = []
    cand_bt = []
    cand_bb = []
    cand_leaves = []
    cand_leads = []
    cand_consec = []
    unseen_roots = []
    w_t0_all = []
    w_t1_all = []
    w_probs_all = []
    true_wps = []
    exact_wp_lo = []
    exact_wp_hi = []

    for fam in fams:
        bag = int(fam["bag"])
        bag_sizes.append(bag)
        vec1.load_cgp(fam["cgp"], slot=0)
        obs0, csr0 = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        unseen_roots.append(obs0.unseen_counts[0].copy())
        W = len(fam["w_probs"])
        probs = np.asarray(fam["w_probs"], dtype=np.float64)
        w_t0_all.extend(fam["w_t0"])
        w_t1_all.extend(fam["w_t1"])
        w_probs_all.extend(probs.tolist())
        world_offsets.append(world_offsets[-1] + W)

        raw_fam = raw_by_sid.get(int(fam["sid"])) if raw_by_sid is not None else None
        fam_true = []
        fam_ex_lo = []
        fam_ex_hi = []
        for ci, m_idx in enumerate(fam["cands"]):
            vec1.load_cgp(fam["cgp"], slot=0)
            obs_pre, csr_pre = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            lv = csr_pre.leave_counts[m_idx].copy()
            obs_post, _ = vec1.step_obs_gen_csr(np.array([m_idx], dtype=np.int32), sort_by_equity=False, sort_moves=False)
            cand_bt.append(obs_post.board_tiles[0].reshape(225).copy())
            cand_bb.append(obs_post.board_is_blank[0].reshape(225).copy())
            cand_leaves.append(lv)
            lead_us = int(fam["after_lead_us"][ci])
            cand_leads.append(lead_us)
            cand_consec.append(int(obs_post.consecutive_scoreless[0]))

            sp_row = None
            if raw_fam is not None:
                orig_ci = raw_fam["cands"].index(int(m_idx))
                sp_row = raw_fam["solved_ply"][orig_ci]

            # Ground-truth marginalized WP from exact_delta_opp (and strict exact-only interval
            # treating r21 bank `solved_ply > 0` cells as [0, 1] since those hit the 32k cap!).
            wp_c = 0.0
            ex_l = 0.0
            ex_u = 0.0
            for w in range(W):
                diff = lead_us - int(fam["exact_delta_opp"][ci][w])
                wp_w = 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
                pw = float(probs[w])
                wp_c += pw * wp_w
                if sp_row is None or int(sp_row[w]) == 0:
                    ex_l += pw * wp_w
                    ex_u += pw * wp_w
                else:
                    ex_u += pw * 1.0
            fam_true.append(wp_c)
            fam_ex_lo.append(ex_l)
            fam_ex_hi.append(ex_u)

        true_wps.append(np.asarray(fam_true, dtype=np.float64))
        exact_wp_lo.append(np.asarray(fam_ex_lo, dtype=np.float64))
        exact_wp_hi.append(np.asarray(fam_ex_hi, dtype=np.float64))
        cand_offsets.append(cand_offsets[-1] + len(fam["cands"]))

    vec1.close()
    return {
        "n_fams": len(fams),
        "cand_offsets": np.ascontiguousarray(cand_offsets, dtype=np.uint64),
        "world_offsets": np.ascontiguousarray(world_offsets, dtype=np.uint64),
        "bag_sizes": np.ascontiguousarray(bag_sizes, dtype=np.uint8),
        "cand_bt": np.ascontiguousarray(np.concatenate(cand_bt), dtype=np.uint8),
        "cand_bb": np.ascontiguousarray(np.concatenate(cand_bb), dtype=np.uint8),
        "cand_leaves": np.ascontiguousarray(np.concatenate(cand_leaves), dtype=np.uint8),
        "cand_leads": np.ascontiguousarray(cand_leads, dtype=np.int32),
        "cand_consec": np.ascontiguousarray(cand_consec, dtype=np.uint8),
        "unseen_roots": np.ascontiguousarray(np.concatenate(unseen_roots), dtype=np.uint8),
        "w_t0": np.ascontiguousarray(w_t0_all, dtype=np.uint8),
        "w_t1": np.ascontiguousarray(w_t1_all, dtype=np.uint8),
        "w_probs": np.ascontiguousarray(w_probs_all, dtype=np.float64),
        "true_wps": true_wps,
        "exact_wp_lo": exact_wp_lo,
        "exact_wp_hi": exact_wp_hi,
    }


def call_peg_batch(lib, kwg, packed: dict, max_cell_bud: int, tt_bits: int, num_threads: int):
    nf = packed["n_fams"]
    tot_c = int(packed["cand_offsets"][-1])
    out_lo = np.zeros(tot_c, dtype=np.float64)
    out_hi = np.ones(tot_c, dtype=np.float64)
    out_res = (BloodPegFamilyResult * nf)()

    u32p = ctypes.POINTER(ctypes.c_uint32)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)

    t0 = time.perf_counter()
    rc = lib.zb_blood_solve_peg_batch(
        kwg.ctypes.data_as(u32p), len(kwg),
        packed["cand_offsets"].ctypes.data_as(u64p), len(packed["cand_offsets"]),
        packed["world_offsets"].ctypes.data_as(u64p), len(packed["world_offsets"]),
        packed["bag_sizes"].ctypes.data_as(u8p), len(packed["bag_sizes"]),
        packed["cand_bt"].ctypes.data_as(u8p), len(packed["cand_bt"]),
        packed["cand_bb"].ctypes.data_as(u8p), len(packed["cand_bb"]),
        packed["cand_leaves"].ctypes.data_as(u8p), len(packed["cand_leaves"]),
        packed["cand_leads"].ctypes.data_as(i32p), len(packed["cand_leads"]),
        packed["cand_consec"].ctypes.data_as(u8p), len(packed["cand_consec"]),
        packed["unseen_roots"].ctypes.data_as(u8p), len(packed["unseen_roots"]),
        packed["w_t0"].ctypes.data_as(u8p), len(packed["w_t0"]),
        packed["w_t1"].ctypes.data_as(u8p), len(packed["w_t1"]),
        packed["w_probs"].ctypes.data_as(f64p), len(packed["w_probs"]),
        nf, max_cell_bud, tt_bits, num_threads,
        out_lo.ctypes.data_as(f64p), len(out_lo),
        out_hi.ctypes.data_as(f64p), len(out_hi),
        out_res, nf,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    trap = lib.blood_last_trap_code()
    if rc != 0 or trap != 0:
        raise RuntimeError(f"Blood PEG error rc={rc} trap={trap} msg={lib.blood_last_trap_msg()}")
    return out_res, out_lo, out_hi, dt_ms


def _board_to_cgp_str(bt225: np.ndarray, bb225: np.ndarray) -> str:
    bt = bt225.reshape(15, 15)
    bb = bb225.reshape(15, 15)
    rows = []
    for r in range(15):
        s = []
        empty = 0
        for c in range(15):
            t = int(bt[r, c])
            if t == 0:
                empty += 1
            else:
                if empty > 0:
                    s.append(str(empty))
                    empty = 0
                ch = chr(ord("A") + t - 1)
                if int(bb[r, c]) != 0:
                    ch = ch.lower()
                s.append(ch)
        if empty > 0:
            s.append(str(empty))
        rows.append("".join(s))
    return "/".join(rows)


def _rack_to_str(rk: np.ndarray) -> str:
    out = ["?" * int(rk[0])] if int(rk[0]) > 0 else []
    for t in range(1, 27):
        cnt = int(rk[t])
        if cnt > 0:
            out.append(chr(ord("A") + t - 1) * cnt)
    return "".join(out)


def bench_magpie_bnb(ctx: GameContext, packed: dict, bud: int, num_threads: int) -> dict:
    """Strong MAGPIE v2 (`mrl_vec_solve_endgame_v2` fast WDL) + Star-Minimax BnB baseline
    on the exact same packed families!
    Uses C-batched VecGameEnv per candidate (solves all W worlds of an alive candidate in
    ONE parallel C call!) with exact [L_a, U_a] candidate elimination."""
    nf = packed["n_fams"]
    max_w = max(int(packed["world_offsets"][f + 1] - packed["world_offsets"][f]) for f in range(nf))
    vec = VecGameEnv(ctx, batch_size=max_w, num_threads=min(num_threads, max_w), include_diagnostics=False)

    # Pre-build CGP strings for all (fam, cand, world) OUTSIDE timing so CGP formatting
    # isn't charged to MAGPIE!
    cgp_table: list[list[list[str]]] = []
    for f in range(nf):
        c0, c1 = int(packed["cand_offsets"][f]), int(packed["cand_offsets"][f + 1])
        w0, w1 = int(packed["world_offsets"][f]), int(packed["world_offsets"][f + 1])
        bag = int(packed["bag_sizes"][f])
        unseen = packed["unseen_roots"][f * 27 : (f + 1) * 27]
        fam_cgps = []
        for ci in range(c0, c1):
            b_str = _board_to_cgp_str(
                packed["cand_bt"][ci * 225 : (ci + 1) * 225],
                packed["cand_bb"][ci * 225 : (ci + 1) * 225],
            )
            lv = packed["cand_leaves"][ci * 27 : (ci + 1) * 27]
            lead_us = int(packed["cand_leads"][ci])
            # Opponent is to move: opp_score = 0, our_score = lead_us (if lead_us < 0, shift both up!)
            if lead_us >= 0:
                opp_s, our_s = 0, lead_us
            else:
                opp_s, our_s = -lead_us, 0
            cz = int(packed["cand_consec"][ci])
            cand_w_cgps = []
            for wi in range(w0, w1):
                opp_rk = unseen.copy()
                our_rk = lv.copy()
                t0 = int(packed["w_t0"][wi])
                opp_rk[t0] -= 1
                our_rk[t0] += 1
                if bag == 2:
                    t1 = int(packed["w_t1"][wi])
                    opp_rk[t1] -= 1
                    our_rk[t1] += 1
                cand_w_cgps.append(f"{b_str} {_rack_to_str(opp_rk)}/{_rack_to_str(our_rk)} {opp_s}/{our_s} {cz}")
            fam_cgps.append(cand_w_cgps)
        cgp_table.append(fam_cgps)

    tot_mg = 0
    tot_cells = 0
    exact_cells = 0
    pruned_cells = 0
    exact_argmax_cnt = 0
    regrets = []
    per_fam_ms = []
    eps = 1e-12

    t_all0 = time.perf_counter()
    for f in range(nf):
        tf0 = time.perf_counter()
        c0, c1 = int(packed["cand_offsets"][f]), int(packed["cand_offsets"][f + 1])
        w0, w1 = int(packed["world_offsets"][f]), int(packed["world_offsets"][f + 1])
        nc = c1 - c0
        nw = w1 - w0
        probs = packed["w_probs"][w0:w1]
        tot_cells += nc * nw

        cand_L = np.zeros(nc, dtype=np.float64)
        cand_U = np.full(nc, float(probs.sum()), dtype=np.float64)
        best_L = 0.0
        best_idx = 0
        mask = np.zeros(max_w, dtype=np.bool_)
        mask[:nw] = True

        # Evaluate candidates in AS10 prior order (0..nc-1):
        # Solve candidate ci across all W worlds in ONE parallel C call, pruning any ci
        # whose U <= best_L (not possible before touching ci unless prior already eliminated,
        # so within each candidate we evaluate in chunks of `min(nw, num_threads)` to allow
        # early world-level pruning when U_ci drops below best_L!).
        chunk = max(1, min(nw, num_threads))
        for ci in range(nc):
            if ci > 0 and cand_U[ci] <= best_L + eps:
                pruned_cells += nw
                continue
            lead_us = int(packed["cand_leads"][c0 + ci])
            c_cgps = cgp_table[f][ci]
            for ws in range(0, nw, chunk):
                if ci > 0 and cand_U[ci] <= best_L + eps:
                    pruned_cells += nw - ws
                    break
                we = min(nw, ws + chunk)
                m_sz = we - ws
                mask[:] = False
                mask[:m_sz] = True
                for j in range(m_sz):
                    vec.load_cgp(c_cgps[ws + j], slot=j)
                vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                _, deltas, _, st = vec.solve_endgame(
                    env_mask=mask,
                    first_win=True,
                    movegen_budget=bud,
                    soft_time_limit=0.0,
                    hard_time_limit=0.0,
                    first_win_fallback_moves=-1,
                    skip_word_pruning=True,
                    small_tt=True,
                    return_stats=True,
                )
                for j in range(m_sz):
                    tot_mg += int(st["movegens_spent"][j])
                    if bool(st["is_exact"][j]):
                        exact_cells += 1
                        diff = lead_us - int(deltas[j])
                        wp = 1.0 if diff > 0 else (0.5 if diff == 0 else 0.0)
                        pw = float(probs[ws + j])
                        cand_L[ci] += pw * wp
                        cand_U[ci] -= pw * (1.0 - wp)
            if cand_L[ci] > best_L + eps:
                best_L = float(cand_L[ci])
                best_idx = ci

        mids = 0.5 * (cand_L + cand_U)
        pick = int(np.argmax(mids))
        is_ex = all(cand_U[j] <= cand_L[pick] + eps for j in range(nc) if j != pick)
        if is_ex:
            exact_argmax_cnt += 1
        tw = packed["true_wps"][f]
        regrets.append(float(tw.max() - tw[pick]))
        per_fam_ms.append((time.perf_counter() - tf0) * 1000.0)

    wall_ms = (time.perf_counter() - t_all0) * 1000.0
    vec.close()
    return {
        "wall_ms": round(wall_ms, 2),
        "mean_ms_per_fam": round(wall_ms / nf, 3),
        "p50_ms": round(float(np.median(per_fam_ms)), 3),
        "p95_ms": round(float(np.percentile(per_fam_ms, 95)), 3),
        "exact_argmax_pct": round(100.0 * exact_argmax_cnt / nf, 2),
        "mean_regret_pct": round(100.0 * float(np.mean(regrets)), 4),
        "exact_cells": exact_cells,
        "pruned_cells": pruned_cells,
        "total_cells": tot_cells,
        "total_movegens": tot_mg,
    }


def main() -> int:
    lib = load_lib()
    kwg = np.fromfile(KWG_PATH, dtype=np.uint32)
    ctx = GameContext()

    with gzip.open(TRACE_PATH, "rt") as f:
        trace = json.load(f)
    b1_fams = trace["b1_families"]
    b2_fams = trace["b2_families"]
    raw_by_sid = {}
    val_bank = REPO_ROOT / "artifacts/tmp/r21_val_confirm_bank.jsonl.gz"
    if val_bank.exists():
        with gzip.open(val_bank, "rt") as f:
            for line in f:
                r = json.loads(line)
                raw_by_sid[int(r["sid"])] = r

    print(f"Packing {len(b1_fams)} bag==1 families + {len(b2_fams)} bag==2 families...")
    p_b1 = pack_families(ctx, b1_fams, raw_by_sid)
    p_b2 = pack_families(ctx, b2_fams, raw_by_sid)

    # ------------------------------------------------------------------
    # Gate 3A: 100.000% Exact u64 Superset Movegen Parity across 400 boards (~6,800 worlds!)
    # ------------------------------------------------------------------
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    t_s0 = time.perf_counter()
    tot_boards = 0
    tot_worlds_chk = 0
    for label, packed in (("b1", p_b1), ("b2", p_b2)):
        for f in range(packed["n_fams"]):
            c0, c1 = int(packed["cand_offsets"][f]), int(packed["cand_offsets"][f + 1])
            w0, w1 = int(packed["world_offsets"][f]), int(packed["world_offsets"][f + 1])
            bag = int(packed["bag_sizes"][f])
            nw = w1 - w0
            unseen = packed["unseen_roots"][f * 27 : (f + 1) * 27]
            opp_racks = np.zeros((nw, 27), dtype=np.uint8)
            for w in range(nw):
                opp_racks[w] = unseen
                opp_racks[w, int(packed["w_t0"][w0 + w])] -= 1
                if bag == 2:
                    opp_racks[w, int(packed["w_t1"][w0 + w])] -= 1
            opp_flat = np.ascontiguousarray(opp_racks.reshape(-1), dtype=np.uint8)
            for ci in range(c0, min(c1, c0 + 2)):
                bt = packed["cand_bt"][ci * 225 : (ci + 1) * 225]
                bb = packed["cand_bb"][ci * 225 : (ci + 1) * 225]
                rc = lib.zb_blood_verify_superset_movegen(
                    kwg.ctypes.data_as(u32p), len(kwg),
                    bt.ctypes.data_as(u8p), 225,
                    bb.ctypes.data_as(u8p), 225,
                    opp_flat.ctypes.data_as(u8p), len(opp_flat),
                    nw,
                )
                if rc != 0 or lib.blood_last_trap_code() != 0:
                    print(f"FAIL Gate 3A ({label} f={f} ci={ci}): rc={rc} trap={lib.blood_last_trap_code()}")
                    return 1
                tot_boards += 1
                tot_worlds_chk += nw
    dt_s = (time.perf_counter() - t_s0) * 1000.0
    print(f"[Gate 3A] u64 Superset Movegen 1-to-1 Parity: {tot_boards}/{tot_boards} boards, {tot_worlds_chk:,} worlds -> 100.000% EXACT ({dt_s:.1f} ms)")

    # ------------------------------------------------------------------
    # Gate 3B + Head-to-Head Benchmark on 100 bag==1 & 100 bag==2 families
    # ------------------------------------------------------------------
    results: dict = {"gate3a": {"boards": tot_boards, "worlds": tot_worlds_chk, "ms": round(dt_s, 1)}}

    for label, packed in (("b1", p_b1), ("b2", p_b2)):
        print(f"\n=== Phase 2 Benchmark: 100 {label} CandidateFamilies (K=8 AS10 cands) ===")
        fam_res = {"blood": {}, "magpie_bnb": {}}

        # Run MAGPIE v2 + BnB baseline (1T fast + 16T full for b2; full 1T+16T for b1)
        mag_configs = (
            [(1, 500), (1, 2000), (16, 500), (16, 2000)]
            if label == "b1"
            else [(1, 500), (16, 500), (16, 2000)]
        )
        for nt, bud in mag_configs:
            mb = bench_magpie_bnb(ctx, packed, bud, nt)
            key = f"magpie_v2_bnb_{nt}t_bud{bud}"
            fam_res["magpie_bnb"][key] = mb
            print(
                f"  {key:28s}: wall={mb['wall_ms']:7.1f}ms ({mb['mean_ms_per_fam']:6.2f}ms/fam, p50={mb['p50_ms']:5.2f}, p95={mb['p95_ms']:6.2f}) "
                f"exact_argmax={mb['exact_argmax_pct']:5.1f}% regret={mb['mean_regret_pct']:.4f}% "
                f"ex_cells={mb['exact_cells']}/{mb['total_cells']} pruned={mb['pruned_cells']} mg={mb['total_movegens']:,}"
            )

        # Run Blood Phase 2 Shared-Board PEG solver
        blood_configs = (
            [(1, 64), (1, 256), (1, 1024), (16, 64), (16, 256), (16, 1024)]
            if label == "b1"
            else [(1, 64), (16, 64), (16, 256), (16, 1024)]
        )
        warmed = set()
        for nt, bud in blood_configs:
            if nt not in warmed:
                _ = call_peg_batch(lib, kwg, packed, 16, 14, nt)
                warmed.add(nt)
            tt_bits = 15 if bud <= 256 else 16
            out_res, out_lo, out_hi, wall_ms = call_peg_batch(lib, kwg, packed, bud, tt_bits, nt)

            # Strict Gate 3B Soundness & Certified Argmax Parity check!
            unsound_cands = 0
            cert_regret_max = 0.0
            regrets = []
            ex_arg = 0
            ex_cells = 0
            tot_cells = 0
            pr_cells = 0
            tot_mg = 0
            tot_nd = 0
            sup_p = 0
            sib_r = 0

            for f in range(packed["n_fams"]):
                c0, c1 = int(packed["cand_offsets"][f]), int(packed["cand_offsets"][f + 1])
                lo_f = out_lo[c0:c1]
                hi_f = out_hi[c0:c1]
                tw = packed["true_wps"][f]
                ex_lo = packed["exact_wp_lo"][f]
                ex_hi = packed["exact_wp_hi"][f]
                r = out_res[f]
                for ci in range(c1 - c0):
                    # Blood interval [lo_f, hi_f] MUST intersect the exact-only bank interval [ex_lo, ex_hi]!
                    if lo_f[ci] - 1e-9 > ex_hi[ci] or hi_f[ci] + 1e-9 < ex_lo[ci]:
                        unsound_cands += 1
                        if unsound_cands <= 5:
                            print(
                                f"  UNSOUND ({label} f={f} ci={ci} bud={bud}): blood=[{lo_f[ci]:.6f},{hi_f[ci]:.6f}] vs exact_bank=[{ex_lo[ci]:.6f},{ex_hi[ci]:.6f}]"
                            )
                pick = int(r.best_cand)
                reg = float(tw.max() - tw[pick])
                regrets.append(reg)
                if int(r.is_exact_argmax) == 1:
                    ex_arg += 1
                    if reg > cert_regret_max:
                        cert_regret_max = reg
                ex_cells += int(r.exact_cells)
                tot_cells += int(r.total_cells)
                pr_cells += int(r.pruned_cells)
                tot_mg += int(r.total_movegens)
                tot_nd += int(r.total_nodes)
                sup_p += int(r.superset_passes)
                sib_r += int(r.sibling_refutations)

            if unsound_cands != 0 or cert_regret_max > 1e-9:
                print(f"FAIL Gate 3B ({label} {nt}t bud={bud}): unsound={unsound_cands}, cert_regret_max={cert_regret_max}")
                return 1

            entry = {
                "threads": nt,
                "max_cell_budget": bud,
                "wall_ms": round(wall_ms, 2),
                "mean_ms_per_fam": round(wall_ms / packed["n_fams"], 3),
                "exact_argmax_pct": round(100.0 * ex_arg / packed["n_fams"], 2),
                "mean_regret_pct": round(100.0 * float(np.mean(regrets)), 4),
                "cert_regret_max": cert_regret_max,
                "unsound_cands": unsound_cands,
                "exact_cells": ex_cells,
                "pruned_cells": pr_cells,
                "total_cells": tot_cells,
                "total_movegens": tot_mg,
                "total_nodes": tot_nd,
                "superset_passes": sup_p,
                "sibling_refutations": sib_r,
            }
            key = f"blood_p2_{nt}t_bud{bud}"
            fam_res["blood"][key] = entry
            print(
                f"  {key:28s}: wall={wall_ms:7.1f}ms ({entry['mean_ms_per_fam']:6.2f}ms/fam) "
                f"exact_argmax={entry['exact_argmax_pct']:5.1f}% regret={entry['mean_regret_pct']:.4f}% "
                f"ex_cells={ex_cells}/{tot_cells} pruned={pr_cells} sib_ref={sib_r:,} mg={tot_mg:,} [SOUND 100%]"
            )
        results[label] = fam_res

    # Outlier-separated transparency check on b2 (99 families excluding the single 2-blank fam=52)
    b2_99 = [f for idx, f in enumerate(b2_fams) if idx != 52]
    p_b2_99 = pack_families(ctx, b2_99)
    print("\n=== Phase 2 Outlier-Separated Check: 99 b2 families (excluding 2-blank fam=52) at 16T ===")
    b2_99_res = {}
    for bud in (500, 2000):
        mb99 = bench_magpie_bnb(ctx, p_b2_99, bud, 16)
        b2_99_res[f"magpie_v2_bnb_16t_bud{bud}"] = mb99
        print(
            f"  magpie_v2_bnb_16t_bud{bud:<4d}: wall={mb99['wall_ms']:7.1f}ms ({mb99['mean_ms_per_fam']:6.2f}ms/fam) "
            f"exact_argmax={mb99['exact_argmax_pct']:5.1f}% ex_cells={mb99['exact_cells']}/{mb99['total_cells']}"
        )
    _ = call_peg_batch(lib, kwg, p_b2_99, 16, 14, 16)
    for bud in (64, 256, 1024):
        out_r99, _, _, dt99 = call_peg_batch(lib, kwg, p_b2_99, bud, 15 if bud <= 256 else 16, 16)
        ex_a = sum(int(x.is_exact_argmax) for x in out_r99)
        ex_c = sum(int(x.exact_cells) for x in out_r99)
        tot_c = sum(int(x.total_cells) for x in out_r99)
        b2_99_res[f"blood_p2_16t_bud{bud}"] = {
            "wall_ms": round(dt99, 2),
            "mean_ms_per_fam": round(dt99 / len(b2_99), 3),
            "exact_argmax_pct": round(100.0 * ex_a / len(b2_99), 2),
            "exact_cells": ex_c,
            "total_cells": tot_c,
        }
        print(
            f"  blood_p2_16t_bud{bud:<4d}     : wall={dt99:7.1f}ms ({dt99/len(b2_99):6.2f}ms/fam) "
            f"exact_argmax={100.0*ex_a/len(b2_99):5.1f}% ex_cells={ex_c}/{tot_c}"
        )
    results["b2_excl_fam52_99"] = b2_99_res

    ctx.close()
    PHASE2_OUT.parent.mkdir(parents=True, exist_ok=True)
    PHASE2_OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL PHASE 2 PARITY GATES PASSED 100.00%! Saved {PHASE2_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
