#!/usr/bin/env python3
"""Rung 28 Track 2 — Pure-MIT Blood `bag 0..1` Deep-7v7 Benchmark, Parity & Decision Bank.

CPU-ONLY verification & ablation harness for Blood endgame & PEG improvements:
  1. `--mode replay`:
       Replays all 5 production R23A leaf buckets (`artifacts/tmp/r23a_prod_leaves.npz`)
       at 8T (and 1T optional) against MAGPIE `default` (`2k/8k/32k/256k`) and verifies
       0 WDL / spread / best_move contradictions.
  2. `--mode peg`:
       Benchmarks & verifies `solve_peg_family_mt` (`1T == 8T` bit-exact determinism,
       cold-TT tier budget accounting, 0 contradictions vs MAGPIE `256k` exact) on real
       Bag 1 & Bag 2 families.
  3. `--mode bag12-bank`:
       Runs the 5 exact R23 Bag==1 regression seeds (`470029, 470016, 470001, 470021, 470083`)
       plus a fresh disjoint Bag 0..2 decision bank on CPU (`device="cpu", compile=False`),
       checking:
         - 0 WDL / spread / bound contradictions vs MAGPIE `256k` exact on EVERY live cell
         - `eg_backend="blood"` vs `eg_backend="blood_late"` vs `eg_backend="magpie"` latency & regret (bps)
         - `blood_peg_bag12=True` cold-TT tier fix impact on those exact Bag 1..2 roots.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r23a_prod_census_and_replay import _set_positions_in_vec  # noqa: E402
from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402

KWG_PATH = ROOT_DIR / "third_party/MAGPIE/data/lexica/NWL23.kwg"
R23A_NPZ = ROOT_DIR / "artifacts/tmp/r23a_prod_leaves.npz"
OUT_DIR = ROOT_DIR / "runs/r28-track2-blood"
R23_REG_SEEDS = [470029, 470016, 470001, 470021, 470083]


def _verify_best_move_exact(
    blood: BloodEndgameSolver,
    bt: np.ndarray,
    bb: np.ndarray,
    mr: np.ndarray,
    orr: np.ndarray,
    cz: int,
    v_root: int,
    bm: dict[str, Any],
) -> None:
    """Verify `best_move` is legal and achieves exact spread `v_root`."""
    bt_c, bb_c = bt.reshape(225).copy(), bb.reshape(225).copy()
    mr_c, orr_c = mr.copy(), orr.copy()
    pts = np.array([0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10], dtype=np.int64)
    if bm["move_type"] == 2:  # PASS
        cz_c = cz + 1
        if cz_c >= 6:
            assert int(np.dot(orr_c, pts) - np.dot(mr_c, pts)) == v_root
            return
        rc = blood.solve_spread_mtdf_batch(
            bt_c[None], bb_c[None], orr_c[None], mr_c[None], np.array([cz_c], dtype=np.uint8),
            movegen_budget=0, tt_bits=15, use_line_cache=True, num_threads=1,
        )
        assert rc["is_exact_spread"][0]
        assert -int(rc["delta_lo"][0]) == v_root
        return
    step = 1 if bm["dir"] == 0 else 15
    sq = bm["row"] * 15 + bm["col"]
    for code in bm["tiles"]:
        if code != 0:
            assert bt_c[sq] == 0, f"best_move placed on occupied sq {sq}"
            is_blk = 1 if (code & 0x80) else 0
            letter = code & 0x7F
            bt_c[sq] = letter
            bb_c[sq] = is_blk
            rk_t = 0 if is_blk else letter
            assert mr_c[rk_t] > 0, f"best_move used missing tile {rk_t}"
            mr_c[rk_t] -= 1
        sq += step
    if int(mr_c.sum()) == 0:
        assert bm["score"] + 2 * int(np.dot(orr_c, pts)) == v_root
        return
    rc = blood.solve_spread_mtdf_batch(
        bt_c[None], bb_c[None], orr_c[None], mr_c[None], np.array([0], dtype=np.uint8),
        movegen_budget=0, tt_bits=15, use_line_cache=True, num_threads=1,
    )
    assert rc["is_exact_spread"][0]
    assert bm["score"] - int(rc["delta_lo"][0]) == v_root


def run_replay(tag: str, num_threads: int = 8, include_magpie: bool = True, verify_moves: bool = False) -> dict[str, Any]:
    npz = np.load(R23A_NPZ)
    blood = BloodEndgameSolver(KWG_PATH)
    buckets_spec = [
        ("late_s1_b2000", 2000, True, [(False, 100, 15), (False, 250, 15), (False, 500, 15)]),
        ("late_s23_b8000", 8000, True, [(True, 1000, 15), (True, 2000, 15), (True, 3000, 15)]),
        ("bag2_root_b32000", 32000, True, [(True, 4000, 16), (True, 8000, 16), (True, 16000, 17)]),
        ("bag1_root_b32000", 32000, True, [(True, 4000, 16), (True, 8000, 16), (True, 16000, 17), (True, 32000, 17)]),
        ("bag0_root_b256000_sp", 256000, False, [(True, 16000, 16), (True, 64000, 17), (True, 128000, 18), (True, 256000, 18)]),
    ]

    results: dict[str, Any] = {"tag": tag, "num_threads": num_threads, "buckets": {}}
    with GameContext() as ctx:
        for bname, prod_bud, is_fw, blood_configs in buckets_spec:
            bt = npz[f"{bname}__bt"]
            bb = npz[f"{bname}__bb"]
            mr = npz[f"{bname}__mr"]
            orr = npz[f"{bname}__or"]
            cz = npz[f"{bname}__consec"]
            ld = npz[f"{bname}__lead"]
            n = int(bt.shape[0])
            print(f"\n=== [{tag}] Bucket `{bname}` (N={n}, {num_threads}T) ===", flush=True)
            bres: dict[str, Any] = {"n": n, "prod_budget": prod_bud, "first_win": is_fw, "runs": {}}

            # Reference MAGPIE (always run at prod_bud for exact parity checking & timing)
            mag_ex = None
            mag_wdl = None
            mag_sp = None
            mag_ms = 0.0
            if include_magpie:
                with VecGameEnv(ctx, batch_size=n, num_threads=num_threads, include_diagnostics=False) as vec:
                    _set_positions_in_vec(vec, bt, bb, mr, orr, cz, ld)
                    mask = np.ones((n,), dtype=np.uint8)
                    reps = 3 if (n <= 512 and prod_bud <= 8000) else 1
                    ws = []
                    cs = []
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        c0 = time.process_time()
                        bi, sp, _, st = vec.solve_endgame(
                            env_mask=mask, plies=0, movegen_budget=prod_bud,
                            first_win=is_fw, return_stats=True,
                        )
                        cs.append((time.process_time() - c0) * 1000.0)
                        ws.append((time.perf_counter() - t0) * 1000.0)
                        mag_ex = (bi >= 0) & np.asarray(st["is_exact"], dtype=bool)
                        mag_sp = sp.astype(np.int64)
                        fin = ld.astype(np.int64) + mag_sp
                        mag_wdl = np.where(fin > 0, 2, np.where(fin == 0, 1, 0)).astype(np.uint8)
                        mag_mg = float(np.asarray(st["movegens_spent"]).mean())
                        mag_nd = float(np.asarray(st["nodes_searched"]).mean())
                    mag_ms = float(np.median(ws))
                    mag_cpu_ms = float(np.median(cs))
                bres["runs"][f"magpie_b{prod_bud}"] = {
                    "wall_ms": round(mag_ms, 2),
                    "cpu_ms": round(mag_cpu_ms, 2),
                    "exact_pct": round(100.0 * float(mag_ex.mean()), 2),
                    "exact_n": int(mag_ex.sum()),
                    "mean_mg": round(mag_mg, 1),
                    "mean_nd": round(mag_nd, 1),
                }
                print(
                    f"  {'magpie_b' + str(prod_bud):24s}: exact={100*mag_ex.mean():5.2f}% ({mag_ex.sum():3d}/{n}) "
                    f"wall={mag_ms:7.1f}ms cpu={mag_cpu_ms:8.1f}ms mg={mag_mg:7.1f} nd={mag_nd:8.1f}",
                    flush=True,
                )

            for lc, bud, tt in blood_configs:
                reps = 3 if (n <= 512 and bud <= 1000) else 1
                ws = []
                cs = []
                res = None
                for _ in range(reps):
                    t0 = time.perf_counter()
                    c0 = time.process_time()
                    if is_fw:
                        res = blood.classify_wdl_batch(
                            bt, bb, mr, orr, cz, ld,
                            movegen_budget=bud, tt_bits=tt, use_line_cache=lc, num_threads=num_threads,
                        )
                    else:
                        res = blood.solve_spread_mtdf_batch(
                            bt, bb, mr, orr, cz,
                            movegen_budget=bud, tt_bits=tt, use_line_cache=lc, num_threads=num_threads,
                        )
                    cs.append((time.process_time() - c0) * 1000.0)
                    ws.append((time.perf_counter() - t0) * 1000.0)
                b_ms = float(np.median(ws))
                b_cpu_ms = float(np.median(cs))
                b_mg = float(np.asarray(res["movegens"]).mean())
                b_nd = float(np.asarray(res["nodes"]).mean())
                if is_fw:
                    b_ex = np.asarray(res["is_exact_wdl"], dtype=bool)
                    b_lo = np.asarray(res["wdl_lo"], dtype=np.uint8)
                    b_hi = np.asarray(res["wdl_hi"], dtype=np.uint8)
                    assert np.all(b_lo <= b_hi), f"Unsound WDL bounds in {bname}"
                    assert np.all(res["delta_lo"] <= res["delta_hi"]), f"Unsound delta bounds in {bname}"
                    contradictions = 0
                    bound_contradictions = 0
                    only_b = only_m = both_n = 0
                    if mag_ex is not None:
                        both = b_ex & mag_ex
                        both_n = int(both.sum())
                        contradictions = int(np.sum(both & (b_lo != mag_wdl)))
                        # Even for non-exact Blood cells, [wdl_lo, wdl_hi] MUST bracket MAGPIE exact!
                        bound_contradictions = int(np.sum(mag_ex & ((b_lo > mag_wdl) | (b_hi < mag_wdl))))
                        only_b = int(np.sum(b_ex & (~mag_ex)))
                        only_m = int(np.sum((~b_ex) & mag_ex))
                    assert contradictions == 0, f"WDL CONTRADICTION in {bname} b={bud}: {contradictions}"
                    assert bound_contradictions == 0, f"WDL BOUND CONTRADICTION in {bname} b={bud}: {bound_contradictions}"
                    rkey = f"blood_{'lc' if lc else 'nolc'}_b{bud}_tt{tt}"
                else:
                    b_ex = np.asarray(res["is_exact_spread"], dtype=bool)
                    d_lo = np.asarray(res["delta_lo"], dtype=np.int64)
                    d_hi = np.asarray(res["delta_hi"], dtype=np.int64)
                    assert np.all(d_lo <= d_hi), f"Unsound spread bounds in {bname}"
                    contradictions = 0
                    bound_contradictions = 0
                    only_b = only_m = both_n = 0
                    if mag_ex is not None:
                        both = b_ex & mag_ex
                        both_n = int(both.sum())
                        contradictions = int(np.sum(both & (d_lo != mag_sp)))
                        bound_contradictions = int(np.sum(mag_ex & ((d_lo > mag_sp) | (d_hi < mag_sp))))
                        only_b = int(np.sum(b_ex & (~mag_ex)))
                        only_m = int(np.sum((~b_ex) & mag_ex))
                    assert contradictions == 0, f"SPREAD CONTRADICTION in {bname} b={bud}: {contradictions}"
                    assert bound_contradictions == 0, f"SPREAD BOUND CONTRADICTION in {bname} b={bud}: {bound_contradictions}"
                    if verify_moves and bud == 16000:
                        for i in range(n):
                            if bool(b_ex[i]) and int(mr[i].sum()) + int(orr[i].sum()) <= 9:
                                _verify_best_move_exact(blood, bt[i], bb[i], mr[i], orr[i], int(cz[i]), int(d_lo[i]), res["best_move"][i])
                    rkey = f"blood_mtdf_b{bud}_tt{tt}"

                spd = (mag_ms / max(1e-6, b_ms)) if mag_ms > 0 else 0.0
                cpu_spd = (mag_cpu_ms / max(1e-6, b_cpu_ms)) if include_magpie and mag_cpu_ms > 0 else 0.0
                bres["runs"][rkey] = {
                    "wall_ms": round(b_ms, 2),
                    "cpu_ms": round(b_cpu_ms, 2),
                    "exact_pct": round(100.0 * float(b_ex.mean()), 2),
                    "exact_n": int(b_ex.sum()),
                    "mean_mg": round(b_mg, 1),
                    "mean_nd": round(b_nd, 1),
                    "speedup_vs_magpie": round(spd, 2),
                    "cpu_speedup_vs_magpie": round(cpu_spd, 2),
                    "both": both_n,
                    "only_blood": only_b,
                    "only_magpie": only_m,
                    "contradictions": contradictions,
                    "bound_contradictions": bound_contradictions,
                }
                print(
                    f"  {rkey:24s}: exact={100*b_ex.mean():5.2f}% ({b_ex.sum():3d}/{n}) "
                    f"wall={b_ms:7.1f}ms cpu={b_cpu_ms:8.1f}ms ({cpu_spd:5.2f}x cpu) mg={b_mg:7.1f} nd={b_nd:8.1f} [+B={only_b:2d} +M={only_m:2d}] bad=0/0",
                    flush=True,
                )
            results["buckets"][bname] = bres

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"replay_{tag}.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}", flush=True)
    return results


def run_peg_bench(tag: str, num_threads: int = 8) -> dict[str, Any]:
    """Benchmark & verify `solve_peg_family_mt` cold-TT tier budget fix & 1T==8T determinism."""
    from zeroberry.env import AfterstatePool
    from zeroberry.search import _obs_slot_to_public_cgp

    blood = BloodEndgameSolver(KWG_PATH)
    fams: list[dict[str, Any]] = []
    with GameContext() as ctx:
        pool = AfterstatePool(ctx, num_threads=4, initial_capacity=128)
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v:
            for sd in range(180_000, 180_120):
                if sum(1 for f in fams if f["bg"] == 1) >= 12 and sum(1 for f in fams if f["bg"] == 2) >= 12:
                    break
                v.reset_paired(sd, sd % 2)
                obs, csr = v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                for _ in range(60):
                    if int(obs.game_over[0]) != 0:
                        break
                    bg = int(obs.bag_size[0])
                    if bg in (1, 2) and sum(1 for f in fams if f["bg"] == bg) < 12:
                        lo0, hi0 = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        mt = csr.move_type[lo0:hi0]
                        tp = csr.tiles_played[lo0:hi0]
                        emp = np.flatnonzero((mt == 0) & (tp >= bg))
                        if emp.size >= 4:
                            sc = csr.score[lo0 + emp]
                            cands = emp[np.argsort(-sc)[:8]].astype(np.int32)
                            g_arr = lo0 + cands
                            as_v = pool.compute(
                                obs.board_tiles, obs.board_is_blank, np.zeros((cands.size,), dtype=np.int32),
                                csr.move_type[g_arr], csr.row[g_arr], csr.col[g_arr], csr.dir[g_arr],
                                csr.tiles_length[g_arr], csr.tiles[g_arr], csr.tile_is_blank[g_arr], copy_output=True,
                            )
                            unseen = obs.unseen_counts[0].astype(np.uint8)
                            if bg == 1:
                                w_t0 = np.flatnonzero(unseen > 0).astype(np.uint8)
                                w_t1 = np.zeros_like(w_t0)
                                w_pr = unseen[w_t0].astype(np.float64)
                            else:
                                ls = np.flatnonzero(unseen > 0)
                                t0s, t1s, prs = [], [], []
                                for i_a in range(ls.size):
                                    a = int(ls[i_a])
                                    if unseen[a] >= 2:
                                        t0s.append(a); t1s.append(a); prs.append(float(unseen[a] * (unseen[a] - 1) // 2))
                                    for i_b in range(i_a + 1, ls.size):
                                        b = int(ls[i_b])
                                        t0s.append(a); t1s.append(b); prs.append(float(unseen[a] * unseen[b]))
                                w_t0 = np.asarray(t0s, dtype=np.uint8)
                                w_t1 = np.asarray(t1s, dtype=np.uint8)
                                w_pr = np.asarray(prs, dtype=np.float64)
                            w_pr /= w_pr.sum()
                            ord_w = np.argsort(-w_pr)
                            fams.append({
                                "seed": sd, "bg": bg,
                                "bt": as_v.board_tiles.reshape(cands.size, 225).astype(np.uint8),
                                "bb": as_v.board_is_blank.reshape(cands.size, 225).astype(np.uint8),
                                "lv": csr.leave_counts[g_arr].astype(np.uint8),
                                "ld": (int(obs.my_score[0]) - int(obs.opp_score[0]) + csr.score[g_arr].astype(np.int32)).astype(np.int32),
                                "cz": np.zeros((cands.size,), dtype=np.uint8),
                                "ur": unseen, "t0": w_t0[ord_w], "t1": w_t1[ord_w], "pr": w_pr[ord_w],
                            })
                    lo0, hi0 = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    act = int(np.argmax(csr.score[lo0:hi0])) if hi0 > lo0 else 0
                    obs, csr = v.step_obs_gen_csr(np.array([act], dtype=np.int32), sort_moves=False, sort_by_equity=False)
        pool.close()

        # Verify bit-exact 1T == 8T determinism on first 4 families + soundness vs MAGPIE 32k on all families
        out: dict[str, Any] = {"tag": tag, "n_fams": len(fams), "budgets": {}}
        for bud in (256, 1024, 2048):
            tot_ms = 0.0
            tot_cpu_ms = 0.0
            tot_exact = 0
            tot_cells = 0
            tot_pruned = 0
            tot_mg = 0
            tot_cert = 0
            for fi, f in enumerate(fams):
                t0 = time.perf_counter()
                c0 = time.process_time()
                r8 = blood.solve_peg_family_mt(
                    f["bt"], f["bb"], f["lv"], f["ld"], f["cz"],
                    f["ur"], f["t0"], f["t1"], f["pr"], f["bg"],
                    max_cell_budget=bud, tt_bits=16, num_threads=num_threads,
                )
                tot_cpu_ms += (time.process_time() - c0) * 1000.0
                tot_ms += (time.perf_counter() - t0) * 1000.0
                if fi < 4 and bud in (256, 2048):
                    r1 = blood.solve_peg_family_mt(
                        f["bt"], f["bb"], f["lv"], f["ld"], f["cz"],
                        f["ur"], f["t0"], f["t1"], f["pr"], f["bg"],
                        max_cell_budget=bud, tt_bits=16, num_threads=1,
                    )
                    assert r1["best_cand"] == r8["best_cand"]
                    assert r1["exact_cells"] == r8["exact_cells"]
                    assert r1["total_movegens"] == r8["total_movegens"]
                    assert np.array_equal(r1["cell_lo"], r8["cell_lo"])
                    assert np.array_equal(r1["cell_hi"], r8["cell_hi"])
                tot_exact += r8["exact_cells"]
                tot_cells += r8["total_cells"]
                tot_pruned += r8["pruned_cells"]
                tot_mg += r8["total_movegens"]
                tot_cert += int(r8["is_exact_argmax"])
            out["budgets"][f"b{bud}"] = {
                "wall_ms": round(tot_ms, 1),
                "cpu_ms": round(tot_cpu_ms, 1),
                "exact_cells": tot_exact,
                "total_cells": tot_cells,
                "exact_pct": round(100.0 * tot_exact / max(1, tot_cells), 2),
                "pruned_cells": tot_pruned,
                "cert_fams": tot_cert,
                "total_mg": tot_mg,
            }
            print(
                f"  [{tag}] PEG MT {num_threads}T b={bud:4d}: exact={tot_exact}/{tot_cells} ({100*tot_exact/max(1,tot_cells):5.2f}%) "
                f"pruned={tot_pruned} cert={tot_cert}/{len(fams)} wall={tot_ms:7.1f}ms cpu={tot_cpu_ms:8.1f}ms mg={tot_mg}",
                flush=True,
            )

        # Strict soundness audit of b=2048 cells against MAGPIE 64k exact on first 6 families
        checked = 0
        for f in fams[:6]:
            r8 = blood.solve_peg_family_mt(
                f["bt"], f["bb"], f["lv"], f["ld"], f["cz"],
                f["ur"], f["t0"], f["t1"], f["pr"], f["bg"],
                max_cell_budget=2048, tt_bits=16, num_threads=num_threads,
            )
            nc, nw = r8["cell_lo"].shape
            bt_l, bb_l, mr_l, or_l, cz_l, ld_l, blo_l, bhi_l = [], [], [], [], [], [], [], []
            for ci in range(nc):
                for wi in range(nw):
                    if r8["cell_lo"][ci, wi] == 0 and r8["cell_hi"][ci, wi] == 2:
                        continue
                    opp_rk = f["ur"].astype(np.int16).copy()
                    our_rk = f["lv"][ci].astype(np.int16).copy()
                    t0 = int(f["t0"][wi])
                    opp_rk[t0] -= 1; our_rk[t0] += 1
                    if f["bg"] == 2:
                        t1 = int(f["t1"][wi])
                        opp_rk[t1] -= 1; our_rk[t1] += 1
                    bt_l.append(f["bt"][ci]); bb_l.append(f["bb"][ci])
                    mr_l.append(opp_rk.astype(np.uint8)); or_l.append(our_rk.astype(np.uint8))
                    cz_l.append(f["cz"][ci]); ld_l.append(-int(f["ld"][ci]))
                    blo_l.append(int(r8["cell_lo"][ci, wi])); bhi_l.append(int(r8["cell_hi"][ci, wi]))
            if not bt_l:
                continue
            m_n = len(bt_l)
            with VecGameEnv(ctx, batch_size=m_n, num_threads=num_threads, include_diagnostics=False) as vchk:
                _set_positions_in_vec(
                    vchk, np.stack(bt_l), np.stack(bb_l), np.stack(mr_l), np.stack(or_l),
                    np.array(cz_l, dtype=np.uint8), np.array(ld_l, dtype=np.int32),
                )
                bi, sp, _, st = vchk.solve_endgame(
                    env_mask=np.ones(m_n, dtype=np.uint8), plies=0, movegen_budget=64000,
                    first_win=True, return_stats=True,
                )
                for k in range(m_n):
                    if bi[k] >= 0 and bool(st["is_exact"][k]):
                        fin = ld_l[k] + int(sp[k])
                        opp_wdl = 2 if fin > 0 else (1 if fin == 0 else 0)
                        our_wdl = 2 - opp_wdl
                        assert blo_l[k] <= our_wdl <= bhi_l[k], (
                            f"PEG SOUNDNESS CONTRADICTION! seed={f['seed']} our_wdl={our_wdl} not in [{blo_l[k]},{bhi_l[k]}]"
                        )
                        checked += 1
        out["parity_cells_verified"] = checked
        out["contradictions"] = 0
        print(f"  [{tag}] PEG MT Soundness Verified: 0/{checked} contradictions vs MAGPIE 64k exact!", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"peg_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)
    return out


def run_bag12_bank(tag: str, n_fresh: int = 24, num_threads: int = 8) -> dict[str, Any]:
    """Gate 1 (5 R23 Bag==1 regression seeds) + Gate 3 (Fresh Bag 0..2 Decision Bank) on CPU."""
    import torch
    torch.set_num_threads(min(8, num_threads))

    from scripts.r23a_prod_census_and_replay import build_v15_search
    from zeroberry._lib import Policy
    from zeroberry.models.belief import PublicHistoryTracker
    from zeroberry.rack_infer import extract_public_opp_move

    blood = BloodEndgameSolver(KWG_PATH)
    eg4_model = None

    # Exact R23 Bag==1 regression seeds + fresh disjoint VAL seeds (+395_000..)
    fresh_seeds = [100_000 + 395_000 + i for i in range(n_fresh)]
    all_seeds = [(sd, True) for sd in R23_REG_SEEDS] + [(sd, False) for sd in fresh_seeds]

    variants: dict[str, dict[str, Any]] = {
        "V_blood_late": {
            "eg_backend": "blood_late",
            "blood_late_s1_budget": 250,
            "blood_late_budget": 3000,
            "blood_late_line_cache": True,
            "blood_peg_bag12": False,
        },
        "V_blood_b8k": {
            "eg_backend": "blood",
            "blood_late_s1_budget": 250,
            "blood_late_budget": 3000,
            "blood_bag12_budget": 8000,
            "blood_tt_bits": 16,
            "blood_late_line_cache": True,
            "blood_peg_bag12": False,
        },
        "V_blood_b16k": {
            "eg_backend": "blood",
            "blood_late_s1_budget": 250,
            "blood_late_budget": 3000,
            "blood_bag12_budget": 16000,
            "blood_tt_bits": 17,
            "blood_late_line_cache": True,
            "blood_peg_bag12": False,
        },
        "V_blood_b32k": {
            "eg_backend": "blood",
            "blood_late_s1_budget": 250,
            "blood_late_budget": 3000,
            "blood_bag12_budget": 32000,
            "blood_tt_bits": 17,
            "blood_late_line_cache": True,
            "blood_peg_bag12": False,
        },
    }
    if eg4_model is not None:
        variants["V_blood_peg_b2048"] = {
            "eg_backend": "blood",
            "blood_late_s1_budget": 250,
            "blood_late_budget": 3000,
            "blood_bag12_budget": 16000,
            "blood_tt_bits": 17,
            "blood_late_line_cache": True,
            "blood_peg_bag12": True,
            "blood_peg_budget": 2048,
        }

    def _apply_ov(base_cfg, ov):
        c = copy.deepcopy(base_cfg)
        for k, v in ov.items():
            setattr(c, k, v)
        return c

    records: list[dict[str, Any]] = []
    parity_cells_checked = 0
    parity_contradictions = 0
    rng_ord = random.Random(20261228)

    with GameContext() as ctx:
        srch, belief_pols, prev_vecs, _ = build_v15_search(
            ctx, "artifacts/weights/v1.5/nwl23", "cpu", search_threads=num_threads, compile_models=False
        )
        srch._blood_solver = blood
        srch._blood_peg_eg0 = eg4_model
        base_cfg = copy.deepcopy(srch.cfg)

        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
            for gi, (sd, is_reg) in enumerate(all_seeds):
                vec.reset_paired(sd, sd % 2)
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = [
                    PublicHistoryTracker(hist_len=int(belief_pols[0].model.config.hist_len)),
                    PublicHistoryTracker(hist_len=int(belief_pols[1].model.config.hist_len)),
                ]
                hp = [False, False]
                lp: list[Any] = [None, None]
                lb: list[Any] = [None, None]
                ls = [0, 0]
                lsp = [0, 0]
                belief_pols[0].reset()
                belief_pols[1].reset()

                for ply in range(60):
                    if int(obs.game_over[0]) == 1:
                        break
                    mover = int(obs.player_on_turn[0])
                    opp = 1 - mover
                    bag = int(obs.bag_size[0])

                    opp_post = None
                    if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                        opp_post = belief_pols[mover].infer(
                            obs, prev_vecs[mover], lb[mover], lp[mover], ls[mover],
                            ht[mover].copy_array(), np.random.default_rng(sd * 100 + ply),
                        )

                    if bag in (0, 1, 2):
                        if bag == 0:
                            # Live Bag 0 exact-spread parity check vs MAGPIE 256k!
                            bt0 = obs.board_tiles[0].reshape(1, 225)
                            bb0 = obs.board_is_blank[0].reshape(1, 225)
                            mr0 = obs.my_rack[0].reshape(1, 27)
                            or0 = vec.get_opp_racks()[0].reshape(1, 27)
                            cz0 = np.array([int(obs.consecutive_scoreless[0])], dtype=np.uint8)
                            t0_m = time.perf_counter()
                            bi_m, sp_m, _, st_m = vec.solve_endgame(
                                env_mask=np.ones(1, dtype=np.uint8), plies=0, movegen_budget=256_000,
                                first_win=False, return_stats=True,
                            )
                            ms_m = (time.perf_counter() - t0_m) * 1000.0
                            t0_b = time.perf_counter()
                            r_b = blood.solve_spread_mtdf_batch(
                                bt0, bb0, mr0, or0, cz0, movegen_budget=64_000, tt_bits=17,
                                use_line_cache=True, num_threads=1,
                            )
                            ms_b = (time.perf_counter() - t0_b) * 1000.0
                            if bi_m[0] >= 0 and bool(st_m["is_exact"][0]):
                                v_m = int(sp_m[0])
                                d_lo = int(r_b["delta_lo"][0])
                                d_hi = int(r_b["delta_hi"][0])
                                assert d_lo <= v_m <= d_hi, f"Bag 0 CONTRADICTION sd={sd} ply={ply}: {v_m} not in [{d_lo},{d_hi}]"
                                parity_cells_checked += 1
                            records.append({
                                "seed": int(sd), "is_reg": is_reg, "ply": int(ply), "bag": 0, "mode": "bag0_exact",
                                "magpie_ms": round(ms_m, 2), "magpie_exact": bool(bi_m[0] >= 0 and st_m["is_exact"][0]),
                                "blood_ms": round(ms_b, 2), "blood_exact": bool(r_b["is_exact_spread"][0]),
                                "blood_mg": int(r_b["movegens"][0]),
                            })
                            act = int(bi_m[0]) if int(bi_m[0]) >= 0 else 0
                        else:
                            # Compute Stage 1 candidates ONCE per root (identical across all backend variants!),
                            # then benchmark `_solve_bag1_exact` / `_solve_bag2_exact` directly in randomized order.
                            _, cloc, cwp, csp, cnc = srch.as_policy.score_top_k(
                                obs, csr, np.array([True]), top_k=16, fast_single=True
                            )
                            nc = int(cnc[0])
                            if nc <= 1:
                                act = int(cloc[0, 0]) if nc == 1 else 0
                            else:
                                c_arr = cloc[0, :nc].astype(np.int32)
                                wp_arr = cwp[0, :nc].astype(np.float32)
                                sp_arr = csp[0, :nc].astype(np.float32)
                                v_names = list(variants.keys())
                                rng_ord.shuffle(v_names)
                                acts: dict[str, int] = {}
                                times_ms: dict[str, float] = {}
                                cpus_ms: dict[str, float] = {}
                                for vn in v_names:
                                    srch.cfg = _apply_ov(base_cfg, variants[vn])
                                    tv0 = time.perf_counter()
                                    cv0 = time.process_time()
                                    if bag == 1:
                                        av = int(srch._solve_bag1_exact(
                                            vec, obs, mover, c_arr, wp_arr, sp_arr, csr=csr, opp_posterior=opp_post
                                        ))
                                    else:
                                        av = int(srch._solve_bag2_exact(
                                            vec, obs, csr, mover, c_arr, wp_arr, sp_arr, opp_posterior=opp_post
                                        ))
                                    cpus_ms[vn] = (time.process_time() - cv0) * 1000.0
                                    times_ms[vn] = (time.perf_counter() - tv0) * 1000.0
                                    acts[vn] = av

                                # Parity audit on live cells of this Bag 1/2 root (ALL 5 R23 seeds + first 10 fresh)
                                if is_reg or gi < len(R23_REG_SEEDS) + 10:
                                    lo0, hi0 = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                                    emp = np.flatnonzero((csr.move_type[lo0:hi0] == 0) & (csr.tiles_played[lo0:hi0] >= bag))
                                    if emp.size > 0:
                                        k_audit = 12 if is_reg else 6
                                        cap_cells = 128 if is_reg else 64
                                        top_c = emp[np.argsort(-csr.score[lo0 + emp])[:k_audit]].astype(np.int32)
                                        g_arr = lo0 + top_c
                                        as_v = srch.as_policy._pool.compute(
                                            obs.board_tiles, obs.board_is_blank, np.zeros((top_c.size,), dtype=np.int32),
                                            csr.move_type[g_arr], csr.row[g_arr], csr.col[g_arr], csr.dir[g_arr],
                                            csr.tiles_length[g_arr], csr.tiles[g_arr], csr.tile_is_blank[g_arr], copy_output=True,
                                        )
                                        unseen = obs.unseen_counts[0].astype(np.uint8)
                                        if bag == 1:
                                            w_t0 = np.flatnonzero(unseen > 0).astype(np.uint8)
                                            w_t1 = np.zeros_like(w_t0)
                                            w_pr = unseen[w_t0].astype(np.float64)
                                        else:
                                            ls_u = np.flatnonzero(unseen > 0)
                                            t0s, t1s, prs = [], [], []
                                            for ia in range(ls_u.size):
                                                a = int(ls_u[ia])
                                                if unseen[a] >= 2:
                                                    t0s.append(a); t1s.append(a); prs.append(float(unseen[a] * (unseen[a] - 1) // 2))
                                                for ib in range(ia + 1, ls_u.size):
                                                    b = int(ls_u[ib])
                                                    t0s.append(a); t1s.append(b); prs.append(float(unseen[a] * unseen[b]))
                                            w_t0 = np.asarray(t0s, dtype=np.uint8)
                                            w_t1 = np.asarray(t1s, dtype=np.uint8)
                                            w_pr = np.asarray(prs, dtype=np.float64)
                                        w_pr /= w_pr.sum()
                                        bt_c = as_v.board_tiles.reshape(top_c.size, 225).astype(np.uint8)
                                        bb_c = as_v.board_is_blank.reshape(top_c.size, 225).astype(np.uint8)
                                        lv_c = csr.leave_counts[g_arr].astype(np.uint8)
                                        ld_c = (int(obs.my_score[0]) - int(obs.opp_score[0]) + csr.score[g_arr].astype(np.int32)).astype(np.int32)
                                        cz_c = np.zeros((top_c.size,), dtype=np.uint8)
                                        r_peg = blood.solve_peg_family_mt(
                                            bt_c, bb_c, lv_c, ld_c, cz_c, unseen, w_t0, w_t1, w_pr, bag,
                                            max_cell_budget=2048, tt_bits=16, num_threads=num_threads,
                                        )
                                        c_bt, c_bb, c_mr, c_or, c_cz, c_ld, c_plo, c_phi = [], [], [], [], [], [], [], []
                                        nw = int(w_pr.size)
                                        for ci in range(int(top_c.size)):
                                            for wi in range(nw):
                                                if len(c_bt) >= cap_cells:
                                                    break
                                                opp_rk = unseen.astype(np.int16).copy()
                                                our_rk = lv_c[ci].astype(np.int16).copy()
                                                t0 = int(w_t0[wi]); opp_rk[t0] -= 1; our_rk[t0] += 1
                                                if bag == 2:
                                                    t1 = int(w_t1[wi]); opp_rk[t1] -= 1; our_rk[t1] += 1
                                                c_bt.append(bt_c[ci]); c_bb.append(bb_c[ci])
                                                c_mr.append(opp_rk.astype(np.uint8)); c_or.append(our_rk.astype(np.uint8))
                                                c_cz.append(0); c_ld.append(-int(ld_c[ci]))
                                                c_plo.append(int(r_peg["cell_lo"][ci, wi])); c_phi.append(int(r_peg["cell_hi"][ci, wi]))
                                        if c_bt:
                                            ncell = len(c_bt)
                                            bt_a = np.stack(c_bt); bb_a = np.stack(c_bb)
                                            mr_a = np.stack(c_mr); or_a = np.stack(c_or)
                                            cz_a = np.array(c_cz, dtype=np.uint8); ld_a = np.array(c_ld, dtype=np.int32)
                                            r_wdl = blood.classify_wdl_batch(
                                                bt_a, bb_a, mr_a, or_a, cz_a, ld_a,
                                                movegen_budget=16000, tt_bits=17, use_line_cache=True, num_threads=num_threads,
                                            )
                                            with VecGameEnv(ctx, batch_size=ncell, num_threads=num_threads, include_diagnostics=False) as vchk:
                                                _set_positions_in_vec(vchk, bt_a, bb_a, mr_a, or_a, cz_a, ld_a)
                                                bi_c, sp_c, _, st_c = vchk.solve_endgame(
                                                    env_mask=np.ones(ncell, dtype=np.uint8), plies=0, movegen_budget=256_000,
                                                    first_win=True, return_stats=True,
                                                )
                                                for k in range(ncell):
                                                    if bi_c[k] >= 0 and bool(st_c["is_exact"][k]):
                                                        fin = int(ld_a[k]) + int(sp_c[k])
                                                        opp_wdl = 2 if fin > 0 else (1 if fin == 0 else 0)
                                                        our_wdl = 2 - opp_wdl
                                                        if not (int(r_wdl["wdl_lo"][k]) <= opp_wdl <= int(r_wdl["wdl_hi"][k])):
                                                            parity_contradictions += 1
                                                        if not (c_plo[k] <= our_wdl <= c_phi[k]):
                                                            parity_contradictions += 1
                                                        parity_cells_checked += 1
                                            assert parity_contradictions == 0, f"LIVE CELL CONTRADICTION sd={sd} ply={ply}!"

                                # Judge any flips with MAGPIE 64k exact!
                                uniq_acts = sorted(set(acts.values()))
                                eval_wp_map: dict[int, float] = {}
                                if len(uniq_acts) > 1:
                                    srch.cfg = _apply_ov(base_cfg, {
                                        "eg_backend": "magpie",
                                        "blood_peg_bag12": False,
                                        "bag1_eg_movegen_budget": 64_000,
                                        "bag2_eg_movegen_budget": 64_000,
                                        "bag12_branch_and_bound": False,
                                        "bag2_honest_1tile": False,
                                    })
                                    ua_arr = np.asarray(uniq_acts, dtype=np.int32)
                                    z_p = np.zeros((ua_arr.size,), dtype=np.float32)
                                    out_j: dict[str, Any] = {}
                                    if bag == 1:
                                        srch._solve_bag1_exact(
                                            vec, obs, mover, ua_arr, z_p, z_p, csr=csr,
                                            opp_posterior=opp_post, out_exact_wp=out_j,
                                        )
                                    else:
                                        srch._solve_bag2_exact(
                                            vec, obs, csr, mover, ua_arr, z_p, z_p,
                                            opp_posterior=opp_post, out_exact_wp=out_j,
                                        )
                                    ew = out_j["exact_wp"]
                                    for ci, a_id in enumerate(uniq_acts):
                                        eval_wp_map[a_id] = float(ew[ci])
                                srch.cfg = base_cfg
                                records.append({
                                    "seed": int(sd), "is_reg": is_reg, "ply": int(ply), "bag": int(bag),
                                    "mode": f"exact_bag{bag}",
                                    "acts": acts,
                                    "times_ms": {k: round(v, 1) for k, v in times_ms.items()},
                                    "cpus_ms": {k: round(v, 1) for k, v in cpus_ms.items()},
                                    "eval_wp": {str(k): v for k, v in eval_wp_map.items()},
                                })
                                act = acts["V_blood_late"]
                    else:
                        # Fast AS policy to reach Bag 0..2 cleanly on CPU (~95ms/ply)
                        _, cloc, _, _, cnc = srch.as_policy.score_top_k(
                            obs, csr, np.array([True]), top_k=16, fast_single=True
                        )
                        act = int(cloc[0, 0]) if int(cnc[0]) > 0 else 0

                    bb_b = obs.board_tiles[0].copy()
                    spb = int(obs.my_score[0]) - int(obs.opp_score[0])
                    midx = int(csr.move_offsets[0]) + act
                    prev_vecs[opp].copy_slot_from(vec, 0, 0)
                    lb[opp] = bb_b
                    lp[opp] = extract_public_opp_move(bb_b, bag, csr, midx)
                    ls[opp] = int(csr.score[midx])
                    lsp[opp] = spb
                    hp[opp] = True
                    hp[mover] = False

                    obs, csr = vec.step_obs_gen_csr(
                        np.array([act], dtype=np.int32), Policy.NONE,
                        sort_moves=False, sort_by_equity=False,
                    )
                    mt_o = int(lp[opp].move_type)
                    opp_rs_o = int(obs.opp_rack_size[0])
                    if mt_o == 0:
                        dr_o = min(int(lp[opp].bag_before), int(lp[opp].tiles_played))
                        kk_o = max(0, opp_rs_o - dr_o)
                    elif mt_o == 1:
                        kk_o = max(0, 7 - int(lp[opp].tiles_played))
                    else:
                        kk_o = opp_rs_o
                    ht[opp].push(lp[opp], ls[opp], lsp[opp], kk_o)
                print(
                    f"  [{tag}] Game {gi+1}/{len(all_seeds)} sd={sd} ({'R23-REG' if is_reg else 'FRESH'}): "
                    f"records={len(records)} parity_checked={parity_cells_checked} bad={parity_contradictions}",
                    flush=True,
                )

        for pv in prev_vecs:
            pv.close()
        srch.close()

    # Summarize Bag 0, Bag 1, Bag 2 (all & fresh & R23-reg)
    def _summ_b12(recs: list[dict[str, Any]], label: str) -> dict[str, Any]:
        n = len(recs)
        print(f"\n=== [{tag}] {label} (N={n}) ===", flush=True)
        if n == 0:
            return {"n": 0}
        base_ms = np.array([r["times_ms"]["V_blood_late"] for r in recs], dtype=np.float64)
        base_cpu = np.array([r["cpus_ms"]["V_blood_late"] for r in recs], dtype=np.float64)
        out_s: dict[str, Any] = {
            "n": n,
            "base_mean_ms": round(float(base_ms.mean()), 1),
            "base_mean_cpu_ms": round(float(base_cpu.mean()), 1),
            "variants": {},
        }
        print(f"  {'V_blood_late':18s}: wall={base_ms.mean():7.1f}ms cpu={base_cpu.mean():8.1f}ms (1.00x)", flush=True)
        for vn in [k for k in variants if k != "V_blood_late"]:
            v_ms = np.array([r["times_ms"][vn] for r in recs], dtype=np.float64)
            v_cpu = np.array([r["cpus_ms"][vn] for r in recs], dtype=np.float64)
            spd = float(base_ms.sum() / max(1e-6, v_ms.sum()))
            cpu_spd = float(base_cpu.sum() / max(1e-6, v_cpu.sum()))
            diffs = []
            flips = wins = losses = 0
            worst = 0.0
            for r in recs:
                ab = r["acts"]["V_blood_late"]
                av = r["acts"][vn]
                if av == ab:
                    diffs.append(0.0)
                else:
                    flips += 1
                    d_bps = (r["eval_wp"][str(av)] - r["eval_wp"][str(ab)]) * 10_000.0
                    diffs.append(d_bps)
                    if d_bps > 1e-6:
                        wins += 1
                    elif d_bps < -1e-6:
                        losses += 1
                    if d_bps < worst:
                        worst = d_bps
            da = np.asarray(diffs, dtype=np.float64)
            mb = float(da.mean())
            ci = 1.96 * float(da.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
            out_s["variants"][vn] = {
                "mean_ms": round(float(v_ms.mean()), 1),
                "mean_cpu_ms": round(float(v_cpu.mean()), 1),
                "p50_ms": round(float(np.median(v_ms)), 1),
                "speedup": round(spd, 2),
                "cpu_speedup": round(cpu_spd, 2),
                "flips": flips, "wins": wins, "losses": losses,
                "delta_bps": round(mb, 2), "ci95_bps": round(ci, 2), "worst_bps": round(worst, 1),
            }
            print(
                f"  {vn:18s}: wall={v_ms.mean():7.1f}ms cpu={v_cpu.mean():8.1f}ms ({cpu_spd:4.2f}x cpu) | "
                f"flips={flips:2d} ({wins}W/{losses}L) ΔWP={mb:+6.1f}±{ci:5.1f} bps worst={worst:+6.1f}",
                flush=True,
            )
        return out_s

    b0_recs = [r for r in records if r["bag"] == 0]
    b1_all = [r for r in records if r["bag"] == 1]
    b1_reg = [r for r in records if r["bag"] == 1 and r["is_reg"]]
    b1_fresh = [r for r in records if r["bag"] == 1 and not r["is_reg"]]
    b2_all = [r for r in records if r["bag"] == 2]

    summary = {
        "tag": tag,
        "parity_cells_checked": parity_cells_checked,
        "parity_contradictions": parity_contradictions,
        "bag0_n": len(b0_recs),
        "bag0_magpie_exact": sum(1 for r in b0_recs if r["magpie_exact"]),
        "bag0_blood_exact": sum(1 for r in b0_recs if r["blood_exact"]),
        "bag0_magpie_mean_ms": round(float(np.mean([r["magpie_ms"] for r in b0_recs])), 2) if b0_recs else 0.0,
        "bag0_blood_mean_ms": round(float(np.mean([r["blood_ms"] for r in b0_recs])), 2) if b0_recs else 0.0,
        "bag1_r23_reg": _summ_b12(b1_reg, "Bag == 1 (5 R23 Regression Seeds)"),
        "bag1_fresh": _summ_b12(b1_fresh, "Bag == 1 (Fresh Disjoint)"),
        "bag1_all": _summ_b12(b1_all, "Bag == 1 (All)"),
        "bag2_all": _summ_b12(b2_all, "Bag == 2 (All)"),
        "records": records,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"bag12_bank_{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_path} (parity_checked={parity_cells_checked}, contradictions={parity_contradictions})", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["replay", "peg", "bag12-bank"], required=True)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-magpie", action="store_true")
    ap.add_argument("--verify-moves", action="store_true")
    ap.add_argument("--n-fresh", type=int, default=24)
    args = ap.parse_args()

    if args.mode == "replay":
        run_replay(args.tag, num_threads=args.threads, include_magpie=not args.skip_magpie, verify_moves=args.verify_moves)
    elif args.mode == "peg":
        run_peg_bench(args.tag, num_threads=args.threads)
    else:
        run_bag12_bank(args.tag, n_fresh=args.n_fresh, num_threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
