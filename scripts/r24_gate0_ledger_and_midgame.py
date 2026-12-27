#!/usr/bin/env python3
"""Rung 24 Gate 0 — Parallel Blood-EG0 Time Ledger + Honest Bag-2 Cost + Midgame 1x/2x/4x Probe.

Runs two independent experiments concurrently across the 8xH100 node:
  - Part A (GPUs 0..3): 32 full games (64 player-games, VAL_SEED + 385,000) measuring:
      * Exact per-player-game wall time for:
          1) blood_late (s1=250, s23=1000)
          2) blood_late + bag2_honest_1tile
          3) blood_late + eg0_0ply (q8, s23_only)
          4) blood_late + blood_eg0 (bud=16, q8, s23_only)
      * Closed sub-component breakdown of blood_eg0:
          proposer, afterstate_pool, eg0_gpu, blood_peg_mt, glue, n_uniq_fams,
          fraction of cells proven by Blood, and fraction of next-ply bag==0 leaves
          whose (chosen_move, true_world) cell Blood ALREADY PROVED!
  - Part B (GPUs 4..7): Fresh midgame (bag >= 15) 1x / 2x / 4x CRN world dose-response
      across 64 full games (~500+ searched midgame turns, VAL_SEED + 386,000),
      with reseed null control and independent R_eval=2048 fresh-seed judge!
"""

from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.r23a_prod_census_and_replay import build_v15_search  # noqa: E402
from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.eg0_inner import BatchedEG0InnerEvaluator  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

EG4_CKPT = str(ROOT / "artifacts/checkpoints/r21_eg0_4l160_480k.pt")
WDIR = "artifacts/weights/v1.5/nwl23"


def _apply_ov(base_cfg, ov: dict[str, Any]):
    c = copy.deepcopy(base_cfg)
    for k, v in ov.items():
        setattr(c, k, v)
    return c


class _InstrumentedBloodEG0(BatchedEG0InnerEvaluator):
    """Subclass adding exact sub-component wall timers and cell-reuse counters (zero behavioral change)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stats = {
            "calls": 0,
            "total_slots": 0,
            "cache_hits": 0,
            "uniq_fams": 0,
            "b1_fams": 0,
            "b2_fams": 0,
            "blood_fams": 0,
            "blood_total_cells": 0,
            "blood_exact_cells": 0,
            "blood_chosen_proven": 0,
            "blood_chosen_total": 0,
            "total_ms": 0.0,
            "blood_ms": 0.0,
            "eg0_gpu_ms": 0.0,
            "pool_ms": 0.0,
        }
        # Wrap _blood_solver.solve_peg_family_mt, _pool.compute, and self.model.__call__
        if self._blood_solver is not None:
            orig_mt = self._blood_solver.solve_peg_family_mt

            def _timed_mt(*a, **kw):
                t0 = time.perf_counter()
                res = orig_mt(*a, **kw)
                self.stats["blood_ms"] += (time.perf_counter() - t0) * 1000.0
                self.stats["blood_fams"] += 1
                self.stats["blood_total_cells"] += int(res["total_cells"])
                self.stats["blood_exact_cells"] += int(res["exact_cells"])
                return res

            self._blood_solver.solve_peg_family_mt = _timed_mt

        orig_pool = self._pool.compute

        def _timed_pool(*a, **kw):
            t0 = time.perf_counter()
            r = orig_pool(*a, **kw)
            self.stats["pool_ms"] += (time.perf_counter() - t0) * 1000.0
            return r

        self._pool.compute = _timed_pool

        orig_fwd = self.model.forward

        def _timed_fwd(*a, **kw):
            torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            r = orig_fwd(*a, **kw)
            torch.cuda.synchronize(self.device)
            self.stats["eg0_gpu_ms"] += (time.perf_counter() - t0) * 1000.0
            return r

        self.model.forward = _timed_fwd

    def pick_moves_batch(self, sim_vec, obs_cur, csr_cur, b12_mask, acts_cur, **kw):
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        idxs = np.flatnonzero(b12_mask)
        self.stats["total_slots"] += int(idxs.size)
        cache = kw.get("cache")
        before_cache_len = len(cache) if cache is not None else 0
        # Capture true bag-tile(s) in sim_vec for each active slot BEFORE move so we can check proven-cell reuse!
        super().pick_moves_batch(sim_vec, obs_cur, csr_cur, b12_mask, acts_cur, **kw)
        after_cache_len = len(cache) if cache is not None else 0
        new_fams = max(0, after_cache_len - before_cache_len)
        self.stats["uniq_fams"] += new_fams
        self.stats["cache_hits"] += max(0, int(idxs.size) - new_fams)
        self.stats["total_ms"] += (time.perf_counter() - t0) * 1000.0


def _worker_part_a(gpu_id: int, seeds: list[int], out_q: mp.Queue) -> None:
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        dev = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        blood = BloodEndgameSolver(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")

        with GameContext() as ctx:
            srch, belief_pols, prev_vecs, _ = build_v15_search(
                ctx, WDIR, dev, search_threads=8, compile_models=True
            )
            srch._blood_solver = blood
            base_cfg = copy.deepcopy(srch.cfg)

            eg0_0ply = BatchedEG0InnerEvaluator(
                ctx, EG4_CKPT, device=dev, mode="0ply", k_short=8, proposer="q", num_threads=8
            )
            eg0_blood = _InstrumentedBloodEG0(
                ctx, EG4_CKPT, device=dev, mode="blood_eg0", k_short=8, c_budget=16, proposer="q",
                num_threads=8, blood_solver=blood,
            )

            # Warmup compiled CUDA once
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as wv:
                wv.reset_paired(seeds[0] + 555_555, 0)
                wo, wc = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                srch.cfg = _apply_ov(base_cfg, {
                    "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                })
                srch.choose_move(wv, wo, wc, det_seed=111)

            # Collect per-phase timings across arms on identical game trajectories (driven by blood_late)!
            arm_names = ["A0_blood_late", "A1_honest_b2", "A2_eg0_0ply_s23", "A3_blood_eg0_s23"]
            phase_ms: dict[str, dict[str, list[float]]] = {
                a: {"mid": [], "late": [], "bag2": [], "bag1": [], "bag0": []} for a in arm_names
            }
            n_pg = 0
            rng_ord = random.Random(2400 + gpu_id)

            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for sd in seeds:
                    vec.reset_paired(sd, sd % 2)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = [PublicHistoryTracker(hist_len=int(belief_pols[i].model.config.hist_len)) for i in range(2)]
                    hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                    belief_pols[0].reset(); belief_pols[1].reset()
                    n_pg += 2

                    for ply in range(60):
                        if int(obs.game_over[0]) == 1:
                            break
                        mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                        opp_post = None
                        if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                            opp_post = belief_pols[mover].infer(
                                obs, prev_vecs[mover], lb[mover], lp[mover], ls[mover],
                                ht[mover].copy_array(), np.random.default_rng(sd * 100 + ply),
                            )

                        if bag >= 15:
                            srch.eg0_inner = None
                            srch.cfg = _apply_ov(base_cfg, {
                                "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                            })
                            torch.cuda.synchronize(dev)
                            t0 = time.perf_counter()
                            act = int(srch.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply))
                            torch.cuda.synchronize(dev)
                            dt = (time.perf_counter() - t0) * 1000.0
                            for a in arm_names:
                                phase_ms[a]["mid"].append(dt)
                        elif 3 <= bag <= 14:
                            order = ["A0_blood_late", "A2_eg0_0ply_s23", "A3_blood_eg0_s23"]
                            rng_ord.shuffle(order)
                            act_base = None
                            for a in order:
                                if a == "A0_blood_late":
                                    srch.eg0_inner = None
                                    srch.cfg = _apply_ov(base_cfg, {
                                        "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                                    })
                                elif a == "A2_eg0_0ply_s23":
                                    srch.eg0_inner = eg0_0ply
                                    srch.cfg = _apply_ov(base_cfg, {
                                        "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                                        "inner_eg0_s23_only": True,
                                    })
                                else:
                                    srch.eg0_inner = eg0_blood
                                    srch.cfg = _apply_ov(base_cfg, {
                                        "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                                        "inner_eg0_s23_only": True,
                                    })
                                torch.cuda.synchronize(dev)
                                t0 = time.perf_counter()
                                av = int(srch.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply))
                                torch.cuda.synchronize(dev)
                                dt = (time.perf_counter() - t0) * 1000.0
                                phase_ms[a]["late"].append(dt)
                                if a == "A0_blood_late":
                                    act_base = av
                                    phase_ms["A1_honest_b2"]["late"].append(dt)
                            act = int(act_base)
                        elif bag == 2:
                            srch.eg0_inner = None
                            order = ["A0_blood_late", "A1_honest_b2"]
                            rng_ord.shuffle(order)
                            act_base = None
                            for a in order:
                                srch.cfg = _apply_ov(base_cfg, {
                                    "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                                    "bag2_honest_1tile": (a == "A1_honest_b2"),
                                })
                                torch.cuda.synchronize(dev)
                                t0 = time.perf_counter()
                                av = int(srch.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply))
                                torch.cuda.synchronize(dev)
                                dt = (time.perf_counter() - t0) * 1000.0
                                phase_ms[a]["bag2"].append(dt)
                                if a == "A0_blood_late":
                                    act_base = av
                                    phase_ms["A2_eg0_0ply_s23"]["bag2"].append(dt)
                                    phase_ms["A3_blood_eg0_s23"]["bag2"].append(dt)
                            act = int(act_base)
                        else:
                            srch.eg0_inner = None
                            srch.cfg = _apply_ov(base_cfg, {
                                "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
                            })
                            torch.cuda.synchronize(dev)
                            t0 = time.perf_counter()
                            act = int(srch.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply))
                            torch.cuda.synchronize(dev)
                            dt = (time.perf_counter() - t0) * 1000.0
                            pk = "bag1" if bag == 1 else "bag0"
                            for a in arm_names:
                                phase_ms[a][pk].append(dt)

                        bb = obs.board_tiles[0].copy()
                        spb = int(obs.my_score[0]) - int(obs.opp_score[0])
                        midx = int(csr.move_offsets[0]) + act
                        prev_vecs[opp].copy_slot_from(vec, 0, 0)
                        lb[opp] = bb; lp[opp] = extract_public_opp_move(bb, bag, csr, midx)
                        ls[opp] = int(csr.score[midx]); lsp[opp] = spb; hp[opp] = True; hp[mover] = False
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        mt_o = int(lp[opp].move_type); opp_rs_o = int(obs.opp_rack_size[0])
                        kk_o = max(0, opp_rs_o - min(int(lp[opp].bag_before), int(lp[opp].tiles_played))) if mt_o == 0 else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else opp_rs_o)
                        ht[opp].push(lp[opp], ls[opp], lsp[opp], kk_o)

            srch.eg0_inner = None
            eg0_0ply.close()
            eg0_blood.close()
            for pv in prev_vecs:
                pv.close()
            srch.close()
        out_q.put(("ok_a", gpu_id, {"n_pg": n_pg, "phase_ms": phase_ms, "eg0_blood_stats": eg0_blood.stats}))
    except BaseException as exc:
        import traceback
        out_q.put(("err", gpu_id, f"PartA: {exc}\n{traceback.format_exc()}"))


def _worker_part_b(gpu_id: int, seeds: list[int], out_q: mp.Queue) -> None:
    """Midgame (bag >= 15) 1x / 2x / 4x CRN world dose-response + reseed null with independent R_eval=2048 judge."""
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        dev = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        blood = BloodEndgameSolver(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")

        mid_variants = {
            "M0_1x": {},
            "M1_reseed": {},
            "M2_2x": {"worlds_r1": 512, "worlds_r2": 768, "worlds_r3": 768, "eoc_stop_eps": 0.0001},
            "M3_4x": {"worlds_r1": 1024, "worlds_r2": 1536, "worlds_r3": 1536, "eoc_stop_eps": 0.00005},
        }

        with GameContext() as ctx:
            srch, belief_pols, prev_vecs, _ = build_v15_search(
                ctx, WDIR, dev, search_threads=8, compile_models=True
            )
            srch._blood_solver = blood
            base_cfg = _apply_ov(srch.cfg, {
                "eg_backend": "blood_late", "blood_late_s1_budget": 250, "blood_late_budget": 1000,
            })
            srch.cfg = base_cfg

            # Warmup
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as wv:
                wv.reset_paired(seeds[0] + 666_666, 0)
                wo, wc = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                srch.choose_move(wv, wo, wc, det_seed=222)

            recs: list[dict[str, Any]] = []
            rng_ord = random.Random(2499 + gpu_id)
            n_pg = 0

            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for sd in seeds:
                    vec.reset_paired(sd, sd % 2)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = [PublicHistoryTracker(hist_len=int(belief_pols[i].model.config.hist_len)) for i in range(2)]
                    hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                    belief_pols[0].reset(); belief_pols[1].reset()
                    n_pg += 2

                    for ply in range(60):
                        if int(obs.game_over[0]) == 1:
                            break
                        mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                        if bag < 15:
                            break  # Part B only needs bag >= 15!
                        opp_post = None
                        if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                            opp_post = belief_pols[mover].infer(
                                obs, prev_vecs[mover], lb[mover], lp[mover], ls[mover],
                                ht[mover].copy_array(), np.random.default_rng(sd * 100 + ply),
                            )

                        srch.cfg = base_cfg
                        det0: dict[str, Any] = {}
                        act0 = int(srch.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply, out_details=det0))
                        # Only compare on turns that actually entered CRN search (not early exit!)
                        if int(det0.get("stages_run", 0)) >= 1:
                            order = list(mid_variants.keys())
                            rng_ord.shuffle(order)
                            acts: dict[str, int] = {}
                            times: dict[str, float] = {}
                            for vn in order:
                                srch.cfg = _apply_ov(base_cfg, mid_variants[vn])
                                d_s = (sd * 1000 + ply + 999_999) if vn == "M1_reseed" else (sd * 1000 + ply)
                                torch.cuda.synchronize(dev)
                                t0 = time.perf_counter()
                                av = int(srch.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=d_s))
                                torch.cuda.synchronize(dev)
                                times[vn] = (time.perf_counter() - t0) * 1000.0
                                acts[vn] = av

                            uniq = sorted(set(acts.values()))
                            eval_wp: dict[str, float] = {}
                            if len(uniq) > 1:
                                # Independent high-budget R_eval=2048 fresh-seed as_sym_de_ply2 judge!
                                srch.cfg = base_cfg
                                erng = np.random.default_rng((sd * 7919 + ply * 131 + 4242) & 0x7FFFFFFF)
                                e_seeds = erng.integers(1, (1 << 63) - 1, size=2048, dtype=np.uint64)
                                lv_e, ex_e = None, None
                                if opp_post is not None and opp_post.weights.size > 0:
                                    w_p = opp_post.weights / float(opp_post.weights.sum())
                                    idx_e = erng.choice(w_p.size, size=2048, replace=True, p=w_p)
                                    lv_e = opp_post.opp_leaves[idx_e]
                                    ex_e = opp_post.opp_exchanged[idx_e] if opp_post.opp_exchanged is not None else None
                                c_arr = np.asarray(uniq, dtype=np.int32)
                                wp_e = srch._eval_worlds_for_cands(
                                    vec, mover, bag, c_arr, e_seeds,
                                    leaf_mode_override="as_sym_de_ply2", use_spread=False,
                                    world_opp_leaves=lv_e, world_opp_exch=ex_e,
                                    parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                )
                                for ci, a_id in enumerate(uniq):
                                    eval_wp[str(a_id)] = float(wp_e[ci].mean())
                            recs.append({
                                "seed": int(sd), "ply": int(ply), "bag": int(bag),
                                "acts": acts, "times_ms": times, "eval_wp": eval_wp,
                            })
                        act = act0
                        bb = obs.board_tiles[0].copy()
                        spb = int(obs.my_score[0]) - int(obs.opp_score[0])
                        midx = int(csr.move_offsets[0]) + act
                        prev_vecs[opp].copy_slot_from(vec, 0, 0)
                        lb[opp] = bb; lp[opp] = extract_public_opp_move(bb, bag, csr, midx)
                        ls[opp] = int(csr.score[midx]); lsp[opp] = spb; hp[opp] = True; hp[mover] = False
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        mt_o = int(lp[opp].move_type); opp_rs_o = int(obs.opp_rack_size[0])
                        kk_o = max(0, opp_rs_o - min(int(lp[opp].bag_before), int(lp[opp].tiles_played))) if mt_o == 0 else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else opp_rs_o)
                        ht[opp].push(lp[opp], ls[opp], lsp[opp], kk_o)

            for pv in prev_vecs:
                pv.close()
            srch.close()
        out_q.put(("ok_b", gpu_id, {"n_pg": n_pg, "records": recs}))
    except BaseException as exc:
        import traceback
        out_q.put(("err", gpu_id, f"PartB: {exc}\n{traceback.format_exc()}"))


def main() -> int:
    mp.set_start_method("spawn")
    t0 = time.perf_counter()
    seeds_a = [VAL_SEED + 385_000 + i for i in range(32)]
    seeds_b = [VAL_SEED + 386_000 + i for i in range(64)]

    q: mp.Queue = mp.Queue()
    procs: list[mp.Process] = []
    for i in range(4):
        p = mp.Process(target=_worker_part_a, args=(i, seeds_a[i::4], q))
        p.start()
        procs.append(p)
    for i in range(4):
        p = mp.Process(target=_worker_part_b, args=(4 + i, seeds_b[i::4], q))
        p.start()
        procs.append(p)

    part_a_res = []
    part_b_res = []
    for _ in range(8):
        kind, gid, payload = q.get()
        if kind == "err":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"GPU {gid} error:\n{payload}")
        if kind == "ok_a":
            part_a_res.append(payload)
        else:
            part_b_res.append(payload)
    for pr in procs:
        pr.join()

    # Aggregate Part A
    total_pg_a = sum(r["n_pg"] for r in part_a_res)
    arm_names = ["A0_blood_late", "A1_honest_b2", "A2_eg0_0ply_s23", "A3_blood_eg0_s23"]
    ledger: dict[str, Any] = {}
    print(f"\n=== R24 GATE 0 PART A: Closed Per-Player-Game Time Ledger (N={total_pg_a} player-games) ===", flush=True)
    for a in arm_names:
        row: dict[str, float] = {}
        tot_s = 0.0
        for pk in ["mid", "late", "bag2", "bag1", "bag0"]:
            vals = [v for r in part_a_res for v in r["phase_ms"][a][pk]]
            s_pg = float(sum(vals)) / 1000.0 / max(1, total_pg_a)
            row[pk] = round(s_pg, 3)
            tot_s += s_pg
        row["total_s_pg"] = round(tot_s, 3)
        ledger[a] = row
        print(
            f"  {a:20s}: total={tot_s:6.3f}s/pg | mid={row['mid']:5.3f} late={row['late']:5.3f} "
            f"bag2={row['bag2']:5.3f} bag1={row['bag1']:5.3f} bag0={row['bag0']:5.3f}",
            flush=True,
        )

    b_stats: dict[str, float] = {}
    for k in part_a_res[0]["eg0_blood_stats"]:
        b_stats[k] = sum(r["eg0_blood_stats"][k] for r in part_a_res)
    tot_eg0_s = b_stats["total_ms"] / 1000.0 / max(1, total_pg_a)
    blood_s = b_stats["blood_ms"] / 1000.0 / max(1, total_pg_a)
    gpu_s = b_stats["eg0_gpu_ms"] / 1000.0 / max(1, total_pg_a)
    pool_s = b_stats["pool_ms"] / 1000.0 / max(1, total_pg_a)
    other_s = tot_eg0_s - blood_s - gpu_s - pool_s
    ex_pct = 100.0 * b_stats["blood_exact_cells"] / max(1.0, b_stats["blood_total_cells"])
    print("\n=== blood_eg0 Internal Breakdown (per player-game) ===", flush=True)
    print(
        f"  pick_moves_batch total={tot_eg0_s:.3f}s/pg | blood_peg_mt={blood_s:.3f}s ({100*blood_s/max(1e-9,tot_eg0_s):.1f}%) "
        f"| eg0_gpu={gpu_s:.3f}s ({100*gpu_s/max(1e-9,tot_eg0_s):.1f}%) "
        f"| afterstate_pool={pool_s:.3f}s ({100*pool_s/max(1e-9,tot_eg0_s):.1f}%) "
        f"| proposer+glue={other_s:.3f}s ({100*other_s/max(1e-9,tot_eg0_s):.1f}%)",
        flush=True,
    )
    print(
        f"  calls/pg={b_stats['calls']/total_pg_a:.1f} | total_slots/pg={b_stats['total_slots']/total_pg_a:.1f} "
        f"| uniq_fams/pg={b_stats['uniq_fams']/total_pg_a:.1f} | blood_fams/pg={b_stats['blood_fams']/total_pg_a:.1f} "
        f"| blood_exact_cells={ex_pct:.1f}% ({int(b_stats['blood_exact_cells'])}/{int(b_stats['blood_total_cells'])})",
        flush=True,
    )
    delta_late = ledger["A3_blood_eg0_s23"]["late"] - ledger["A0_blood_late"]["late"]
    print(
        f"  total Late delta vs blood_late = {delta_late:+.3f}s/pg (pick_moves_batch={tot_eg0_s:.3f}s, "
        f"lost_overlap+downstream_delta={delta_late - tot_eg0_s:+.3f}s)",
        flush=True,
    )

    # Aggregate Part B (Midgame 1x / 2x / 4x)
    total_pg_b = sum(r["n_pg"] for r in part_b_res)
    recs_b = [rec for r in part_b_res for rec in r["records"]]
    n_b = len(recs_b)
    print(f"\n=== R24 GATE 0 PART B: Midgame (bag >= 15) 1x / 2x / 4x Dose-Response (N={n_b} searched turns, {total_pg_b} pg) ===", flush=True)
    mid_summary: dict[str, Any] = {"n_turns": n_b, "n_pg": total_pg_b, "variants": {}}
    base_ms_b = np.array([r["times_ms"]["M0_1x"] for r in recs_b], dtype=np.float64)
    print(f"  M0_1x     : mean={base_ms_b.mean():6.1f}ms/turn ({base_ms_b.sum()/1000.0/total_pg_b:5.2f}s/pg)", flush=True)
    for vn in ["M1_reseed", "M2_2x", "M3_4x"]:
        vms = np.array([r["times_ms"][vn] for r in recs_b], dtype=np.float64)
        # Cluster by seed (game)!
        by_seed: dict[int, float] = {}
        flips = 0; wins = 0; losses = 0
        turn_diffs = []
        for r in recs_b:
            a0 = r["acts"]["M0_1x"]; av = r["acts"][vn]
            d_bps = 0.0
            if av != a0:
                flips += 1
                d_bps = (r["eval_wp"][str(av)] - r["eval_wp"][str(a0)]) * 10_000.0
                if d_bps > 1e-6: wins += 1
                elif d_bps < -1e-6: losses += 1
            turn_diffs.append(d_bps)
            by_seed[r["seed"]] = by_seed.get(r["seed"], 0.0) + d_bps
        # Per-player-game clustered (2 player-games per game seed -> sum / 2)
        pg_diffs = np.array([v * 0.5 for v in by_seed.values()], dtype=np.float64)
        td_arr = np.asarray(turn_diffs, dtype=np.float64)
        mean_turn = float(td_arr.mean())
        ci_turn = 1.96 * float(td_arr.std(ddof=1)) / math.sqrt(n_b) if n_b > 1 else 0.0
        mean_pg = float(pg_diffs.mean()) if pg_diffs.size else 0.0
        ci_pg = 1.96 * float(pg_diffs.std(ddof=1)) / math.sqrt(pg_diffs.size) if pg_diffs.size > 1 else 0.0
        extra_s_pg = float(vms.sum() - base_ms_b.sum()) / 1000.0 / max(1, total_pg_b)
        mid_summary["variants"][vn] = {
            "mean_ms": round(float(vms.mean()), 1),
            "s_pg": round(float(vms.sum() / 1000.0 / total_pg_b), 3),
            "extra_s_pg": round(extra_s_pg, 3),
            "flips": flips, "wins": wins, "losses": losses,
            "delta_bps_turn": round(mean_turn, 2), "ci95_bps_turn": round(ci_turn, 2),
            "delta_bps_pg": round(mean_pg, 2), "ci95_bps_pg": round(ci_pg, 2),
        }
        print(
            f"  {vn:10s}: mean={vms.mean():6.1f}ms ({vms.sum()/1000.0/total_pg_b:5.2f}s/pg, {extra_s_pg:+5.2f}s/pg) "
            f"| flips={flips:3d} ({wins}W/{losses}L) Δ/turn={mean_turn:+6.2f}±{ci_turn:5.2f} bps | Δ/pg={mean_pg:+6.2f}±{ci_pg:5.2f} bps",
            flush=True,
        )

    out_dir = ROOT / "runs/r24-strength-integration"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "wall_sec": round(time.perf_counter() - t0, 1),
        "part_a_pg": total_pg_a,
        "ledger": ledger,
        "eg0_blood_stats": {k: round(float(v), 3) for k, v in b_stats.items()},
        "part_b_midgame": mid_summary,
    }
    (out_dir / "gate0_ledger_and_midgame.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'gate0_ledger_and_midgame.json'} in {out['wall_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
