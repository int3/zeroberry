#!/usr/bin/env python3
"""Rung 21 Option 1 — Full 755-Root `bag 3..14` Outer-Root Substitution Bank (Matched to Rung 20 Gate 2B).

Tests our already-trained `EG4` (`eg0_as4_delta.pt`) AND Option 2 fast C-solver hybrid directly inside
real `bag 3..14` outer search on the EXACT SAME 755 roots (`322` bag 3..7 + `433` bag 8..14) as Rung 20:
  1. `prod`                 : v1.5 production inner policy
  2. `eg4_0ply_q8`          : GPU-batched EG4 0-ply (Q11 top-8)
  3. `eg4_1ply_q8`          : GPU-batched EG4 1-ply (top-3 contenders, Q11 top-8)
  4. `c_fast_b500+eg4_q8`   : Option 2 fast C solver (bud=500, skip_prune, no_d0, small_tt) on top-3 + EG4 fallback

Adjudicates every root flip (`a_arm != a_prod`) on `R_adj = 48` fresh disjoint paired CRN worlds under
Judge P (`prod` inner + exact `bag == 0` `eg_budget=32k`), reporting pair-clustered 95% CIs + mean/p95 latency!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue as _queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import Policy  # noqa: E402
from zeroberry.eg0_inner import BatchedEG0InnerEvaluator  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402


def _det_seed(tag: str, rid: int) -> int:
    h = hashlib.blake2b(f"{tag}:{rid}".encode("ascii"), digest_size=8).digest()
    return max(1, int.from_bytes(h[:4], "little") & 0x7FFFFFFF)


def _adjudicate_judge_p(
    root_v: VecGameEnv,
    obs_root: Any,
    sim_v: VecGameEnv,
    q_pol: NeuralQPolicy,
    as4: AfterStateRerankerPolicy,
    cand_locals: list[int],
    r_adj: int,
    seed_base: int,
    eg_budget: int = 32000,
) -> np.ndarray:
    """Adjudicate candidate root moves on `r_adj` fresh paired CRN worlds under Judge P (exact bag==0 32k)."""
    M = len(cand_locals)
    S = sim_v.batch_size
    root_mover = int(obs_root.player_on_turn[0])
    wp_mat = np.zeros((M, r_adj), dtype=np.float64)

    pairs = [(ci, wi) for wi in range(r_adj) for ci in range(M)]
    for off in range(0, len(pairs), S):
        ch = pairs[off : off + S]
        nu = len(ch)
        src_b = np.full((S,), -1, dtype=np.int32)
        cnd_b = np.zeros((S,), dtype=np.int32)
        seed_b = np.zeros((S,), dtype=np.uint64)
        bc = np.zeros((nu,), dtype=np.int32)
        bw = np.zeros((nu,), dtype=np.int32)
        for ki, (ci, wi) in enumerate(ch):
            src_b[ki] = 0
            cnd_b[ki] = cand_locals[ci]
            seed_b[ki] = np.uint64(seed_base + wi)
            bc[ki] = ci
            bw[ki] = wi
        obs_s, csr_s = sim_v.fork_crn_csr(root_v, src_b, cnd_b, seed_b, sort_by_equity=False, sort_moves=False)
        done = np.ones((S,), dtype=bool)
        done[:nu] = False
        w_res = np.full((S,), 0.5, dtype=np.float64)

        fin0 = (~done) & (obs_s.game_over != 0)
        if np.any(fin0):
            sp = np.where(
                obs_s.player_on_turn[fin0] == root_mover,
                obs_s.my_score[fin0].astype(np.int32) - obs_s.opp_score[fin0].astype(np.int32),
                obs_s.opp_score[fin0].astype(np.int32) - obs_s.my_score[fin0].astype(np.int32),
            )
            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
            done[fin0] = True

        step_i = 0
        while np.any(~done) and step_i < 24:
            eg_m = (~done) & (obs_s.bag_size == 0)
            if np.any(eg_m):
                eb_i, eb_sp, _eb_d, eb_st = sim_v.solve_endgame(
                    env_mask=eg_m.astype(np.uint8),
                    plies=0, movegen_budget=eg_budget, first_win=True,
                    first_win_fallback_moves=-1, skip_word_pruning=True, small_tt=False,
                    return_stats=True,
                )
                ok = eg_m & (eb_i >= 0) & np.asarray(eb_st["is_exact"], dtype=bool)
                if np.any(ok):
                    lead_m = obs_s.my_score[ok].astype(np.int32) - obs_s.opp_score[ok].astype(np.int32)
                    fin_m = lead_m + eb_sp[ok].astype(np.int32)
                    rsp = np.where(obs_s.player_on_turn[ok] == root_mover, fin_m, -fin_m)
                    w_res[ok] = np.where(rsp > 0, 1.0, np.where(rsp < 0, 0.0, 0.5))
                    done[ok] = True
            rem = ~done
            if not np.any(rem):
                break
            acts = np.zeros((S,), dtype=np.int32)
            as_envs, as_loc, _, _, as_nc = as4.score_top_k(
                obs_s, csr_s, rem, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True
            )
            for ri, ei in enumerate(as_envs):
                acts[int(ei)] = int(as_loc[ri, 0]) if int(as_nc[ri]) > 0 else 0
            obs_s, csr_s = sim_v.step_obs_gen_csr(
                acts, Policy.NONE, env_mask=rem.astype(np.uint8), sort_by_equity=False, sort_moves=False
            )
            newly = rem & (obs_s.game_over != 0)
            if np.any(newly):
                sp = np.where(
                    obs_s.player_on_turn[newly] == root_mover,
                    obs_s.my_score[newly].astype(np.int32) - obs_s.opp_score[newly].astype(np.int32),
                    obs_s.opp_score[newly].astype(np.int32) - obs_s.my_score[newly].astype(np.int32),
                )
                w_res[newly] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                done[newly] = True
            step_i += 1

        for ki in range(nu):
            wp_mat[int(bc[ki]), int(bw[ki])] = float(w_res[ki])
    return wp_mat


def _worker(
    gpu_id: int,
    weights_dir: str,
    eg4_ckpt: str,
    r1: int,
    r2: int,
    r_adj: int,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    dev = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    try:
        rel = load_release_defaults(weights_dir, preset="search")
        with GameContext() as ctx:
            q_pol = NeuralQPolicy.from_checkpoint(
                rel["agent"], device=dev, use_bf16=True, compile_model=False,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as10 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=int(rel["as_top_k"]), device=dev, use_bf16=True,
                rank_mode=str(rel["rank_mode"]), hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=2,
            )
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
                device=dev, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )

            root_cfg = SearchConfig(
                prop_k=int(rel["as_top_k"]), search_m=10,
                worlds_r1=r1, halve_m2=4, worlds_r2=r2,
                halve_m3=0, worlds_r3=0,
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", leaf_fast_single=True,
                rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14, hybrid_bag_thresh=0,
                late_worlds_cap=r1, late_include_stick=False, late_peg_v2=False,
                late_peg_all_legal=True, late_peg_prop_k=0,
                late_halve_m2=4, late_worlds_r2=r2,
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=10, late_prior_tau_wp=-1.0,
                late_rollout_as_k=4, prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=0.08, prune_wp_gap=0.07, adaptive_halve_z=2.0,
                eoc_stop_eps=0.0, late_eoc=False, eoc_prune_cands=False,
                use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256000,
                eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=8000,
                late_s1_eg_movegen_budget=2000, late_s1_eg_retry=False, late_eg_retry=True,
                late_eg_no_trunc_fw=True, bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True, bag1_m=8, bag1_eg_movegen_budget=2000,
                use_exact_bag2=True, bag2_m=8, bag2_eg_movegen_budget=2000,
                bag12_branch_and_bound=True, bag12_interval_bnb=False,
                num_threads=6, seed=20261226 + gpu_id * 1031,
            )

            eg_0p = BatchedEG0InnerEvaluator(ctx, eg4_ckpt, device=dev, mode="0ply", proposer="q", k_short=8, refine_top_r=3, num_threads=6)
            eg_1p = BatchedEG0InnerEvaluator(ctx, eg4_ckpt, device=dev, mode="1ply", proposer="q", k_short=8, refine_top_r=3, k_opp=8, num_threads=6)
            eg_1p_as4 = BatchedEG0InnerEvaluator(ctx, eg4_ckpt, device=dev, mode="1ply", proposer="as4", k_short=8, refine_top_r=3, k_opp=8, num_threads=6)
            eg_cf = BatchedEG0InnerEvaluator(ctx, eg4_ckpt, device=dev, mode="c_fast_hybrid", proposer="q", k_short=8, refine_top_r=3, c_budget=500, num_threads=6)

            srch_map = {
                "prod": OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg, eg0_inner=None),
                "eg4_0ply_q8": OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg, eg0_inner=eg_0p),
                "eg4_1ply_q8": OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg, eg0_inner=eg_1p),
                "eg4_1ply_as4_8": OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg, eg0_inner=eg_1p_as4),
                "c_fast_b500+eg4_q8": OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg, eg0_inner=eg_cf),
            }

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as rv, \
                 VecGameEnv(ctx, batch_size=96, num_threads=6, include_diagnostics=False) as adj_v:
                while True:
                    t = task_q.get()
                    if t is None:
                        break
                    rid = int(t["rid"])
                    rv.load_cgp(t["cgp"], slot=0, turn_number=int(t["ply"]))
                    obs_r, csr_r = rv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    lo, hi = int(csr_r.move_offsets[0]), int(csr_r.move_offsets[1])
                    if (hi - lo) < 2 or int(obs_r.game_over[0]) != 0:
                        res_q.put(("ok", {"rid": rid, "skip": True}))
                        continue

                    det_s = _det_seed("r20_g2b_root", rid)
                    picks: dict[str, int] = {}
                    lat_ms: dict[str, float] = {}
                    for nm, pol in srch_map.items():
                        t0 = time.perf_counter()
                        picks[nm] = int(pol.choose_move(rv, obs_r, csr_r, det_seed=det_s))
                        lat_ms[nm] = (time.perf_counter() - t0) * 1000.0

                    p_prod = picks["prod"]
                    test_arms = ("eg4_0ply_q8", "eg4_1ply_q8", "eg4_1ply_as4_8", "c_fast_b500+eg4_q8")
                    uniq_cands = list(dict.fromkeys([p_prod] + [picks[nm] for nm in test_arms]))
                    wp_by_c: dict[int, float] = {}
                    if len(uniq_cands) > 1:
                        wm = _adjudicate_judge_p(rv, obs_r, adj_v, q_pol, as4, uniq_cands, r_adj, seed_base=90_000_000 + rid * 1000)
                        for ci, ml in enumerate(uniq_cands):
                            wp_by_c[ml] = float(wm[ci].mean())
                    else:
                        wp_by_c[p_prod] = 0.0

                    arms_out = {}
                    for nm in test_arms:
                        pm = picks[nm]
                        fl = pm != p_prod
                        arms_out[nm] = {
                            "flipped": fl,
                            "diff_P": (wp_by_c[pm] - wp_by_c[p_prod]) if fl else 0.0,
                        }
                    res_q.put(("ok", {
                        "rid": rid, "skip": False, "stratum": t["stratum"], "pair_idx": int(t["pair_idx"]),
                        "lat_ms": lat_ms, "arms": arms_out,
                    }))

            for pol in srch_map.values():
                pol.close()
            eg_0p.close(); eg_1p.close(); eg_1p_as4.close(); eg_cf.close(); as10.close(); as4.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def _pair_clustered_mean_ci95(vals: np.ndarray, pair_ids: np.ndarray) -> tuple[float, float]:
    n = int(vals.size)
    if n == 0:
        return 0.0, 0.0
    mu = float(vals.mean())
    uniq_p = np.unique(pair_ids)
    G = int(uniq_p.size)
    if G <= 1:
        return mu, 0.0
    u_g = np.array([float(np.sum(vals[pair_ids == p] - mu)) for p in uniq_p], dtype=np.float64)
    var_mu = (G / max(1, G - 1)) * float(np.sum(u_g * u_g)) / float(n * n)
    return mu, 1.96 * math.sqrt(max(0.0, var_mu))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="artifacts/tmp/r20_gate0a_harvest.json.gz")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--eg4-ckpt", default="artifacts/tmp/r21_gate0_ckpts/eg0_as4_delta.pt")
    ap.add_argument("--r1", type=int, default=16)
    ap.add_argument("--r2", type=int, default=32)
    ap.add_argument("--r-adj", type=int, default=48)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="runs/r21-pre-endgame/gate1a_root_bank.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    with gzip.open(ROOT_DIR / args.harvest, "rt") as f:
        harv = json.load(f)
    roots = harv["root_snapshots"]
    b37 = [r for r in roots if 3 <= int(r["root_bag"]) <= 7]
    b814 = [r for r in roots if 8 <= int(r["root_bag"]) <= 14]
    tasks = []
    for r in b37:
        tasks.append({"rid": len(tasks), "stratum": "bag3_7", "pair_idx": int(r["pair_idx"]), "ply": int(r["ply"]), "cgp": r["cgp"]})
    for r in b814:
        tasks.append({"rid": len(tasks), "stratum": "bag8_14", "pair_idx": int(r["pair_idx"]), "ply": int(r["ply"]), "cgp": r["cgp"]})

    print(f"[R21 Option 1 Root Bank] Running {len(b37)} bag3_7 + {len(b814)} bag8_14 = {len(tasks)} roots across {args.workers} workers...", flush=True)
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for t in tasks:
        tq.put(t)
    for _ in range(args.workers):
        tq.put(None)

    procs = [
        ctx_mp.Process(target=_worker, args=(wi % 8, args.weights_dir, str(ROOT_DIR / args.eg4_ckpt), args.r1, args.r2, args.r_adj, tq, rq))
        for wi in range(args.workers)
    ]
    for pr in procs: pr.start()

    res_list: list[Any] = [None] * len(tasks)
    done_i = 0
    while done_i < len(tasks):
        try:
            k, pl = rq.get(timeout=15.0)
        except _queue.Empty:
            bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            if bad or all(not pr.is_alive() for pr in procs):
                for pr in procs:
                    if pr.is_alive(): pr.terminate()
                raise RuntimeError(f"Workers died! done={done_i}/{len(tasks)} bad={bad}")
            continue
        if k != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(pl)
        res_list[int(pl["rid"])] = pl
        done_i += 1
        if done_i % 50 == 0 or done_i == len(tasks):
            print(f"  done {done_i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    valid = [r for r in res_list if r and not r.get("skip")]
    rates = {"bag3_7": 0.419, "bag8_14": 0.564}
    all_arms = ("prod", "eg4_0ply_q8", "eg4_1ply_q8", "eg4_1ply_as4_8", "c_fast_b500+eg4_q8")
    lat_summary = {
        a: {
            "mean_ms": round(float(np.mean([r["lat_ms"][a] for r in valid])), 1),
            "p95_ms": round(float(np.percentile([r["lat_ms"][a] for r in valid], 95)), 1),
        }
        for a in all_arms
    }

    report: dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_bag37": sum(1 for r in valid if r["stratum"] == "bag3_7"),
        "n_bag814": sum(1 for r in valid if r["stratum"] == "bag8_14"),
        "latency_ms": lat_summary,
        "arms": {},
    }

    print(f"\n=== R21 OPTION 1 FULL 755-ROOT BANK (n={len(valid)}, {time.perf_counter()-t0:.1f}s) ===")
    for a in all_arms:
        print(f"  Latency {a:<20}: mean={lat_summary[a]['mean_ms']:6.1f} ms  p95={lat_summary[a]['p95_ms']:6.1f} ms")

    for arm in ("eg4_0ply_q8", "eg4_1ply_q8", "eg4_1ply_as4_8", "c_fast_b500+eg4_q8"):
        report["arms"][arm] = {}
        print(f"\n--- Arm: {arm} ---")
        for st in ("bag3_7", "bag8_14"):
            rows_st = [r for r in valid if r["stratum"] == st]
            pids = np.array([r["pair_idx"] for r in rows_st], dtype=np.int32)
            flips = np.array([1.0 if r["arms"][arm]["flipped"] else 0.0 for r in rows_st], dtype=np.float64)
            dp = np.array([r["arms"][arm]["diff_P"] for r in rows_st], dtype=np.float64) * 10000.0
            mp_, cp = _pair_clustered_mean_ci95(dp, pids)
            rt = rates[st]
            wins = int(sum(1 for r in rows_st if r["arms"][arm]["flipped"] and r["arms"][arm]["diff_P"] > 0))
            losses = int(sum(1 for r in rows_st if r["arms"][arm]["flipped"] and r["arms"][arm]["diff_P"] < 0))
            report["arms"][arm][st] = {
                "n_roots": len(rows_st),
                "flip_rate_pct": round(100 * float(flips.mean()), 2),
                "n_flips": int(flips.sum()),
                "flip_w_l": [wins, losses],
                "judge_P_bps_per_dec": round(mp_, 2), "judge_P_ci95_dec": round(cp, 2),
                "judge_P_bps_per_pg": round(mp_ * rt, 2), "judge_P_ci95_pg": round(cp * rt, 2),
            }
            print(f"  {st:7s} (n={len(rows_st):3d}): flips={100*flips.mean():5.2f}% ({int(flips.sum()):3d}, W/L={wins}/{losses}) | JudgeP={mp_*rt:+6.2f}±{cp*rt:5.2f} bps/pg")

        # Combined pair-clustered CI across bag 3..14
        uniq_p = sorted({int(r["pair_idx"]) for r in valid})
        p_to_g = {p: i for i, p in enumerate(uniq_p)}
        G = len(uniq_p)
        n37 = max(1, report["n_bag37"]); n814 = max(1, report["n_bag814"])
        g_sum = np.zeros((G,), dtype=np.float64)
        for r in valid:
            g = p_to_g[int(r["pair_idx"])]
            wt = (rates["bag3_7"] / n37) if r["stratum"] == "bag3_7" else (rates["bag8_14"] / n814)
            g_sum[g] += wt * float(r["arms"][arm]["diff_P"]) * 10000.0
        tot_pg = float(g_sum.sum())
        se_pg = math.sqrt(max(0.0, (G / max(1, G - 1)) * float(np.sum((g_sum - tot_pg / G) ** 2))))
        report["arms"][arm]["combined_bag3_14"] = {
            "judge_P_bps_per_pg": round(tot_pg, 2),
            "judge_P_ci95_pg": round(1.96 * se_pg, 2),
            "judge_P_pct_per_pg": round(tot_pg / 100.0, 4),
        }
        print(f"  COMBINED bag 3..14: JudgeP = {tot_pg:+6.2f} ± {1.96*se_pg:5.2f} bps/pg ({tot_pg/100:+.3f}% WP/game)")

    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
