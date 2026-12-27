#!/usr/bin/env python3
"""Rung 21 Track A — Closed-Loop Paired Zeroberry-vs-Zeroberry `VAL` Match from `bag ∈ {3..14}` Entry States.

Zero proxy judges: plays FULL closed-loop paired games from fresh disjoint `VAL` `bag ∈ {3..14}` entry
positions (VAL_SEED=100,000, pair_offset=350,000 -> strictly disjoint from R20 offset=300k, VAL_R21,
VAL_R21_CONFIRM, and TEST=42!) all the way to exact `game_over == 1`:
  - Game A: Candidate (`v1.5 + EG0 1-ply`) plays as entry-mover vs `v1.5` as opponent.
  - Game B: `v1.5` plays as entry-mover vs Candidate (`v1.5 + EG0 1-ply`) as opponent.
  - Identical initial board, both racks, and full remaining bag tile order in Games A & B!
"""

from __future__ import annotations

import argparse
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
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402


def _worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    eg0_ckpt: str,
    eg0_mode: str,
    eg0_proposer: str,
    eg0_k: int,
    r1: int,
    r2: int,
    seed_list: list[int],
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

            base_kw: dict[str, Any] = dict(
                prop_k=int(rel["as_top_k"]), search_m=10,
                worlds_r1=r1, halve_m2=4, worlds_r2=r2, halve_m3=0, worlds_r3=0,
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
                num_threads=4, seed=20261227 + wid * 977,
            )

            pol_base = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**base_kw))
            pol_cand = OnlineASSearchPolicy(
                ctx=ctx, as_policy=as10, rollout_as_policy=as4,
                cfg=SearchConfig(
                    **base_kw,
                    inner_eg0_checkpoint=eg0_ckpt,
                    inner_eg0_mode=eg0_mode,
                    inner_eg0_proposer=eg0_proposer,
                    inner_eg0_k=eg0_k,
                    inner_eg0_refine_top_r=3,
                    inner_eg0_k_opp=8,
                ),
            )

            live1 = np.array([True], dtype=np.bool_)
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v_ent, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v_play:

                for gseed in seed_list:
                    # 1. Advance deterministically with fast AS4 policy until bag first enters [3, 14]
                    v_ent.reset_paired(np.array([gseed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = v_ent.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    reached = False
                    for _ in range(40):
                        if int(obs.game_over[0]) != 0:
                            break
                        bg = int(obs.bag_size[0])
                        if 3 <= bg <= 14:
                            reached = True
                            break
                        _, cl, _, _, nc = as4.score_top_k(obs, csr, live1, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True)
                        act = int(cl[0, 0]) if int(nc[0]) > 0 else 0
                        obs, csr = v_ent.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                    if not reached:
                        res_q.put(("ok", {"seed": gseed, "skip": True}))
                        continue

                    entry_mover = int(obs.player_on_turn[0])
                    entry_bag = int(obs.bag_size[0])
                    cand_pts = 0.0
                    cand_sp = 0.0
                    base_b314_ms: list[float] = []
                    cand_b314_ms: list[float] = []
                    cand_side_res: list[float] = []

                    # 2. Play paired Games A (cand=entry_mover) and B (cand=1-entry_mover) to exact game_over!
                    for cand_side in (entry_mover, 1 - entry_mover):
                        v_play.copy_slot_from(v_ent, 0, 0)
                        ob, cs = v_play.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        turn_k = 0
                        while int(ob.game_over[0]) == 0 and turn_k < 40:
                            side = int(ob.player_on_turn[0])
                            bg_now = int(ob.bag_size[0])
                            is_cand = side == cand_side
                            pol = pol_cand if is_cand else pol_base
                            det_s = int((gseed * 131 + turn_k * 17 + side) & 0x7FFFFFFF)
                            t0 = time.perf_counter()
                            mv = int(pol.choose_move(v_play, ob, cs, det_seed=det_s))
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            if 3 <= bg_now <= 14:
                                (cand_b314_ms if is_cand else base_b314_ms).append(dt_ms)
                            ob, cs = v_play.step_obs_gen_csr(np.array([mv], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                            turn_k += 1

                        s0, s1 = v_play.get_scores()
                        sp_c = float(int(s0[0]) - int(s1[0])) if cand_side == 0 else float(int(s1[0]) - int(s0[0]))
                        pt_c = 1.0 if sp_c > 0 else (0.5 if sp_c == 0 else 0.0)
                        cand_pts += pt_c
                        cand_sp += sp_c
                        cand_side_res.append(pt_c)

                    res_q.put(("ok", {
                        "seed": gseed,
                        "skip": False,
                        "entry_bag": entry_bag,
                        "cand_pts": cand_pts,          # in {0.0, 0.5, 1.0, 1.5, 2.0}
                        "cand_sp_sum": cand_sp,        # sum of candidate spreads across both games
                        "gA": cand_side_res[0],
                        "gB": cand_side_res[1],
                        "base_b314_ms": base_b314_ms,
                        "cand_b314_ms": cand_b314_ms,
                    }))

            pol_base.close(); pol_cand.close(); as10.close(); as4.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--eg0-ckpt", default="artifacts/checkpoints/r21_eg0_4l160_480k.pt")
    ap.add_argument("--eg0-mode", default="1ply")
    ap.add_argument("--eg0-proposer", default="q")
    ap.add_argument("--eg0-k", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=512)
    ap.add_argument("--val-offset", type=int, default=350000)
    ap.add_argument("--r1", type=int, default=16)
    ap.add_argument("--r2", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="runs/r21-pre-endgame/paired_h2h_bag314.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    # VAL_SEED = 100_000 + val_offset
    seeds = [100_000 + args.val_offset + i for i in range(args.pairs)]
    chunks: list[list[int]] = [[] for _ in range(args.workers)]
    for i, s in enumerate(seeds):
        chunks[i % args.workers].append(s)

    print(f"[R21 Closed-Loop Paired H2H] {args.pairs} pairs ({2*args.pairs} games) from VAL bag 3..14 entry states (seed >= {seeds[0]:,}), {args.eg0_mode}/{args.eg0_proposer} k={args.eg0_k} vs v1.5 across {args.workers} workers...", flush=True)
    ctx_mp = mp.get_context("spawn")
    rq: mp.Queue = ctx_mp.Queue()
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wi, wi % 8, args.weights_dir, str(ROOT_DIR / args.eg0_ckpt), args.eg0_mode, args.eg0_proposer, args.eg0_k, args.r1, args.r2, chunks[wi], rq),
        )
        for wi in range(args.workers)
    ]
    for pr in procs: pr.start()

    rows: list[dict[str, Any]] = []
    done = 0
    while done < len(seeds):
        try:
            k, pl = rq.get(timeout=20.0)
        except _queue.Empty:
            bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            if bad or all(not pr.is_alive() for pr in procs):
                for pr in procs:
                    if pr.is_alive(): pr.terminate()
                raise RuntimeError(f"Workers died! done={done}/{len(seeds)} bad={bad}")
            continue
        if k != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(pl)
        done += 1
        if not pl.get("skip"):
            rows.append(pl)
        if done % 64 == 0 or done == len(seeds):
            pts = np.array([r["cand_pts"] for r in rows], dtype=np.float64)
            wr = float(pts.sum()) / max(1.0, 2.0 * len(rows))
            p20 = sum(1 for r in rows if r["cand_pts"] == 2.0)
            p02 = sum(1 for r in rows if r["cand_pts"] == 0.0)
            print(f"  done {done}/{len(seeds)} (valid={len(rows)}, WR={100*wr:.2f}%, 2-0={p20} vs 0-2={p02}, {time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    n = len(rows)
    pair_wr = np.array([r["cand_pts"] / 2.0 for r in rows], dtype=np.float64)
    pair_sp = np.array([r["cand_sp_sum"] / 2.0 for r in rows], dtype=np.float64)
    mu_wr = float(pair_wr.mean())
    se_wr = float(np.std(pair_wr, ddof=1)) / math.sqrt(max(1, n))
    z_wr = (mu_wr - 0.5) / max(1e-12, se_wr)
    mu_sp = float(pair_sp.mean())
    se_sp = float(np.std(pair_sp, ddof=1)) / math.sqrt(max(1, n))
    p20 = int(sum(1 for r in rows if r["cand_pts"] == 2.0))
    p02 = int(sum(1 for r in rows if r["cand_pts"] == 0.0))
    p15 = int(sum(1 for r in rows if r["cand_pts"] == 1.5))
    p05 = int(sum(1 for r in rows if r["cand_pts"] == 0.5))
    p11 = int(sum(1 for r in rows if r["cand_pts"] == 1.0))

    base_ms = [x for r in rows for x in r["base_b314_ms"]]
    cand_ms = [x for r in rows for x in r["cand_b314_ms"]]

    summary = {
        "eg0_ckpt": args.eg0_ckpt,
        "eg0_mode": args.eg0_mode,
        "eg0_proposer": args.eg0_proposer,
        "eg0_k": args.eg0_k,
        "pairs_valid": n,
        "games": 2 * n,
        "wr_pct": round(100.0 * mu_wr, 2),
        "wr_ci95_pct": round(100.0 * 1.96 * se_wr, 2),
        "wr_z": round(z_wr, 2),
        "spread_per_game": round(mu_sp, 2),
        "spread_ci95": round(1.96 * se_sp, 2),
        "pairs_won_lost_tied": [p20 + p15, p02 + p05, p11],
        "pairs_2_0_vs_0_2": [p20, p02],
        "base_b314_mean_ms": round(float(np.mean(base_ms)), 1) if base_ms else 0.0,
        "cand_b314_mean_ms": round(float(np.mean(cand_ms)), 1) if cand_ms else 0.0,
        "cand_b314_p95_ms": round(float(np.percentile(cand_ms, 95)), 1) if cand_ms else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"\n=== R21 CLOSED-LOOP PAIRED H2H (bag 3..14 entry -> exact terminal, {n} pairs = {2*n} games) ===")
    print(f"  Win Rate: {summary['wr_pct']:.2f}% ± {summary['wr_ci95_pct']:.2f}% (z = {summary['wr_z']:+.2f})")
    print(f"  Spread:   {summary['spread_per_game']:+.2f} ± {summary['spread_ci95']:.2f} pts/game")
    print(f"  Pairs:    {p20} (2-0), {p15} (1.5-0.5), {p11} (1-1), {p05} (0.5-1.5), {p02} (0-2)")
    print(f"  bag 3..14 move latency: v1.5={summary['base_b314_mean_ms']:.0f} ms vs EG0={summary['cand_b314_mean_ms']:.0f} ms (p95={summary['cand_b314_p95_ms']:.0f} ms)")

    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_p} in {time.perf_counter()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
