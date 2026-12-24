#!/usr/bin/env python3
"""Rung 16 Wave 2 — Crab #3b Bag 1-2 Proof-Only Exit Gate (Removing <=1% / >=99% Shortcuts).

Replays all `bag == 1` and `bag == 2` Zeroberry turns from the 1,024-game fresh VAL trace bank
(`artifacts/r13/phase1a_traces.jsonl`, offset 80000) under frozen Zeroberry v1.3 (`lagged_v5_x_qfull`).

Measures separately for `c_wp[0] >= 0.99` ("high-shortcut") and `c_wp[0] <= 0.01` ("low-shortcut")
plus unconditional across ALL `bag 1-2` turns:
  1. Frequency of shortcut-triggering turns (`>= 0.99` vs `<= 0.01` vs interior).
  2. Exact decision parity between `proof_only` (`bag12_no_decided_skip=True` + `bnb=True`) and
     `exhaustive` (`bag12_no_decided_skip=True` + `bnb=False`) within the candidate set (MUST be 100.00%!).
  3. Exact regret saved (bps, evaluated under `exhaustive` exact WP!) when removing:
       - `>= 0.99` shortcut alone (`cand0_first=True`)
       - BOTH `>= 0.99` and `<= 0.01` shortcuts (`bag12_no_decided_skip=True`)
  4. Exact cost: worlds evaluated, worlds pruned by BnB, and wall-clock latency (`ms`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402

from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402


def _worker(cfg: dict[str, Any]) -> dict[str, Any]:
    gpu_id = int(cfg["gpu_id"])
    items = list(cfg["items"])
    weights_dir = str(cfg["weights_dir"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = "cuda:0"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=rel["agent"],
        proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel.get("as_extra_checkpoints") or None,
        top_k=int(rel.get("as_top_k", 24)),
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=False,
        num_threads=2,
    )
    rollout_as = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=rel["agent"],
        proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"],
        top_k=12,
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=False,
        num_threads=2,
    )
    cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
        vleaf_ckpt=rel["cached_vleaf_checkpoint"],
        ctx=ctx,
        base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
        device=device,
        use_bf16=True,
        num_threads=2,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"],
        ctx=ctx,
        device=device,
        observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False,
        use_bf16=True,
        logit_scale=float(rel.get("belief_scale", 1.0)),
        defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=int(rel.get("belief_max_bag", 86)),
        min_bag=1,
        num_threads=2,
    )
    bma_inf = ZeroPriorLogitBMAInferrer(
        ctx=ctx,
        q_policy=q_pol,
        num_particles=int(rel.get("belief_bma_particles", 128)),
        defensive_eps=float(rel.get("belief_bma_eps", 0.2585)),
        max_bag=int(rel.get("belief_max_bag", 86)),
        min_bag=1,
        num_threads=2,
    )
    belief_pol = ZeroPriorLaggedBMAPolicy(v5_pol, bma_inf)

    cfg_old = _build_v13_search_cfg(rel, stratified=False)
    cfg_old.bag12_cand0_first = False
    cfg_old.bag12_no_decided_skip = False

    cfg_proof = _build_v13_search_cfg(rel, stratified=False)
    cfg_proof.bag12_cand0_first = True
    cfg_proof.bag12_no_decided_skip = True

    cfg_exh = _build_v13_search_cfg(rel, stratified=False)
    cfg_exh.bag12_cand0_first = False
    cfg_exh.bag12_no_decided_skip = True
    cfg_exh.bag12_branch_and_bound = False

    sp_old = OnlineASSearchPolicy(ctx, as_pol, cfg_old, rollout_as_policy=rollout_as, cached_vleaf=cached_vleaf)
    sp_proof = OnlineASSearchPolicy(ctx, as_pol, cfg_proof, rollout_as_policy=rollout_as, cached_vleaf=cached_vleaf)
    sp_exh = OnlineASSearchPolicy(ctx, as_pol, cfg_exh, rollout_as_policy=rollout_as, cached_vleaf=cached_vleaf)

    counts = {"bag1_total": 0, "bag2_total": 0, "high99": 0, "low01": 0, "interior": 0}
    shortcut_rows: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
            for it in items:
                seed = int(it["seed"])
                g = it["game"]
                start_seat = int(g["start_seat"])
                rng_b = np.random.default_rng(seed * 131 + start_seat * 7 + 19)
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                belief_pol.reset()
                hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                opp_post = None

                for ply, t in enumerate(g["turns"]):
                    if bool(obs.game_over[0]):
                        break
                    bag_now = int(obs.bag_size[0])
                    lo = int(csr.move_offsets[0])
                    bt_b = obs.board_tiles[0].copy()
                    bb_b = obs.board_is_blank[0].copy()
                    mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                    if mi < lo:
                        break
                    ml = mi - lo

                    if int(t["mover"]) == 0 and bag_now in (1, 2):
                        counts[f"bag{bag_now}_total"] += 1
                        # Probe Stage-1 c_wp[0] via sp_old first (fast if shortcut triggers!)
                        det_old: dict[str, Any] = {}
                        t0_old = time.perf_counter()
                        mv_old = sp_old.choose_move(vec, obs, csr, det_seed=42, opp_posterior=opp_post, out_details=det_old)
                        ms_old = (time.perf_counter() - t0_old) * 1000.0
                        s1_wp = det_old.get("stage1_wp")
                        c0_wp = float(s1_wp[0]) if (s1_wp is not None and len(s1_wp) > 0) else 0.5

                        if c0_wp >= float(cfg_old.decided_wp_thresh):
                            bucket = "high99"
                            counts["high99"] += 1
                        elif c0_wp <= (1.0 - float(cfg_old.decided_wp_thresh)):
                            bucket = "low01"
                            counts["low01"] += 1
                        else:
                            bucket = "interior"
                            counts["interior"] += 1

                        if bucket in ("high99", "low01"):
                            # Run proof-only BnB and exhaustive reference on identical state + belief!
                            b_tot_before = sp_proof.bag1_bnb_total_worlds + sp_proof.bag2_bnb_total_worlds
                            b_pr_before = sp_proof.bag1_pruned_worlds + sp_proof.bag2_pruned_worlds
                            det_p: dict[str, Any] = {}
                            t0_p = time.perf_counter()
                            mv_proof = sp_proof.choose_move(vec, obs, csr, det_seed=42, opp_posterior=opp_post, out_details=det_p)
                            ms_proof = (time.perf_counter() - t0_p) * 1000.0
                            worlds_tot = (sp_proof.bag1_bnb_total_worlds + sp_proof.bag2_bnb_total_worlds) - b_tot_before
                            worlds_pruned = (sp_proof.bag1_pruned_worlds + sp_proof.bag2_pruned_worlds) - b_pr_before

                            det_e: dict[str, Any] = {}
                            t0_e = time.perf_counter()
                            mv_exh = sp_exh.choose_move(vec, obs, csr, det_seed=42, opp_posterior=opp_post, out_details=det_e)
                            ms_exh = (time.perf_counter() - t0_e) * 1000.0

                            ex_out = det_e.get("exact_bag_out", {})
                            ex_locs = ex_out.get("cand_locals")
                            ex_wps = ex_out.get("exact_wp")
                            wp_old, wp_proof, wp_exh = 0.0, 0.0, 0.0
                            if ex_locs is not None and ex_wps is not None:
                                wmap = {int(l): float(w) for l, w in zip(ex_locs, ex_wps)}
                                wp_old = wmap.get(int(mv_old), 0.0)
                                wp_proof = wmap.get(int(mv_proof), 0.0)
                                wp_exh = wmap.get(int(mv_exh), 0.0)
                            shortcut_rows.append({
                                "gid": str(it["gid"]),
                                "ply": int(ply),
                                "bag": int(bag_now),
                                "bucket": bucket,
                                "c0_wp": round(c0_wp, 5),
                                "mv_old": int(mv_old),
                                "mv_proof": int(mv_proof),
                                "mv_exh": int(mv_exh),
                                "parity_ok": bool(int(mv_proof) == int(mv_exh)),
                                "old_flipped": bool(int(mv_old) != int(mv_exh)),
                                "wp_old": round(wp_old, 6),
                                "wp_proof": round(wp_proof, 6),
                                "wp_exh": round(wp_exh, 6),
                                "regret_old_bps": round((wp_exh - wp_old) * 10000.0, 2),
                                "regret_proof_bps": round((wp_exh - wp_proof) * 10000.0, 2),
                                "worlds_tot": int(worlds_tot),
                                "worlds_eval": int(worlds_tot - worlds_pruned),
                                "worlds_pruned": int(worlds_pruned),
                                "ms_old": round(ms_old, 1),
                                "ms_proof": round(ms_proof, 1),
                                "ms_exh": round(ms_exh, 1),
                            })

                    if int(t["mover"]) == 1:
                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_now, csr, mi)
                        last_sc = int(csr.score[mi])
                        hist.push(pub, last_sc, sc_b, int(csr.leave_counts[mi].sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            opp_post = belief_pol.infer(obs, prev_vec, bt_b, pub, last_sc, hist.copy_array(), rng_b)
                        else:
                            opp_post = None
                    else:
                        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
    finally:
        sp_old.close()
        sp_proof.close()
        sp_exh.close()
        belief_pol.close()
        as_pol.close()
        rollout_as.close()
        ctx.close()
    return {"counts": counts, "rows": shortcut_rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-games", type=int, default=512)
    ap.add_argument("--out", default="runs/r16-crab3b-bag12-proof-exit/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    games = []
    with open(args.traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                games.append({"gid": f"val_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(games) >= args.n_games:
                break
    games = games[: args.n_games]

    jobs = []
    for ci, gpu_id in enumerate(gpus):
        sub = games[ci :: len(gpus)]
        if sub:
            jobs.append({"gpu_id": gpu_id, "items": sub, "weights_dir": args.weights_dir})

    print(f"[R16 Crab #3b] Bag 1-2 Proof-Only Exit audit across {len(games)} VAL games on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(jobs)) as pool:
        res_list = pool.map(_worker, jobs)

    tot_counts = {"bag1_total": 0, "bag2_total": 0, "high99": 0, "low01": 0, "interior": 0}
    rows: list[dict[str, Any]] = []
    for r in res_list:
        for k in tot_counts:
            tot_counts[k] += int(r["counts"][k])
        rows.extend(r["rows"])

    tot_b12 = tot_counts["bag1_total"] + tot_counts["bag2_total"]

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        reg_old = np.array([r["regret_old_bps"] for r in sub], dtype=np.float64)
        reg_pr = np.array([r["regret_proof_bps"] for r in sub], dtype=np.float64)
        ms_old = np.array([r["ms_old"] for r in sub], dtype=np.float64)
        ms_pr = np.array([r["ms_proof"] for r in sub], dtype=np.float64)
        ms_ex = np.array([r["ms_exh"] for r in sub], dtype=np.float64)
        wt = np.array([r["worlds_tot"] for r in sub], dtype=np.float64)
        we = np.array([r["worlds_eval"] for r in sub], dtype=np.float64)
        return {
            "n": len(sub),
            "freq_of_bag12_pct": round(100.0 * len(sub) / max(1, tot_b12), 2),
            "parity_violations": int(sum(1 for r in sub if not r["parity_ok"])),
            "old_flips": int(sum(1 for r in sub if r["old_flipped"])),
            "old_nonzero_regret_cnt": int(np.sum(reg_old > 1e-6)),
            "mean_regret_old_bps": round(float(reg_old.mean()), 2),
            "max_regret_old_bps": round(float(reg_old.max()), 2),
            "uncond_regret_saved_per_bag12_bps": round(float(reg_old.sum()) / max(1, tot_b12), 2),
            "uncond_regret_saved_per_game_bps": round(float(reg_old.sum()) / max(1, len(games)), 2),
            "mean_regret_proof_bps": round(float(reg_pr.mean()), 2),
            "worlds_eval_frac_pct": round(100.0 * float(we.sum()) / max(1.0, float(wt.sum())), 2),
            "mean_ms_old": round(float(ms_old.mean()), 1),
            "mean_ms_proof": round(float(ms_pr.mean()), 1),
            "p95_ms_proof": round(float(np.percentile(ms_pr, 95)), 1),
            "mean_ms_exh": round(float(ms_ex.mean()), 1),
            "extra_ms_per_game": round(float((ms_pr - ms_old).sum()) / max(1, len(games)), 1),
        }

    summary = {
        "n_games": len(games),
        "counts": tot_counts,
        "ALL_shortcut": _agg(rows),
        "high99": _agg([r for r in rows if r["bucket"] == "high99"]),
        "low01": _agg([r for r in rows if r["bucket"] == "low01"]),
    }
    print("\n=== CRAB #3b: BAG 1-2 PROOF-ONLY EXIT AUDIT ===", flush=True)
    print(f"Total bag 1-2 turns across {len(games)} games: {tot_b12} (bag1={tot_counts['bag1_total']}, bag2={tot_counts['bag2_total']}, high99={tot_counts['high99']}, low01={tot_counts['low01']}, interior={tot_counts['interior']})", flush=True)
    for k in ("high99", "low01", "ALL_shortcut"):
        s = summary[k]
        if s["n"] == 0:
            continue
        print(
            f"  {k:12s} (n={s['n']:3d}, {s['freq_of_bag12_pct']:5.1f}% of b1-2) | parity_viol={s['parity_violations']} | "
            f"old_flips={s['old_flips']} (reg>0: {s['old_nonzero_regret_cnt']}) | "
            f"regret_old={s['mean_regret_old_bps']:.1f}bps (max {s['max_regret_old_bps']:.0f}, {s['uncond_regret_saved_per_game_bps']:.2f}bps/g) | "
            f"worlds={s['worlds_eval_frac_pct']:.1f}% | ms: old={s['mean_ms_old']:.0f} -> proof={s['mean_ms_proof']:.0f} (p95={s['p95_ms_proof']:.0f}, exh={s['mean_ms_exh']:.0f}, +{s['extra_ms_per_game']:.0f}ms/g)",
            flush=True,
        )

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "top_regret_turns": sorted(rows, key=lambda r: -r["regret_old_bps"])[:15],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
