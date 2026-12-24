#!/usr/bin/env python3
"""Rung 16 Step 0 — Exact `bag == 0` Certification of ALLETEN Ply 21 from Mike Johnson's Seat.

Before treating ALLETEN Ply 21 (`J11 ..E +6` vs `13H TIE +13`) as evidence of belief misspecification,
certify Mike Johnson's actual optimal play (`SEUTIER`, `bag = 8`, down `-59`) at `R = 8,192` paired CRN
worlds with `100.00%` exact `bag == 0` (`eg_budget = 128,000` with retry) under:
  1. `uniform`: Mike's bag-8 uniform prior over Nigel's rack + bag
  2. `lagged_v5_x_qfull`: Mike's strictly zero-leak rack inference after Nigel's `O11 FUN +17`
     (primed strictly from Mike's own turn t-1 rack `STEONSE`, zero opponent rack leakage)
  3. `oracle`: Nigel's actual hidden rack `ALLETEN` (diagnostic only)

Verdict:
  - If `13H.TIE` beats `J11.(W)(O)E` clearly: Mike erred, washing toward uniform was right, and
    ALLETEN Ply 21 is NOT evidence for Direction 1 or 2.
  - If `J11.(W)(O)E` is close to or beats `13H.TIE`: 1-ply Q and Quick Search misvalue pre-endgame
    fishing by ~10% WP — a direct playing-strength / value bug in Zeroberry itself!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r14_verify_iconic_nigel_qfull import _worker
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload
from zeroberry.macondo_bridge import csr_move_to_siu
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy
from zeroberry.rack_infer import (
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
)

MUST_INCLUDE_SIUS = [
    "13H.TIE",
    "J11.(W)(O)E",
    "J11.WOE",
    "6E.(C)UE",
    "11E.(R)UT",
    "13H.TI",
    "13H.TUI",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--worlds", type=int, default=8192)
    ap.add_argument("--eg-budget", type=int, default=128_000)
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--out", default="runs/r16-step0-alleten-ply21/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gcg_path = "web/app/src/data/games/02_johnson_richards_55430.gcg"
    all_lines = Path(gcg_path).read_text().splitlines()

    # Stop right BEFORE Mike Johnson's Ply 21 (`SEUTIER J11 ..E +6`)
    prefix = []
    for ln in all_lines:
        if "J11 ..E" in ln:
            break
        prefix.append(ln)
    payload = redact_gcg_to_public_payload("\n".join(prefix), "SEUTIER")
    pub = reconstruct_public_state(payload, hist_len=12)

    # Stop right BEFORE Mike Johnson's turn t-1 (`STEONSE N10 .ONES +28`) for strictly zero-leak lag
    prefix_prev = []
    for ln in all_lines:
        if "N10 .ONES" in ln:
            break
        prefix_prev.append(ln)
    payload_prev = redact_gcg_to_public_payload("\n".join(prefix_prev), "STEONSE")
    pub_prev = reconstruct_public_state(payload_prev, hist_len=12)

    rel = load_release_defaults(args.weights_dir, preset="search")
    ctx = GameContext()
    try:
        as_ens = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=24,
            device=f"cuda:{gpus[0]}",
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
            coarse_filter_k=64,
        )
        bel_v5 = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"],
            ctx=ctx,
            device=f"cuda:{gpus[0]}",
            observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=False,
            amp_dtype=torch.float32,
            num_samples=2048,
            defensive_eps=float(rel.get("belief_eps", 0.1102)),
            logit_scale=1.0,
            num_threads=4,
            q_policy=as_ens.proposal_policy,
        )
        bma_lag = ZeroPriorLogitBMAInferrer(
            ctx=ctx,
            q_policy=as_ens.proposal_policy,
            num_particles=1024,
            defensive_eps=DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
            num_threads=4,
        )
        lag_pol = ZeroPriorLaggedBMAPolicy(bel_v5, bma_lag)
        lag_pol.reset()

        with (
            VecGameEnv(ctx, batch_size=1, num_threads=2) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=2) as pvec,
            VecGameEnv(ctx, batch_size=1, num_threads=2) as vec_p,
            VecGameEnv(ctx, batch_size=1, num_threads=2) as pvec_p,
        ):
            vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            pvec.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)

            # Prime lagged DP state strictly from Mike's turn t-1 public state
            vec_p.load_cgp(pub_prev.current_cgp, slot=0, turn_number=pub_prev.turn_number)
            obs_p, _ = vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            pvec_p.load_cgp(pub_prev.prev_opp_cgp, slot=0, turn_number=pub_prev.prev_opp_turn_number)
            _ = lag_pol.infer(
                obs_p, pvec_p, pub_prev.prev_opp_board_tiles,
                pub_prev.last_public_opp_move, pub_prev.last_opp_score,
                pub_prev.opp_hist_array, np.random.default_rng(201),
            )
            lag_diag: dict[str, Any] = {}
            post_lag = lag_pol.infer(
                obs, pvec, pub.prev_opp_board_tiles,
                pub.last_public_opp_move, pub.last_opp_score,
                pub.opp_hist_array, np.random.default_rng(202),
                out_diagnostics=lag_diag,
            )
            assert post_lag is not None

            # Collect top-10 AS-10L moves + all must-include fishing/TIE candidates
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            siu_map = {
                csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml): ml
                for ml in range(hi - lo)
            }
            # Also find Mike's exact J11..E move robustly by position/word
            _, cl_as, cw_as, _, nc_as = as_ens.score_top_k(obs, csr, np.array([True]), top_k=24)
            cands_ml = [int(cl_as[0, i]) for i in range(min(10, int(nc_as[0])))]
            for s in MUST_INCLUDE_SIUS:
                if s in siu_map and siu_map[s] not in cands_ml:
                    cands_ml.append(siu_map[s])
            # Also scan for any move at J11 playing 1 tile E
            for siu, ml in siu_map.items():
                if siu.startswith("J11.") and ml not in cands_ml and int(csr.tiles_played[lo + ml]) == 1:
                    cands_ml.append(ml)
                if siu.startswith("13H.") and ml not in cands_ml and int(csr.tiles_played[lo + ml]) <= 3:
                    cands_ml.append(ml)
            cands_siu = [csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml) for ml in cands_ml]

            # Record static 1-ply Q and AS-10L scores on all candidates
            with torch.inference_mode():
                _, qwp_t, _, _, _, _ = as_ens.proposal_policy._score_csr_tensors_with_probs(
                    obs, csr, np.array([0], dtype=np.int32)
                )
                qwp_all = qwp_t.cpu().numpy()
            q_scores = {cands_siu[i]: round(100.0 * float(qwp_all[cands_ml[i]]), 2) for i in range(len(cands_ml))}
            as_map = {int(cl_as[0, i]): float(cw_as[0, i]) for i in range(int(nc_as[0]))}
            as_scores = {cands_siu[i]: round(100.0 * as_map[cands_ml[i]], 2) if cands_ml[i] in as_map else None for i in range(len(cands_ml))}

            rng = np.random.default_rng(20261224)
            idx_lag = rng.choice(post_lag.weights.size, size=args.worlds, replace=True, p=post_lag.weights)
            lv_lag = post_lag.opp_leaves[idx_lag].copy()
            lv_ora = np.repeat(rack_str_to_counts("ALLETEN")[None, :], args.worlds, axis=0)
            priors = [
                ("uniform", None),
                ("lagged_v5_x_qfull", lv_lag),
                ("oracle_alleten", lv_ora),
            ]
            print(f"[R16 Step 0] ALLETEN Ply 21 (Mike SEUTIER, bag={int(obs.bag_size[0])}, lead={int(obs.my_score[0])-int(obs.opp_score[0])})", flush=True)
            print(f"  Candidates ({len(cands_siu)}): {cands_siu}", flush=True)
            print(f"  1-ply Q WP%: {q_scores}", flush=True)
            print(f"  AS-10L WP%:  {as_scores}", flush=True)
        lag_pol.close()
        as_ens.close()
    finally:
        ctx.close()

    # Fan out exact bag==0 CRN worlds across GPUs
    ctx_mp = mp.get_context("spawn")
    task_q = ctx_mp.Queue()
    res_q = ctx_mp.Queue()
    n_workers = len(gpus) * 2
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wi, gpus[wi % len(gpus)], args.weights_dir, pub.current_cgp, pub.turn_number, cands_ml, args.eg_budget, task_q, res_q),
        )
        for wi in range(n_workers)
    ]
    for pr in procs:
        pr.start()

    seeds_all = np.arange(20_000_000, 20_000_000 + args.worlds, dtype=np.uint64)
    chunk_sz = 256
    n_chunks = (args.worlds + chunk_sz - 1) // chunk_sz
    total_tasks = 0
    for tag, lvs in priors:
        for ci in range(n_chunks):
            s0, s1 = ci * chunk_sz, min((ci + 1) * chunk_sz, args.worlds)
            task_q.put({"tag": tag, "chunk_id": ci, "seeds": seeds_all[s0:s1], "opp_leaves": (lvs[s0:s1] if lvs is not None else None)})
            total_tasks += 1
    for _ in procs:
        task_q.put(None)

    wp_by_tag = {tag: np.zeros((len(cands_ml), args.worlds), dtype=np.float64) for tag, _ in priors}
    exact_by_tag = {tag: [0, 0] for tag, _ in priors}
    try:
        for _ in range(total_tasks):
            r = res_q.get()
            if r["kind"] == "error":
                raise RuntimeError(r["error"])
            tag = r["tag"]
            ci = r["chunk_id"]
            s0, s1 = ci * chunk_sz, min((ci + 1) * chunk_sz, args.worlds)
            wp_by_tag[tag][:, s0:s1] = r["wp"]
            exact_by_tag[tag][0] += r["exact_cnt"]
            exact_by_tag[tag][1] += r["tot_worlds"]
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
            pr.join(timeout=5.0)

    out_d: dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "worlds": args.worlds,
        "q_scores_pct": q_scores,
        "as_scores_pct": as_scores,
        "lag_diag": lag_diag,
        "priors": {},
    }
    print(f"\n=== R16 STEP 0: ALLETEN PLY 21 (Mike SEUTIER, bag=8, R={args.worlds}, {out_d['elapsed_sec']}s) ===")
    for tag, _ in priors:
        mat = wp_by_tag[tag]
        means = mat.mean(axis=1)
        ord_i = np.argsort(-means)
        best_i = int(ord_i[0])
        ex_pct = 100.0 * exact_by_tag[tag][0] / max(1, exact_by_tag[tag][1])
        rows = []
        print(f"\n--- {tag} (exact={ex_pct:.2f}%) ---")
        for rk, i in enumerate(ord_i):
            se = float(mat[i].std(ddof=1) / math.sqrt(args.worlds))
            diff = mat[i] - mat[best_i]
            d_mu = float(diff.mean())
            d_se = float(diff.std(ddof=1) / math.sqrt(args.worlds)) if i != best_i else 0.0
            z = d_mu / d_se if d_se > 1e-12 else 0.0
            rows.append({
                "rank": rk + 1, "move": cands_siu[i],
                "wp_pct": round(100.0 * float(means[i]), 3),
                "ci95_pct": round(196.0 * se, 3),
                "delta_vs_best_pct": round(100.0 * d_mu, 3),
                "z_vs_best": round(z, 2),
            })
            print(f"  #{rk+1:2d} {cands_siu[i]:14s} | WP={100*means[i]:6.2f}% +- {196*se:4.2f}% | d={100*d_mu:+6.2f}% (z={z:+6.2f})")
        out_d["priors"][tag] = {"exact_pct": round(ex_pct, 2), "ranking": rows}

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
