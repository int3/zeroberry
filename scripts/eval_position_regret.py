#!/usr/bin/env python3
"""High-power fixed-position decision-regret screener (Fable Efficiency #3).

Evaluates multiple ZeroBerry search architectures on the EXACT same stratified VAL
positions (`bag>=35`, `15..34`, `8..14`, `3..7`) and adjudicates the union of their
chosen moves with an INDEPENDENT held-out deep referee (`AS11-M-4ply`, `R=512` fresh
CRN worlds: 4-ply `as_de_ply4` `opp_as_k=12` in midgame; exact-EG terminal rollouts
in `bag 3..14`), yielding ~7-13x more Elo signal per GPU-hour than full-game H2H!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

BUCKETS = [
    ("bag>=35", 35, 99),
    ("bag_15_34", 15, 34),
    ("bag_8_14", 8, 14),
    ("bag_3_7", 3, 7),
]

Q11 = "artifacts/checkpoints/h100-r7-gen11-q-1.78M-warm/ckpt_final.pt"
AS11_10L = "artifacts/checkpoints/h100-r7-gen11-as-7.16M-10L-4ply-pcs/ckpt_final.pt"
AS11_M4 = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"
AS11_MP = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-pure11-pcs/ckpt_final.pt"
AS12_MID = "artifacts/checkpoints/h100-r7-gen12-as-7.16M-10L-midfocus/ckpt_final.pt"
AS12_PURE = "artifacts/checkpoints/h100-r7-gen12-as-7.16M-10L-pure12/ckpt_final.pt"
# Independent referee model NOT inside Hybrid12!
REF_Q = "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_final.pt"
REF_AS = "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt"
REF_AS_EX = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"

CAL_TAU = (0.0098, 0.0176, 0.0341, 0.0861)


def _bucket_name(bag: int) -> str | None:
    for name, lo, hi in BUCKETS:
        if lo <= bag <= hi:
            return name
    return None


def _build_arms(ctx: GameContext, device: str, wid: int) -> tuple[dict[str, OnlineASSearchPolicy], list[Any]]:
    gen11_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=Q11, as_ckpt=AS11_10L, extra_as_ckpts=[AS11_M4, AS11_MP],
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=True,
        compile_models=True, num_threads=2,
    )
    hyb12_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=Q11, as_ckpt=AS12_MID, extra_as_ckpts=[AS12_PURE, AS11_10L],
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=True,
        compile_models=True, num_threads=2,
    )
    base_kw = dict(
        prop_k=24, search_m=18, worlds_r1=128, halve_m2=6, worlds_r2=256, halve_m3=3, worlds_r3=384,
        leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", stage3_leaf_mode="as_ply2_k1",
        opp_as_k=1, prior_tau_wp=0.02, late_bag_thresh=14, late_search_m=18, late_halve_m2=6,
        late_worlds_cap=160, late_worlds_r2=160, late_stage1_tau_wp=0.015, late_prior_tau_wp=0.0,
        late_rollout_as_k=8, late_include_stick=True, late_peg_v2=True, late_peg_prop_k=48,
        late_eg_solve=True, late_eg_soft_sec=0.010, late_eg_hard_sec=0.030,
        early_exit_wp_gap=0.12, prune_wp_gap=0.10, adaptive_halve_z=2.5, num_threads=2,
        seed=20261217 + wid * 97,
    )

    def _mk(pol: AfterStateRerankerPolicy, **ov: Any) -> OnlineASSearchPolicy:
        kw = dict(base_kw)
        kw.update(ov)
        return OnlineASSearchPolicy(ctx=ctx, as_policy=pol, cfg=SearchConfig(**kw))

    arms = {
        "C0_gen11_base": _mk(gen11_pol),
        "C1_hyb12_caltau_symde3": _mk(
            hyb12_pol, calibrated_tau=CAL_TAU, stage3_leaf_mode="as_sym_de_ply2", opp_as_k=8,
        ),
        "C2_hyb12_caltau_symde23": _mk(
            hyb12_pol, calibrated_tau=CAL_TAU,
            leaf_mode="as_sym_de_ply2", stage3_leaf_mode="as_sym_de_ply2", opp_as_k=8,
        ),
        "C3_hyb12_caltau_sym2_ply4s3": _mk(
            hyb12_pol, calibrated_tau=CAL_TAU,
            leaf_mode="as_sym_de_ply2", stage3_leaf_mode="as_de_ply4", opp_as_k=8, worlds_r3=256,
        ),
        "C4_hyb12_caltau_sym123": _mk(
            hyb12_pol, calibrated_tau=CAL_TAU,
            stage1_leaf_mode="as_opp_de_ply2", leaf_mode="as_sym_de_ply2",
            stage3_leaf_mode="as_sym_de_ply2", opp_as_k=8,
        ),
        "C5_hyb12_symde23_alllegal7": _mk(
            hyb12_pol, calibrated_tau=CAL_TAU,
            leaf_mode="as_sym_de_ply2", stage3_leaf_mode="as_sym_de_ply2", opp_as_k=8,
            late_peg_all_legal=True, late_worlds_r2=256,
        ),
    }
    return arms, [gen11_pol, hyb12_pol]


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)
        torch._dynamo.config.cache_size_limit = 64

    wid = int(cfg["worker_id"])
    per_b = int(cfg["per_bucket"])
    r_ref = int(cfg["r_ref"])
    rng = np.random.default_rng(VAL_SEED + 350_000 + wid * 7919)

    records: list[dict[str, Any]] = []
    counts = {name: 0 for name, _, _ in BUCKETS}

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        arms, pols_to_close = _build_arms(ctx, device, wid)
        ref_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=REF_Q, as_ckpt=REF_AS, extra_as_ckpts=[REF_AS_EX],
            top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=True,
            compile_models=True, num_threads=2,
        )
        ref_cfg = SearchConfig(
            prop_k=24, search_m=8, worlds_r1=r_ref,
            leaf_mode="as_de_ply4", stage1_leaf_mode="as_de_ply4", opp_as_k=12,
            late_bag_thresh=14, late_rollout_as_k=12, late_eg_solve=True,
            late_eg_soft_sec=0.015, late_eg_hard_sec=0.045, num_threads=2,
            seed=99991 + wid * 31,
        )
        ref_srch = OnlineASSearchPolicy(ctx=ctx, as_policy=ref_pol, cfg=ref_cfg)
        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                g_idx = 0
                while any(counts[name] < per_b for name, _, _ in BUCKETS):
                    seed = VAL_SEED + 350_000 + wid * 10_000 + g_idx
                    g_idx += 1
                    vec.reset_paired(
                        np.array([seed], dtype=np.uint64),
                        np.array([g_idx & 1], dtype=np.int32),
                    )
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ply = 0
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        bname = _bucket_name(bag)
                        if bname is not None and counts[bname] < per_b and rng.random() < 0.35:
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if hi - lo >= 2:
                                det_s = int(rng.integers(1, 1 << 30))
                                chosen: dict[str, int] = {}
                                lat_ms: dict[str, float] = {}
                                for aname, asrch in arms.items():
                                    t0 = time.perf_counter()
                                    mv = asrch.choose_move(vec, obs, csr, det_seed=det_s)
                                    lat_ms[aname] = (time.perf_counter() - t0) * 1000.0
                                    chosen[aname] = int(mv)
                                uniq = sorted(set(chosen.values()))
                                if len(uniq) == 1:
                                    # All arms agreed -> zero regret difference for all arms!
                                    vals = {uniq[0]: 0.5}
                                else:
                                    c_arr = np.asarray(uniq, dtype=np.int32)
                                    ref_seeds = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                    rm = int(obs.player_on_turn[0])
                                    wp_ref = ref_srch._eval_worlds_for_cands(
                                        vec, rm, bag, c_arr, ref_seeds,
                                        leaf_mode_override="as_de_ply4", use_spread=False,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    means = wp_ref.mean(axis=1)
                                    vals = {uniq[i]: float(means[i]) for i in range(len(uniq))}
                                best_v = max(vals.values())
                                records.append(
                                    {
                                        "bucket": bname,
                                        "bag": bag,
                                        "n_uniq": len(uniq),
                                        "val": {k: vals[v] for k, v in chosen.items()},
                                        "regret": {k: best_v - vals[v] for k, v in chosen.items()},
                                        "lat_ms": lat_ms,
                                    }
                                )
                                counts[bname] += 1
                        acts = ref_pol(obs, csr, live1)
                        obs, csr = vec.step_obs_gen_csr(
                            acts, auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        ply += 1
        finally:
            ref_srch.close()
            ref_pol.close()
            for a in arms.values():
                a.close()
            for p_c in pols_to_close:
                p_c.close()
    return records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--per-bucket", type=int, default=128)
    p.add_argument("--r-ref", type=int, default=512)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    per_w = max(1, (int(args.per_bucket) + int(args.workers) - 1) // int(args.workers))
    cfgs = [
        {"worker_id": w, "gpu_id": gpu_ids[w % len(gpu_ids)], "per_bucket": per_w, "r_ref": int(args.r_ref)}
        for w in range(int(args.workers))
    ]
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=int(args.workers)) as pool:
        chunks = pool.map(_worker, cfgs)
    elapsed = time.perf_counter() - t0
    recs = [r for ch in chunks for r in ch]
    arm_names = list(recs[0]["regret"].keys())
    base_name = arm_names[0]

    print(f"\n=== Position-Regret Sweep (N={len(recs)} pos, R_ref={args.r_ref}, {elapsed:.1f}s) ===", flush=True)
    summary: dict[str, Any] = {"n": len(recs), "r_ref": int(args.r_ref), "elapsed_sec": round(elapsed, 1), "overall": {}, "buckets": {}}
    for scope, subset in [("ALL", recs)] + [(bn, [r for r in recs if r["bucket"] == bn]) for bn, _, _ in BUCKETS]:
        print(f"\n--- {scope} (n={len(subset)}) ---", flush=True)
        sc_d: dict[str, Any] = {}
        for an in arm_names:
            reg = np.array([r["regret"][an] for r in subset], dtype=np.float64) * 100.0
            diff = np.array([r["val"][an] - r["val"][base_name] for r in subset], dtype=np.float64) * 100.0
            lat = np.array([r["lat_ms"][an] for r in subset], dtype=np.float64)
            d_m = float(diff.mean())
            d_se = float(diff.std(ddof=1) / math.sqrt(len(subset))) if len(subset) > 1 else 0.0
            d_z = d_m / d_se if d_se > 0 else 0.0
            sc_d[an] = {
                "regret_pp": float(reg.mean()),
                "delta_vs_c0_pp": d_m,
                "delta_ci95_pp": 1.96 * d_se,
                "delta_z": d_z,
                "lat_p50_ms": float(np.median(lat)),
                "lat_mean_ms": float(lat.mean()),
            }
            print(
                f"  {an:30s}: regret={reg.mean():.3f}pp | vs C0={d_m:+.3f} +/- {1.96*d_se:.3f}pp (z={d_z:+.2f}) "
                f"| p50={np.median(lat):6.0f}ms mean={lat.mean():6.0f}ms",
                flush=True,
            )
        if scope == "ALL":
            summary["overall"] = sc_d
        else:
            summary["buckets"][scope] = sc_d

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
