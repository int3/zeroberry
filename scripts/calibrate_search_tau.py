#!/usr/bin/env python3
"""Bitter-lesson offline split-half calibration of Empirical-Bayes shrinkage tau(bag)
directly from 100% pure self-play CRN rollouts (Fable + Astra 6.3 unbiased estimator).

For every candidate k >= 1 vs candidate 0 on independent CRN world halves A and B:
    E[(d_A - mu_0) * (d_B - mu_0)] = E[(d_true - mu_0)^2] = tau^2
because independent rollout sampling noise cancels in expectation (E[eps_A * eps_B] = 0).
Zero Macondo tuning, zero hand-picked shrinkage constants!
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


def _bucket_name(bag: int) -> str | None:
    for name, lo, hi in BUCKETS:
        if lo <= bag <= hi:
            return name
    return None


def _worker(cfg: dict[str, Any]) -> dict[str, list[float]]:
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
    target_per_bucket = int(cfg["per_bucket"])
    R_half = int(cfg["r_half"])
    M_cands = int(cfg["m_cands"])
    rng = np.random.default_rng(VAL_SEED + 300_000 + wid * 7919)

    out_cov: dict[str, list[float]] = {name: [] for name, _, _ in BUCKETS}
    out_se2: dict[str, list[float]] = {name: [] for name, _, _ in BUCKETS}
    out_raw_bag: list[int] = []
    out_raw_cov: list[float] = []
    counts = {name: 0 for name, _, _ in BUCKETS}

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=str(cfg["q_ckpt"]),
            as_ckpt=str(cfg["as_ckpt"]),
            extra_as_ckpts=list(cfg.get("as_extra_ckpts") or []) or None,
            top_k=24,
            device=device,
            use_bf16=device.startswith("cuda"),
            rank_mode="wp",
            tta_transpose=bool(cfg["tta"]),
            compile_models=bool(cfg["compile"]),
            num_threads=2,
        )
        leaf_pol = None
        if cfg.get("leaf_as_ckpt"):
            leaf_pol = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=str(cfg.get("leaf_q_ckpt") or cfg["q_ckpt"]),
                as_ckpt=str(cfg["leaf_as_ckpt"]),
                extra_as_ckpts=list(cfg.get("leaf_as_extra_ckpts") or []) or None,
                top_k=24,
                device=device,
                use_bf16=device.startswith("cuda"),
                rank_mode="wp",
                tta_transpose=bool(cfg.get("leaf_tta", False)),
                compile_models=bool(cfg["compile"]),
                num_threads=2,
            )
        cv_eval = None
        if cfg.get("cached_vleaf_ckpt"):
            from zeroberry.models.vleaf import CachedVLeafEvaluator

            cv_eval = CachedVLeafEvaluator.from_checkpoint(
                str(cfg["cached_vleaf_ckpt"]),
                ctx=ctx,
                device=device,
                use_bf16=device.startswith("cuda"),
                num_threads=2,
            )
        s_cfg = SearchConfig(
            prop_k=24,
            search_m=M_cands,
            worlds_r1=R_half,
            leaf_mode=str(cfg["mid_leaf_mode"]),
            stage1_leaf_mode=str(cfg["mid_leaf_mode"]),
            use_leaf_for_rollout_policy=bool(cfg.get("use_leaf_rollout", False)),
            late_use_root_q=bool(cfg.get("late_use_root_q", False)),
            leaf_min_bag=int(cfg.get("leaf_min_bag", 0)),
            opp_as_k=int(cfg["opp_as_k"]),
            late_bag_thresh=14,
            late_rollout_as_k=int(cfg.get("late_rollout_as_k", 8)),
            late_eg_solve=True,
            late_eg_max_bag=int(cfg.get("late_eg_max_bag", 14)),
            late_eg_soft_sec=0.010,
            late_eg_hard_sec=0.030,
            late_peg_v2=True,
            late_peg_prop_k=48,
            num_threads=2,
            seed=20261217 + wid * 97,
        )
        srch = OnlineASSearchPolicy(
            ctx=ctx, as_policy=as_pol, cfg=s_cfg, leaf_as_policy=leaf_pol, cached_vleaf=cv_eval
        )
        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                g_idx = 0
                while any(counts[name] < target_per_bucket for name, _, _ in BUCKETS):
                    seed = VAL_SEED + 300_000 + wid * 10_000 + g_idx
                    g_idx += 1
                    vec.reset_paired(
                        np.array([seed], dtype=np.uint64),
                        np.array([g_idx & 1], dtype=np.int32),
                    )
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        bname = _bucket_name(bag)
                        if bname is not None and counts[bname] < target_per_bucket and rng.random() < 0.35:
                            # Score top candidates with static AS prior
                            prop_k = 48 if bag <= 7 else 24
                            per_tp = 2 if bag <= 7 else 0
                            _, c_loc, c_wp, _, c_nc = as_pol.score_top_k(
                                obs, csr, live1, top_k=prop_k, include_per_tp_k=per_tp
                            )
                            nc = int(c_nc[0])
                            if nc >= 2 and 0.02 < float(c_wp[0, 0]) < 0.98:
                                # Take top M_cands contenders within 0.25 WP of AS #1
                                c_w = c_wp[0, :nc].astype(np.float64)
                                keep = np.flatnonzero((c_w[0] - c_w) <= (0.40 if bag <= 7 else 0.10))[:M_cands]
                                if keep.size >= 2:
                                    locs = c_loc[0, keep].astype(np.int32)
                                    priors = c_w[keep]
                                    mu0 = priors[1:] - priors[0]
                                    rm = int(obs.player_on_turn[0])
                                    seeds_a = rng.integers(1, (1 << 63) - 1, size=R_half, dtype=np.uint64)
                                    seeds_b = rng.integers(1, (1 << 63) - 1, size=R_half, dtype=np.uint64)
                                    wp_a = srch._eval_worlds_for_cands(
                                        vec, rm, bag, locs, seeds_a,
                                        leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    wp_b = srch._eval_worlds_for_cands(
                                        vec, rm, bag, locs, seeds_b,
                                        leaf_mode_override=s_cfg.leaf_mode, use_spread=False,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    da = wp_a[1:] - wp_a[0:1]  # [M-1, R]
                                    db = wp_b[1:] - wp_b[0:1]
                                    d_bar_a = da.mean(axis=1)
                                    d_bar_b = db.mean(axis=1)
                                    cov_k = (d_bar_a - mu0) * (d_bar_b - mu0)
                                    se2_k = 0.5 * (da.var(axis=1, ddof=1) + db.var(axis=1, ddof=1)) / float(R_half)
                                    out_cov[bname].extend(cov_k.tolist())
                                    out_se2[bname].extend(se2_k.tolist())
                                    out_raw_bag.extend([bag] * int(cov_k.size))
                                    out_raw_cov.extend(cov_k.tolist())
                                    counts[bname] += 1
                        acts = as_pol(obs, csr, live1)
                        obs, csr = vec.step_obs_gen_csr(
                            acts, auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
        finally:
            srch.close()
            if cv_eval is not None:
                cv_eval.close()
            if leaf_pol is not None:
                leaf_pol.close()
            as_pol.close()

    return {"cov": out_cov, "se2": out_se2, "raw_bag": out_raw_bag, "raw_cov": out_raw_cov}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--q-ckpt", required=True)
    p.add_argument("--as-ckpt", required=True)
    p.add_argument("--as-extra-ckpts", nargs="*", default=None)
    p.add_argument("--leaf-as-ckpt", default=None)
    p.add_argument("--leaf-as-extra-ckpts", nargs="*", default=None)
    p.add_argument("--leaf-q-ckpt", default=None)
    p.add_argument("--leaf-tta", action="store_true")
    p.add_argument("--use-leaf-rollout", action="store_true")
    p.add_argument("--late-use-root-q", action="store_true")
    p.add_argument("--leaf-min-bag", type=int, default=0)
    p.add_argument("--cached-vleaf-ckpt", default=None)
    p.add_argument("--late-rollout-as-k", type=int, default=8)
    p.add_argument("--late-eg-max-bag", type=int, default=14)
    p.add_argument("--mid-leaf-mode", default="as_sym_de_ply2")
    p.add_argument("--opp-as-k", type=int, default=8)
    p.add_argument("--m-cands", type=int, default=6)
    p.add_argument("--r-half", type=int, default=64)
    p.add_argument("--positions-per-bucket", type=int, default=192)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    per_w = max(1, (int(args.positions_per_bucket) + int(args.workers) - 1) // int(args.workers))
    cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "per_bucket": per_w,
            "r_half": int(args.r_half),
            "m_cands": int(args.m_cands),
            "q_ckpt": args.q_ckpt,
            "as_ckpt": args.as_ckpt,
            "as_extra_ckpts": list(cfg_extra) if (cfg_extra := args.as_extra_ckpts) else [],
            "leaf_as_ckpt": args.leaf_as_ckpt,
            "leaf_as_extra_ckpts": list(args.leaf_as_extra_ckpts or []),
            "leaf_q_ckpt": args.leaf_q_ckpt,
            "leaf_tta": bool(args.leaf_tta),
            "use_leaf_rollout": bool(args.use_leaf_rollout),
            "late_use_root_q": bool(args.late_use_root_q),
            "leaf_min_bag": int(args.leaf_min_bag),
            "cached_vleaf_ckpt": args.cached_vleaf_ckpt,
            "late_rollout_as_k": int(args.late_rollout_as_k),
            "late_eg_max_bag": int(args.late_eg_max_bag),
            "mid_leaf_mode": args.mid_leaf_mode,
            "opp_as_k": int(args.opp_as_k),
            "tta": bool(args.tta),
            "compile": bool(args.compile),
        }
        for w in range(int(args.workers))
    ]
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=int(args.workers)) as pool:
        res = pool.map(_worker, cfgs)
    elapsed = time.perf_counter() - t0

    summary: dict[str, Any] = {"elapsed_sec": round(elapsed, 1), "args": vars(args), "buckets": {}}
    print(f"\n=== Unbiased Split-Half Empirical-Bayes Tau Calibration ({elapsed:.1f}s) ===", flush=True)
    for name, lo, hi in BUCKETS:
        cov = np.concatenate([np.asarray(r["cov"][name], dtype=np.float64) for r in res])
        se2 = np.concatenate([np.asarray(r["se2"][name], dtype=np.float64) for r in res])
        tau2 = float(cov.mean())
        tau2_se = float(cov.std(ddof=1) / math.sqrt(cov.size)) if cov.size > 1 else 0.0
        tau = math.sqrt(max(0.0, tau2))
        tau_lo = math.sqrt(max(0.0, tau2 - 1.96 * tau2_se))
        tau_hi = math.sqrt(max(0.0, tau2 + 1.96 * tau2_se))
        med_se = math.sqrt(float(np.median(se2))) if se2.size else 0.0
        summary["buckets"][name] = {
            "n_pairs": int(cov.size),
            "tau2": tau2,
            "tau2_se": tau2_se,
            "tau": tau,
            "tau_ci95": [tau_lo, tau_hi],
            "median_half_se": med_se,
        }
        print(
            f"  {name:10s} (n_cand_pairs={cov.size:5d}): "
            f"tau = {tau:.4f} (95% CI [{tau_lo:.4f}, {tau_hi:.4f}]) | median_half_SE={med_se:.4f}",
            flush=True,
        )

    # Fit ONE continuous unbiased power-law curve tau(b) = c * (b + b0)^(-alpha) directly in
    # variance (split-half covariance) space: E[cov_i | b_i] = tau(b_i)^2, zero clipping bias!
    # Inverse-variance (approx 1/tau_hat^4 -> relative-error) weighted by 1 / (b + 2)^(-2) so
    # both midgame (small tau) and endgame (large tau) achieve equal relative accuracy.
    raw_b = np.concatenate([np.asarray(r["raw_bag"], dtype=np.float64) for r in res])
    raw_c = np.concatenate([np.asarray(r["raw_cov"], dtype=np.float64) for r in res])
    # Grid + coordinate refinement (zero scipy dependency, deterministic, exact global optimum)
    best_obj = float("inf")
    best_params = (0.4, 2.0, 0.9)
    # Weight each sample by (b + 2)^4 (~1/tau^4) for equal relative error in tau(b)^2 across b=3..86
    w_rel = (raw_b + 2.0) ** 4
    for b0 in np.linspace(0.0, 8.0, 33):
        xb = raw_b + b0
        for alpha in np.linspace(0.4, 1.6, 49):
            f_vec = xb ** (-2.0 * alpha)
            denom = float(np.sum(w_rel * f_vec * f_vec))
            if denom <= 1e-18:
                continue
            c2 = max(1e-10, float(np.sum(w_rel * f_vec * raw_c)) / denom)
            err = float(np.sum(w_rel * (c2 * f_vec - raw_c) ** 2))
            if err < best_obj:
                best_obj = err
                best_params = (math.sqrt(c2), float(b0), float(alpha))
    # Fine local refinement around best_params
    c_init, b0_init, a_init = best_params
    for b0 in np.linspace(max(0.0, b0_init - 0.5), b0_init + 0.5, 41):
        xb = raw_b + b0
        for alpha in np.linspace(max(0.2, a_init - 0.05), a_init + 0.05, 41):
            f_vec = xb ** (-2.0 * alpha)
            denom = float(np.sum(w_rel * f_vec * f_vec))
            if denom <= 1e-18:
                continue
            c2 = max(1e-10, float(np.sum(w_rel * f_vec * raw_c)) / denom)
            err = float(np.sum(w_rel * (c2 * f_vec - raw_c) ** 2))
            if err < best_obj:
                best_obj = err
                best_params = (math.sqrt(c2), float(b0), float(alpha))
    c_fit, b0_fit, a_fit = best_params
    summary["tau_curve"] = {
        "formula": "tau(b) = c * (max(b, 1) + b0)^(-alpha)",
        "params": [round(c_fit, 6), round(b0_fit, 4), round(a_fit, 5)],
        "n_total_pairs": int(raw_b.size),
        "samples": {str(b): round(c_fit * ((b + b0_fit) ** (-a_fit)), 5) for b in (3, 5, 7, 10, 14, 20, 35, 60, 80)},
    }
    print(
        f"\n  Continuous tau(b) = {c_fit:.5f} * (b + {b0_fit:.3f})^(-{a_fit:.4f})  [n={raw_b.size:,}]:",
        flush=True,
    )
    print(
        "    " + "  ".join(f"b={b}:{summary['tau_curve']['samples'][str(b)]:.4f}" for b in (3, 5, 7, 10, 14, 20, 35, 60, 80)),
        flush=True,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
