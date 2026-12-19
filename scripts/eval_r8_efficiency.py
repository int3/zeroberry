#!/usr/bin/env python3
"""Rung 8 Phase-0 zero-training efficiency & independent regret screener.

Evaluates isolated efficiency levers against frozen `v1.0` on identical stratified VAL
positions (`bag>=35`, `15..34`, `8..14`, `3..7`), measuring BOTH:
  1. Independent deep-referee WP regret (and paired delta vs. `v1.0` with 95% CI),
     including the independent referee's top-2 static candidates in the union so shared
     mistakes are captured.
  2. Exact per-move neural eval counts (`AS_10L_eq`, `Q_boards`, `Q_moves`) and calibrated
     Apple M4 Mini wall-clock estimate (`est_m4_sec/mv`).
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
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

BUCKETS = [
    ("bag>=35", 35, 99),
    ("bag_15_34", 15, 34),
    ("bag_8_14", 8, 14),
    ("bag_3_7", 3, 7),
]
# Empirical turn weights across a full game (remaining ~0.16 is bag 0..2)
GAME_BUCKET_WEIGHTS = {
    "bag>=35": 0.48,
    "bag_15_34": 0.24,
    "bag_8_14": 0.08,
    "bag_3_7": 0.04,
}
# Calibrated from M4 Mac Mini native FP16 profile (notes/apple-silicon-bench.md):
# 10L d=256 AS = 1.45 ms/eval; 4L d=192 Q = 0.49 ms/board trunk + 2.8 us/CSR-move head
M4_AS_10L_MS = 1.45
M4_Q_TRUNK_MS = 0.49
M4_Q_MOVE_US = 2.80
M4_FIXED_C_MS = 1750.0  # C exact bag 0/1/2 EG + movegen + Belief v2 + glue

REF_Q = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"  # Q10-S (not Q11-S)
REF_AS = "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt"
REF_AS_6L = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"


def _bucket_name(bag: int) -> str | None:
    for name, lo, hi in BUCKETS:
        if lo <= bag <= hi:
            return name
    return None


def _as_flop_scale(as_model: Any) -> float:
    """FLOPs ratio relative to v1.0 10L d=256 d_ff=768 ZeroBerryASNet."""
    c = as_model.config
    # Per-layer linear + attn FLOPs proxy over S=253 tokens
    s = 253.0
    def _layer_f(d: float, dff: float) -> float:
        return 4.0 * s * d * d + 2.0 * s * d * dff + 2.0 * s * s * d
    ref = 10.0 * _layer_f(256.0, 768.0)
    cur = float(c.n_layers) * _layer_f(float(c.d_model), float(c.d_ff))
    return cur / ref


class _EvalCounter:
    def __init__(self) -> None:
        self.as_10l_eq = 0.0
        self.q_boards = 0
        self.q_moves = 0

    def reset(self) -> None:
        self.as_10l_eq = 0.0
        self.q_boards = 0
        self.q_moves = 0

    def m4_neural_ms(self) -> float:
        return (
            self.as_10l_eq * M4_AS_10L_MS
            + self.q_boards * M4_Q_TRUNK_MS
            + self.q_moves * (M4_Q_MOVE_US / 1000.0)
        )


def _instrument_policy(as_pol: AfterStateRerankerPolicy, counter: _EvalCounter) -> None:
    scales = [_as_flop_scale(as_pol.as_model)] + [_as_flop_scale(m) for m in as_pol.extra_as_models]
    orig_eval_as = as_pol._eval_as_batch

    def wrap_eval_as(bt, *args, fast_single=False, model_idx=None, exclude_model_idx=None, **kwargs):
        n = int(bt.shape[0])
        if model_idx is not None and 0 <= int(model_idx) < len(scales):
            f_mult = scales[int(model_idx)]
        elif fast_single:
            f_mult = scales[0]
        elif exclude_model_idx is not None and len(scales) > 1 and 0 <= int(exclude_model_idx) < len(scales):
            f_mult = sum(s for i, s in enumerate(scales) if i != int(exclude_model_idx)) * (
                2.0 if as_pol.tta_transpose else 1.0
            )
        else:
            f_mult = sum(scales) * (2.0 if as_pol.tta_transpose else 1.0)
        counter.as_10l_eq += n * f_mult
        return orig_eval_as(
            bt, *args, fast_single=fast_single, model_idx=model_idx, exclude_model_idx=exclude_model_idx, **kwargs
        )

    as_pol._eval_as_batch = wrap_eval_as

    q_pol = as_pol.proposal_policy
    if not getattr(q_pol, "_r8_wrapped", False):
        orig_score = q_pol._score_csr_tensors_with_probs

        def wrap_score(obs, csr, live_envs):
            counter.q_boards += int(len(live_envs))
            counter.q_moves += int(np.sum(csr.move_offsets[live_envs + 1] - csr.move_offsets[live_envs]))
            return orig_score(obs, csr, live_envs)

        q_pol._score_csr_tensors_with_probs = wrap_score
        q_pol._r8_wrapped = True


def _build_arms(
    ctx: GameContext, device: str, wid: int, counter: _EvalCounter, use_compile: bool, mode: str = "all"
) -> tuple[dict[str, tuple[str, Any]], list[Any]]:
    d = load_release_defaults("artifacts/weights/v1.0/nwl23", preset="search")
    v1_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=d["agent"],
        as_ckpt=d["as_checkpoint"],
        extra_as_ckpts=d["as_extra_checkpoints"],
        top_k=int(d["as_top_k"]),
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=True,
        compile_models=use_compile,
        num_threads=2,
    )
    _instrument_policy(v1_pol, counter)

    single10_pol = AfterStateRerankerPolicy(
        ctx=ctx,
        proposal_policy=v1_pol.proposal_policy,
        as_model=v1_pol.as_model,
        top_k=int(d["as_top_k"]),
        num_threads=2,
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_as=use_compile,
    )
    _instrument_policy(single10_pol, counter)

    leaf6_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=d["agent"],
        as_ckpt=REF_AS_6L,
        top_k=int(d["as_top_k"]),
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=use_compile,
        num_threads=2,
    )
    # Share the already-instrumented Q policy to avoid duplicate VRAM & keep counts exact
    leaf6_pol.proposal_policy = v1_pol.proposal_policy
    _instrument_policy(leaf6_pol, counter)

    base_kw = dict(
        prop_k=int(d["as_top_k"]),
        search_m=int(d["search_m"]),
        worlds_r1=int(d["search_r1"]),
        halve_m2=int(d["search_halve_m2"]),
        worlds_r2=int(d["search_r2"]),
        halve_m3=int(d["search_halve_m3"]),
        worlds_r3=int(d["search_r3"]),
        leaf_mode=str(d["search_leaf_mode"]),
        stage1_leaf_mode=str(d["search_stage1_leaf_mode"]),
        stage3_leaf_mode=str(d["search_stage3_leaf_mode"]),
        opp_as_k=int(d["search_opp_as_k"]),
        late_bag_thresh=int(d["search_late_bag"]),
        late_search_m=int(d["search_late_search_m"]),
        late_halve_m2=int(d["search_late_halve_m2"]),
        late_worlds_cap=int(d["search_late_worlds_cap"]),
        late_worlds_r2=int(d["search_late_worlds_r2"]),
        late_stage1_tau_wp=float(d["search_late_stage1_tau_wp"]),
        late_prior_tau_wp=float(d["search_late_tau_wp"]),
        late_rollout_as_k=int(d["search_late_rollout_as_k"]),
        late_peg_v2=bool(d["search_late_peg_v2"]),
        late_peg_all_legal=bool(d["search_late_peg_all_legal"]),
        late_eg_solve=bool(d["search_late_eg_solve"]),
        late_eg_soft_sec=float(d["search_late_eg_soft_ms"]) / 1000.0,
        late_eg_hard_sec=float(d["search_late_eg_hard_ms"]) / 1000.0,
        calibrated_tau=tuple(d["search_calibrated_tau"]),
        early_exit_wp_gap=float(d["search_early_gap"]),
        prune_wp_gap=float(d["search_prune_gap"]),
        adaptive_halve_z=float(d["search_adaptive_halve_z"]),
        use_endgame_solver=False,
        num_threads=2,
        seed=20261218 + wid * 97,
    )

    def _mk(pol: AfterStateRerankerPolicy, leaf_pol: AfterStateRerankerPolicy | None = None, **ov: Any) -> tuple[str, OnlineASSearchPolicy]:
        kw = dict(base_kw)
        kw.update(ov)
        return ("search", OnlineASSearchPolicy(ctx=ctx, as_policy=pol, cfg=SearchConfig(**kw), leaf_as_policy=leaf_pol))

    arms_all: dict[str, tuple[str, Any]] = {
        # Exact frozen v1.0 baseline
        "A0_v1_full": _mk(v1_pol),
        # Isolated Lever 1: single AS (no ens3/TTA) at inner leaves only
        "A1_leaf_single": _mk(v1_pol, leaf_fast_single=True),
        # Isolated Lever 2: adaptive stopping on top of A1
        "A2_adapt_z25": _mk(v1_pol, leaf_fast_single=True, adaptive_halve_z=2.5),
        "A3_adapt_z20": _mk(v1_pol, leaf_fast_single=True, adaptive_halve_z=2.0),
        # Isolated Lever 3: leaner search schedules (on top of A2)
        "A4_sched_med": _mk(
            v1_pol, leaf_fast_single=True, adaptive_halve_z=2.5,
            search_m=12, worlds_r1=64, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
        ),
        "A5_sched_fast": _mk(
            v1_pol, leaf_fast_single=True, adaptive_halve_z=2.0,
            search_m=10, worlds_r1=32, halve_m2=4, worlds_r2=64, halve_m3=2, worlds_r3=128, opp_as_k=4,
        ),
        # Isolated Lever 4: drop expensive Stage 3 as_sym_de_ply2 (on top of A4)
        "A6_med_no_s3": _mk(
            v1_pol, leaf_fast_single=True, adaptive_halve_z=2.5,
            search_m=12, worlds_r1=64, halve_m2=4, worlds_r2=128, halve_m3=0, worlds_r3=0, opp_as_k=4,
        ),
        # Isolated Lever 5: 1-ply Stage 1 screen (cuts Stage 1 Q calls 2x!)
        "A7_med_ply1_s1": _mk(
            v1_pol, leaf_fast_single=True, adaptive_halve_z=2.5,
            stage1_leaf_mode="as_ply1_k1",
            search_m=12, worlds_r1=64, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
        ),
        # Isolated Lever 6: late-game bag 8..14 tail trim (keeps late_eg_solve on bag<=7!)
        "A8_late_cap64_k2": _mk(
            v1_pol, leaf_fast_single=True, adaptive_halve_z=2.5,
            search_m=12, worlds_r1=64, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
            late_search_m=12, late_halve_m2=4, late_worlds_cap=64, late_worlds_r2=128, late_rollout_as_k=2,
            late_eg_max_bag=7,
        ),
        "A8b_late_cap64_q": _mk(
            v1_pol, leaf_fast_single=True, adaptive_halve_z=2.5,
            search_m=12, worlds_r1=64, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
            late_search_m=12, late_halve_m2=4, late_worlds_cap=64, late_worlds_r2=128, late_rollout_as_k=0,
            late_eg_max_bag=7,
        ),
        # Isolated Lever 7: 6L 4.5M leaf + rollout policy (on top of A8!)
        "A9_fast_6L_leaf": _mk(
            v1_pol, leaf_pol=leaf6_pol, use_leaf_for_rollout_policy=True, adaptive_halve_z=2.0,
            search_m=10, worlds_r1=48, halve_m2=4, worlds_r2=96, halve_m3=2, worlds_r3=128, opp_as_k=3,
            late_search_m=12, late_halve_m2=4, late_worlds_cap=64, late_worlds_r2=128, late_rollout_as_k=2,
            late_eg_max_bag=7,
        ),
        # Static zero-search anchors
        "A10_static_ens3": ("static", v1_pol),
        "A11_static_10L_1x": ("static", single10_pol),
    }
    if mode == "mid":
        keep = [
            "A0_v1_full", "A1_leaf_single", "A2_adapt_z25", "A3_adapt_z20",
            "A4_sched_med", "A5_sched_fast", "A6_med_no_s3", "A7_med_ply1_s1",
            "A9_fast_6L_leaf", "A10_static_ens3", "A11_static_10L_1x",
        ]
        arms = {k: arms_all[k] for k in keep}
    elif mode == "late":
        keep = [
            "A0_v1_full", "A2_adapt_z25", "A8_late_cap64_k2", "A8b_late_cap64_q",
            "A9_fast_6L_leaf", "A10_static_ens3",
        ]
        arms = {k: arms_all[k] for k in keep}
    else:
        arms = arms_all
    for k, (kind, obj) in arms_all.items():
        if k not in arms and kind == "search":
            obj.close()
    return arms, [v1_pol, single10_pol, leaf6_pol]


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
    use_compile = bool(cfg["compile"])
    rng = np.random.default_rng(VAL_SEED + 400_000 + wid * 7919)

    mode = str(cfg["mode"])
    active_buckets = (
        [b for b in BUCKETS if b[0] in ("bag>=35", "bag_15_34")]
        if mode == "mid"
        else ([b for b in BUCKETS if b[0] in ("bag_8_14", "bag_3_7")] if mode == "late" else list(BUCKETS))
    )
    counter = _EvalCounter()
    records: list[dict[str, Any]] = []
    counts = {name: 0 for name, _, _ in active_buckets}

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        arms, pols_to_close = _build_arms(ctx, device, wid, counter, use_compile, mode=mode)
        # Independent referee (Gen-10 Q + Gen-10 10L AS + Gen-11 6L AS — disjoint from v1.0's 3 AS models!)
        ref_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=REF_Q,
            as_ckpt=REF_AS,
            extra_as_ckpts=[REF_AS_6L],
            top_k=24,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=True,
            compile_models=use_compile,
            num_threads=2,
        )
        ref_cfg = SearchConfig(
            prop_k=24,
            search_m=8,
            worlds_r1=r_ref,
            leaf_mode="as_de_ply4",
            stage1_leaf_mode="as_de_ply4",
            opp_as_k=8,
            late_bag_thresh=14,
            late_rollout_as_k=8,
            late_eg_solve=True,
            late_eg_soft_sec=0.012,
            late_eg_hard_sec=0.035,
            num_threads=2,
            seed=88881 + wid * 31,
        )
        ref_srch = OnlineASSearchPolicy(ctx=ctx, as_policy=ref_pol, cfg=ref_cfg)
        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                g_idx = 0
                while any(counts[name] < per_b for name, _, _ in active_buckets):
                    seed = VAL_SEED + 400_000 + wid * 10_000 + g_idx
                    g_idx += 1
                    vec.reset_paired(
                        np.array([seed], dtype=np.uint64),
                        np.array([g_idx & 1], dtype=np.int32),
                    )
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        bname = _bucket_name(bag)
                        p_take = 0.25 if bname == "bag>=35" else (0.50 if bname == "bag_15_34" else 1.0)
                        if bname is not None and bname in counts and counts[bname] < per_b and rng.random() < p_take:
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if hi - lo >= 2:
                                det_s = int(rng.integers(1, 1 << 30))
                                chosen: dict[str, int] = {}
                                h100_ms: dict[str, float] = {}
                                as_eq: dict[str, float] = {}
                                q_brd: dict[str, int] = {}
                                q_mv: dict[str, int] = {}
                                m4_ms: dict[str, float] = {}
                                for aname, (kind, obj) in arms.items():
                                    counter.reset()
                                    t0 = time.perf_counter()
                                    if kind == "search":
                                        mv = int(obj.choose_move(vec, obs, csr, det_seed=det_s))
                                    else:
                                        mv = int(obj(obs, csr, live1)[0])
                                    h100_ms[aname] = (time.perf_counter() - t0) * 1000.0
                                    chosen[aname] = mv
                                    as_eq[aname] = float(counter.as_10l_eq)
                                    q_brd[aname] = int(counter.q_boards)
                                    q_mv[aname] = int(counter.q_moves)
                                    m4_ms[aname] = float(counter.m4_neural_ms())

                                # Include independent referee's top-2 static candidates so shared mistakes are exposed
                                _, ref_loc, _, _, ref_nc = ref_pol.score_top_k(obs, csr, live1, top_k=24)
                                extra_ref = [int(ref_loc[0, i]) for i in range(min(2, int(ref_nc[0])))]
                                uniq = sorted(set(chosen.values()) | set(extra_ref))
                                if len(uniq) == 1:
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
                                        "chosen": chosen,
                                        "val": {k: vals[v] for k, v in chosen.items()},
                                        "regret": {k: best_v - vals[v] for k, v in chosen.items()},
                                        "h100_ms": h100_ms,
                                        "as_eq": as_eq,
                                        "q_brd": q_brd,
                                        "q_mv": q_mv,
                                        "m4_neural_ms": m4_ms,
                                    }
                                )
                                counts[bname] += 1
                                if wid == 0:
                                    print(f"  [w0] counts={counts} (last={bname} bag={bag} uniq={len(uniq)})", flush=True)
                        acts = ref_pol(obs, csr, live1)
                        obs, csr = vec.step_obs_gen_csr(
                            acts, auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
        finally:
            ref_srch.close()
            ref_pol.close()
            for _, (kind, obj) in arms.items():
                if kind == "search":
                    obj.close()
            for p_c in pols_to_close:
                p_c.close()
    return records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--per-bucket", type=int, default=256)
    p.add_argument("--r-ref", type=int, default=256)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--mode", choices=["all", "mid", "late"], default="all")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    per_w = max(1, (int(args.per_bucket) + int(args.workers) - 1) // int(args.workers))
    cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "per_bucket": per_w,
            "r_ref": int(args.r_ref),
            "compile": bool(args.compile),
            "mode": str(args.mode),
        }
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

    print(
        f"\n=== Rung 8 Phase-0 Efficiency & Regret Sweep (N={len(recs)} pos, R_ref={args.r_ref}, {elapsed:.1f}s) ===",
        flush=True,
    )
    summary: dict[str, Any] = {
        "n": len(recs),
        "r_ref": int(args.r_ref),
        "elapsed_sec": round(elapsed, 1),
        "overall": {},
        "game_weighted": {},
        "buckets": {},
    }

    active_buckets = (
        [b for b in BUCKETS if b[0] in ("bag>=35", "bag_15_34")]
        if args.mode == "mid"
        else ([b for b in BUCKETS if b[0] in ("bag_8_14", "bag_3_7")] if args.mode == "late" else list(BUCKETS))
    )
    by_bucket = {bn: [r for r in recs if r["bucket"] == bn] for bn, _, _ in active_buckets}
    for scope, subset in [("ALL", recs)] + [(bn, by_bucket[bn]) for bn, _, _ in active_buckets]:
        print(f"\n--- {scope} (n={len(subset)}) ---", flush=True)
        sc_d: dict[str, Any] = {}
        for an in arm_names:
            reg = np.array([r["regret"][an] for r in subset], dtype=np.float64) * 100.0
            diff = np.array([r["val"][an] - r["val"][base_name] for r in subset], dtype=np.float64) * 100.0
            agree = np.mean([r["chosen"][an] == r["chosen"][base_name] for r in subset]) * 100.0
            as_e = np.array([r["as_eq"][an] for r in subset], dtype=np.float64)
            qb = np.array([r["q_brd"][an] for r in subset], dtype=np.float64)
            m4n = np.array([r["m4_neural_ms"][an] for r in subset], dtype=np.float64)
            h100 = np.array([r["h100_ms"][an] for r in subset], dtype=np.float64)
            d_m = float(diff.mean())
            d_se = float(diff.std(ddof=1) / math.sqrt(len(subset))) if len(subset) > 1 else 0.0
            d_z = d_m / d_se if d_se > 0 else 0.0
            sc_d[an] = {
                "regret_pp": float(reg.mean()),
                "delta_vs_v1_pp": d_m,
                "delta_ci95_pp": 1.96 * d_se,
                "delta_z": d_z,
                "agree_v1_pct": float(agree),
                "as_10l_eq_mean": float(as_e.mean()),
                "q_boards_mean": float(qb.mean()),
                "est_m4_neural_s": float(m4n.mean() / 1000.0),
                "h100_mean_ms": float(h100.mean()),
            }
            print(
                f"  {an:18s}: reg={reg.mean():.3f}pp | vs v1={d_m:+.3f}±{1.96*d_se:.3f}pp (z={d_z:+.2f}) "
                f"| agr={agree:5.1f}% | AS={as_e.mean():7.0f} Q={qb.mean():5.0f} | estM4_nn={m4n.mean()/1000.0:5.2f}s",
                flush=True,
            )
        if scope == "ALL":
            summary["overall"] = sc_d
        else:
            summary["buckets"][scope] = sc_d

    print("\n--- GAME-WEIGHTED ESTIMATE OVER ACTIVE BUCKETS ---", flush=True)
    w_sum = sum(GAME_BUCKET_WEIGHTS[bn] for bn, _, _ in active_buckets)
    for an in arm_names:
        gw_nn = sum(GAME_BUCKET_WEIGHTS[bn] * summary["buckets"][bn][an]["est_m4_neural_s"] for bn, _, _ in active_buckets)
        gw_as = sum(GAME_BUCKET_WEIGHTS[bn] * summary["buckets"][bn][an]["as_10l_eq_mean"] for bn, _, _ in active_buckets)
        gw_q = sum(GAME_BUCKET_WEIGHTS[bn] * summary["buckets"][bn][an]["q_boards_mean"] for bn, _, _ in active_buckets)
        gw_delta = sum(GAME_BUCKET_WEIGHTS[bn] * summary["buckets"][bn][an]["delta_vs_v1_pp"] for bn, _, _ in active_buckets) / max(w_sum, 1e-9)
        summary["game_weighted"][an] = {
            "as_10l_eq_per_mv": gw_as,
            "q_boards_per_mv": gw_q,
            "est_m4_neural_s_per_mv": gw_nn,
            "weighted_delta_vs_v1_pp": gw_delta,
        }
        print(
            f"  {an:18s}: estM4_nn_contrib={gw_nn:5.2f}s/mv | AS_eq={gw_as:7.0f}/mv Q_brd={gw_q:5.0f}/mv "
            f"| wDelta_vs_v1={gw_delta:+.3f}pp",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
