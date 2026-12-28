#!/usr/bin/env python3
"""Paired-seed head-to-head evaluator: ZeroBerry vs Macondo (`macondo-zig` SIU).

Uses MAGPIE's exact `VecGameEnv(batch_size=1)` game engine and ZeroBerry's
canonical disjoint seed ranges (`VAL_SEED=100_000`, `TEST_SEED=42`), while
driving persistent `macondo-zig` SIU workers over pipes across multiple GPUs/CPUs.

Measures both exact paired win rate / spread (with 95% CIs) AND honest
single-game wall-clock latency (`ms/move`: mean, p50, p95) for both engines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import TEST_SEED, VAL_SEED
from zeroberry.macondo_bridge import (
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    rack_counts_to_str,
    siu_move_to_csr_idx,
)


def _derived_seed(tag: str, base_seed: int, p_idx: int, start_seat: int, ply: int) -> int:
    """One-way, worker-count-invariant deterministic 31-bit seed from non-deal tag + coordinates."""
    h = hashlib.blake2b(
        f"{tag}:{base_seed}:{p_idx}:{start_seat}:{ply}".encode("ascii"), digest_size=8
    ).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def _build_macondo_spec(args: argparse.Namespace, triton_url: str) -> MacondoBotSpec:
    bot = args.macondo_bot
    if bot == "macondo-hasty":
        return MacondoBotSpec(kind="hasty", threads=args.macondo_threads)
    if bot in ("macondo-tf", "macondo-tf-selfplay"):
        return MacondoBotSpec(
            kind="ml",
            model=bot,
            ml_candidates=args.macondo_ml_topn,
            quick_eg_plies=args.macondo_quick_eg_plies,
            quick_eg_margin=args.macondo_quick_eg_margin,
            threads=args.macondo_threads,
            triton_url=triton_url,
        )
    if bot == "macondo-sim2":
        return MacondoBotSpec(
            kind="sim",
            sim_depth=2,
            sim_candidates=args.macondo_sim_candidates or 50,
            sim_iterations=args.macondo_sim_iterations,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            quick_eg_plies=args.macondo_quick_eg_plies,
            quick_eg_margin=args.macondo_quick_eg_margin,
            sim_no_eg_leaves=args.macondo_no_eg_leaves,
            movetime_ms=args.macondo_movetime_ms,
            threads=args.macondo_threads,
        )
    if bot == "macondo-sim5":
        return MacondoBotSpec(
            kind="sim",
            sim_depth=5,
            sim_candidates=args.macondo_sim_candidates or 100,
            sim_iterations=args.macondo_sim_iterations,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            quick_eg_plies=args.macondo_quick_eg_plies,
            quick_eg_margin=args.macondo_quick_eg_margin,
            sim_no_eg_leaves=args.macondo_no_eg_leaves,
            movetime_ms=args.macondo_movetime_ms,
            threads=args.macondo_threads,
        )
    if bot == "macondo-auto":
        return MacondoBotSpec(
            kind="auto",
            sim_candidates=args.macondo_sim_candidates or 100,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            movetime_ms=args.macondo_movetime_ms,
            infer_budget=args.macondo_infer_budget,
            infer_time_ms=args.macondo_infer_time_ms,
            threads=args.macondo_threads,
        )
    if bot == "bestbot":
        # Macondo's official BestBot (SIMMING_BOT): 5-ply midgame / up to 14-ply late,
        # top-100 plays, Stop99 (cap=1000, bestcap=10000), PEG + exact endgame, no inference.
        return MacondoBotSpec(
            kind="auto",
            sim_candidates=args.macondo_sim_candidates or 100,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            movetime_ms=args.macondo_movetime_ms,  # 0 = uncapped Stop99 (explicit 600s safety ceiling)
            infer_budget=0,
            infer_time_ms=0,
            threads=args.macondo_threads,
        )
    if bot == "bestbot-infer":
        # Macondo's elite SIMMING_INFER_BOT: BestBot + Bayesian rack inference (default budget=200).
        return MacondoBotSpec(
            kind="auto",
            sim_candidates=args.macondo_sim_candidates or 100,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            movetime_ms=args.macondo_movetime_ms,  # 0 = uncapped Stop99 (explicit 600s safety ceiling)
            infer_budget=args.macondo_infer_budget,
            infer_time_ms=args.macondo_infer_time_ms,  # 0 = uncapped inferbudget (explicit 180s ceiling)
            threads=args.macondo_threads,
        )
    raise ValueError(f"Unknown --macondo-bot: {bot!r}")


def _sync_device(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    elif device.startswith("mps"):
        import torch

        torch.mps.synchronize()


def _parse_amp_dtype(name: str | None):
    if not name or name == "auto":
        return None
    import torch

    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported amp_dtype: {name!r}")
    return mapping[name]


def _worker_main(cfg: dict[str, Any], task_q: mp.Queue | None = None, res_q: mp.Queue | None = None) -> dict[str, Any]:
    """Run assigned paired seeds (or pull dynamically from task_q) on one GPU + one persistent `macondo-zig` client."""
    gpu_id = int(cfg["gpu_id"])
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    agent_str = str(cfg["agent"])
    as_ckpt = cfg["as_checkpoint"]
    explicit_device = cfg.get("device")
    if agent_str in ("hasty", "greedy"):
        device = "cpu"
    elif explicit_device:
        device = str(explicit_device)
    else:
        device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    amp_dtype = _parse_amp_dtype(cfg.get("amp_dtype"))
    use_amp_flag = amp_dtype is None or str(cfg.get("amp_dtype")) != "fp32"
    pool_threads = max(2, int(cfg.get("search_threads", 2))) if device.startswith("mps") else 2

    # Import torch lazily inside worker so parent doesn't initialize CUDA before fork/spawn
    policy_fn = None
    as_pol_ctx = None
    ctx_kwargs: dict[str, Any] = {}
    if agent_str == "hasty":
        # Need diagnostics (static_equity) only when evaluating HastyBot baseline
        use_hasty_diag = True
    else:
        use_hasty_diag = False

    with GameContext(**ctx_kwargs) as ctx:
        if agent_str == "hasty":
            def _hasty_fn(obs, csr, live):
                b = int(obs.board_tiles.shape[0])
                acts = np.full((b,), -1, dtype=np.int32)
                for i in np.flatnonzero(live):
                    lo, hi = int(csr.move_offsets[i]), int(csr.move_offsets[i + 1])
                    if hi > lo:
                        acts[i] = int(np.argmax(csr.static_equity[lo:hi]))
                return acts
            policy_fn = _hasty_fn
        elif agent_str == "greedy":
            def _greedy_fn(obs, csr, live):
                b = int(obs.board_tiles.shape[0])
                acts = np.full((b,), -1, dtype=np.int32)
                for i in np.flatnonzero(live):
                    lo, hi = int(csr.move_offsets[i]), int(csr.move_offsets[i + 1])
                    if hi > lo:
                        acts[i] = int(np.argmax(csr.score[lo:hi]))
                return acts
            policy_fn = _greedy_fn
        elif as_ckpt is not None:
            from zeroberry.models.afterstate import AfterStateRerankerPolicy

            as_pol_ctx = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=agent_str,
                as_ckpt=as_ckpt,
                extra_as_ckpts=cfg.get("as_extra_checkpoints") or None,
                top_k=int(cfg["as_top_k"]),
                device=device,
                use_bf16=use_amp_flag,
                amp_dtype=amp_dtype,
                rank_mode=str(cfg["rank_mode"]),
                hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
                tta_transpose=bool(cfg.get("tta_transpose", False)),
                compile_models=bool(cfg["compile"]),
                num_threads=pool_threads,
                coarse_head_ckpt=cfg.get("coarse_q_checkpoint"),
                coarse_filter_k=int(cfg.get("coarse_q_k", 64)),
            )
            policy_fn = as_pol_ctx
        else:
            from zeroberry.models.policy import NeuralQPolicy

            policy_fn = NeuralQPolicy.from_checkpoint(
                agent_str,
                device=device,
                use_bf16=use_amp_flag,
                amp_dtype=amp_dtype,
                rank_mode=str(cfg["rank_mode"]),
                hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
                compile_model=bool(cfg["compile"]),
            )

        search_ctx = None
        leaf_as_ctx = None
        rollout_as_ctx = None
        cached_vleaf_ctx = None
        inferrer_ctx = None
        belief_ctx = None
        prev_opp_vec = None
        if cfg.get("use_search", False):
            if as_pol_ctx is None:
                raise ValueError("--search requires --as-checkpoint")
            from zeroberry.search import OnlineASSearchPolicy, SearchConfig

            if cfg.get("leaf_as_checkpoint"):
                from zeroberry.models.afterstate import AfterStateRerankerPolicy

                leaf_as_ctx = AfterStateRerankerPolicy.from_checkpoints(
                    ctx=ctx,
                    proposal_ckpt=str(cfg.get("leaf_q_checkpoint") or agent_str),
                    as_ckpt=str(cfg["leaf_as_checkpoint"]),
                    extra_as_ckpts=cfg.get("leaf_as_extra_checkpoints") or None,
                    top_k=int(cfg["as_top_k"]),
                    device=device,
                    use_bf16=use_amp_flag,
                    amp_dtype=amp_dtype,
                    rank_mode=str(cfg["rank_mode"]),
                    hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
                    tta_transpose=bool(cfg.get("leaf_tta_transpose", False)),
                    compile_models=bool(cfg["compile"]),
                    num_threads=pool_threads,
                )

            if cfg.get("rollout_as_checkpoint"):
                from zeroberry.models.afterstate import AfterStateRerankerPolicy

                rollout_as_ctx = AfterStateRerankerPolicy.from_checkpoints(
                    ctx=ctx,
                    proposal_ckpt=agent_str,
                    proposal_policy=as_pol_ctx.proposal_policy,
                    as_ckpt=str(cfg["rollout_as_checkpoint"]),
                    extra_as_ckpts=cfg.get("rollout_as_extra_checkpoints") or None,
                    top_k=int(cfg["as_top_k"]),
                    device=device,
                    use_bf16=use_amp_flag,
                    amp_dtype=amp_dtype,
                    rank_mode=str(cfg["rank_mode"]),
                    hybrid_bag_threshold=int(cfg["hybrid_bag_threshold"]),
                    tta_transpose=False,
                    compile_models=bool(cfg["compile"]),
                    num_threads=pool_threads,
                )

            if cfg.get("cached_vleaf_checkpoint"):
                from zeroberry.models.vleaf import CachedVLeafEvaluator

                cached_vleaf_ctx = CachedVLeafEvaluator.from_checkpoint(
                    str(cfg["cached_vleaf_checkpoint"]),
                    ctx=ctx,
                    base_as_ckpt=cfg.get("cached_vleaf_base_as_checkpoint"),
                    device=device,
                    use_bf16=use_amp_flag,
                    amp_dtype=amp_dtype,
                    num_threads=pool_threads,
                )

            s_cfg = SearchConfig(
                prop_k=int(cfg["as_top_k"]),
                search_m=int(cfg["search_m"]),
                worlds_r1=int(cfg["search_r1"]),
                halve_m2=int(cfg["search_halve_m2"]),
                worlds_r2=int(cfg["search_r2"]),
                halve_m3=int(cfg["search_halve_m3"]),
                worlds_r3=int(cfg["search_r3"]),
                leaf_mode=str(cfg["search_leaf_mode"]),
                stage1_leaf_mode=str(cfg["search_stage1_leaf_mode"]),
                stage3_leaf_mode=str(cfg["search_stage3_leaf_mode"]),
                leaf_fast_single=bool(cfg.get("search_leaf_fast_single", False)),
                leaf_static_kv_cutoff=(
                    None if cfg.get("search_leaf_static_kv_cutoff") is None else int(cfg["search_leaf_static_kv_cutoff"])
                ),
                s0_static_kv_cutoff=(
                    None if cfg.get("search_s0_static_kv_cutoff") is None else int(cfg["search_s0_static_kv_cutoff"])
                ),
                leaf_static_kv_mode=str(cfg.get("search_leaf_static_kv_mode", "streamed")),
                leaf_static_kv_min_bag=int(cfg.get("search_leaf_static_kv_min_bag", 15)),
                use_leaf_for_rollout_policy=bool(cfg.get("search_use_leaf_rollout", False)),
                late_use_root_q=bool(cfg.get("search_late_use_root_q", False)),
                leaf_min_bag=int(cfg.get("search_leaf_min_bag", 0)),
                rollout_as_min_bag=int(cfg.get("search_rollout_as_min_bag", 0)),
                opp_as_k=int(cfg["search_opp_as_k"]),
                late_bag_thresh=int(cfg["search_late_bag"]),
                hybrid_bag_thresh=int(cfg["search_hybrid_bag"]),
                late_worlds_cap=int(cfg["search_late_worlds_cap"]),
                late_include_stick=bool(cfg["search_late_include_stick"]),
                late_diverse_peg_cands=bool(cfg["search_late_diverse_peg"]),
                late_peg_v2=bool(cfg["search_late_peg_v2"]),
                late_peg_all_legal=bool(cfg.get("search_late_peg_all_legal", False)),
                late_peg_prop_k=int(cfg.get("search_late_peg_prop_k", 0)),
                late_halve_m2=int(cfg["search_late_halve_m2"]),
                late_worlds_r2=int(cfg["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(cfg["search_late_stage1_tau_wp"]),
                late_search_m=int(cfg["search_late_search_m"]),
                late_prior_tau_wp=float(cfg["search_late_tau_wp"]),
                late_rollout_as_k=int(cfg["search_late_rollout_as_k"]),
                prior_tau_wp=float(cfg["search_tau_wp"]),
                calibrated_tau=tuple(cfg["search_calibrated_tau"]) if cfg.get("search_calibrated_tau") else None,
                tau_curve=tuple(cfg["search_tau_curve"]) if cfg.get("search_tau_curve") else None,
                early_exit_tau_mult=float(cfg.get("search_early_exit_tau_mult", 0.0)),
                prune_tau_mult=float(cfg.get("search_prune_tau_mult", 0.0)),
                q_early_exit_wp_gap=float(cfg["search_q_early_gap"]),
                early_exit_wp_gap=float(cfg["search_early_gap"]),
                prune_wp_gap=float(cfg["search_prune_gap"]),
                adaptive_halve_z=float(cfg["search_adaptive_halve_z"]),
                eoc_stop_eps=float(cfg.get("search_eoc_stop_eps", 0.0)),
                eoc_chunk_worlds=int(cfg.get("search_eoc_chunk_worlds", 96)),
                eoc_prune_cands=bool(cfg.get("search_eoc_prune_cands", False)),
                late_eoc=bool(cfg.get("search_late_eoc", False)),
                late_eoc_chunk_worlds=int(cfg.get("search_late_eoc_chunk_worlds", 48)),
                late_s1_eoc=bool(cfg.get("search_late_s1_eoc", False)),
                late_s1_eoc_chunk_worlds=int(cfg.get("search_late_s1_eoc_chunk_worlds", 16)),
                use_endgame_solver=bool(cfg["endgame_solver"]),
                eg_backend=str(cfg.get("eg_backend", "magpie")),
                blood_kwg_path=cfg.get("blood_kwg_path"),
                blood_lib_path=cfg.get("blood_lib_path"),
                blood_late_budget=int(cfg.get("blood_late_budget", 0)),
                blood_late_s1_budget=int(cfg.get("blood_late_s1_budget", 0)),
                blood_bag12_budget=int(cfg.get("blood_bag12_budget", 0)),
                blood_late_line_cache=bool(cfg.get("blood_late_line_cache", True)),
                blood_tt_bits=int(cfg.get("blood_tt_bits", 15)),
                blood_peg_bag12=bool(cfg.get("blood_peg_bag12", False)),
                blood_peg_budget=int(cfg.get("blood_peg_budget", 256)),
                blood_peg_honest_opp_budget=int(cfg.get("blood_peg_honest_opp_budget", 64)),
                blood_peg_eg0_checkpoint=cfg.get("blood_peg_eg0_checkpoint"),
                bag2_honest_1tile=bool(cfg.get("search_bag2_honest_1tile", cfg.get("bag2_honest_1tile", False))),
                bag2_honest_opp_k=int(cfg.get("search_bag2_honest_opp_k", 8)),
                bag2_honest_opp_budget=int(cfg.get("search_bag2_honest_opp_budget", 2000)),
                inner_eg0_checkpoint=cfg.get("inner_eg0_checkpoint"),
                inner_eg0_mode=str(cfg.get("inner_eg0_mode", "1ply")),
                inner_eg0_proposer=str(cfg.get("inner_eg0_proposer", "q")),
                inner_eg0_k=int(cfg.get("inner_eg0_k", 8)),
                inner_eg0_refine_top_r=int(cfg.get("inner_eg0_refine_top_r", 3)),
                inner_eg0_k_opp=int(cfg.get("inner_eg0_k_opp", 8)),
                inner_eg0_c_budget=int(cfg.get("inner_eg0_c_budget", 500)),
                inner_eg0_s23_only=bool(cfg.get("inner_eg0_s23_only", False)),
                inner_eg0_max_bag=int(cfg.get("inner_eg0_max_bag", 14)),
                eg_plies=int(cfg["eg_plies"]),
                eg_soft_sec=float(cfg["eg_soft_ms"]) / 1000.0,
                eg_hard_sec=float(cfg["eg_hard_ms"]) / 1000.0,
                eg_movegen_budget=int(cfg.get("eg_movegen_budget", 0)),
                eg_first_win=bool(cfg["eg_first_win"]),
                eg_close_fw_margin=int(cfg["eg_close_fw_margin"]),
                eg_close_fw_exact_only=bool(cfg.get("eg_close_fw_exact_only", False)),
                eg_margin=int(cfg["eg_margin"]),
                late_eg_solve=bool(cfg["search_late_eg_solve"]),
                late_eg_max_bag=int(cfg.get("search_late_eg_max_bag", 14)),
                late_eg_soft_sec=float(cfg["search_late_eg_soft_ms"]) / 1000.0,
                late_eg_hard_sec=float(cfg["search_late_eg_hard_ms"]) / 1000.0,
                late_eg_movegen_budget=int(cfg.get("search_late_eg_movegen_budget", 0)),
                late_s1_eg_movegen_budget=int(cfg.get("search_late_s1_eg_movegen_budget", 0)),
                late_eg_retry=bool(cfg.get("search_late_eg_retry", False)),
                late_s1_eg_retry=(
                    None if cfg.get("search_late_s1_eg_retry") is None else bool(cfg.get("search_late_s1_eg_retry"))
                ),
                bag12_eg_retry=(
                    None if cfg.get("search_bag12_eg_retry") is None else bool(cfg.get("search_bag12_eg_retry"))
                ),
                late_eg_no_trunc_fw=bool(cfg.get("search_late_eg_no_trunc_fw", False)),
                bag12_eg_no_trunc_fw=(
                    None
                    if cfg.get("search_bag12_eg_no_trunc_fw") is None
                    else bool(cfg.get("search_bag12_eg_no_trunc_fw"))
                ),
                late_eg_dual_fb=bool(cfg.get("search_late_eg_dual_fb", False)),
                use_exact_bag1=bool(cfg["search_exact_bag1"]),
                bag1_m=int(cfg["search_bag1_m"]),
                bag1_eg_soft_sec=float(cfg["search_bag1_eg_soft_ms"]) / 1000.0,
                bag1_eg_hard_sec=float(cfg["search_bag1_eg_hard_ms"]) / 1000.0,
                bag1_eg_movegen_budget=int(cfg.get("search_bag1_eg_movegen_budget", 0)),
                use_exact_bag2=bool(cfg["search_exact_bag2"]),
                bag2_m=int(cfg["search_bag2_m"]),
                bag2_eg_soft_sec=float(cfg["search_bag2_eg_soft_ms"]) / 1000.0,
                bag2_eg_hard_sec=float(cfg["search_bag2_eg_hard_ms"]) / 1000.0,
                bag2_eg_movegen_budget=int(cfg.get("search_bag2_eg_movegen_budget", 0)),
                bag12_branch_and_bound=bool(cfg.get("search_bag12_bnb", True)),
                bag12_interval_bnb=bool(cfg.get("search_bag12_interval_bnb", False)),
                bag12_minimax_select=bool(cfg.get("search_bag12_minimax_select", False)),
                bag12_escalate_budget=int(cfg.get("search_bag12_escalate_budget", 0)),
                bag12_cand0_first=bool(cfg.get("search_bag12_cand0_first", False)),
                infer_importance_weight=(
                    False
                    if (cfg.get("belief_checkpoint") or str(cfg.get("belief_mode", "neural")) in ("lagged_bma", "logit_bma"))
                    else bool(cfg["search_infer_iw"])
                ),
                infer_max_bag=(
                    int(cfg.get("belief_bma_max_bag", cfg.get("belief_max_bag", 86)))
                    if str(cfg.get("belief_mode", "neural")) == "logit_bma"
                    else (
                        int(cfg.get("belief_max_bag", 86))
                        if (cfg.get("belief_checkpoint") or str(cfg.get("belief_mode", "neural")) == "lagged_bma")
                        else int(cfg["search_infer_max_bag"])
                    )
                ),
                use_draw_cv=bool(cfg.get("search_draw_cv", False)),
                num_threads=int(cfg["search_threads"]),
                seed=20261212 + gpu_id * 997,
            )
            search_ctx = OnlineASSearchPolicy(
                ctx=ctx,
                as_policy=as_pol_ctx,
                cfg=s_cfg,
                leaf_as_policy=leaf_as_ctx,
                cached_vleaf=cached_vleaf_ctx,
                rollout_as_policy=rollout_as_ctx,
            )
            b_mode = str(cfg.get("belief_mode", "neural"))
            b_ckpt = cfg.get("belief_checkpoint")
            if b_mode == "lagged_bma" and not b_ckpt:
                raise ValueError("belief_mode='lagged_bma' requires --belief-checkpoint")
            if b_mode == "logit_bma":
                from zeroberry.rack_infer import build_bma_inferrer_from_cfg

                inferrer_ctx = build_bma_inferrer_from_cfg(
                    ctx,
                    as_pol_ctx.proposal_policy,
                    cfg,
                    default_particles=128,
                    num_threads=int(cfg["search_threads"]),
                )
                prev_opp_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
            elif b_ckpt:
                from zeroberry.models.belief import NeuralRackBeliefPolicy

                neural_b = NeuralRackBeliefPolicy.from_checkpoint(
                    b_ckpt,
                    ctx=ctx,
                    device=device,
                    rerank_ckpt=cfg.get("belief_rerank_checkpoint"),
                    observer_q_ckpt=cfg.get("belief_observer_q"),
                    compile_observer=bool(cfg["compile"]),
                    rerank_scale=float(cfg.get("belief_rerank_scale", 1.0)),
                    # Belief runs batch=1; keep FP32 on MPS even when --amp-dtype fp16 is set (faster + <1e-5 parity).
                    use_bf16=device.startswith("cuda") if (amp_dtype is None or device.startswith("mps")) else use_amp_flag,
                    amp_dtype=None if device.startswith("mps") else amp_dtype,
                    num_samples=int(cfg.get("belief_samples", 1024)),
                    defensive_eps=float(cfg.get("belief_eps", 0.25)),
                    logit_scale=float(cfg.get("belief_scale", 1.0)),
                    max_bag=int(cfg.get("belief_max_bag", 86)),
                    min_bag=int(cfg.get("belief_min_bag", 1)),
                    num_threads=int(cfg["search_threads"]),
                    q_policy=as_pol_ctx.proposal_policy,
                )
                if b_mode == "lagged_bma":
                    from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, build_bma_inferrer_from_cfg

                    bma_inf = build_bma_inferrer_from_cfg(
                        ctx,
                        as_pol_ctx.proposal_policy,
                        cfg,
                        default_particles=128,
                        num_threads=int(cfg["search_threads"]),
                    )
                    belief_ctx = ZeroPriorLaggedBMAPolicy(neural_b, bma_inf)
                else:
                    belief_ctx = neural_b
                prev_opp_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
            elif cfg.get("search_rack_infer", False):
                from zeroberry.rack_infer import ZeroPriorRackInferrer

                inferrer_ctx = ZeroPriorRackInferrer(
                    ctx=ctx,
                    q_policy=as_pol_ctx.proposal_policy,
                    as_policy=as_pol_ctx if cfg.get("search_infer_use_as", False) else None,
                    as_top_k=int(cfg["search_infer_as_k"]),
                    num_particles=int(cfg["search_infer_particles"]),
                    beta=float(cfg["search_infer_beta"]),
                    uniform_mix=float(cfg["search_infer_mix"]),
                    sequential=bool(cfg["search_infer_seq"]),
                    num_threads=int(cfg["search_threads"]),
                )
                prev_opp_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)

        spec = MacondoBotSpec(**cfg["macondo_spec"])
        pair_indices: list[int] = list(cfg.get("pair_indices") or [])
        base_seed = int(cfg["base_seed"])

        # Per-pair accumulators (each pair has game0: agent=seat0, game1: agent=seat1)
        pair_wins: list[float] = []
        pair_spreads: list[float] = []
        agent_scores: list[int] = []
        mac_scores: list[int] = []
        agent_bingos = 0
        mac_bingos = 0
        agent_exchanges = 0
        mac_exchanges = 0
        agent_turns = 0
        mac_turns = 0
        agent_lat_ms: list[float] = []
        agent_policy_lat_ms: list[float] = []
        mac_lat_ms: list[float] = []
        eg_calls = 0
        eg_hits = 0
        eg_lat_ms: list[float] = []
        # Phase diagnostics (Fable + Astra #0): lead at first bag==0 vs final result
        bag0_leads: list[int] = []
        bag0_wins: list[float] = []

        use_eg = bool(cfg.get("endgame_solver", False))
        eg_plies = int(cfg.get("eg_plies", 0))
        eg_soft_sec = float(cfg.get("eg_soft_ms", 25.0)) / 1000.0
        eg_hard_sec = float(cfg.get("eg_hard_ms", 60.0)) / 1000.0
        eg_first_win = bool(cfg.get("eg_first_win", False))
        eg_margin = int(cfg.get("eg_margin", 0))

        live1 = np.array([True], dtype=np.bool_)
        save_traces = bool(cfg.get("save_traces", False))

        mac_diag: dict[str, Any] = {}
        try:
            with VecGameEnv(
                ctx, batch_size=1, num_threads=1, include_diagnostics=use_hasty_diag
            ) as vec, MacondoSIUClient(
                spec, macondo_dir=cfg["macondo_dir"]
            ) as mac:
                # Warm up both Macondo (wordmap/Triton) and ZeroBerry outside timed games, using VAL_SEED
                mac.warmup()
                if agent_str not in ("hasty", "greedy"):
                    vec.reset_paired(
                        np.array([VAL_SEED], dtype=np.uint64),
                        np.array([0], dtype=np.int32),
                    )
                    w_obs, w_csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    if search_ctx is not None:
                        _ = search_ctx.choose_move(vec, w_obs, w_csr, det_seed=1)
                    else:
                        _ = policy_fn(w_obs, w_csr, live1)
                    _sync_device(device)

                def _next_pair():
                    if task_q is not None:
                        while True:
                            v = task_q.get()
                            if v is None:
                                break
                            yield int(v)
                    else:
                        for v in pair_indices:
                            yield int(v)

                for p_idx in _next_pair():
                    seed = base_seed + p_idx
                    p_win_sum = 0.0
                    p_sp_sum = 0.0
                    p_game_wins = []
                    p_game_sps = []
                    p_game_traces: list[dict[str, Any]] = []

                    # Player 0 is always Agent (ZeroBerry), Player 1 is always Macondo.
                    # start_seat=0 -> Agent goes first; start_seat=1 -> Macondo goes first (same bag/racks swapped).
                    for start_seat in (0, 1):
                        vec.reset_paired(
                            np.array([seed], dtype=np.uint64),
                            np.array([start_seat], dtype=np.int32),
                        )
                        mac.new_game()
                        t_mg0 = time.perf_counter()
                        obs, csr = vec.observe_and_gen_csr(
                            sort_moves=False, sort_by_equity=use_hasty_diag
                        )
                        last_movegen_ms = (time.perf_counter() - t_mg0) * 1000.0
                        last_move_siu: str | None = None
                        last_move_score: int | None = None
                        turns_since_bingo = [0, 0]
                        ply = 0
                        seen_bag0 = False
                        game_bag0_lead: int | None = None
                        has_prev_opp = False
                        last_public_opp_move = None
                        last_opp_board_before = None
                        last_opp_score = 0
                        last_opp_spread_before = 0
                        last_opp_true_leave_counts: np.ndarray | None = None
                        game_turns_trace: list[dict[str, Any]] = []
                        prev_opp_post = None
                        prev_opp_unseen = None
                        opp_hist_tracker = None
                        if belief_ctx is not None:
                            from zeroberry.models.belief import PublicHistoryTracker

                            if hasattr(belief_ctx, "reset"):
                                belief_ctx.reset()
                            opp_hist_tracker = PublicHistoryTracker(
                                hist_len=int(belief_ctx.model.config.hist_len)
                            )

                        while not bool(obs.game_over[0]):
                            mover = int(obs.player_on_turn[0])
                            is_agent = mover == 0
                            bag_sz_now = int(obs.bag_size[0])
                            if not seen_bag0 and bag_sz_now == 0:
                                seen_bag0 = True
                                cur_my = int(obs.my_score[0])
                                cur_opp = int(obs.opp_score[0])
                                game_bag0_lead = (cur_my - cur_opp) if is_agent else (cur_opp - cur_my)

                            lo = int(csr.move_offsets[0])
                            hi = int(csr.move_offsets[1])
                            assert hi > lo, "No legal moves on non-terminal state"

                            board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy()
                            cgp_before = (
                                obs_to_cgp(
                                    obs,
                                    0,
                                    lexicon=spec.lexicon,
                                    last_move_siu=last_move_siu,
                                    last_move_score=last_move_score,
                                )
                                if (save_traces or (not is_agent))
                                else ""
                            )
                            turn_rec: dict[str, Any] | None = None
                            if save_traces:
                                turn_rec = {
                                    "ply": int(ply),
                                    "mover": int(mover),
                                    "bag_before": int(bag_sz_now),
                                    "my_score": int(obs.my_score[0]),
                                    "opp_score": int(obs.opp_score[0]),
                                    "scoreless_before": int(obs.consecutive_scoreless[0]),
                                    "n_legal": int(hi - lo),
                                    "rack_before": rack_counts_to_str(obs.my_rack[0]),
                                    "cgp_before": cgp_before,
                                    "last_move_siu_before": last_move_siu,
                                    "last_move_score_before": last_move_score,
                                    "turns_since_bingo_before": list(turns_since_bingo),
                                }

                            if is_agent:
                                t0 = time.perf_counter()
                                zb_details: dict[str, Any] | None = {} if save_traces else None
                                belief_params: dict[str, Any] | None = {} if save_traces else None
                                det_s_log: int | None = None
                                if search_ctx is not None:
                                    # Independent reproducible one-way search RNG stream
                                    det_s = _derived_seed("zb_search", base_seed, p_idx, start_seat, ply)
                                    det_s_log = det_s
                                    opp_post = None
                                    if (
                                        belief_ctx is not None
                                        and prev_opp_vec is not None
                                        and has_prev_opp
                                        and last_public_opp_move is not None
                                        and last_opp_board_before is not None
                                        and opp_hist_tracker is not None
                                        and int(cfg.get("belief_min_bag", 1)) <= bag_sz_now <= int(cfg.get("belief_max_bag", 86))
                                    ):
                                        inf_s = _derived_seed("zb_belief", base_seed, p_idx, start_seat, ply)
                                        opp_post = belief_ctx.infer(
                                            obs,
                                            prev_opp_vec,
                                            last_opp_board_before,
                                            last_public_opp_move,
                                            last_opp_score,
                                            opp_hist_tracker.copy_array(),
                                            np.random.default_rng(inf_s),
                                            out_params=belief_params,
                                        )
                                    elif (
                                        inferrer_ctx is not None
                                        and prev_opp_vec is not None
                                        and has_prev_opp
                                        and last_public_opp_move is not None
                                        and 1 <= bag_sz_now <= int(getattr(inferrer_ctx, "max_bag", cfg["search_infer_max_bag"]))
                                    ):
                                        inf_s = _derived_seed("zb_infer", base_seed, p_idx, start_seat, ply)
                                        from zeroberry.rack_infer import ZeroPriorLogitBMAInferrer

                                        if isinstance(inferrer_ctx, ZeroPriorLogitBMAInferrer):
                                            opp_post = inferrer_ctx.infer(
                                                prev_opp_vec,
                                                last_public_opp_move,
                                                obs.unseen_counts[0],
                                                bag_sz_now,
                                                np.random.default_rng(inf_s),
                                            )
                                        else:
                                            opp_post = inferrer_ctx.infer(
                                                prev_opp_vec,
                                                last_public_opp_move,
                                                obs.unseen_counts[0],
                                                bag_sz_now,
                                                np.random.default_rng(inf_s),
                                                prev_posterior=prev_opp_post,
                                                prev_unseen=prev_opp_unseen,
                                            )
                                            prev_opp_post = opp_post
                                            prev_opp_unseen = obs.unseen_counts[0].copy() if opp_post is not None else None
                                    move_local = search_ctx.choose_move(
                                        vec, obs, csr, det_seed=det_s, opp_posterior=opp_post,
                                        out_details=zb_details,
                                    )
                                    has_prev_opp = False
                                    last_public_opp_move = None
                                    _sync_device(device)
                                else:
                                    solved_idx = -1
                                    if (
                                        use_eg
                                        and bag_sz_now == 0
                                        and (eg_margin <= 0 or abs(int(obs.my_score[0]) - int(obs.opp_score[0])) <= eg_margin)
                                    ):
                                        eg_calls += 1
                                        t_eg0 = time.perf_counter()
                                        b_idx, _, b_dep = vec.solve_endgame(
                                            plies=eg_plies,
                                            soft_time_limit=eg_soft_sec,
                                            hard_time_limit=eg_hard_sec,
                                            first_win=eg_first_win,
                                        )
                                        eg_lat_ms.append((time.perf_counter() - t_eg0) * 1000.0)
                                        if int(b_idx[0]) >= 0 and int(b_dep[0]) >= 2:
                                            solved_idx = int(b_idx[0])
                                            eg_hits += 1

                                    if solved_idx >= 0:
                                        move_local = solved_idx
                                    else:
                                        acts = policy_fn(obs, csr, live1)
                                        _sync_device(device)
                                        move_local = int(acts[0])

                                pol_ms = (time.perf_counter() - t0) * 1000.0
                                move_idx = lo + move_local
                                agent_policy_lat_ms.append(pol_ms)
                                agent_lat_ms.append(pol_ms + last_movegen_ms)
                                agent_turns += 1
                                if int(csr.is_bingo[move_idx]):
                                    agent_bingos += 1
                                if int(csr.move_type[move_idx]) == 1:
                                    agent_exchanges += 1
                                    prev_opp_post = None
                                    prev_opp_unseen = None
                                if turn_rec is not None:
                                    turn_rec["lat_ms"] = round(float(pol_ms + last_movegen_ms), 2)
                                    turn_rec["policy_ms"] = round(float(pol_ms), 2)
                                    if det_s_log is not None:
                                        turn_rec["zb_det_seed"] = int(det_s_log)
                                    if zb_details:
                                        turn_rec["zb_mode"] = zb_details.get("mode", "")
                                        turn_rec["zb_stages_run"] = int(zb_details.get("stages_run", 0))
                                        turn_rec["zb_worlds_evaluated"] = int(zb_details.get("worlds_evaluated", 0))
                                        turn_rec["zb_finalist_worlds"] = int(zb_details.get("finalist_worlds", 0))
                                        turn_rec["zb_used_belief"] = bool(zb_details.get("used_belief", False))
                                        if "stage_timings_ms" in zb_details:
                                            turn_rec["zb_stage_timings_ms"] = {
                                                k: round(float(v), 2)
                                                for k, v in zb_details["stage_timings_ms"].items()
                                            }
                                        if "stage1_locs" in zb_details:
                                            s1_locs = zb_details["stage1_locs"]
                                            s1_wp = zb_details["stage1_wp"]
                                            s1_sp = zb_details["stage1_sp"]
                                            lim = min(int(s1_locs.size), 48)
                                            turn_rec["zb_all_legal_peg"] = bool(zb_details.get("all_legal_peg", False))
                                            turn_rec["zb_stage1_n"] = int(s1_locs.size)
                                            turn_rec["zb_stage1_cands"] = [
                                                [
                                                    csr_move_to_siu(
                                                        board_before, blank_before, csr, lo + int(s1_locs[i]),
                                                        is_opponent_last_move=False,
                                                    ),
                                                    round(float(s1_wp[i]), 5),
                                                    round(float(s1_sp[i]), 2),
                                                ]
                                                for i in range(lim)
                                            ]
                                        if "searched_locs" in zb_details:
                                            slocs = zb_details["searched_locs"]
                                            stiers = zb_details.get("cand_stage_tier")
                                            spost = zb_details.get("final_post_val")
                                            sse = zb_details.get("final_se")
                                            sw = zb_details.get("final_worlds")
                                            turn_rec["zb_searched_cands"] = [
                                                [
                                                    csr_move_to_siu(
                                                        board_before, blank_before, csr, lo + int(slocs[i]),
                                                        is_opponent_last_move=False,
                                                    ),
                                                    int(stiers[i]) if stiers is not None else 0,
                                                    round(float(spost[i]), 5) if spost is not None else None,
                                                    round(float(sse[i]), 5) if sse is not None else None,
                                                    int(sw[i]) if sw is not None else 0,
                                                ]
                                                for i in range(int(slocs.size))
                                            ]
                                        if "exact_solve" in zb_details:
                                            turn_rec["zb_exact_solve"] = zb_details["exact_solve"]
                                        if "exact_bag_out" in zb_details and zb_details["exact_bag_out"]:
                                            eb = zb_details["exact_bag_out"]
                                            eb_locs = eb["cand_locals"]
                                            eb_wp = eb["exact_wp"]
                                            ord_eb = np.argsort(-eb_wp)[:16]
                                            turn_rec["zb_exact_bag_top"] = [
                                                [
                                                    csr_move_to_siu(
                                                        board_before, blank_before, csr, lo + int(eb_locs[i]),
                                                        is_opponent_last_move=False,
                                                    ),
                                                    round(float(eb_wp[i]), 6),
                                                ]
                                                for i in ord_eb
                                            ]
                                            turn_rec["zb_exact_bag_worlds"] = int(eb.get("worlds", 0))
                                    if (
                                        belief_ctx is not None
                                        and belief_params
                                        and int(belief_params.get("k_keep", 0)) > 0
                                        and last_opp_true_leave_counts is not None
                                        and int(last_opp_true_leave_counts.sum()) == int(belief_params["k_keep"])
                                        and bool(np.all(obs.unseen_counts[0] >= last_opp_true_leave_counts))
                                    ):
                                        ba = belief_ctx.score_leave_exact(
                                            belief_params,
                                            obs.unseen_counts[0],
                                            last_opp_true_leave_counts,
                                        )
                                        ba["true_leave"] = rack_counts_to_str(last_opp_true_leave_counts)
                                        turn_rec["zb_belief_audit"] = ba
                                    last_opp_true_leave_counts = None
                            else:
                                opp_seat = 1 - mover
                                cgp = cgp_before
                                spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                                bag_sz = int(obs.bag_size[0])
                                det_sim_seed = _derived_seed("macondo_sim", base_seed, p_idx, start_seat, ply)
                                siu_mv, dt_ms = mac.choose_move(
                                    cgp,
                                    spread_now=spread_now,
                                    bag_size=bag_sz,
                                    opp_turns_since_bingo=turns_since_bingo[opp_seat],
                                    sim_seed=det_sim_seed,
                                )
                                move_idx = siu_move_to_csr_idx(
                                    siu_mv, board_before, blank_before, csr, env_idx=0
                                )
                                move_local = move_idx - lo
                                mac_lat_ms.append(dt_ms)
                                mac_turns += 1
                                if int(csr.is_bingo[move_idx]):
                                    mac_bingos += 1
                                if int(csr.move_type[move_idx]) == 1:
                                    mac_exchanges += 1
                                if save_traces:
                                    last_opp_true_leave_counts = csr.leave_counts[move_idx].copy()
                                if turn_rec is not None:
                                    turn_rec["lat_ms"] = round(float(dt_ms), 2)
                                    turn_rec["mac_sim_seed"] = int(det_sim_seed)
                                    turn_rec["mac_turn_diag"] = dict(mac.last_turn_diag)
                                if (inferrer_ctx is not None or belief_ctx is not None) and prev_opp_vec is not None:
                                    from zeroberry.rack_infer import extract_public_opp_move

                                    prev_opp_vec.copy_slot_from(vec, 0, 0)
                                    last_opp_board_before = board_before.copy()
                                    last_public_opp_move = extract_public_opp_move(
                                        board_before, bag_sz, csr, move_idx
                                    )
                                    last_opp_score = int(csr.score[move_idx])
                                    last_opp_spread_before = spread_now
                                    has_prev_opp = True

                            if turn_rec is not None:
                                turn_rec["siu_move"] = csr_move_to_siu(
                                    board_before,
                                    blank_before,
                                    csr,
                                    move_idx,
                                    is_opponent_last_move=False,
                                )
                                turn_rec["move_type"] = int(csr.move_type[move_idx])
                                turn_rec["tiles_played"] = int(csr.tiles_played[move_idx])
                                turn_rec["score"] = int(csr.score[move_idx])
                                turn_rec["is_bingo"] = bool(csr.is_bingo[move_idx])
                                turn_rec["leave_after"] = rack_counts_to_str(csr.leave_counts[move_idx])
                                game_turns_trace.append(turn_rec)

                            # Record public last move & turns-since-bingo before stepping
                            last_move_siu = csr_move_to_siu(
                                board_before,
                                blank_before,
                                csr,
                                move_idx,
                                is_opponent_last_move=True,
                            )
                            last_move_score = int(csr.score[move_idx])
                            if int(csr.is_bingo[move_idx]):
                                turns_since_bingo[mover] = 0
                            else:
                                turns_since_bingo[mover] += 1
                            ply += 1

                            t_mg0 = time.perf_counter()
                            obs, csr = vec.step_obs_gen_csr(
                                np.array([move_local], dtype=np.int32),
                                sort_moves=False,
                                sort_by_equity=use_hasty_diag,
                            )
                            last_movegen_ms = (time.perf_counter() - t_mg0) * 1000.0
                            if (
                                (not is_agent)
                                and opp_hist_tracker is not None
                                and last_public_opp_move is not None
                            ):
                                mt_o = int(last_public_opp_move.move_type)
                                opp_rs_o = int(obs.opp_rack_size[0])
                                if mt_o == 0:
                                    dr_o = min(int(last_public_opp_move.bag_before), int(last_public_opp_move.tiles_played))
                                    kk_o = max(0, opp_rs_o - dr_o)
                                elif mt_o == 1:
                                    kk_o = max(0, 7 - int(last_public_opp_move.tiles_played))
                                else:
                                    kk_o = opp_rs_o
                                opp_hist_tracker.push(
                                    last_public_opp_move, last_opp_score, last_opp_spread_before, kk_o
                                )

                        s0, s1 = vec.get_scores()
                        a_sc = int(s0[0])
                        m_sc = int(s1[0])
                        agent_scores.append(a_sc)
                        mac_scores.append(m_sc)
                        sp = a_sc - m_sc
                        w = 1.0 if sp > 0 else (0.5 if sp == 0 else 0.0)
                        if game_bag0_lead is not None:
                            bag0_leads.append(game_bag0_lead)
                            bag0_wins.append(w)
                        p_win_sum += w
                        p_sp_sum += float(sp)
                        p_game_wins.append(w)
                        p_game_sps.append(float(sp))
                        if save_traces:
                            p_game_traces.append(
                                {
                                    "start_seat": int(start_seat),
                                    "agent_score": int(a_sc),
                                    "macondo_score": int(m_sc),
                                    "spread": int(sp),
                                    "win": float(w),
                                    "bag0_lead": game_bag0_lead,
                                    "turns": game_turns_trace,
                                }
                            )

                    pair_wins.append(0.5 * p_win_sum)
                    pair_spreads.append(0.5 * p_sp_sum)
                    if res_q is not None:
                        pair_msg: dict[str, Any] = {
                            "kind": "pair",
                            "pair_idx": int(p_idx),
                            "seed": int(seed),
                            "pair_win": 0.5 * p_win_sum,
                            "pair_spread": 0.5 * p_sp_sum,
                            "game_wins": p_game_wins,
                            "game_spreads": p_game_sps,
                        }
                        if save_traces:
                            pair_msg["games"] = p_game_traces
                        res_q.put(pair_msg)
                mac_diag = dict(mac.diag)
        finally:
            if belief_ctx is not None:
                belief_ctx.close()
            if inferrer_ctx is not None:
                inferrer_ctx.close()
            if prev_opp_vec is not None:
                prev_opp_vec.close()
            if search_ctx is not None:
                eg_hits += search_ctx.eg_solved_moves
                search_ctx.close()
            if cached_vleaf_ctx is not None:
                cached_vleaf_ctx.close()
            if rollout_as_ctx is not None:
                rollout_as_ctx.close()
            if leaf_as_ctx is not None:
                leaf_as_ctx.close()
            if as_pol_ctx is not None:
                as_pol_ctx.close()

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = float(rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss_raw) / 1024.0
    child_rss_raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    child_peak_rss_mb = (
        float(child_rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(child_rss_raw) / 1024.0
    )
    mps_driver_mb = 0.0
    if device.startswith("mps"):
        import torch

        mps_driver_mb = float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)

    worker_res = {
        "kind": "worker_done",
        "pair_wins": pair_wins,
        "pair_spreads": pair_spreads,
        "agent_scores": agent_scores,
        "mac_scores": mac_scores,
        "agent_bingos": agent_bingos,
        "mac_bingos": mac_bingos,
        "agent_exchanges": agent_exchanges,
        "mac_exchanges": mac_exchanges,
        "agent_turns": agent_turns,
        "mac_turns": mac_turns,
        "agent_lat_ms": agent_lat_ms,
        "agent_policy_lat_ms": agent_policy_lat_ms,
        "mac_lat_ms": mac_lat_ms,
        "eg_calls": eg_calls,
        "eg_hits": eg_hits,
        "eg_lat_ms": eg_lat_ms,
        "bag0_leads": bag0_leads,
        "bag0_wins": bag0_wins,
        "mac_diag": mac_diag,
        "worker_peak_rss_mb": peak_rss_mb,
        "worker_mps_driver_mb": mps_driver_mb,
        "child_peak_rss_mb": child_peak_rss_mb,
    }
    if res_q is not None:
        res_q.put(worker_res)
    return worker_res


def _worker_entry(cfg: dict[str, Any], task_q: mp.Queue, res_q: mp.Queue) -> None:
    try:
        _worker_main(cfg, task_q, res_q)
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "error": traceback.format_exc()})
        raise


def _start_triton_server(
    gpus: list[int], port: int, model_repo: str, model_name: str, provider: str = "auto"
) -> tuple[subprocess.Popen[str], Any]:
    cmd = [
        sys.executable,
        "scripts/serve_triton_onnx.py",
        "--model-repo",
        model_repo,
        "--port",
        str(port),
        "--gpus",
        ",".join(str(g) for g in gpus),
        "--provider",
        provider,
        "--models",
        model_name,
    ]
    log_dir = Path("artifacts/tmp")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"triton_onnx_{port}.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}/v2/health/ready"
    deadline = time.time() + 60.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            out = log_path.read_text() if log_path.exists() else ""
            raise RuntimeError(f"Triton ONNX server failed to start:\n{out}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return proc, log_f
        except Exception:
            time.sleep(0.25)
    proc.kill()
    log_f.close()
    raise RuntimeError("Timed out waiting for local Triton ONNX server")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Pass 1: check for --weights-dir / --preset so manifest.json supplies defaults
    # that any explicit CLI flag can still override cleanly.
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_help = "-h" in raw_argv or "--help" in raw_argv
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--weights-dir", default=None)
    pre.add_argument("--preset", choices=["search", "single-pass"], default=None)
    pre_args, _ = pre.parse_known_args(raw_argv)

    p = argparse.ArgumentParser(description="Paired-seed Zeroberry vs Macondo (`macondo-zig`) evaluator.")
    p.add_argument(
        "--weights-dir",
        default=None,
        help="Path to downloaded Zeroberry weights directory (or manifest.json) to auto-load checkpoints and search/belief config.",
    )
    p.add_argument(
        "--preset",
        choices=["search", "single-pass"],
        default=None,
        help="Config preset when --weights-dir is set: 'search' (default: full search+belief+EG) or 'single-pass' (Q+AS ens+TTA, zero search/EG).",
    )
    p.add_argument("--agent", default=None, help="'hasty', 'greedy', or path to ZeroBerry-Q .pt checkpoint (auto-filled by --weights-dir).")
    p.add_argument("--as-checkpoint", default=None, help="Optional ZeroBerry-AS checkpoint to rerank --agent's top-K.")
    p.add_argument("--as-extra-checkpoints", nargs="*", default=[], help="Optional extra ZeroBerry-AS checkpoints to ensemble with --as-checkpoint.")
    p.add_argument("--tta-transpose", action=argparse.BooleanOptionalAction, default=False, help="Average board and transposed board in ZeroBerry-AS (exact Scrabble symmetry).")
    p.add_argument("--as-top-k", type=int, default=12, help="Top-K candidates for ZeroBerry-AS (default: 12).")
    p.add_argument("--rank-mode", choices=["hybrid", "wp", "spread"], default="hybrid")
    p.add_argument("--hybrid-bag-threshold", type=int, default=21)
    p.add_argument("--endgame-solver", action=argparse.BooleanOptionalAction, default=False, help="Use pure-rules MAGPIE exact bag==0 solver for agent.")
    p.add_argument("--eg-plies", type=int, default=0, help="Endgame solver max plies (0 = auto).")
    p.add_argument("--eg-soft-ms", type=float, default=25.0, help="Endgame solver soft time limit (ms).")
    p.add_argument("--eg-hard-ms", type=float, default=60.0, help="Endgame solver hard time limit (ms).")
    p.add_argument("--eg-first-win", action="store_true", help="Use [-1,+1] win/loss/draw window in endgame solver.")
    p.add_argument("--eg-close-fw-margin", type=int, default=0, help="Fallback to first_win only when |lead|<=margin and exact-spread did not finish full depth.")
    p.add_argument("--eg-close-fw-exact-only", action=argparse.BooleanOptionalAction, default=False, help="Adopt close-game first_win fallback ONLY when fw_exact and fw_not_loss.")
    p.add_argument("--eg-margin", type=int, default=0, help="If >0, only invoke endgame solver when |spread| <= margin.")
    p.add_argument("--eg-movegen-budget", type=int, default=256000, help="If >0, deterministic MAGPIE MovegenBudget for root bag==0 endgame solver (0 = legacy wall-clock timers).")
    # Online GPU CRN search wrapping ZeroBerry-AS
    p.add_argument("--search", action=argparse.BooleanOptionalAction, default=False, help="Enable OnlineASSearchPolicy (requires --as-checkpoint).")
    p.add_argument("--search-m", type=int, default=4, help="Stage 2 contender width M.")
    p.add_argument("--search-r1", type=int, default=16, help="Stage 2a CRN shared worlds R1.")
    p.add_argument("--search-halve-m2", type=int, default=0, help="Stage 2b sequential halving contenders M2 (0=off).")
    p.add_argument("--search-r2", type=int, default=0, help="Stage 2b additional shared worlds R2.")
    p.add_argument("--search-halve-m3", type=int, default=0, help="Stage 2c final shootout contenders M3 (0=off).")
    p.add_argument("--search-r3", type=int, default=0, help="Stage 2c additional shared worlds R3.")
    p.add_argument("--search-leaf-mode", choices=["q_ply2", "q_ply4", "as_ply2", "as_ply2_k1", "as_ply2_vleaf", "as_opp_de_ply2", "as_sym_de_ply2", "as_full_ply2", "as_full_ply4", "as_full_ply6", "as_de_ply4", "as_ply4", "as_ply6", "as_ply1", "as_ply1_k1", "cached_vleaf"], default="q_ply2")
    p.add_argument("--search-stage1-leaf-mode", choices=["", "q_ply2", "q_ply4", "as_ply2", "as_ply2_k1", "as_ply2_vleaf", "as_opp_de_ply2", "as_sym_de_ply2", "as_full_ply2", "as_full_ply4", "as_full_ply6", "as_de_ply4", "as_ply4", "as_ply6", "as_ply1", "as_ply1_k1", "cached_vleaf"], default="")
    p.add_argument("--search-stage3-leaf-mode", choices=["", "q_ply2", "q_ply4", "as_ply2", "as_ply2_k1", "as_ply2_vleaf", "as_opp_de_ply2", "as_sym_de_ply2", "as_full_ply2", "as_full_ply4", "as_full_ply6", "as_de_ply4", "as_ply4", "as_ply6", "as_ply1", "as_ply1_k1", "cached_vleaf"], default="")
    p.add_argument("--cached-vleaf-checkpoint", default=None, help="Optional board-cached late-fusion ZeroBerryCachedVLeaf checkpoint.")
    p.add_argument("--cached-vleaf-base-as-checkpoint", default=None, help="Optional override for cached VLeaf's frozen base AS checkpoint.")
    p.add_argument("--search-leaf-fast-single", action=argparse.BooleanOptionalAction, default=False, help="Evaluate inner leaves with 1 AS model and no TTA.")
    p.add_argument("--search-use-leaf-rollout", action=argparse.BooleanOptionalAction, default=False, help="Also use --leaf-as-checkpoint for inner rollout policy picks.")
    p.add_argument("--search-late-use-root-q", action=argparse.BooleanOptionalAction, default=False, help="Keep root Q policy for late-game (bag<=late_bag_thresh) PEG rollouts even when --search-use-leaf-rollout is enabled.")
    p.add_argument("--search-leaf-min-bag", type=int, default=0, help="Only use leaf_as_policy / fast Q when bag_size >= leaf_min_bag (e.g. 8 keeps bag<=7 full-precision).")
    p.add_argument("--search-rollout-as-min-bag", type=int, default=0, help="Only use --rollout-as-checkpoint for inner rollout move selection when bag_size >= min_bag (e.g. 15 = Stage-3 midgame only; 3 = midgame + bag 3..14).")
    p.add_argument("--leaf-tta-transpose", action=argparse.BooleanOptionalAction, default=False, help="Enable transpose TTA on --leaf-as-checkpoint (default: False).")
    p.add_argument("--search-opp-as-k", type=int, default=4, help="Top-K moves scored by AS in as_ply2 / as_full_ply* modes.")
    p.add_argument("--search-late-bag", type=int, default=7, help="Bag threshold for terminal playouts.")
    p.add_argument("--search-hybrid-bag", type=int, default=0, help="If >0 (e.g. 21), maximize CRN spread (/100) for bag>thresh and WP for bag<=thresh.")
    p.add_argument("--search-late-worlds-cap", type=int, default=0, help="Cap R1/R2 on bag <= late_bag_thresh (0=uncapped).")
    p.add_argument("--search-late-include-stick", action="store_true", help="Force-include pass & 1-in-the-bag sticking move on late roots.")
    p.add_argument("--search-late-diverse-peg", action="store_true", help="Force-include pass + best empty/1-stick/2-stick/1-tile moves on bag<=late_bag.")
    p.add_argument("--search-late-peg-v2", action="store_true", help="Fable+Astra PEG v2: per-tiles_played coverage + unbiased fresh Stage-2 confirmation.")
    p.add_argument("--search-late-peg-all-legal", action="store_true", help="Fable bitter-lesson PEG: score ALL legal moves directly with AS on 1<=bag<=7.")
    p.add_argument("--search-calibrated-tau", nargs=4, type=float, default=None, help="Legacy 4-bucket calibrated tau(bag): ge35, 15_34, 8_14, 3_7.")
    p.add_argument("--search-tau-curve", nargs=3, type=float, default=None, help="Continuous self-play calibrated tau(b) = c * (max(b,1) + b0)^(-alpha): c b0 alpha.")
    p.add_argument("--search-early-exit-tau-mult", type=float, default=0.0, help="If >0, derive WP early-exit gap directly as mult * tau(b) (replaces 0.08).")
    p.add_argument("--search-prune-tau-mult", type=float, default=0.0, help="If >0, derive WP pruning gap directly as mult * tau(b) (replaces 0.07 / 0.40).")
    p.add_argument("--search-late-peg-prop-k", type=int, default=0, help="If >0, widen Stage-1 proposal K on 1<=bag<=7 (e.g. 48) without diluting midgame.")
    p.add_argument("--search-late-halve-m2", type=int, default=6, help="Finalists confirmed on fresh independent worlds in PEG v2.")
    p.add_argument("--search-late-worlds-r2", type=int, default=256, help="Fresh confirmation worlds in PEG v2.")
    p.add_argument("--search-late-stage1-tau-wp", type=float, default=0.08, help="Stage-1 screening shrinkage in PEG v2.")
    p.add_argument("--search-late-search-m", type=int, default=0, help="If >0, widen Stage 2a candidate width M on 1<=bag<=late_bag.")
    p.add_argument("--search-late-tau-wp", type=float, default=-1.0, help="If >=0, override prior_tau_wp on bag<=late_bag (0.0=unshrunk exact terminal WP).")
    p.add_argument("--search-late-rollout-as-k", type=int, default=0, help="If >0, use AS top-K instead of Q-greedy for pre-bag0 rollout plies on bag<=late_bag.")
    p.add_argument("--search-tau-wp", type=float, default=0.045, help="Bayesian shrinkage prior std in WP units.")
    p.add_argument("--search-q-early-gap", type=float, default=0.0, help="Fast Q-only confident exit WP gap before AS/search.")
    p.add_argument("--search-early-gap", type=float, default=0.08, help="Early-exit AS WP gap.")
    p.add_argument("--search-prune-gap", type=float, default=0.07, help="Prune contenders >gap below AS #1.")
    p.add_argument("--search-adaptive-halve-z", type=float, default=0.0, help="Skip Stage 2b when Stage 2a #1-#2 gap >= z * SE.")
    p.add_argument("--search-eoc-stop-eps", type=float, default=0.0, help="Midgame EB EOC whole-stage early-stopping threshold in WP units (e.g. 0.0002 = 2 bps; 0 = disabled).")
    p.add_argument("--search-eoc-chunk-worlds", type=int, default=96, help="Chunk size in worlds between midgame EOC stopping checks.")
    p.add_argument("--search-eoc-prune-cands", action=argparse.BooleanOptionalAction, default=False, help="Drop dominated Stage-2 candidates inside EOC chunks (R17).")
    p.add_argument("--search-late-eoc", action=argparse.BooleanOptionalAction, default=False, help="Enable EB EOC stopping in Late Stage-2 PEG search (R17).")
    p.add_argument("--search-late-eoc-chunk-worlds", type=int, default=48, help="Chunk size in worlds for Late Stage-2 EOC checks (R17).")
    p.add_argument("--search-late-s1-eg-movegen-budget", type=int, default=0, help="Override Stage-1 late EG movegen budget (0 = inherit --search-late-eg-movegen-budget; R17=2000).")
    p.add_argument("--search-late-s1-eg-retry", action=argparse.BooleanOptionalAction, default=None, help="Override Stage-1 late EG retry (None = inherit; R17=False).")
    p.add_argument("--coarse-q-checkpoint", default=None, help="Optional frozen-trunk CoarseQHead checkpoint for inner rollout Q pre-filtering.")
    p.add_argument("--coarse-q-k", type=int, default=64, help="Top-K legal moves retained by CoarseQHead before fine Q scoring.")
    p.add_argument("--search-late-eg-solve", action="store_true", help="Solve bag==0 leaves inside late rollouts (1-shot PEG).")
    p.add_argument("--search-late-eg-max-bag", type=int, default=14, help="Only invoke late_eg_solve when root bag_size <= max_bag.")
    p.add_argument("--search-late-eg-soft-ms", type=float, default=8.0, help="Soft ms for late_eg_solve.")
    p.add_argument("--search-late-eg-hard-ms", type=float, default=25.0, help="Hard ms for late_eg_solve.")
    p.add_argument("--search-late-eg-movegen-budget", type=int, default=8000, help="If >0, deterministic MovegenBudget for late_eg_solve (0 = legacy timers).")
    p.add_argument("--search-late-eg-retry", action=argparse.BooleanOptionalAction, default=False, help="Retry solve_endgame on subsequent bag==0 plies after a budget cap (R13 fix).")
    p.add_argument("--search-late-eg-no-trunc-fw", action=argparse.BooleanOptionalAction, default=False, help="Route non-exact first_win solves directly to neural fallback instead of executing truncated depth>=2 moves.")
    p.add_argument("--search-bag12-eg-no-trunc-fw", action=argparse.BooleanOptionalAction, default=None, help="Optional override of --search-late-eg-no-trunc-fw specifically for bag 1-2 (None = inherit).")
    p.add_argument("--search-late-eg-dual-fb", action=argparse.BooleanOptionalAction, default=False, help="Targeted Phase-3a dual-fallback bound intersection on overlapping EG_NODE_LIMIT unproven worlds.")
    p.add_argument("--search-exact-bag1", action="store_true", help="Enable exact pure-rules bag==1 hypergeometric PEG solver.")
    p.add_argument("--search-bag1-m", type=int, default=10, help="Top-M AS candidates (+ PASS) evaluated in exact bag==1 solver.")
    p.add_argument("--search-bag1-eg-soft-ms", type=float, default=30.0, help="Soft ms per bag==0 solve inside exact bag==1.")
    p.add_argument("--search-bag1-eg-hard-ms", type=float, default=100.0, help="Hard ms per bag==0 solve inside exact bag==1.")
    p.add_argument("--search-bag1-eg-movegen-budget", type=int, default=32000, help="If >0, deterministic MovegenBudget for bag==1 solves (0 = legacy timers).")
    p.add_argument("--search-exact-bag2", action="store_true", help="Enable exact pure-rules bag==2 hypergeometric/Bayesian PEG solver.")
    p.add_argument("--search-bag2-m", type=int, default=14, help="Top-M AS candidates (+ PEG specials) evaluated in exact bag==2 solver.")
    p.add_argument("--search-bag2-eg-soft-ms", type=float, default=50.0, help="Soft ms per bag==0 solve inside exact bag==2.")
    p.add_argument("--search-bag2-eg-hard-ms", type=float, default=150.0, help="Hard ms per bag==0 solve inside exact bag==2.")
    p.add_argument("--search-bag2-eg-movegen-budget", type=int, default=32000, help="If >0, deterministic MovegenBudget for bag==2 solves (0 = legacy timers).")
    p.add_argument("--search-bag12-bnb", action=argparse.BooleanOptionalAction, default=True, help="Enable exact branch-and-bound pruning in exact bag==1 and bag==2 PEG solvers.")
    p.add_argument("--search-bag12-interval-bnb", action=argparse.BooleanOptionalAction, default=False, help="Enable certified exact interval BnB in bag==1 and bag==2 PEG solvers.")
    p.add_argument("--search-bag12-minimax-select", action=argparse.BooleanOptionalAction, default=False, help="Select unresolved candidates by minimax worst-case regret R_m inside certified interval BnB.")
    p.add_argument("--search-bag12-escalate-budget", type=int, default=0, help="Targeted Phase-3b EG movegen budget for overlapping unproven worlds (0 = off).")
    p.add_argument("--search-bag12-cand0-first", action=argparse.BooleanOptionalAction, default=False, help="Evaluate candidate 0 alone first when Stage-1 prior >= 0.99 for fast 1.000 certification.")
    p.add_argument("--eg-backend", choices=["magpie", "magpie_v2", "blood", "blood_late"], default="magpie", help="Exact bag==0 WDL solver backend (default: magpie).")
    p.add_argument("--blood-kwg-path", default=None, help="Optional NWL23.kwg path override for Blood solver.")
    p.add_argument("--blood-lib-path", default=None, help="Optional libblood_endgame.so path override for Blood solver.")
    p.add_argument("--blood-late-budget", type=int, default=0, help="Blood WDL movegen budget for Stage 2/3 late_eg_solve (0 = inherit --search-late-eg-movegen-budget).")
    p.add_argument("--blood-late-s1-budget", type=int, default=0, help="Blood WDL movegen budget for Stage 1 late_eg_solve (0 = inherit --search-late-s1-eg-movegen-budget).")
    p.add_argument("--blood-bag12-budget", type=int, default=0, help="Blood WDL movegen budget for bag 1/2 playout loops (0 = inherit bag1/2_eg_movegen_budget).")
    p.add_argument("--blood-late-line-cache", action=argparse.BooleanOptionalAction, default=True, help="Enable Blood SWAR line play-table cache when budget >= 500.")
    p.add_argument("--blood-tt-bits", type=int, default=15, help="Per-worker Blood TT size (2^bits entries).")
    p.add_argument("--blood-peg-bag12", action=argparse.BooleanOptionalAction, default=False, help="Use deterministic MIT Blood solve_peg_family_mt for bag 1/2 bag-emptying candidates.")
    p.add_argument("--blood-peg-budget", type=int, default=256, help="Per-cell Blood movegen budget for root bag 1/2 PEG.")
    p.add_argument("--blood-peg-honest-opp-budget", type=int, default=64, help="Per-cell Blood movegen budget for bag2_honest_1tile opponent bag==1 info-set solves.")
    p.add_argument("--blood-peg-eg0-checkpoint", default=None, help="Optional ZeroBerryEG0Net (mode=delta) checkpoint for Blood PEG unproven cells.")
    p.add_argument("--search-bag2-honest-1tile", action=argparse.BooleanOptionalAction, default=False, help="Enable honest bag==2 1-tile opponent info-set recheck.")
    p.add_argument("--search-bag2-honest-opp-k", type=int, default=8, help="Q11 top-K shortlist for bag2_honest_1tile opponent bag==1 info-set reply.")
    p.add_argument("--search-bag2-honest-opp-budget", type=int, default=2000, help="MovegenBudget for bag2_honest_1tile opponent bag==1 info-set reply.")
    p.add_argument("--inner-eg0-checkpoint", default=None, help="Optional ZeroBerryEG0Net checkpoint for inner bag 1/2 rollout evaluation.")
    p.add_argument("--inner-eg0-mode", default="1ply", help="Inner EG0 mode: 0ply, 1ply, c_fast_hybrid, or blood_eg0.")
    p.add_argument("--inner-eg0-proposer", default="q", help="Inner EG0 shortlist proposer: q, as4, as, or q_as4.")
    p.add_argument("--inner-eg0-k", type=int, default=8, help="Inner EG0 shortlist size K.")
    p.add_argument("--inner-eg0-refine-top-r", type=int, default=3, help="Inner EG0 refine top-R count.")
    p.add_argument("--inner-eg0-k-opp", type=int, default=8, help="Inner EG0 opponent reply K.")
    p.add_argument("--inner-eg0-c-budget", type=int, default=500, help="Inner EG0 Blood/C movegen budget.")
    p.add_argument("--inner-eg0-s23-only", action=argparse.BooleanOptionalAction, default=False, help="Run inner EG0 only on Stage 2/3.")
    p.add_argument("--inner-eg0-max-bag", type=int, default=14, help="Maximum root bag size for inner EG0 (e.g. 7 for bag 3..7).")
    p.add_argument("--search-rack-infer", action="store_true", help="Enable strictly zero-prior Bayesian opponent-rack inference.")
    p.add_argument("--search-infer-use-as", action="store_true", help="Use ZeroBerry-AS top-K likelihood instead of Q-only for rack inference.")
    p.add_argument("--search-infer-as-k", type=int, default=12, help="Top-K Q proposals reranked by AS per rack particle.")
    p.add_argument("--search-infer-seq", action="store_true", help="Enable multi-turn sequential SMC belief propagation across turns.")
    p.add_argument("--search-infer-particles", type=int, default=64, help="Number of leave particles for zero-prior rack inference.")
    p.add_argument("--search-infer-beta", type=float, default=35.0, help="Softmax inverse temperature beta for rack inference.")
    p.add_argument("--search-infer-mix", type=float, default=0.15, help="Mixture weight on exact hypergeometric prior for rack inference.")
    p.add_argument("--search-infer-iw", action="store_true", help="Use exact importance-weighted unique worlds + Kish ESS (zero resampling collapse).")
    p.add_argument("--search-infer-max-bag", type=int, default=86, help="Only run rack inference when 1 <= bag <= max_bag.")
    p.add_argument("--belief-checkpoint", default=None, help="Optional ZeroBerry-Belief checkpoint (exact DP multiset opponent-rack posterior).")
    p.add_argument("--no-belief", action="store_true", help="Disable belief network even when loaded from --weights-dir.")
    p.add_argument("--belief-rerank-checkpoint", default=None, help="Optional ZeroBerry-Belief v3 set-level full-rack residual energy checkpoint.")
    p.add_argument("--belief-observer-q", default=None, help="Optional decoupled observer Q checkpoint for ZeroBerry-Belief features (Fable P1-1).")
    p.add_argument("--belief-rerank-scale", type=float, default=1.0, help="Temperature scale for Belief v3 residual energy logits.")
    p.add_argument("--belief-eps", type=float, default=0.15, help="World-level defensive uniform mixture weight for ZeroBerry-Belief.")
    p.add_argument("--belief-scale", type=float, default=1.0, help="Logit temperature scale for ZeroBerry-Belief.")
    p.add_argument("--belief-samples", type=int, default=1024, help="Number of sampled posterior leaves per turn for ZeroBerry-Belief.")
    p.add_argument("--belief-min-bag", type=int, default=1, help="Minimum bag size to apply ZeroBerry-Belief.")
    p.add_argument("--belief-max-bag", type=int, default=86, help="Maximum bag size to apply ZeroBerry-Belief.")
    from zeroberry.rack_infer import DEFAULT_LOGIT_Q_DEFENSIVE_EPS

    p.add_argument("--belief-mode", choices=["neural", "lagged_bma", "logit_bma"], default="neural", help="Rack inference backend: neural (amortized Belief v2/v5), lagged_bma (Belief v5 DP prior x full-action logit-Q BMA), or logit_bma (stateless full-action logit-Q BMA).")
    p.add_argument("--belief-bma-particles", type=int, default=128, help="Monte Carlo leave particles (and exact enum cap) for lagged_bma / logit_bma.")
    p.add_argument("--belief-bma-eps", type=float, default=DEFAULT_LOGIT_Q_DEFENSIVE_EPS, help="Defensive uniform mixture epsilon for lagged_bma / logit_bma.")
    p.add_argument("--belief-bma-max-bag", type=int, default=None, help="Optional max bag for BMA pass in lagged_bma/logit_bma (defaults to --belief-max-bag; above this, lagged_bma falls back to amortized Belief v5).")
    p.add_argument("--belief-bma-utility", choices=["logit_wp", "spread"], default="logit_wp", help="Action utility head for lagged_bma/logit_bma ('logit_wp' = v1.3 BMA, 'spread' = R16/R18 spread utility).")
    p.add_argument("--belief-bma-agg-mode", choices=["auto", "bma", "conditional_stack", "nml2", "nml3"], default="auto", help="Posterior aggregation mode for lagged_bma/logit_bma ('auto', 'bma', 'conditional_stack', or 0-param Shtarkov 'nml2'/'nml3').")
    p.add_argument("--belief-bma-use-stack", action=argparse.BooleanOptionalAction, default=None, help="Explicitly enable/disable conditional stacking in lagged_bma/logit_bma (default: auto from utility).")
    p.add_argument("--belief-bma-beta-grid", nargs="+", type=float, default=None, help="Optional custom beta grid for lagged_bma/logit_bma.")
    p.add_argument("--belief-stack-w0", nargs="+", type=float, default=None, help="Optional bag=0 stacking weights [w_unif, w_1, ..., w_K].")
    p.add_argument("--belief-stack-w1", nargs="+", type=float, default=None, help="Optional bag=86 stacking weights [w_unif, w_1, ..., w_K].")
    p.add_argument("--leaf-as-checkpoint", default=None, help="Optional opponent-rack-aware V_leaf(s', my_rack, opp_rack) or fast student AS checkpoint used at simulated search leaves.")
    p.add_argument("--leaf-q-checkpoint", default=None, help="Optional fast Q checkpoint used as proposal/rollout policy inside leaf_as_policy.")
    p.add_argument("--leaf-as-extra-checkpoints", nargs="*", default=None, help="Optional extra V_leaf checkpoints for leaf ensembling.")
    p.add_argument("--rollout-as-checkpoint", default=None, help="Optional fast AS checkpoint used strictly for inner rollout move selection (Stage-3 ply-1/2 and/or late pre-bag0 rollouts), keeping full AS for root and leaf evaluation.")
    p.add_argument("--rollout-as-extra-checkpoints", nargs="*", default=None, help="Optional extra rollout AS checkpoints (e.g. second model for ply-2 selection in as_sym_de_ply2).")
    p.add_argument("--search-draw-cv", action="store_true", help="Enable exact zero-mean 2-fold cross-fitted ply-0 draw-luck control variate (bag>14, uniform worlds).")
    p.add_argument("--search-threads", type=int, default=4, help="C threads per worker for CRN sim_vec.")
    p.add_argument(
        "--macondo-bot",
        required=True,
        choices=[
            "macondo-hasty",
            "macondo-tf",
            "macondo-tf-selfplay",
            "macondo-sim2",
            "macondo-sim5",
            "macondo-auto",
            "bestbot",
            "bestbot-infer",
        ],
    )
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--pairs", type=int, default=500, help="Number of paired seeds (2 * pairs games).")
    p.add_argument("--pair-offset", type=int, default=0, help="Starting pair index offset for disjoint VAL/TEST slices.")
    p.add_argument("--workers", type=int, default=16, help="Parallel worker processes.")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs (or '-1' for CPU).")
    p.add_argument("--device", default=None, help="Explicit PyTorch device override (e.g. 'mps', 'cpu', 'cuda:0'). Overrides --gpus.")
    p.add_argument("--amp-dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto", help="Autocast precision override (default: auto -> bf16 on CUDA, fp16 on MPS, fp32 on CPU).")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False, help="Enable torch.compile on Zeroberry policy.")
    p.add_argument("--triton-url", default="", help="Existing Triton URL; if empty and ML bot selected, auto-spawns one.")
    p.add_argument("--triton-port", type=int, default=8095)
    p.add_argument("--triton-provider", choices=["auto", "cuda", "coreml", "cpu"], default="auto", help="ONNX Runtime execution provider for local macondo-tf server.")
    p.add_argument("--macondo-dir", default="artifacts/external/macondo")
    p.add_argument("--model-repo", default="artifacts/external/macondo-models")
    # Macondo compute/time knobs
    p.add_argument("--macondo-ml-topn", type=int, default=50)
    p.add_argument("--macondo-quick-eg-plies", type=int, default=0)
    p.add_argument("--macondo-quick-eg-margin", type=int, default=60)
    p.add_argument("--macondo-sim-candidates", type=int, default=0)
    p.add_argument("--macondo-sim-iterations", type=int, default=0, help="If >0, fixed iterations; else Stop99 best-arm.")
    p.add_argument("--macondo-sim-cap", type=int, default=1000)
    p.add_argument("--macondo-sim-bestcap", type=int, default=10000)
    p.add_argument("--macondo-no-eg-leaves", action="store_true")
    p.add_argument("--macondo-movetime-ms", type=int, default=0, help="Optional per-move time cap in ms for sim/auto (0 = uncapped 600s ceiling).")
    p.add_argument("--macondo-infer-budget", type=int, default=200)
    p.add_argument("--macondo-infer-time-ms", type=int, default=0, help="Optional inference time cap in ms for auto (0 = uncapped 180s ceiling).")
    p.add_argument("--macondo-threads", type=int, default=1)
    p.add_argument("--save-traces", default=None, help="Optional JSONL path to stream full per-pair turn-by-turn traces and search/belief telemetry.")
    p.add_argument("--out", default=None, help="Optional output JSON path.")

    manifest_defaults: dict[str, Any] = {}
    if pre_args.weights_dir and not wants_help:
        from zeroberry.manifest import load_release_defaults

        known_dests = {a.dest for a in p._actions}
        eff_preset = pre_args.preset or "search"
        try:
            manifest_defaults = load_release_defaults(pre_args.weights_dir, preset=eff_preset)
        except (FileNotFoundError, ValueError) as exc:
            p.error(str(exc))
        p.set_defaults(**{k: v for k, v in manifest_defaults.items() if k in known_dests})

    args = p.parse_args(raw_argv)
    if args.preset is not None and not args.weights_dir:
        p.error("--preset requires --weights-dir")
    if args.preset == "single-pass" and args.search:
        p.error("--preset single-pass cannot be combined with --search; use --preset search instead")
    if args.no_belief or not args.search:
        args.belief_checkpoint = None
        args.belief_observer_q = None
        args.belief_mode = "neural"
    if args.belief_mode == "lagged_bma" and not args.belief_checkpoint:
        p.error("--belief-mode lagged_bma requires --belief-checkpoint")
    if (
        manifest_defaults.get("cached_vleaf_checkpoint") is not None
        and args.cached_vleaf_checkpoint != manifest_defaults.get("cached_vleaf_checkpoint")
        and not any(
            a == "--cached-vleaf-base-as-checkpoint"
            or a.startswith("--cached-vleaf-base-as-checkpoint=")
            for a in raw_argv
        )
    ):
        args.cached_vleaf_base_as_checkpoint = None
    if not args.search:
        args.cached_vleaf_checkpoint = None
        args.cached_vleaf_base_as_checkpoint = None
        args.rollout_as_checkpoint = None
    if not args.agent:
        p.error("the following arguments are required: --agent (or provide --weights-dir)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_seed = TEST_SEED if args.split == "test" else VAL_SEED
    if int(args.pair_offset) < 0 or int(args.pairs) <= 0:
        raise ValueError(f"Invalid --pair-offset={args.pair_offset} or --pairs={args.pairs}")
    end_seed = base_seed + int(args.pair_offset) + int(args.pairs)
    if args.split == "test" and end_seed > VAL_SEED:
        raise ValueError(
            f"TEST slice [{base_seed + int(args.pair_offset)}, {end_seed}) crosses into VAL_SEED ({VAL_SEED})"
        )
    if args.split == "val" and end_seed > 1_000_000:
        raise ValueError(
            f"VAL slice [{base_seed + int(args.pair_offset)}, {end_seed}) crosses into TRAIN seeds (>=1,000,000)"
        )
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    triton_proc = None
    triton_log_f = None
    triton_url = args.triton_url
    need_triton = args.macondo_bot in ("macondo-tf", "macondo-tf-selfplay")
    if need_triton and not triton_url:
        if args.device == "cpu":
            triton_gpus = [-1]
        elif args.device == "mps":
            triton_gpus = [0]
        else:
            triton_gpus = [g for g in gpu_ids if g >= 0] or [-1]
        print(
            f"Starting local KServe v2 ONNX server on GPUs {triton_gpus} (provider={args.triton_provider}), port {args.triton_port}...",
            flush=True,
        )
        triton_proc, triton_log_f = _start_triton_server(
            triton_gpus, args.triton_port, args.model_repo, args.macondo_bot, provider=args.triton_provider
        )
        triton_url = f"http://127.0.0.1:{args.triton_port}"

    try:
        spec = _build_macondo_spec(args, triton_url)
        n_workers = min(int(args.workers), int(args.pairs))
        shards: list[list[int]] = [[] for _ in range(n_workers)]
        pair_offset = int(args.pair_offset)
        for p in range(pair_offset, pair_offset + int(args.pairs)):
            shards[(p - pair_offset) % n_workers].append(p)

        worker_cfgs = []
        for w in range(n_workers):
            worker_cfgs.append({
                "gpu_id": gpu_ids[w % len(gpu_ids)],
                "device": args.device,
                "amp_dtype": args.amp_dtype,
                "agent": args.agent,
                "as_checkpoint": args.as_checkpoint,
                "as_extra_checkpoints": list(args.as_extra_checkpoints or []),
                "tta_transpose": bool(args.tta_transpose),
                "as_top_k": args.as_top_k,
                "rank_mode": args.rank_mode,
                "hybrid_bag_threshold": args.hybrid_bag_threshold,
                "endgame_solver": args.endgame_solver,
                "eg_plies": args.eg_plies,
                "eg_soft_ms": args.eg_soft_ms,
                "eg_hard_ms": args.eg_hard_ms,
                "eg_movegen_budget": int(args.eg_movegen_budget),
                "eg_first_win": args.eg_first_win,
                "eg_close_fw_margin": args.eg_close_fw_margin,
                "eg_close_fw_exact_only": bool(args.eg_close_fw_exact_only),
                "eg_margin": args.eg_margin,
                "use_search": args.search,
                "search_m": args.search_m,
                "search_r1": args.search_r1,
                "search_halve_m2": args.search_halve_m2,
                "search_r2": args.search_r2,
                "search_halve_m3": args.search_halve_m3,
                "search_r3": args.search_r3,
                "search_leaf_mode": args.search_leaf_mode,
                "search_stage1_leaf_mode": args.search_stage1_leaf_mode,
                "search_stage3_leaf_mode": args.search_stage3_leaf_mode,
                "search_leaf_fast_single": bool(args.search_leaf_fast_single),
                "search_use_leaf_rollout": bool(args.search_use_leaf_rollout),
                "search_late_use_root_q": bool(args.search_late_use_root_q),
                "search_leaf_min_bag": int(args.search_leaf_min_bag),
                "search_rollout_as_min_bag": int(args.search_rollout_as_min_bag),
                "leaf_tta_transpose": bool(args.leaf_tta_transpose),
                "search_opp_as_k": args.search_opp_as_k,
                "search_late_bag": args.search_late_bag,
                "search_hybrid_bag": args.search_hybrid_bag,
                "search_late_worlds_cap": args.search_late_worlds_cap,
                "search_late_include_stick": args.search_late_include_stick,
                "search_late_diverse_peg": args.search_late_diverse_peg,
                "search_late_peg_v2": args.search_late_peg_v2,
                "search_late_peg_all_legal": args.search_late_peg_all_legal,
                "search_calibrated_tau": list(args.search_calibrated_tau) if args.search_calibrated_tau else None,
                "search_tau_curve": list(args.search_tau_curve) if args.search_tau_curve else None,
                "search_early_exit_tau_mult": float(args.search_early_exit_tau_mult),
                "search_prune_tau_mult": float(args.search_prune_tau_mult),
                "search_late_peg_prop_k": args.search_late_peg_prop_k,
                "search_late_halve_m2": args.search_late_halve_m2,
                "search_late_worlds_r2": args.search_late_worlds_r2,
                "search_late_stage1_tau_wp": args.search_late_stage1_tau_wp,
                "search_late_search_m": args.search_late_search_m,
                "search_late_tau_wp": args.search_late_tau_wp,
                "search_late_rollout_as_k": args.search_late_rollout_as_k,
                "search_tau_wp": args.search_tau_wp,
                "search_q_early_gap": args.search_q_early_gap,
                "search_early_gap": args.search_early_gap,
                "search_prune_gap": args.search_prune_gap,
                "search_adaptive_halve_z": args.search_adaptive_halve_z,
                "search_eoc_stop_eps": float(args.search_eoc_stop_eps),
                "search_eoc_chunk_worlds": int(args.search_eoc_chunk_worlds),
                "search_eoc_prune_cands": bool(args.search_eoc_prune_cands),
                "search_late_eoc": bool(args.search_late_eoc),
                "search_late_eoc_chunk_worlds": int(args.search_late_eoc_chunk_worlds),
                "search_late_s1_eg_movegen_budget": int(args.search_late_s1_eg_movegen_budget),
                "search_late_s1_eg_retry": args.search_late_s1_eg_retry,
                "coarse_q_checkpoint": args.coarse_q_checkpoint,
                "coarse_q_k": int(args.coarse_q_k),
                "search_late_eg_solve": args.search_late_eg_solve,
                "search_late_eg_max_bag": int(args.search_late_eg_max_bag),
                "search_late_eg_soft_ms": args.search_late_eg_soft_ms,
                "search_late_eg_hard_ms": args.search_late_eg_hard_ms,
                "search_late_eg_movegen_budget": int(args.search_late_eg_movegen_budget),
                "search_late_eg_retry": bool(args.search_late_eg_retry),
                "search_late_eg_no_trunc_fw": bool(args.search_late_eg_no_trunc_fw),
                "search_bag12_eg_no_trunc_fw": args.search_bag12_eg_no_trunc_fw,
                "search_late_eg_dual_fb": bool(args.search_late_eg_dual_fb),
                "search_exact_bag1": args.search_exact_bag1,
                "search_bag1_m": args.search_bag1_m,
                "search_bag1_eg_soft_ms": args.search_bag1_eg_soft_ms,
                "search_bag1_eg_hard_ms": args.search_bag1_eg_hard_ms,
                "search_bag1_eg_movegen_budget": int(args.search_bag1_eg_movegen_budget),
                "search_exact_bag2": args.search_exact_bag2,
                "search_bag2_m": args.search_bag2_m,
                "search_bag2_eg_soft_ms": args.search_bag2_eg_soft_ms,
                "search_bag2_eg_hard_ms": args.search_bag2_eg_hard_ms,
                "search_bag2_eg_movegen_budget": int(args.search_bag2_eg_movegen_budget),
                "search_bag12_bnb": bool(args.search_bag12_bnb),
                "search_bag12_interval_bnb": bool(args.search_bag12_interval_bnb),
                "search_bag12_minimax_select": bool(args.search_bag12_minimax_select),
                "search_bag12_escalate_budget": int(args.search_bag12_escalate_budget),
                "search_bag12_cand0_first": bool(args.search_bag12_cand0_first),
                "eg_backend": str(args.eg_backend),
                "blood_kwg_path": args.blood_kwg_path,
                "blood_lib_path": args.blood_lib_path,
                "blood_late_budget": int(args.blood_late_budget),
                "blood_late_s1_budget": int(args.blood_late_s1_budget),
                "blood_bag12_budget": int(args.blood_bag12_budget),
                "blood_late_line_cache": bool(args.blood_late_line_cache),
                "blood_tt_bits": int(args.blood_tt_bits),
                "blood_peg_bag12": bool(args.blood_peg_bag12),
                "blood_peg_budget": int(args.blood_peg_budget),
                "blood_peg_honest_opp_budget": int(args.blood_peg_honest_opp_budget),
                "blood_peg_eg0_checkpoint": args.blood_peg_eg0_checkpoint,
                "search_bag2_honest_1tile": bool(args.search_bag2_honest_1tile),
                "search_bag2_honest_opp_k": int(args.search_bag2_honest_opp_k),
                "search_bag2_honest_opp_budget": int(args.search_bag2_honest_opp_budget),
                "inner_eg0_checkpoint": args.inner_eg0_checkpoint,
                "inner_eg0_mode": str(args.inner_eg0_mode),
                "inner_eg0_proposer": str(args.inner_eg0_proposer),
                "inner_eg0_k": int(args.inner_eg0_k),
                "inner_eg0_refine_top_r": int(args.inner_eg0_refine_top_r),
                "inner_eg0_k_opp": int(args.inner_eg0_k_opp),
                "inner_eg0_c_budget": int(args.inner_eg0_c_budget),
                "inner_eg0_s23_only": bool(args.inner_eg0_s23_only),
                "inner_eg0_max_bag": int(args.inner_eg0_max_bag),
                "search_rack_infer": args.search_rack_infer,
                "search_infer_use_as": args.search_infer_use_as,
                "search_infer_as_k": args.search_infer_as_k,
                "search_infer_seq": args.search_infer_seq,
                "search_infer_particles": args.search_infer_particles,
                "search_infer_beta": args.search_infer_beta,
                "search_infer_mix": args.search_infer_mix,
                "search_infer_iw": args.search_infer_iw,
                "search_infer_max_bag": args.search_infer_max_bag,
                "belief_checkpoint": args.belief_checkpoint,
                "belief_rerank_checkpoint": args.belief_rerank_checkpoint,
                "belief_observer_q": args.belief_observer_q,
                "belief_rerank_scale": args.belief_rerank_scale,
                "belief_eps": args.belief_eps,
                "belief_scale": args.belief_scale,
                "belief_samples": args.belief_samples,
                "belief_min_bag": args.belief_min_bag,
                "belief_max_bag": args.belief_max_bag,
                "belief_mode": args.belief_mode,
                "belief_bma_particles": int(args.belief_bma_particles),
                "belief_bma_eps": (
                    0.0
                    if str(getattr(args, "belief_bma_agg_mode", "auto")).lower() in ("nml2", "nml3")
                    else float(args.belief_bma_eps)
                ),
                "belief_bma_max_bag": int(args.belief_bma_max_bag if args.belief_bma_max_bag is not None else args.belief_max_bag),
                "belief_bma_utility": str(args.belief_bma_utility),
                "belief_bma_agg_mode": str(getattr(args, "belief_bma_agg_mode", "auto")),
                "belief_bma_use_stack": getattr(args, "belief_bma_use_stack", None),
                "belief_bma_beta_grid": getattr(args, "belief_bma_beta_grid", None),
                "belief_stack_w0": (
                    None
                    if str(getattr(args, "belief_bma_agg_mode", "auto")).lower() in ("nml2", "nml3")
                    else getattr(args, "belief_stack_w0", None)
                ),
                "belief_stack_w1": (
                    None
                    if str(getattr(args, "belief_bma_agg_mode", "auto")).lower() in ("nml2", "nml3")
                    else getattr(args, "belief_stack_w1", None)
                ),
                "leaf_as_checkpoint": args.leaf_as_checkpoint,
                "leaf_q_checkpoint": args.leaf_q_checkpoint,
                "leaf_as_extra_checkpoints": list(args.leaf_as_extra_checkpoints or []),
                "rollout_as_checkpoint": args.rollout_as_checkpoint,
                "rollout_as_extra_checkpoints": list(args.rollout_as_extra_checkpoints or []),
                "cached_vleaf_checkpoint": args.cached_vleaf_checkpoint,
                "cached_vleaf_base_as_checkpoint": args.cached_vleaf_base_as_checkpoint,
                "search_draw_cv": args.search_draw_cv,
                "search_threads": args.search_threads,
                "compile": args.compile,
                "macondo_spec": spec.__dict__,
                "macondo_dir": args.macondo_dir,
                "base_seed": base_seed,
                "save_traces": bool(args.save_traces),
                "pair_indices": [],
            })

        t0 = time.perf_counter()
        ctx_mp = mp.get_context("spawn")
        task_q: mp.Queue = ctx_mp.Queue()
        res_q: mp.Queue = ctx_mp.Queue()
        for p_idx in range(pair_offset, pair_offset + int(args.pairs)):
            task_q.put(p_idx)
        for _ in range(n_workers):
            task_q.put(None)

        sidecar_f = None
        if args.out:
            out_p_sc = Path(args.out)
            out_p_sc.parent.mkdir(parents=True, exist_ok=True)
            sidecar_f = out_p_sc.with_suffix(".pairs.jsonl").open("w", encoding="utf-8")
        traces_f = None
        if args.save_traces:
            tr_p = Path(args.save_traces)
            tr_p.parent.mkdir(parents=True, exist_ok=True)
            traces_f = tr_p.open("w", encoding="utf-8")

        procs = []
        for w in range(n_workers):
            pr = ctx_mp.Process(target=_worker_entry, args=(worker_cfgs[w], task_q, res_q))
            pr.start()
            procs.append(pr)

        results = []
        pairs_done = 0
        workers_done = 0
        import queue as _queue

        failed = False
        try:
            while workers_done < n_workers:
                try:
                    msg = res_q.get(timeout=5.0)
                except _queue.Empty:
                    dead = [pr for pr in procs if (not pr.is_alive()) and (pr.exitcode not in (0, None))]
                    if dead:
                        raise RuntimeError(f"Worker process died unexpectedly (exitcode={dead[0].exitcode})")
                    continue
                if msg.get("kind") == "error":
                    raise RuntimeError(f"Worker crashed:\n{msg['error']}")
                if msg.get("kind") == "pair":
                    pairs_done += 1
                    if sidecar_f is not None:
                        sidecar_f.write(
                            json.dumps(
                                {
                                    "pair_idx": msg["pair_idx"],
                                    "seed": msg["seed"],
                                    "pair_win": msg["pair_win"],
                                    "pair_spread": msg["pair_spread"],
                                    "game_wins": msg["game_wins"],
                                    "game_spreads": msg["game_spreads"],
                                }
                            )
                            + "\n"
                        )
                        if pairs_done % 32 == 0:
                            sidecar_f.flush()
                    if traces_f is not None and "games" in msg:
                        gw = msg["game_wins"]
                        arm = (
                            "2-0"
                            if (gw[0] == 1.0 and gw[1] == 1.0)
                            else ("0-2" if (gw[0] == 0.0 and gw[1] == 0.0) else "split")
                        )
                        traces_f.write(
                            json.dumps(
                                {
                                    "pair_idx": msg["pair_idx"],
                                    "seed": msg["seed"],
                                    "pair_win": msg["pair_win"],
                                    "pair_spread": msg["pair_spread"],
                                    "game_wins": msg["game_wins"],
                                    "game_spreads": msg["game_spreads"],
                                    "arm": arm,
                                    "games": msg["games"],
                                }
                            )
                            + "\n"
                        )
                        traces_f.flush()
                else:
                    workers_done += 1
                    results.append(msg)
        except BaseException:
            failed = True
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise
        finally:
            for pr in procs:
                pr.join(timeout=5.0 if failed else None)
                if pr.is_alive():
                    pr.kill()
                    pr.join()
            if sidecar_f is not None:
                sidecar_f.close()
            if traces_f is not None:
                traces_f.close()
        elapsed = time.perf_counter() - t0

        pair_wins = np.concatenate([np.asarray(r["pair_wins"], dtype=np.float64) for r in results])
        pair_spreads = np.concatenate([np.asarray(r["pair_spreads"], dtype=np.float64) for r in results])
        agent_scores = np.concatenate([np.asarray(r["agent_scores"], dtype=np.float64) for r in results])
        mac_scores = np.concatenate([np.asarray(r["mac_scores"], dtype=np.float64) for r in results])
        agent_lat = np.concatenate([np.asarray(r["agent_lat_ms"], dtype=np.float64) for r in results])
        agent_pol_lat = np.concatenate([np.asarray(r["agent_policy_lat_ms"], dtype=np.float64) for r in results])
        mac_lat = np.concatenate([np.asarray(r["mac_lat_ms"], dtype=np.float64) for r in results])

        n_pairs = int(pair_wins.size)
        n_games = 2 * n_pairs
        wr = float(pair_wins.mean())
        wr_se = float(pair_wins.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0
        wr_z = (wr - 0.5) / wr_se if wr_se > 0 else 0.0
        sp = float(pair_spreads.mean())
        sp_se = float(pair_spreads.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0
        sp_z = sp / sp_se if sp_se > 0 else 0.0

        a_turns = sum(int(r["agent_turns"]) for r in results)
        m_turns = sum(int(r["mac_turns"]) for r in results)
        a_bingos = sum(int(r["agent_bingos"]) for r in results)
        m_bingos = sum(int(r["mac_bingos"]) for r in results)
        a_ex = sum(int(r["agent_exchanges"]) for r in results)
        m_ex = sum(int(r["mac_exchanges"]) for r in results)
        eg_calls = sum(int(r["eg_calls"]) for r in results)
        eg_hits = sum(int(r["eg_hits"]) for r in results)
        eg_lat = np.concatenate([np.asarray(r["eg_lat_ms"], dtype=np.float64) for r in results]) if eg_calls > 0 else np.array([], dtype=np.float64)
        bag0_leads = np.concatenate([np.asarray(r["bag0_leads"], dtype=np.float64) for r in results])
        bag0_wins = np.concatenate([np.asarray(r["bag0_wins"], dtype=np.float64) for r in results])

        # Aggregate Macondo SIU diagnostics across workers
        m_modes = {"sim": 0, "peg": 0, "endgame": 0, "static": 0, "other": 0}
        m_provs: set[str] = set()
        m_inf_ran = m_inf_noinfo = m_inf_skip_other = m_inf_trunc = 0
        m_inf_sims = m_inf_meas = m_inf_bits_n = m_ml_calls = m_ml_cands = 0
        m_inf_bits_sum = 0.0
        for r in results:
            md = r.get("mac_diag") or {}
            if md.get("provenance"):
                m_provs.add(str(md["provenance"]))
            for k in m_modes:
                m_modes[k] += int((md.get("modes") or {}).get(k, 0))
            m_inf_ran += int(md.get("infer_ran", 0))
            m_inf_noinfo += int(md.get("infer_skipped_noinfo", 0))
            m_inf_skip_other += int(md.get("infer_skipped_other", 0))
            m_inf_trunc += int(md.get("infer_movetime_trunc", 0))
            m_inf_sims += int(md.get("infer_sims_sum", 0))
            m_inf_meas += int(md.get("infer_measured_sum", 0))
            m_inf_bits_sum += float(md.get("infer_bits_sum", 0.0))
            m_inf_bits_n += int(md.get("infer_bits_count", 0))
            m_ml_calls += int(md.get("ml_calls", 0))
            m_ml_cands += int(md.get("ml_cands_sum", 0))
        if len(m_provs) > 1:
            raise RuntimeError(f"Inconsistent Macondo provenance across workers: {sorted(m_provs)}")
        m_prov = next(iter(m_provs), "")
        macondo_diag = {
            "provenance": m_prov,
            "modes": m_modes,
            "infer_ran": m_inf_ran,
            "infer_skipped_noinfo": m_inf_noinfo,
            "infer_skipped_other": m_inf_skip_other,
            "infer_movetime_trunc": m_inf_trunc,
            "infer_mean_sims": (m_inf_sims / m_inf_ran) if m_inf_ran > 0 else 0.0,
            "infer_mean_measured": (m_inf_meas / m_inf_ran) if m_inf_ran > 0 else 0.0,
            "infer_mean_bits": (m_inf_bits_sum / m_inf_bits_n) if m_inf_bits_n > 0 else 0.0,
            "ml_calls": m_ml_calls,
            "ml_mean_cands": (m_ml_cands / m_ml_calls) if m_ml_calls > 0 else 0.0,
        }
        game_margins = agent_scores - mac_scores
        win_margins = game_margins[game_margins > 0]
        loss_margins = -game_margins[game_margins < 0]
        close_mask = np.abs(game_margins) <= 10
        close_wr = float(((game_margins[close_mask] > 0).astype(np.float64) + 0.5 * (game_margins[close_mask] == 0)).mean()) if np.any(close_mask) else float("nan")
        bag0_lead_pos = bag0_leads > 0
        bag0_lead_neg = bag0_leads < 0
        diagnostics = {
            "median_margin": float(np.median(game_margins)),
            "mean_win_margin": float(win_margins.mean()) if win_margins.size else 0.0,
            "mean_loss_margin": float(loss_margins.mean()) if loss_margins.size else 0.0,
            "close_games_le10_count": int(close_mask.sum()),
            "close_games_le10_wr": close_wr,
            "bag0_lead_frac": float((bag0_leads > 0).mean() + 0.5 * (bag0_leads == 0).mean()) if bag0_leads.size else float("nan"),
            "bag0_mean_lead": float(bag0_leads.mean()) if bag0_leads.size else 0.0,
            "wr_given_bag0_lead": float(bag0_wins[bag0_lead_pos].mean()) if np.any(bag0_lead_pos) else float("nan"),
            "wr_given_bag0_trail": float(bag0_wins[bag0_lead_neg].mean()) if np.any(bag0_lead_neg) else float("nan"),
            "eg_calls": eg_calls,
            "eg_hits": eg_hits,
            "eg_mean_ms": float(eg_lat.mean()) if eg_lat.size else 0.0,
        }

        summary = {
            "git_sha": _git_sha(),
            "split": args.split,
            "base_seed": base_seed,
            "pair_offset": int(args.pair_offset),
            "pairs": n_pairs,
            "games": n_games,
            "elapsed_sec": round(elapsed, 2),
            "games_per_sec": round(n_games / max(elapsed, 1e-6), 2),
            "agent": args.agent,
            "as_checkpoint": args.as_checkpoint,
            "as_extra_checkpoints": list(args.as_extra_checkpoints or []),
            "tta_transpose": bool(args.tta_transpose),
            "as_top_k": args.as_top_k if args.as_checkpoint else 0,
            "belief_checkpoint": args.belief_checkpoint,
            "belief_rerank_checkpoint": args.belief_rerank_checkpoint,
            "belief_observer_q": args.belief_observer_q,
            "leaf_as_checkpoint": args.leaf_as_checkpoint,
            "belief_eps": args.belief_eps if args.belief_checkpoint else None,
            "belief_scale": args.belief_scale if args.belief_checkpoint else None,
            "belief_samples": args.belief_samples if args.belief_checkpoint else None,
            "cli_args": vars(args),
            "macondo_bot": args.macondo_bot,
            "macondo_spec": spec.__dict__,
            "win_rate": wr,
            "win_rate_ci95": 1.96 * wr_se,
            "win_rate_z": wr_z,
            "spread": sp,
            "spread_ci95": 1.96 * sp_se,
            "spread_z": sp_z,
            "agent_mean_score": float(agent_scores.mean()),
            "macondo_mean_score": float(mac_scores.mean()),
            "agent_bingo_rate": a_bingos / max(a_turns, 1),
            "macondo_bingo_rate": m_bingos / max(m_turns, 1),
            "agent_exchange_rate": a_ex / max(a_turns, 1),
            "macondo_exchange_rate": m_ex / max(m_turns, 1),
            "endgame_solver": bool(args.endgame_solver),
            "diagnostics": diagnostics,
            "macondo_diag": macondo_diag,
            "agent_ms_per_move": {
                "mean": float(agent_lat.mean()),
                "p50": float(np.percentile(agent_lat, 50)),
                "p95": float(np.percentile(agent_lat, 95)),
            },
            "agent_policy_ms_per_move": {
                "mean": float(agent_pol_lat.mean()),
                "p50": float(np.percentile(agent_pol_lat, 50)),
                "p95": float(np.percentile(agent_pol_lat, 95)),
            },
            "macondo_ms_per_move": {
                "mean": float(mac_lat.mean()),
                "p50": float(np.percentile(mac_lat, 50)),
                "p95": float(np.percentile(mac_lat, 95)),
            },
            "worker_peak_rss_mb": float(max((r.get("worker_peak_rss_mb", 0.0) for r in results), default=0.0)),
            "worker_mps_driver_mb": float(max((r.get("worker_mps_driver_mb", 0.0) for r in results), default=0.0)),
            "macondo_peak_rss_mb": float(max((r.get("child_peak_rss_mb", 0.0) for r in results), default=0.0)),
        }

        print(
            f"\n[{args.split.upper()} {n_pairs} pairs = {n_games} games in {elapsed:.1f}s ({summary['games_per_sec']:.1f} g/s)]\n"
            f"  Agent:   {args.agent}" + (f" + AS({args.as_checkpoint}, K={args.as_top_k})" if args.as_checkpoint else "") + "\n"
            f"  Macondo: {args.macondo_bot}\n"
            f"  WinRate: {wr*100:.2f}% ± {1.96*wr_se*100:.2f}% ({wr_z:+.2f}σ)\n"
            f"  Spread:  {sp:+.2f} ± {1.96*sp_se:.2f} pts ({sp_z:+.2f}σ) "
            f"[{summary['agent_mean_score']:.2f} vs {summary['macondo_mean_score']:.2f}]\n"
            f"  Bingos:  agent={summary['agent_bingo_rate']*100:.2f}% vs macondo={summary['macondo_bingo_rate']*100:.2f}% | "
            f"Exch: agent={summary['agent_exchange_rate']*100:.2f}% vs macondo={summary['macondo_exchange_rate']*100:.2f}%\n"
            f"  Latency: agent_total={summary['agent_ms_per_move']['mean']:.2f} ms/mv (p50={summary['agent_ms_per_move']['p50']:.2f}, p95={summary['agent_ms_per_move']['p95']:.2f}) "
            f"[policy={summary['agent_policy_ms_per_move']['p50']:.2f}ms] | "
            f"macondo={summary['macondo_ms_per_move']['mean']:.2f} ms/mv (p50={summary['macondo_ms_per_move']['p50']:.2f}, p95={summary['macondo_ms_per_move']['p95']:.2f})\n"
            f"  Diag:    median_sp={diagnostics['median_margin']:+.1f} | win/loss_margin={diagnostics['mean_win_margin']:.1f}/{diagnostics['mean_loss_margin']:.1f} | "
            f"close(<=10)={diagnostics['close_games_le10_wr']*100:.1f}% ({diagnostics['close_games_le10_count']}g) | "
            f"bag0_lead={diagnostics['bag0_lead_frac']*100:.1f}% ({diagnostics['bag0_mean_lead']:+.1f}pt) -> WR|lead={diagnostics['wr_given_bag0_lead']*100:.1f}%, WR|trail={diagnostics['wr_given_bag0_trail']*100:.1f}%"
            + (f" | EG={eg_hits}/{eg_calls} ({diagnostics['eg_mean_ms']:.1f}ms)" if eg_calls > 0 else "")
            + (
                f"\n  MacDiag: {macondo_diag['provenance']} | modes={macondo_diag['modes']} | "
                f"infer ran={macondo_diag['infer_ran']} noinfo={macondo_diag['infer_skipped_noinfo']} "
                f"trunc={macondo_diag['infer_movetime_trunc']} mean_sims={macondo_diag['infer_mean_sims']:.1f} "
                f"mean_bits={macondo_diag['infer_mean_bits']:.3f}"
                if (macondo_diag["provenance"] or macondo_diag["infer_ran"] > 0)
                else ""
            ),
            flush=True,
        )

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Wrote {out_path}", flush=True)
        return 0
    finally:
        if triton_proc is not None:
            triton_proc.terminate()
            try:
                triton_proc.wait(timeout=3.0)
            except Exception:
                triton_proc.kill()
        if triton_log_f is not None:
            triton_log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
