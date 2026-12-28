#!/usr/bin/env python3
"""Fast paired-seed head-to-head evaluator for two ZeroBerry search/policy configs.

Features:
  - Dynamic single-pair work queue (zero static-shard stragglers; models loaded once per worker)
  - Incremental per-pair JSONL sidecar (`<out>.pairs.jsonl`) for crash-safety & paired diffs
  - Shared mirrored search/belief seeds `(base_seed + pair_idx, ply)` for lower H2H variance
  - Strict VAL/TEST split-range validation
  - Supports `Belief v2/v3` (with decoupled `belief_observer_q_ckpt`) and `V_leaf` (`leaf_as_checkpoint`)
  - Optional `--peg-prefix-bag K` shared-prefix PEG benchmark
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import TEST_SEED, VAL_SEED


def _derived_seed(tag: str, abs_seed: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{abs_seed}:{ply}".encode(), digest_size=4).digest()
    return max(1, int.from_bytes(h, "little") & 0x7FFFFFFF)


def _build_side(ctx: GameContext, spec: dict[str, Any], device: str, gpu_id: int, side_tag: int):
    from zeroberry.models.afterstate import AfterStateRerankerPolicy
    from zeroberry.rack_infer import ZeroPriorRackInferrer
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig

    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=str(spec["agent"]),
        as_ckpt=str(spec["as_checkpoint"]),
        extra_as_ckpts=list(spec.get("as_extra_checkpoints") or []) or None,
        top_k=int(spec.get("as_top_k", 24)),
        device=device,
        use_bf16=True,
        rank_mode=str(spec.get("rank_mode", "wp")),
        hybrid_bag_threshold=int(spec.get("hybrid_bag_threshold", 21)),
        tta_transpose=bool(spec.get("tta_transpose", False)),
        compile_models=bool(spec.get("compile", False)),
        num_threads=2,
        coarse_head_ckpt=spec.get("coarse_q_checkpoint"),
        coarse_filter_k=int(spec.get("coarse_q_k", 0)),
    )
    leaf_as_pol = None
    if spec.get("leaf_as_checkpoint"):
        leaf_as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=str(spec.get("leaf_q_checkpoint") or spec["agent"]),
            as_ckpt=str(spec["leaf_as_checkpoint"]),
            extra_as_ckpts=list(spec.get("leaf_as_extra_checkpoints") or []) or None,
            top_k=int(spec.get("as_top_k", 24)),
            device=device,
            use_bf16=True,
            rank_mode=str(spec.get("rank_mode", "wp")),
            hybrid_bag_threshold=int(spec.get("hybrid_bag_threshold", 21)),
            tta_transpose=bool(spec.get("leaf_tta_transpose", False)),
            compile_models=bool(spec.get("compile", False)),
            num_threads=2,
            coarse_head_ckpt=spec.get("leaf_coarse_q_checkpoint") or (
                spec.get("coarse_q_checkpoint") if not spec.get("leaf_q_checkpoint") else None
            ),
            coarse_filter_k=int(spec.get("coarse_q_k", 0)) if not spec.get("leaf_q_checkpoint") else 0,
        )

    rollout_as_pol = None
    if spec.get("rollout_as_checkpoint"):
        rollout_as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=str(spec["agent"]),
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=str(spec["rollout_as_checkpoint"]),
            extra_as_ckpts=list(spec.get("rollout_as_extra_checkpoints") or []) or None,
            top_k=int(spec.get("as_top_k", 24)),
            device=device,
            use_bf16=True,
            rank_mode=str(spec.get("rank_mode", "wp")),
            hybrid_bag_threshold=int(spec.get("hybrid_bag_threshold", 21)),
            tta_transpose=False,
            compile_models=bool(spec.get("compile", False)),
            num_threads=2,
        )

    cached_vleaf_pol = None
    if spec.get("cached_vleaf_checkpoint"):
        from zeroberry.models.vleaf import CachedVLeafEvaluator

        cached_vleaf_pol = CachedVLeafEvaluator.from_checkpoint(
            str(spec["cached_vleaf_checkpoint"]),
            ctx=ctx,
            base_as_ckpt=spec.get("cached_vleaf_base_as_checkpoint"),
            device=device,
            use_bf16=True,
            num_threads=2,
        )
    search_pol = None
    inferrer = None
    belief_pol = None
    prev_vec = None
    if bool(spec.get("use_search", True)):
        s_cfg = SearchConfig(
            prop_k=int(spec.get("as_top_k", 24)),
            search_m=int(spec.get("search_m", 10)),
            worlds_r1=int(spec.get("search_r1", 64)),
            halve_m2=int(spec.get("search_halve_m2", 4)),
            worlds_r2=int(spec.get("search_r2", 256)),
            halve_m3=int(spec.get("search_halve_m3", 0)),
            worlds_r3=int(spec.get("search_r3", 0)),
            leaf_mode=str(spec.get("search_leaf_mode", "as_full_ply2")),
            stage1_leaf_mode=str(spec.get("search_stage1_leaf_mode", "as_ply2_k1")),
            stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "")),
            leaf_fast_single=bool(spec.get("search_leaf_fast_single", False)),
            leaf_static_kv_cutoff=(
                None if spec.get("search_leaf_static_kv_cutoff") is None else int(spec["search_leaf_static_kv_cutoff"])
            ),
            s0_static_kv_cutoff=(
                None if spec.get("search_s0_static_kv_cutoff") is None else int(spec["search_s0_static_kv_cutoff"])
            ),
            leaf_static_kv_mode=str(spec.get("search_leaf_static_kv_mode", "streamed")),
            leaf_static_kv_min_bag=int(spec.get("search_leaf_static_kv_min_bag", 15)),
            use_leaf_for_rollout_policy=bool(spec.get("search_use_leaf_rollout", False)),
            late_use_root_q=bool(spec.get("search_late_use_root_q", False)),
            leaf_min_bag=int(spec.get("search_leaf_min_bag", 0)),
            rollout_as_min_bag=int(spec.get("search_rollout_as_min_bag", 0)),
            opp_as_k=int(spec.get("search_opp_as_k", 4)),
            late_bag_thresh=int(spec.get("search_late_bag", 7)),
            hybrid_bag_thresh=int(spec.get("search_hybrid_bag", 0)),
            late_worlds_cap=int(spec.get("search_late_worlds_cap", 0)),
            late_include_stick=bool(spec.get("search_late_include_stick", False)),
            late_diverse_peg_cands=bool(spec.get("search_late_diverse_peg", False)),
            late_peg_v2=bool(spec.get("search_late_peg_v2", False)),
            late_peg_all_legal=bool(spec.get("search_late_peg_all_legal", False)),
            late_peg_prop_k=int(spec.get("search_late_peg_prop_k", 0)),
            late_halve_m2=int(spec.get("search_late_halve_m2", 6)),
            late_worlds_r2=int(spec.get("search_late_worlds_r2", 256)),
            late_stage1_tau_wp=float(spec.get("search_late_stage1_tau_wp", 0.08)),
            late_search_m=int(spec.get("search_late_search_m", 0)),
            late_prior_tau_wp=float(spec.get("search_late_tau_wp", -1.0)),
            late_rollout_as_k=int(spec.get("search_late_rollout_as_k", 0)),
            prior_tau_wp=float(spec.get("search_tau_wp", 0.045)),
            calibrated_tau=tuple(spec["search_calibrated_tau"]) if spec.get("search_calibrated_tau") else None,
            tau_curve=tuple(spec["search_tau_curve"]) if spec.get("search_tau_curve") else None,
            early_exit_tau_mult=float(spec.get("search_early_exit_tau_mult", 0.0)),
            prune_tau_mult=float(spec.get("search_prune_tau_mult", 0.0)),
            q_early_exit_wp_gap=float(spec.get("search_q_early_gap", 0.0)),
            early_exit_wp_gap=float(spec.get("search_early_gap", 0.12)),
            prune_wp_gap=float(spec.get("search_prune_gap", 0.10)),
            adaptive_halve_z=float(spec.get("search_adaptive_halve_z", 2.5)),
            eoc_stop_eps=float(spec.get("search_eoc_stop_eps", 0.0)),
            eoc_chunk_worlds=int(spec.get("search_eoc_chunk_worlds", 96)),
            eoc_prune_cands=bool(spec.get("search_eoc_prune_cands", False)),
            late_eoc=bool(spec.get("search_late_eoc", False)),
            late_eoc_chunk_worlds=int(spec.get("search_late_eoc_chunk_worlds", 48)),
            late_s1_eoc=bool(spec.get("search_late_s1_eoc", False)),
            late_s1_eoc_chunk_worlds=int(spec.get("search_late_s1_eoc_chunk_worlds", 16)),
            use_endgame_solver=bool(spec.get("endgame_solver", True)),
            eg_backend=str(spec.get("eg_backend", "magpie")),
            blood_kwg_path=spec.get("blood_kwg_path"),
            blood_lib_path=spec.get("blood_lib_path"),
            blood_late_budget=int(spec.get("blood_late_budget", 0)),
            blood_late_s1_budget=int(spec.get("blood_late_s1_budget", 0)),
            blood_bag12_budget=int(spec.get("blood_bag12_budget", 0)),
            blood_late_line_cache=bool(spec.get("blood_late_line_cache", True)),
            blood_tt_bits=int(spec.get("blood_tt_bits", 15)),
            blood_peg_bag12=bool(spec.get("blood_peg_bag12", False)),
            blood_peg_budget=int(spec.get("blood_peg_budget", 256)),
            blood_peg_honest_opp_budget=int(spec.get("blood_peg_honest_opp_budget", 64)),
            blood_peg_eg0_checkpoint=spec.get("blood_peg_eg0_checkpoint"),
            bag2_honest_1tile=bool(spec.get("search_bag2_honest_1tile", spec.get("bag2_honest_1tile", False))),
            bag2_honest_opp_k=int(spec.get("search_bag2_honest_opp_k", 8)),
            bag2_honest_opp_budget=int(spec.get("search_bag2_honest_opp_budget", 2000)),
            inner_eg0_checkpoint=spec.get("inner_eg0_checkpoint"),
            inner_eg0_mode=str(spec.get("inner_eg0_mode", "1ply")),
            inner_eg0_proposer=str(spec.get("inner_eg0_proposer", "q")),
            inner_eg0_k=int(spec.get("inner_eg0_k", 8)),
            inner_eg0_refine_top_r=int(spec.get("inner_eg0_refine_top_r", 3)),
            inner_eg0_k_opp=int(spec.get("inner_eg0_k_opp", 8)),
            inner_eg0_c_budget=int(spec.get("inner_eg0_c_budget", 500)),
            inner_eg0_s23_only=bool(spec.get("inner_eg0_s23_only", False)),
            inner_eg0_max_bag=int(spec.get("inner_eg0_max_bag", 14)),
            eg_plies=int(spec.get("eg_plies", 0)),
            eg_soft_sec=float(spec.get("eg_soft_ms", 100.0)) / 1000.0,
            eg_hard_sec=float(spec.get("eg_hard_ms", 300.0)) / 1000.0,
            eg_movegen_budget=int(spec.get("eg_movegen_budget", 0)),
            eg_first_win=bool(spec.get("eg_first_win", False)),
            eg_close_fw_margin=int(spec.get("eg_close_fw_margin", 35)),
            eg_close_fw_exact_only=bool(spec.get("eg_close_fw_exact_only", False)),
            eg_margin=int(spec.get("eg_margin", 150)),
            late_eg_solve=bool(spec.get("search_late_eg_solve", True)),
            late_eg_max_bag=int(spec.get("search_late_eg_max_bag", 14)),
            late_eg_soft_sec=float(spec.get("search_late_eg_soft_ms", 25.0)) / 1000.0,
            late_eg_hard_sec=float(spec.get("search_late_eg_hard_ms", 80.0)) / 1000.0,
            late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 0)),
            late_s1_eg_movegen_budget=int(spec.get("search_late_s1_eg_movegen_budget", 0)),
            late_eg_retry=bool(spec.get("search_late_eg_retry", False)),
            late_s1_eg_retry=(
                None if spec.get("search_late_s1_eg_retry") is None else bool(spec.get("search_late_s1_eg_retry"))
            ),
            bag12_eg_retry=(
                None if spec.get("search_bag12_eg_retry") is None else bool(spec.get("search_bag12_eg_retry"))
            ),
            late_eg_no_trunc_fw=bool(spec.get("search_late_eg_no_trunc_fw", False)),
            bag12_eg_no_trunc_fw=(
                None if spec.get("search_bag12_eg_no_trunc_fw") is None else bool(spec.get("search_bag12_eg_no_trunc_fw"))
            ),
            late_eg_dual_fb=bool(spec.get("search_late_eg_dual_fb", False)),
            use_exact_bag1=bool(spec.get("search_exact_bag1", True)),
            bag1_m=int(spec.get("search_bag1_m", 12)),
            bag1_eg_soft_sec=float(spec.get("search_bag1_eg_soft_ms", 80.0)) / 1000.0,
            bag1_eg_hard_sec=float(spec.get("search_bag1_eg_hard_ms", 250.0)) / 1000.0,
            bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 0)),
            use_exact_bag2=bool(spec.get("search_exact_bag2", False)),
            bag2_m=int(spec.get("search_bag2_m", 14)),
            bag2_eg_soft_sec=float(spec.get("search_bag2_eg_soft_ms", 50.0)) / 1000.0,
            bag2_eg_hard_sec=float(spec.get("search_bag2_eg_hard_ms", 150.0)) / 1000.0,
            bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 0)),
            bag12_branch_and_bound=bool(
                spec.get("search_bag12_bnb", spec.get("search_bag12_branch_and_bound", True))
            ),
            bag12_interval_bnb=bool(spec.get("search_bag12_interval_bnb", False)),
            bag12_minimax_select=bool(spec.get("search_bag12_minimax_select", False)),
            bag12_escalate_budget=int(spec.get("search_bag12_escalate_budget", 0)),
            bag12_cand0_first=bool(spec.get("search_bag12_cand0_first", False)),
            infer_importance_weight=(
                False
                if (spec.get("belief_checkpoint") or str(spec.get("belief_mode", "neural")).lower() in ("lagged_bma", "logit_bma"))
                else bool(spec.get("search_infer_iw", False))
            ),
            infer_max_bag=(
                int(spec["belief_bma_max_bag"] if spec.get("belief_bma_max_bag") is not None else spec.get("belief_max_bag", 86))
                if str(spec.get("belief_mode", "neural")).lower() == "logit_bma"
                else (
                    int(spec.get("belief_max_bag", 86))
                    if (spec.get("belief_checkpoint") or str(spec.get("belief_mode", "neural")).lower() == "lagged_bma")
                    else int(spec.get("search_infer_max_bag", 86))
                )
            ),
            use_draw_cv=bool(spec.get("search_draw_cv", False)),
            num_threads=int(spec.get("search_threads", 2)),
            seed=20261212 + gpu_id * 997 + side_tag * 7919,
        )
        search_pol = OnlineASSearchPolicy(
            ctx=ctx,
            as_policy=as_pol,
            cfg=s_cfg,
            leaf_as_policy=leaf_as_pol,
            cached_vleaf=cached_vleaf_pol,
            rollout_as_policy=rollout_as_pol,
        )
        b_mode = str(spec.get("belief_mode", "neural")).lower()
        bma_max_bag_val = spec.get("belief_bma_max_bag")
        if bma_max_bag_val is None:
            bma_max_bag_val = spec.get("belief_max_bag", 86)
        if b_mode == "lagged_bma" and not spec.get("belief_checkpoint"):
            raise ValueError("belief_mode='lagged_bma' requires 'belief_checkpoint' in spec")
        if b_mode == "logit_bma":
            from zeroberry.rack_infer import build_bma_inferrer_from_cfg

            inferrer = build_bma_inferrer_from_cfg(
                ctx,
                as_pol.proposal_policy,
                spec,
                default_particles=128,
                num_threads=int(spec.get("search_threads", 2)),
            )
            prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        elif spec.get("belief_checkpoint"):
            from zeroberry.models.belief import NeuralRackBeliefPolicy

            neural_bel = NeuralRackBeliefPolicy.from_checkpoint(
                str(spec["belief_checkpoint"]),
                ctx=ctx,
                device=device,
                rerank_ckpt=spec.get("belief_rerank_checkpoint"),
                observer_q_ckpt=(
                    spec.get("belief_observer_q_ckpt") or spec.get("belief_observer_q")
                ),
                compile_observer=bool(spec.get("compile", False)),
                rerank_scale=float(spec.get("belief_rerank_scale", 1.0)),
                use_bf16=device.startswith("cuda"),
                num_samples=int(spec.get("belief_samples", 1024)),
                defensive_eps=float(spec.get("belief_eps", 0.15)),
                logit_scale=float(spec.get("belief_scale", 1.0)),
                max_bag=int(spec.get("belief_max_bag", 86)),
                min_bag=int(spec.get("belief_min_bag", 1)),
                num_threads=int(spec.get("search_threads", 2)),
                q_policy=as_pol.proposal_policy,
            )
            if b_mode == "lagged_bma":
                from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, build_bma_inferrer_from_cfg

                bma_inf = build_bma_inferrer_from_cfg(
                    ctx,
                    as_pol.proposal_policy,
                    spec,
                    default_particles=128,
                    num_threads=int(spec.get("search_threads", 2)),
                )
                belief_pol = ZeroPriorLaggedBMAPolicy(neural_bel, bma_inf)
            else:
                belief_pol = neural_bel
            prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        elif bool(spec.get("search_rack_infer", False)):
            inferrer = ZeroPriorRackInferrer(
                ctx=ctx,
                q_policy=as_pol.proposal_policy,
                as_policy=as_pol if bool(spec.get("search_infer_use_as", False)) else None,
                as_top_k=int(spec.get("search_infer_as_k", 12)),
                num_particles=int(spec.get("search_infer_particles", 64)),
                beta=float(spec.get("search_infer_beta", 25.0)),
                uniform_mix=float(spec.get("search_infer_mix", 0.20)),
                sequential=bool(spec.get("search_infer_seq", False)),
                num_threads=int(spec.get("search_threads", 2)),
            )
            prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    return as_pol, leaf_as_pol, rollout_as_pol, cached_vleaf_pol, search_pol, inferrer, belief_pol, prev_vec


def _worker_loop(cfg: dict[str, Any], task_q: mp.Queue, res_q: mp.Queue) -> None:
    import torch
    from zeroberry.rack_infer import extract_public_opp_move

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)

    peg_prefix_bag = int(cfg["peg_prefix_bag"])
    base_seed = int(cfg["base_seed"])

    try:
      with GameContext() as ctx:
        a_as, a_lf, a_ra, a_cv, a_srch, a_inf, a_bel, a_prev = _build_side(ctx, cfg["a_spec"], device, gpu_id, 0)
        b_as, b_lf, b_ra, b_cv, b_srch, b_inf, b_bel, b_prev = _build_side(ctx, cfg["b_spec"], device, gpu_id, 1)
        sides_as = [a_as, b_as]
        sides_lf = [a_lf, b_lf]
        sides_ra = [a_ra, b_ra]
        sides_cv = [a_cv, b_cv]
        sides_srch = [a_srch, b_srch]
        sides_inf = [a_inf, b_inf]
        sides_bel = [a_bel, b_bel]
        sides_prev = [a_prev, b_prev]
        live1 = np.array([True], dtype=np.bool_)

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                while True:
                    p_idx = task_q.get()
                    if p_idx is None:
                        break
                    seed = base_seed + int(p_idx)
                    game_wins = []
                    game_spreads = []
                    a_lat_p: list[float] = []
                    b_lat_p: list[float] = []
                    bag0_l_p: list[int] = []
                    bag0_w_p: list[float] = []

                    for start_seat in (0, 1):
                        vec.reset_paired(
                            np.array([seed], dtype=np.uint64),
                            np.array([start_seat], dtype=np.int32),
                        )
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ply = 0
                        seen_bag0 = False
                        game_bag0_lead: int | None = None
                        has_prev = [False, False]
                        last_pub = [None, None]
                        last_board = [None, None]
                        last_score = [0, 0]
                        last_spread = [0, 0]
                        prev_post = [None, None]
                        prev_unseen = [None, None]
                        hist_trackers = [None, None]
                        for s_i in (0, 1):
                            if sides_bel[s_i] is not None:
                                from zeroberry.models.belief import PublicHistoryTracker

                                if hasattr(sides_bel[s_i], "reset"):
                                    sides_bel[s_i].reset()
                                hist_trackers[s_i] = PublicHistoryTracker(
                                    hist_len=int(sides_bel[s_i].model.config.hist_len)
                                )

                        while not bool(obs.game_over[0]):
                            mover = int(obs.player_on_turn[0])  # 0 = Agent A, 1 = Agent B
                            opp = 1 - mover
                            bag_sz = int(obs.bag_size[0])
                            if not seen_bag0 and bag_sz == 0:
                                seen_bag0 = True
                                cur_my = int(obs.my_score[0])
                                cur_opp = int(obs.opp_score[0])
                                game_bag0_lead = (cur_my - cur_opp) if mover == 0 else (cur_opp - cur_my)

                            lo = int(csr.move_offsets[0])
                            board_before = obs.board_tiles[0].copy()
                            spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                            in_prefix = peg_prefix_bag > 0 and bag_sz > peg_prefix_bag

                            t0 = time.perf_counter()
                            if in_prefix:
                                acts = a_as(obs, csr, live1)
                                move_local = int(acts[0])
                            elif sides_srch[mover] is not None:
                                # Shared mirrored seed across start_seat/mover for variance reduction (Fable Eff #2)
                                det_s = _derived_seed("h2h_search", seed, ply)
                                opp_post = None
                                if (
                                    sides_bel[mover] is not None
                                    and sides_prev[mover] is not None
                                    and has_prev[mover]
                                    and last_pub[mover] is not None
                                    and last_board[mover] is not None
                                    and hist_trackers[mover] is not None
                                    and int(sides_bel[mover].min_bag) <= bag_sz <= int(sides_bel[mover].max_bag)
                                ):
                                    inf_s = _derived_seed("h2h_belief", seed, ply)
                                    opp_post = sides_bel[mover].infer(
                                        obs,
                                        sides_prev[mover],
                                        last_board[mover],
                                        last_pub[mover],
                                        last_score[mover],
                                        hist_trackers[mover].copy_array(),
                                        np.random.default_rng(inf_s),
                                    )
                                elif (
                                    sides_inf[mover] is not None
                                    and sides_prev[mover] is not None
                                    and has_prev[mover]
                                    and last_pub[mover] is not None
                                    and 1 <= bag_sz <= int(sides_srch[mover].cfg.infer_max_bag)
                                ):
                                    inf_s = _derived_seed("h2h_infer", seed, ply)
                                    from zeroberry.rack_infer import ZeroPriorLogitBMAInferrer

                                    if isinstance(sides_inf[mover], ZeroPriorLogitBMAInferrer):
                                        opp_post = sides_inf[mover].infer(
                                            sides_prev[mover],
                                            last_pub[mover],
                                            obs.unseen_counts[0],
                                            bag_sz,
                                            np.random.default_rng(inf_s),
                                        )
                                    else:
                                        opp_post = sides_inf[mover].infer(
                                            sides_prev[mover],
                                            last_pub[mover],
                                            obs.unseen_counts[0],
                                            bag_sz,
                                            np.random.default_rng(inf_s),
                                            prev_posterior=prev_post[mover],
                                            prev_unseen=prev_unseen[mover],
                                        )
                                    prev_post[mover] = opp_post
                                    prev_unseen[mover] = (
                                        obs.unseen_counts[0].copy() if opp_post is not None else None
                                    )
                                move_local = sides_srch[mover].choose_move(
                                    vec, obs, csr, det_seed=det_s, opp_posterior=opp_post
                                )
                                has_prev[mover] = False
                                last_pub[mover] = None
                            else:
                                acts = sides_as[mover](obs, csr, live1)
                                move_local = int(acts[0])
                            dt_ms = (time.perf_counter() - t0) * 1000.0

                            if not in_prefix:
                                if mover == 0:
                                    a_lat_p.append(dt_ms)
                                else:
                                    b_lat_p.append(dt_ms)

                            move_idx = lo + move_local
                            if int(csr.move_type[move_idx]) == 1:
                                prev_post[mover] = None
                                prev_unseen[mover] = None

                            if (sides_inf[opp] is not None or sides_bel[opp] is not None) and sides_prev[opp] is not None:
                                sides_prev[opp].copy_slot_from(vec, 0, 0)
                                last_board[opp] = board_before.copy()
                                last_pub[opp] = extract_public_opp_move(
                                    board_before, bag_sz, csr, move_idx
                                )
                                last_score[opp] = int(csr.score[move_idx])
                                last_spread[opp] = spread_before
                                has_prev[opp] = True

                            obs, csr = vec.step_obs_gen_csr(
                                np.array([move_local], dtype=np.int32),
                                sort_moves=False,
                                sort_by_equity=False,
                            )
                            if hist_trackers[opp] is not None and last_pub[opp] is not None:
                                mt_o = int(last_pub[opp].move_type)
                                opp_rs_o = int(obs.opp_rack_size[0])
                                if mt_o == 0:
                                    dr_o = min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played))
                                    kk_o = max(0, opp_rs_o - dr_o)
                                elif mt_o == 1:
                                    kk_o = max(0, 7 - int(last_pub[opp].tiles_played))
                                else:
                                    kk_o = opp_rs_o
                                hist_trackers[opp].push(
                                    last_pub[opp], last_score[opp], last_spread[opp], kk_o
                                )
                            ply += 1

                        s0, s1 = vec.get_scores()
                        sp = int(s0[0]) - int(s1[0])
                        w = 1.0 if sp > 0 else (0.5 if sp == 0 else 0.0)
                        if game_bag0_lead is not None:
                            bag0_l_p.append(game_bag0_lead)
                            bag0_w_p.append(w)
                        game_wins.append(w)
                        game_spreads.append(float(sp))

                    res_q.put(
                        {
                            "worker_id": int(cfg.get("worker_id", -1)),
                            "pair_idx": int(p_idx),
                            "seed": int(seed),
                            "pair_win": 0.5 * sum(game_wins),
                            "pair_spread": 0.5 * sum(game_spreads),
                            "game_wins": game_wins,
                            "game_spreads": game_spreads,
                            "a_lat_ms": a_lat_p,
                            "b_lat_ms": b_lat_p,
                            "bag0_leads": bag0_l_p,
                            "bag0_wins": bag0_w_p,
                        }
                    )
        finally:
            for x in (*sides_bel, *sides_inf, *sides_prev, *sides_srch, *sides_cv, *sides_ra, *sides_lf, *sides_as):
                if x is not None:
                    x.close()
    except BaseException as exc:
        import traceback
        res_q.put({"kind": "error", "error": traceback.format_exc()})
        raise


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fast paired H2H evaluator for two ZeroBerry search configs.")
    p.add_argument("--a-json", required=True, help="JSON string or path to JSON config for Agent A (challenger).")
    p.add_argument("--b-json", required=True, help="JSON string or path to JSON config for Agent B (baseline).")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--pair-offset", type=int, default=0)
    p.add_argument("--pairs", type=int, default=1024)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--peg-prefix-bag", type=int, default=0, help="If >0 (e.g. 7), share fast AS prefix until bag <= K.")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    # Strict split-range validation (Astra A13)
    if args.pairs <= 0:
        p.error("--pairs must be > 0")
    if args.pair_offset < 0:
        p.error("--pair-offset must be >= 0")
    base_seed = TEST_SEED if args.split == "test" else VAL_SEED
    if args.split == "test" and (base_seed + args.pair_offset + args.pairs > VAL_SEED):
        p.error("TEST split seed range would collide with VAL_SEED!")
    if args.split == "val" and (base_seed + args.pair_offset + args.pairs > 1_000_000):
        p.error("VAL split seed range would collide with TRAIN seeds (>= 1_000_000)!")

    def _load_spec(s: str) -> dict[str, Any]:
        if s.lstrip().startswith("{"):
            return json.loads(s)
        pth = Path(s)
        if pth.exists():
            return json.loads(pth.read_text())
        return json.loads(s)

    a_spec = _load_spec(args.a_json)
    b_spec = _load_spec(args.b_json)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpu_ids:
        p.error("--gpus must be non-empty")

    n_workers = min(int(args.workers), int(args.pairs))
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()

    for i in range(int(args.pairs)):
        task_q.put(int(args.pair_offset) + i)
    for _ in range(n_workers):
        task_q.put(None)

    sidecar_f = None
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sidecar_p = out_p.with_suffix(".pairs.jsonl")
        sidecar_f = sidecar_p.open("w", encoding="utf-8")

    t0 = time.perf_counter()
    procs = []
    for w in range(n_workers):
        w_cfg = {
            "worker_id": int(w),
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "a_spec": a_spec,
            "b_spec": b_spec,
            "base_seed": base_seed,
            "peg_prefix_bag": int(args.peg_prefix_bag),
        }
        pr = ctx_mp.Process(target=_worker_loop, args=(w_cfg, task_q, res_q))
        pr.start()
        procs.append(pr)

    pair_wins_list: list[float] = []
    pair_spreads_list: list[float] = []
    a_lat_list: list[float] = []
    b_lat_list: list[float] = []
    a_lat_warm: list[float] = []
    b_lat_warm: list[float] = []
    a_pg_warm: list[float] = []
    b_pg_warm: list[float] = []
    seen_workers: set[int] = set()
    b0_l_list: list[float] = []
    b0_w_list: list[float] = []
    import queue as _queue

    failed = False
    try:
        done_i = 0
        while done_i < int(args.pairs):
            try:
                r = res_q.get(timeout=5.0)
            except _queue.Empty:
                dead = [pr for pr in procs if (not pr.is_alive()) and (pr.exitcode not in (0, None))]
                if dead:
                    raise RuntimeError(f"Worker process died unexpectedly (exitcode={dead[0].exitcode})")
                continue
            if r.get("kind") == "error":
                raise RuntimeError(f"Worker crashed:\n{r['error']}")
            done_i += 1
            pair_wins_list.append(float(r["pair_win"]))
            pair_spreads_list.append(float(r["pair_spread"]))
            a_lat_list.extend(r["a_lat_ms"])
            b_lat_list.extend(r["b_lat_ms"])
            wid = int(r.get("worker_id", -1))
            if wid in seen_workers:
                a_lat_warm.extend(r["a_lat_ms"])
                b_lat_warm.extend(r["b_lat_ms"])
                a_pg_warm.append(0.5 * float(sum(r["a_lat_ms"])) / 1000.0)
                b_pg_warm.append(0.5 * float(sum(r["b_lat_ms"])) / 1000.0)
            else:
                seen_workers.add(wid)
            b0_l_list.extend(r["bag0_leads"])
            b0_w_list.extend(r["bag0_wins"])
            if sidecar_f is not None:
                rec = {
                    "pair_idx": r["pair_idx"],
                    "seed": r["seed"],
                    "pair_win": r["pair_win"],
                    "pair_spread": r["pair_spread"],
                    "game_wins": r["game_wins"],
                    "game_spreads": r["game_spreads"],
                    "a_sec": round(0.5 * float(sum(r["a_lat_ms"])) / 1000.0, 3),
                    "b_sec": round(0.5 * float(sum(r["b_lat_ms"])) / 1000.0, 3),
                }
                sidecar_f.write(json.dumps(rec) + "\n")
                if done_i % 32 == 0:
                    sidecar_f.flush()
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
    elapsed = time.perf_counter() - t0

    pw = np.asarray(pair_wins_list, dtype=np.float64)
    ps = np.asarray(pair_spreads_list, dtype=np.float64)
    a_lat = np.asarray(a_lat_list, dtype=np.float64)
    b_lat = np.asarray(b_lat_list, dtype=np.float64)
    b0_l = np.asarray(b0_l_list, dtype=np.float64)

    n_p = int(pw.size)
    wr = float(pw.mean())
    wr_se = float(pw.std(ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
    wr_z = (wr - 0.5) / wr_se if wr_se > 0 else 0.0
    sp = float(ps.mean())
    sp_se = float(ps.std(ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
    sp_z = sp / sp_se if sp_se > 0 else 0.0

    summary = {
        "split": args.split,
        "base_seed": int(base_seed),
        "pair_offset": int(args.pair_offset),
        "pairs": n_p,
        "games": 2 * n_p,
        "peg_prefix_bag": int(args.peg_prefix_bag),
        "elapsed_sec": round(elapsed, 2),
        "win_rate": wr,
        "win_rate_ci95": 1.96 * wr_se,
        "win_rate_z": wr_z,
        "spread": sp,
        "spread_ci95": 1.96 * sp_se,
        "spread_z": sp_z,
        "a_ms_p50": float(np.median(a_lat)) if a_lat.size else 0.0,
        "a_ms_mean": float(a_lat.mean()) if a_lat.size else 0.0,
        "a_ms_p95": float(np.percentile(a_lat, 95)) if a_lat.size else 0.0,
        "b_ms_p50": float(np.median(b_lat)) if b_lat.size else 0.0,
        "b_ms_mean": float(b_lat.mean()) if b_lat.size else 0.0,
        "b_ms_p95": float(np.percentile(b_lat, 95)) if b_lat.size else 0.0,
        "a_ms_mean_warm": float(np.mean(a_lat_warm)) if a_lat_warm else 0.0,
        "b_ms_mean_warm": float(np.mean(b_lat_warm)) if b_lat_warm else 0.0,
        "a_sec_per_game_warm": float(np.mean(a_pg_warm)) if a_pg_warm else 0.0,
        "b_sec_per_game_warm": float(np.mean(b_pg_warm)) if b_pg_warm else 0.0,
        "speedup_warm": (
            round(float(np.mean(b_pg_warm)) / max(1e-9, float(np.mean(a_pg_warm))), 3)
            if (a_pg_warm and b_pg_warm) else 0.0
        ),
        "bag0_mean_lead": float(b0_l.mean()) if b0_l.size else 0.0,
        "bag0_lead_frac": (
            float((b0_l > 0).mean() + 0.5 * (b0_l == 0).mean()) if b0_l.size else None
        ),
        "a_spec": a_spec,
        "b_spec": b_spec,
    }
    print(
        f"H2H A vs B ({n_p}p = {2*n_p}g, peg_prefix={args.peg_prefix_bag}, {elapsed:.1f}s): "
        f"WR={wr*100:.2f}% +/- {1.96*wr_se*100:.2f}% (z={wr_z:+.2f}), "
        f"Spread={sp:+.2f} +/- {1.96*sp_se:.2f} (z={sp_z:+.2f}) | "
        f"lat A={summary['a_ms_p50']:.0f}/{summary['a_ms_mean']:.0f}ms (warm {summary['a_sec_per_game_warm']:.2f}s/g) vs "
        f"B={summary['b_ms_p50']:.0f}/{summary['b_ms_mean']:.0f}ms (warm {summary['b_sec_per_game_warm']:.2f}s/g, {summary['speedup_warm']:.2f}x) | "
        f"bag0_lead={summary['bag0_mean_lead']:+.2f}",
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
