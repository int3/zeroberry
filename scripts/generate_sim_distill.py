#!/usr/bin/env python3
"""Generate zero-prior 2-ply CRN multi-move distillation shards on GPU+C."""

from __future__ import annotations

import argparse
from pathlib import Path

from zeroberry.crn_sim import CRN2PlyEvaluator
from zeroberry.distill import generate_sim_distill_data
from zeroberry.env import GameContext
from zeroberry.eval import train_seed_for
from zeroberry.models.policy import NeuralQPolicy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate 2-ply CRN multi-move distillation shards.")
    p.add_argument("--checkpoint", required=True, help="Zero-prior Q checkpoint for 2-ply CRN.")
    p.add_argument("--as-checkpoint", default=None, help="Optional ZeroBerry-AS checkpoint for double-estimator AS ply-2/4 leaf & broad root proposals.")
    p.add_argument("--as-extra-checkpoints", nargs="*", default=[], help="Optional extra ZeroBerry-AS checkpoints to ensemble at root & leaf (Born-Again distillation).")
    p.add_argument("--as-prop-k", type=int, default=48, help="Q proposal width scored by AS in candidate-mode=as_broad.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--states", type=int, default=100_000, help="Target labeled states.")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--num-worlds", type=int, default=8)
    p.add_argument("--sim-batch-size", type=int, default=1024)
    p.add_argument("--parent-batch-size", type=int, default=64)
    p.add_argument("--num-threads", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=50_000)
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="hybrid")
    p.add_argument("--hybrid-bag-threshold", type=int, default=21)
    p.add_argument("--actor-top-k", type=int, default=4)
    p.add_argument("--actor-top-k-prob", type=float, default=0.20)
    p.add_argument("--actor-eps", type=float, default=0.02)
    p.add_argument("--actor-exch-boost", type=float, default=0.35)
    p.add_argument("--actor-open-plies", type=int, default=1)
    p.add_argument("--p-midgame", type=float, default=0.25)
    p.add_argument("--p-endgame", type=float, default=0.75)
    p.add_argument("--p-bag0", type=float, default=None, help="Optional separate sampling probability for bag==0 states.")
    p.add_argument("--endgame-bag-thresh", type=int, default=10)
    p.add_argument("--endgame-4ply-bag-thresh", type=int, default=-1, help="Extend CRN rollouts to 4 plies whenever root bag_size <= this threshold (e.g. 7).")
    p.add_argument("--midgame-plies", type=int, choices=[2, 4, 6], default=2, help="Midgame CRN rollout depth (2, 4, or 6 plies).")
    p.add_argument("--late-terminal-bag-thresh", type=int, default=-1, help="Roll out to terminal + exact bag==0 minimax EG solve whenever root bag_size <= this threshold (e.g. 12).")
    p.add_argument("--late-num-worlds", type=int, default=0, help="If >0, cap CRN worlds R on late-terminal states (1 <= bag <= late_terminal_bag_thresh).")
    p.add_argument("--late-max-plies", type=int, default=20)
    p.add_argument("--no-late-eg-solve", action="store_true", help="Disable exact minimax bag==0 endgame solving inside late-terminal CRN rollouts.")
    p.add_argument("--late-eg-soft-ms", type=float, default=10.0)
    p.add_argument("--late-eg-hard-ms", type=float, default=25.0)
    p.add_argument("--peg-diverse-bag-thresh", type=int, default=-1, help="Include per-tiles_played diverse PEG candidates (PASS + 1..7 tiles) whenever bag_size <= this threshold (e.g. 7).")
    p.add_argument("--rollout-as-k", type=int, default=0, help="If >0, use AS top-K (fast_single) for all internal rollout steps (midgame stepping plies and late-terminal rollouts) instead of Q.")
    p.add_argument("--actor-follow-teacher-prob", type=float, default=0.0, help="Probability that the parent actor plays the deep CRN teacher move on sampled turns (search-guided self-play).")
    p.add_argument("--preserve-opp-leave", action="store_true", help="Offline self-play only: preserve opponent's real kept leave during CRN resampling (only resample random refill + bag).")
    p.add_argument("--candidate-mode", choices=["neural_topk", "neural_plus_explore", "legacy_reserved", "as_broad"], default="neural_plus_explore", help="Root candidate selection mode (default: neural_plus_explore).")
    p.add_argument("--log-every", type=int, default=5_000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) for faster GPU inference.")
    p.add_argument("--chunk-size", type=int, default=262144, help="Max CSR moves per Q-head chunk.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = train_seed_for(args.gen, args.worker)
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        # Clean greedy evaluator policy for inside the 2-ply CRN rollouts
        sim_pol = NeuralQPolicy.from_checkpoint(
            args.checkpoint,
            ctx=ctx,
            device=args.device,
            use_bf16=not args.no_bf16,
            rank_mode=args.rank_mode,
            hybrid_bag_threshold=args.hybrid_bag_threshold,
            seed=seed + 11,
            chunk_size=args.chunk_size,
            compile_model=args.compile,
        )
        # Mildly exploratory actor policy sharing the same GPU model for diverse state visitation
        actor_pol = NeuralQPolicy(
            model=sim_pol.model,
            device=args.device,
            use_bf16=not args.no_bf16,
            rank_mode=args.rank_mode,
            hybrid_bag_threshold=args.hybrid_bag_threshold,
            top_k=args.actor_top_k,
            top_k_prob=args.actor_top_k_prob,
            epsilon=args.actor_eps,
            exchange_boost=args.actor_exch_boost,
            random_opening_plies=args.actor_open_plies,
            seed=seed + 29,
            chunk_size=args.chunk_size,
            compile_model=False,
        )
        if args.compile:
            actor_pol._encode_fn = sim_pol._encode_fn
            actor_pol._score_chunk_fn = sim_pol._score_chunk_fn

        as_leaf_pol = None
        if args.as_checkpoint is not None:
            import torch
            from zeroberry.models.afterstate import (
                AfterStateRerankerPolicy,
                AfterstateModelConfig,
                ZeroBerryASNet,
            )
            from zeroberry.models.qnet import encode_bonus_types

            def _load_as(ckpt_path: str) -> ZeroBerryASNet:
                pl = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                cfg_i = AfterstateModelConfig.from_dict(pl["model_config"])
                m_i = ZeroBerryASNet(
                    config=cfg_i,
                    bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
                    tile_counts=ctx.tile_counts,
                    tile_scores=ctx.tile_scores,
                )
                m_i.load_state_dict(pl["model_state_dict"])
                return m_i

            as_model = _load_as(args.as_checkpoint)
            extra_as_models = [_load_as(p) for p in (args.as_extra_checkpoints or [])]
            as_leaf_pol = AfterStateRerankerPolicy(
                ctx=ctx,
                proposal_policy=sim_pol,
                as_model=as_model,
                extra_as_models=extra_as_models,
                top_k=max(args.top_k, args.as_prop_k),
                num_threads=args.num_threads,
                device=args.device,
                use_bf16=not args.no_bf16,
                rank_mode=args.rank_mode,
                hybrid_bag_threshold=args.hybrid_bag_threshold,
                seed=seed + 71,
                as_batch_size=2048,
                compile_as=args.compile,
            )
        try:
            with CRN2PlyEvaluator(
                ctx=ctx,
                policy=sim_pol,
                top_k=args.top_k,
                num_worlds=args.num_worlds,
                sim_batch_size=args.sim_batch_size,
                num_threads=args.num_threads,
                seed=seed + 47,
                candidate_mode=args.candidate_mode,
                endgame_4ply_bag_thresh=args.endgame_4ply_bag_thresh,
                midgame_plies=args.midgame_plies,
                late_terminal_bag_thresh=args.late_terminal_bag_thresh,
                late_num_worlds=args.late_num_worlds,
                late_max_plies=args.late_max_plies,
                late_eg_solve=not args.no_late_eg_solve,
                late_eg_soft_sec=args.late_eg_soft_ms / 1000.0,
                late_eg_hard_sec=args.late_eg_hard_ms / 1000.0,
                peg_diverse_bag_thresh=args.peg_diverse_bag_thresh,
                rollout_as_k=args.rollout_as_k,
                preserve_opp_leave=args.preserve_opp_leave,
                as_leaf_policy=as_leaf_pol,
                as_prop_k=args.as_prop_k,
            ) as crn_eval:
                summary = generate_sim_distill_data(
                    ctx=ctx,
                    actor_policy=actor_pol,
                    crn_eval=crn_eval,
                    out_dir=Path(args.out_dir),
                    target_states=args.states,
                    gen=args.gen,
                    worker=args.worker,
                    parent_batch_size=args.parent_batch_size,
                    num_threads=args.num_threads,
                    shard_size=args.shard_size,
                    p_sample_midgame=args.p_midgame,
                    p_sample_endgame=args.p_endgame,
                    p_sample_bag0=args.p_bag0,
                    endgame_bag_thresh=args.endgame_bag_thresh,
                    actor_follow_teacher_prob=args.actor_follow_teacher_prob,
                    log_every_states=args.log_every,
                )
        finally:
            if as_leaf_pol is not None:
                as_leaf_pol.close()
    print(
        f"Done: {summary.num_states:,} states ({summary.states_per_sec:.1f} states/s, "
        f"bag<=7={summary.frac_bag_le7*100:.1f}%, bag==0={summary.frac_bag_eq0*100:.1f}%, "
        f"top1_flip={summary.top1_changed_rate*100:.1f}%, avg_gain={summary.mean_top1_gain_pts:+.2f} pts) "
        f"in {summary.elapsed_sec/60:.1f} min -> {len(summary.shard_paths)} shards.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
