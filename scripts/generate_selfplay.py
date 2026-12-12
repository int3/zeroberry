#!/usr/bin/env python3
"""Generate sharded self-play replay datasets (Gen 0 Greedy+exploration or Gen k NeuralQPolicy)."""

from __future__ import annotations

import argparse
from pathlib import Path

from zeroberry.env import GameContext
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.replay import generate_selfplay_data, make_greedy_exploration_policy


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate compact Rung-2-ready self-play replay shards.")
    p.add_argument("--gen", type=int, required=True, help="Generation index (0 = Greedy+exploration)")
    p.add_argument("--worker", type=int, default=0, help="Disjoint worker ID for train_seed_for")
    p.add_argument("--num-games", type=int, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint for neural self-play (gen >= 1)")
    p.add_argument("--samples-per-game", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=250_000)
    p.add_argument("--epsilon", type=float, default=0.08)
    p.add_argument("--exchange-boost", type=float, default=0.25)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--wp-margin", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-k-prob", type=float, default=0.0)
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="wp")
    p.add_argument("--hybrid-bag-threshold", type=int, default=21)
    p.add_argument("--random-opening-plies", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--endgame-solver", action="store_true", help="Solve bag==0 turns with pure-rules MAGPIE endgame solver.")
    p.add_argument("--eg-soft-ms", type=float, default=15.0)
    p.add_argument("--eg-hard-ms", type=float, default=40.0)
    p.add_argument("--eg-exact-spread", action="store_true", help="Solve exact spread instead of first_win window.")
    p.add_argument("--eg-margin", type=int, default=100)
    p.add_argument("--log-every", type=int, default=50_000)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        if args.checkpoint is None:
            policy_fn = make_greedy_exploration_policy(
                epsilon=args.epsilon,
                exchange_boost=args.exchange_boost,
                random_opening_plies=args.random_opening_plies,
                seed=args.gen * 10000 + args.worker + 17,
            )
            label = f"Greedy+explore(eps={args.epsilon}, exch_boost={args.exchange_boost}, open={args.random_opening_plies})"
        else:
            policy_fn = NeuralQPolicy.from_checkpoint(
                args.checkpoint,
                ctx=ctx,
                device=args.device,
                use_bf16=not args.no_bf16,
                temperature=args.temperature,
                wp_margin=args.wp_margin,
                top_k=args.top_k,
                top_k_prob=args.top_k_prob,
                rank_mode=args.rank_mode,
                hybrid_bag_threshold=args.hybrid_bag_threshold,
                epsilon=args.epsilon,
                exchange_boost=args.exchange_boost,
                random_opening_plies=args.random_opening_plies,
                seed=args.gen * 10000 + args.worker + 17,
                compile_model=args.compile,
            )
            label = (
                f"Neural({args.checkpoint.name}, mode={args.rank_mode}, temp={args.temperature}, "
                f"margin={args.wp_margin}, topk={args.top_k}@{args.top_k_prob}, "
                f"eps={args.epsilon}, exch_boost={args.exchange_boost}, open={args.random_opening_plies})"
            )

        print(f"[selfplay] gen={args.gen} worker={args.worker} games={args.num_games:,} policy={label}", flush=True)
        summary = generate_selfplay_data(
            ctx=ctx,
            policy_fn=policy_fn,
            out_dir=args.out_dir,
            num_games=args.num_games,
            gen=args.gen,
            worker=args.worker,
            samples_per_game=args.samples_per_game,
            batch_size=args.batch_size,
            num_threads=args.num_threads,
            shard_size=args.shard_size,
            log_every_games=args.log_every,
            use_endgame_solver=args.endgame_solver,
            eg_soft_sec=args.eg_soft_ms / 1000.0,
            eg_hard_sec=args.eg_hard_ms / 1000.0,
            eg_first_win=not args.eg_exact_spread,
            eg_margin=args.eg_margin,
        )
        print(
            f"[selfplay] Done: {summary.num_games:,} games -> {summary.num_samples:,} samples "
            f"in {summary.elapsed_sec:.1f}s ({summary.games_per_sec:,.1f} games/s, "
            f"{summary.turns_per_sec:,.0f} turns/s) | "
            f"exch={summary.exchange_rate * 100:.2f}% bingo={summary.bingo_rate * 100:.2f}% "
            f"mean_score={summary.mean_score:.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
