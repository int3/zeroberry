#!/usr/bin/env python3
"""Train a Rung 1 Q(s, a) model on replay shards, run end-of-gen eval, and log to runs/."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from zeroberry.env import GameContext
from zeroberry.eval import (
    VAL_SEED,
    Policy,
    evaluate_python_policy_paired_csr,
    evaluate_python_vs_python_paired_csr,
    get_eval_split_config,
)
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig
from zeroberry.train import TrainConfig, append_run_index, git_short_sha, train_qnet


def _expand_shards(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            paths.extend(sorted(str(x) for x in p.glob("*.npz")))
        else:
            matches = sorted(glob.glob(pat))
            paths.extend(matches)
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for x in paths:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Rung 1 Q(s, a) crossword model.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--rung", type=int, default=1)
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--parent-run", default=None)
    p.add_argument("--shards", nargs="+", required=True, help="Shard directories or .npz globs.")
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--prev-checkpoint", default=None, help="Previous gen ckpt for vs_prev eval.")
    p.add_argument("--max-samples", type=int, default=None)

    # Model hyperparameters
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=576)
    p.add_argument("--residual-spread", action="store_true")
    p.add_argument("--spatial-aux", action="store_true")
    p.add_argument("--opp-reply-aux", action="store_true")
    p.add_argument("--opp-reply-target-ratio", type=float, default=0.15)
    p.add_argument("--transpose-aug", action="store_true")
    p.add_argument("--tta-transpose", action="store_true")
    p.add_argument("--hybrid-bag-threshold", type=int, default=7)
    p.add_argument("--aux-target-ratio", type=float, default=0.15)
    p.add_argument("--aux-balance-every", type=int, default=100)

    # Training hyperparameters
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--spread-weight", type=float, default=0.25)
    p.add_argument("--spread-beta", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="wp")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-val-pairs", type=int, default=500)
    p.add_argument("--final-eval-split", choices=["none", "screen", "confirm"], default="screen")
    p.add_argument("--final-eval-pairs", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=20)
    p.add_argument("--status", default="complete")
    p.add_argument("--takeaway", default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shards = _expand_shards(args.shards)
    if not shards:
        raise SystemExit(f"No .npz shards found matching {args.shards}")

    mcfg = ModelConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        residual_spread=args.residual_spread,
        use_spatial_aux=args.spatial_aux,
        use_opp_reply_aux=args.opp_reply_aux,
    )
    tcfg = TrainConfig(
        run_id=args.run_id,
        rung=args.rung,
        gen=args.gen,
        parent_run=args.parent_run,
        shard_paths=tuple(shards),
        init_checkpoint=args.init_checkpoint,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        spread_weight=args.spread_weight,
        spread_beta=args.spread_beta,
        ema_decay=args.ema_decay,
        transpose_aug=args.transpose_aug,
        use_spatial_aux=args.spatial_aux,
        use_opp_reply_aux=args.opp_reply_aux,
        opp_reply_target_ratio=args.opp_reply_target_ratio,
        aux_target_ratio=args.aux_target_ratio,
        aux_balance_every=args.aux_balance_every,
        rank_mode=args.rank_mode,
        hybrid_bag_threshold=args.hybrid_bag_threshold,
        tta_transpose_eval=args.tta_transpose,
        use_bf16=not args.no_bf16,
        use_compile=not args.no_compile,
        seed=args.seed,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_val_pairs=args.eval_val_pairs,
        eval_batch_size=args.eval_batch_size,
        eval_num_threads=args.num_threads,
        use_wandb=not args.no_wandb,
        wandb_tags=(
            (f"rung{args.rung}",)
            + (("spatial_aux",) if args.spatial_aux else ())
            + (("opp_reply_aux",) if args.opp_reply_aux else ())
            + (("transpose_aug",) if args.transpose_aug else ())
        ),
        device=args.device,
    )

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        res = train_qnet(tcfg, model_cfg=mcfg, ctx=ctx)

        if args.final_eval_split != "none":
            eval_ckpt = res.best_ckpt if res.best_ckpt.exists() else res.final_ckpt
            master_seed, def_pairs = get_eval_split_config(args.final_eval_split)
            pairs = int(args.final_eval_pairs) if args.final_eval_pairs is not None else def_pairs
            split_label = (
                args.final_eval_split
                if args.final_eval_pairs is None
                else f"{args.final_eval_split}_custom_{pairs}"
            )
            pol = NeuralQPolicy.from_checkpoint(
                eval_ckpt,
                ctx=ctx,
                device=args.device,
                use_bf16=not args.no_bf16,
                rank_mode=args.rank_mode,
                hybrid_bag_threshold=args.hybrid_bag_threshold,
                tta_transpose=args.tta_transpose,
                seed=args.seed + 999,
            )
            r_g = evaluate_python_policy_paired_csr(
                ctx,
                pol,
                opponent_policy=Policy.GREEDY,
                num_pairs=pairs,
                master_seed=master_seed,
                batch_size=args.eval_batch_size,
                num_threads=args.num_threads,
                include_diagnostics=False,
                sort_by_equity=False,
                sort_moves=False,
            )
            r_h = evaluate_python_policy_paired_csr(
                ctx,
                pol,
                opponent_policy=Policy.HASTY,
                num_pairs=pairs,
                master_seed=master_seed,
                batch_size=args.eval_batch_size,
                num_threads=args.num_threads,
                include_diagnostics=False,
                sort_by_equity=False,
                sort_moves=False,
            )
            print(r_g.format_summary(f"{args.run_id} vs greedy"), flush=True)
            print(r_h.format_summary(f"{args.run_id} vs hasty"), flush=True)

            try:
                ckpt_rel = str(eval_ckpt.resolve().relative_to(Path(__file__).resolve().parent.parent))
            except ValueError:
                ckpt_rel = str(eval_ckpt)
            eval_payload: dict = {
                "run_id": args.run_id,
                "checkpoint": ckpt_rel,
                "git_sha": git_short_sha(),
                "lexicon": "NWL23",
                "hasty_config": "classic_klv2_no_pat_no_pegadjust",
                "rank_mode": args.rank_mode,
                "hybrid_bag_threshold": args.hybrid_bag_threshold,
                "tta_transpose": bool(args.tta_transpose),
                "split": split_label,
                "seed": master_seed,
                "pairs": pairs,
                "vs_greedy": r_g.to_dict(split=split_label, seed=master_seed),
                "vs_hasty": r_h.to_dict(split=split_label, seed=master_seed),
            }

            r_prev = None
            if args.prev_checkpoint is not None:
                import torch as _torch

                _prev_meta = _torch.load(args.prev_checkpoint, map_location="cpu", weights_only=False)
                prev_rank_mode = (
                    _prev_meta.get("train_config", {}).get("rank_mode", "wp")
                    if isinstance(_prev_meta, dict)
                    else "wp"
                )
                prev_pol = NeuralQPolicy.from_checkpoint(
                    args.prev_checkpoint,
                    ctx=ctx,
                    device=args.device,
                    use_bf16=not args.no_bf16,
                    rank_mode=prev_rank_mode,
                    seed=args.seed + 1999,
                )
                r_prev = evaluate_python_vs_python_paired_csr(
                    ctx,
                    pol,
                    prev_pol,
                    num_pairs=pairs,
                    master_seed=master_seed,
                    batch_size=args.eval_batch_size,
                    num_threads=args.num_threads,
                    include_diagnostics=False,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                print(r_prev.format_summary(f"{args.run_id} vs prev"), flush=True)
                prev_dict = r_prev.to_dict(split=split_label, seed=master_seed)
                prev_dict["opponent_checkpoint"] = args.prev_checkpoint
                eval_payload["vs_prev"] = prev_dict

            (res.run_dir / "eval.json").write_text(json.dumps(eval_payload, indent=2) + "\n")

            gpu_hours = round(
                (res.elapsed_sec + r_g.elapsed_sec + r_h.elapsed_sec + (r_prev.elapsed_sec if r_prev else 0.0))
                / 3600.0,
                4,
            )
            idx_row: dict = {
                "run_id": args.run_id,
                "rung": args.rung,
                "gen": args.gen,
                "git_sha": git_short_sha(),
                "parent_run": args.parent_run,
                "eval_split": split_label,
                "eval_seed": master_seed,
                "eval_pairs": pairs,
                "win_rate_vs_greedy": eval_payload["vs_greedy"]["win_rate"],
                "ci95_vs_greedy": eval_payload["vs_greedy"]["ci95"],
                "win_rate_vs_hasty": eval_payload["vs_hasty"]["win_rate"],
                "ci95_vs_hasty": eval_payload["vs_hasty"]["ci95"],
                "spread_vs_hasty": eval_payload["vs_hasty"]["mean_spread"],
                "gpu_hours": gpu_hours,
                "status": args.status,
                "takeaway": args.takeaway
                or (
                    f"Gen {args.gen} ({res.total_steps} steps): "
                    f"{r_h.win_rate * 100:.2f}% vs Hasty ({r_h.mean_spread:+.1f} pts), "
                    f"{r_g.win_rate * 100:.2f}% vs Greedy."
                ),
            }
            if r_prev is not None:
                idx_row["win_rate_vs_prev"] = eval_payload["vs_prev"]["win_rate"]
                idx_row["ci95_vs_prev"] = eval_payload["vs_prev"]["ci95"]
            append_run_index(idx_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
