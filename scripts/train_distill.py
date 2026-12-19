#!/usr/bin/env python3
"""Train a Rung 3 single-forward-pass ZeroBerryQNet via 2-ply CRN multi-move distillation + replay co-training."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import torch

from zeroberry.distill import DistillTrainConfig, train_sim_distill
from zeroberry.env import GameContext
from zeroberry.eval import (
    Policy,
    evaluate_python_policy_paired_csr,
    evaluate_python_vs_python_paired_csr,
    get_eval_split_config,
)
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig
from zeroberry.train import append_run_index, git_short_sha


def _expand_shards(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pat in patterns:
        p = Path(pat)
        if p.is_dir():
            paths.extend(sorted(str(x) for x in p.glob("*.npz")))
        else:
            paths.extend(sorted(glob.glob(pat)))
    seen: set[str] = set()
    out: list[str] = []
    for x in paths:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Rung 3 CRN-distilled ZeroBerryQNet.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--rung", type=int, default=3)
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--parent-run", default=None)
    p.add_argument("--sim-shards", nargs="+", required=True)
    p.add_argument("--replay-shards", nargs="*", default=[])
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--extend-layers", type=int, default=0, help="If >0 with --init-checkpoint, extend n_layers via zero-init identity residual blocks.")
    p.add_argument("--prev-checkpoint", default=None)
    p.add_argument("--max-sim-samples", type=int, default=None)
    p.add_argument("--max-replay-samples", type=int, default=None)
    p.add_argument("--sim-batch-size", type=int, default=256)
    p.add_argument("--replay-batch-size", type=int, default=512)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=576)
    p.add_argument("--d-sq-proj", type=int, default=64)
    p.add_argument("--d-leave-static", type=int, default=128)
    p.add_argument("--d-leave-ctx", type=int, default=32)
    p.add_argument("--d-q-hidden", type=int, default=256)
    p.add_argument("--move-perimeter", action="store_true")
    p.add_argument("--sq-tile-interaction", action="store_true")
    p.add_argument("--d-sq-interact", type=int, default=32)
    p.add_argument("--epochs", type=float, default=8.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--pair-spread-weight", type=float, default=10.0)
    p.add_argument("--pair-wp-weight", type=float, default=10.0)
    p.add_argument("--replay-weight", type=float, default=0.5)
    p.add_argument("--replay-phase-weight", action="store_true", help="Phase-weight replay WDL: 0.25 at bag>=28 ramping to 1.0 at bag<=8.")
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="hybrid")
    p.add_argument("--hybrid-bag-threshold", type=int, default=21)
    p.add_argument("--tta-transpose", action="store_true")
    p.add_argument("--eval-val-pairs", type=int, default=500)
    p.add_argument("--final-eval-split", choices=["none", "screen", "confirm"], default="confirm")
    p.add_argument("--final-eval-pairs", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=20)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--takeaway", default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sim_shards = _expand_shards(args.sim_shards)
    rep_shards = _expand_shards(args.replay_shards) if args.replay_shards else []
    if not sim_shards:
        raise SystemExit(f"No sim shards found matching {args.sim_shards}")

    if args.init_checkpoint is not None:
        payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        mcfg_dict = dict(payload["model_config"])
        if args.extend_layers > 0:
            ckpt_l = int(mcfg_dict["n_layers"])
            if args.extend_layers < ckpt_l:
                raise ValueError(f"--extend-layers ({args.extend_layers}) < checkpoint n_layers ({ckpt_l})")
            mcfg_dict["n_layers"] = int(args.extend_layers)
        mcfg_dict["use_spatial_aux"] = True
        mcfg_dict["use_opp_reply_aux"] = True
        if args.move_perimeter:
            mcfg_dict["use_move_perimeter"] = True
        if args.sq_tile_interaction:
            mcfg_dict["use_sq_tile_interaction"] = True
            mcfg_dict["d_sq_interact"] = args.d_sq_interact
        mcfg = ModelConfig.from_dict(mcfg_dict)
    else:
        mcfg = ModelConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            d_sq_proj=args.d_sq_proj,
            d_leave_static=args.d_leave_static,
            d_leave_ctx=args.d_leave_ctx,
            d_q_hidden=args.d_q_hidden,
            residual_spread=True,
            use_spatial_aux=True,
            use_opp_reply_aux=True,
            use_move_perimeter=args.move_perimeter,
            use_sq_tile_interaction=args.sq_tile_interaction,
            d_sq_interact=args.d_sq_interact,
        )

    cfg = DistillTrainConfig(
        run_id=args.run_id,
        rung=args.rung,
        gen=args.gen,
        parent_run=args.parent_run,
        sim_shard_paths=tuple(sim_shards),
        replay_shard_paths=tuple(rep_shards),
        init_checkpoint=args.init_checkpoint,
        max_sim_samples=args.max_sim_samples,
        max_replay_samples=args.max_replay_samples,
        sim_batch_size=args.sim_batch_size,
        replay_batch_size=args.replay_batch_size,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        pair_spread_weight=args.pair_spread_weight,
        pair_wp_weight=args.pair_wp_weight,
        replay_weight=args.replay_weight,
        replay_phase_weight=args.replay_phase_weight,
        ema_decay=args.ema_decay,
        rank_mode=args.rank_mode,
        hybrid_bag_threshold=args.hybrid_bag_threshold,
        tta_transpose_eval=args.tta_transpose,
        eval_val_pairs=args.eval_val_pairs,
        eval_batch_size=args.eval_batch_size,
        eval_num_threads=args.num_threads,
        seed=args.seed,
        use_wandb=not args.no_wandb,
        use_bf16=not args.no_bf16,
        use_compile=not args.no_compile,
        device=args.device,
    )

    import os

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        res = train_sim_distill(cfg, model_cfg=mcfg, ctx=ctx)

        if is_main and args.final_eval_split != "none":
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
                ctx, pol, opponent_policy=Policy.GREEDY, num_pairs=pairs, master_seed=master_seed,
                batch_size=args.eval_batch_size, num_threads=args.num_threads,
                include_diagnostics=False, sort_by_equity=False, sort_moves=False,
            )
            r_h = evaluate_python_policy_paired_csr(
                ctx, pol, opponent_policy=Policy.HASTY, num_pairs=pairs, master_seed=master_seed,
                batch_size=args.eval_batch_size, num_threads=args.num_threads,
                include_diagnostics=False, sort_by_equity=False, sort_moves=False,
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
                prev_meta = torch.load(args.prev_checkpoint, map_location="cpu", weights_only=False)
                tc_prev = prev_meta.get("train_config", {}) if isinstance(prev_meta, dict) else {}
                prev_pol = NeuralQPolicy.from_checkpoint(
                    args.prev_checkpoint,
                    ctx=ctx,
                    device=args.device,
                    use_bf16=not args.no_bf16,
                    rank_mode=tc_prev.get("rank_mode", "hybrid"),
                    hybrid_bag_threshold=tc_prev.get("hybrid_bag_threshold", 7),
                    seed=args.seed + 1999,
                )
                r_prev = evaluate_python_vs_python_paired_csr(
                    ctx, pol, prev_pol, num_pairs=pairs, master_seed=master_seed,
                    batch_size=args.eval_batch_size, num_threads=args.num_threads,
                    include_diagnostics=False, sort_by_equity=False, sort_moves=False,
                )
                print(r_prev.format_summary(f"{args.run_id} vs prev"), flush=True)
                prev_dict = r_prev.to_dict(split=split_label, seed=master_seed)
                prev_dict["opponent_checkpoint"] = args.prev_checkpoint
                eval_payload["vs_prev"] = prev_dict

            (res.run_dir / "eval.json").write_text(json.dumps(eval_payload, indent=2) + "\n")

            eval_sec = r_g.elapsed_sec + r_h.elapsed_sec + (r_prev.elapsed_sec if r_prev else 0.0)
            wall_hours = round((res.elapsed_sec + eval_sec) / 3600.0, 4)
            gpu_hours = round((res.elapsed_sec * world_size + eval_sec) / 3600.0, 4)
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
                "wall_hours": wall_hours,
                "status": "complete",
                "takeaway": args.takeaway
                or (
                    f"Rung 3 CRN distill ({res.total_steps} steps): "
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
