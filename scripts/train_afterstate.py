#!/usr/bin/env python3
"""Train ZeroBerry-AS (strictly zero-prior post-move After-State evaluator) on CRN shards via DDP."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml

from zeroberry.distill import InMemorySimDistillDataset, compute_sim_distill_losses
from zeroberry.replay import InMemoryReplayDataset
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.eval import (
    VAL_SEED,
    Policy,
    evaluate_python_policy_paired_csr,
    evaluate_python_vs_python_paired_csr,
    get_eval_split_config,
)
from zeroberry.models.afterstate import (
    AfterstateModelConfig,
    AfterStateRerankerPolicy,
    ZeroBerryASNet,
)
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import (
    compute_rank_score_from_wp,
    encode_bonus_types,
    get_transpose_sq_perm,
)
from zeroberry.train import (
    _ModelEMA,
    append_run_index,
    git_short_sha,
    init_wandb_safe,
    repo_root,
)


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
    p = argparse.ArgumentParser(description="Train ZeroBerry-AS after-state evaluator on CRN shards.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--rung", type=int, default=4)
    p.add_argument("--gen", type=int, required=True)
    p.add_argument("--parent-run", default=None)
    p.add_argument("--sim-shards", nargs="+", required=True)
    p.add_argument("--replay-shards", nargs="*", default=None, help="Optional real-outcome replay shards for WDL/spread co-training.")
    p.add_argument("--max-replay-samples", type=int, default=None)
    p.add_argument("--replay-batch-size", type=int, default=512, help="Real-outcome replay after-states per rank per step.")
    p.add_argument("--replay-wdl-weight", type=float, default=1.0, help="Weight on real-outcome terminal WDL cross-entropy.")
    p.add_argument("--replay-phase-weight", action="store_true", help="Phase-weight replay WDL: 0.25 at bag>=28 ramping to 1.0 at bag<=8 (preserves midgame spread!).")
    p.add_argument("--replay-spread-weight", type=float, default=1.0, help="Weight on real-outcome terminal spread SmoothL1.")
    p.add_argument("--crn-wdl-weight", type=float, default=1.0, help="Weight on CRN bootstrapped WDL KL loss (lower when co-training real outcomes).")
    p.add_argument("--proposal-checkpoint", required=True, help="ZeroBerry-Q checkpoint for top-K proposal during eval.")
    p.add_argument("--init-checkpoint", default=None, help="Optional ZeroBerry-AS checkpoint to warm-start from.")
    p.add_argument("--extend-layers", type=int, default=0, help="If >0 with --init-checkpoint, extend n_layers via zero-init identity residual blocks.")
    p.add_argument("--prev-checkpoint", default=None, help="Optional single-pass Q checkpoint for H2H vs_prev eval.")
    p.add_argument("--max-sim-samples", type=int, default=None)
    p.add_argument("--sim-batch-size", type=int, default=64, help="Parent states per rank per step (batch_size * K afterstates).")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=576)
    p.add_argument("--d-head-hidden", type=int, default=256)
    p.add_argument("--use-playable-cs", action="store_true", help="Enable zero-prior unseen/leave playable cross-set square features (zero-init on warm-start).")
    p.add_argument("--epochs", type=float, default=4.0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--distill-spread-weight", type=float, default=2.0)
    p.add_argument("--pair-spread-weight", type=float, default=10.0)
    p.add_argument("--pair-wp-weight", type=float, default=10.0)
    p.add_argument("--opp-reply-weight", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--as-top-k", type=int, default=8, help="Top-K proposal moves reranked by ZeroBerry-AS during eval.")
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="hybrid")
    p.add_argument("--hybrid-bag-threshold", type=int, default=21)
    p.add_argument("--eval-val-pairs", type=int, default=500)
    p.add_argument("--final-eval-split", choices=["none", "screen", "confirm"], default="confirm")
    p.add_argument("--final-eval-pairs", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=24)
    p.add_argument("--seed", type=int, default=4101)
    p.add_argument("--takeaway", default="")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sim_shards = _expand_shards(args.sim_shards)
    if not sim_shards:
        raise SystemExit(f"No sim shards found matching {args.sim_shards}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        req_dev = torch.device(args.device)
        if req_dev.type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    else:
        device = torch.device(args.device)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed + rank * 7919)

    root = repo_root()
    run_dir = root / "runs" / args.run_id
    ckpt_dir = root / "artifacts" / "checkpoints" / args.run_id
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Keep CRN shards rank-sharded in CPU host RAM (~1.1 GB/rank) so C AfterstatePool
    # computes exact post-move boards directly with zero GPU->CPU roundtrip.
    sim_ds = InMemorySimDistillDataset(
        sim_shards,
        max_samples=args.max_sim_samples,
        device=None,
        rank=rank if is_ddp else 0,
        world_size=world_size if is_ddp else 1,
    )
    n_sim_local = len(sim_ds)
    k_cands = int(sim_ds.top_k)
    if is_ddp:
        min_t = torch.tensor([n_sim_local], device=device, dtype=torch.int64)
        tot_t = torch.tensor([n_sim_local], device=device, dtype=torch.int64)
        dist.all_reduce(min_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(tot_t, op=dist.ReduceOp.SUM)
        n_sim_min_local = int(min_t.item())
        n_sim_global = int(tot_t.item())
    else:
        n_sim_min_local = n_sim_local
        n_sim_global = n_sim_local

    if n_sim_min_local < args.sim_batch_size:
        raise ValueError(
            f"Rank-local sim dataset ({n_sim_min_local}) is smaller than --sim-batch-size ({args.sim_batch_size})"
        )

    replay_ds: InMemoryReplayDataset | None = None
    n_rep_local = 0
    n_rep_global = 0
    if args.replay_shards:
        rep_paths = _expand_shards(args.replay_shards)
        if not rep_paths:
            raise SystemExit(f"No replay shards found matching {args.replay_shards}")
        replay_ds = InMemoryReplayDataset(
            rep_paths,
            max_samples=args.max_replay_samples,
            include_opp_reply=True,
            device=None,
            rank=rank if is_ddp else 0,
            world_size=world_size if is_ddp else 1,
        )
        n_rep_local = len(replay_ds)
        if is_ddp:
            rt = torch.tensor([n_rep_local], device=device, dtype=torch.int64)
            dist.all_reduce(rt, op=dist.ReduceOp.SUM)
            n_rep_global = int(rt.item())
            rm = torch.tensor([n_rep_local], device=device, dtype=torch.int64)
            dist.all_reduce(rm, op=dist.ReduceOp.MIN)
            n_rep_min_local = int(rm.item())
        else:
            n_rep_global = n_rep_local
            n_rep_min_local = n_rep_local
        if n_rep_min_local < args.replay_batch_size:
            raise ValueError(
                f"Rank-local replay dataset ({n_rep_min_local}) < --replay-batch-size ({args.replay_batch_size})"
            )

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        ckpt_n_layers = 0
        if args.init_checkpoint is not None:
            payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
            mcfg_dict = dict(payload["model_config"])
            ckpt_n_layers = int(mcfg_dict["n_layers"])
            if args.extend_layers > 0:
                if args.extend_layers < ckpt_n_layers:
                    raise ValueError(f"--extend-layers ({args.extend_layers}) < checkpoint n_layers ({ckpt_n_layers})")
                mcfg_dict["n_layers"] = int(args.extend_layers)
            if args.use_playable_cs:
                mcfg_dict["use_playable_cs"] = True
            mcfg = AfterstateModelConfig.from_dict(mcfg_dict)
        else:
            mcfg = AfterstateModelConfig(
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                d_ff=args.d_ff,
                d_head_hidden=args.d_head_hidden,
                residual_spread=True,
                use_opp_reply_aux=True,
                use_playable_cs=bool(args.use_playable_cs),
            )

        model = ZeroBerryASNet(
            config=mcfg,
            bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        ).to(device)
        if args.init_checkpoint is not None:
            payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
            incompat = model.load_state_dict(payload["model_state_dict"], strict=False)
            allowed_missing = {"playable_cs_proj.weight"} if args.use_playable_cs else set()
            ext_prefixes = tuple(f"blocks.{k}." for k in range(ckpt_n_layers, mcfg.n_layers))
            bad_missing = {
                k for k in incompat.missing_keys
                if k not in allowed_missing and not (ext_prefixes and k.startswith(ext_prefixes))
            }
            if bad_missing or incompat.unexpected_keys:
                raise RuntimeError(
                    f"Checkpoint mismatch on warm-start: missing={sorted(bad_missing)}, "
                    f"unexpected={incompat.unexpected_keys}"
                )
            for k in range(ckpt_n_layers, mcfg.n_layers):
                nn.init.zeros_(model.blocks[k].proj.weight)
                nn.init.zeros_(model.blocks[k].proj.bias)
                nn.init.zeros_(model.blocks[k].fc2.weight)
                nn.init.zeros_(model.blocks[k].fc2.bias)
            if is_main:
                ext_msg = f" (extended {ckpt_n_layers}L->{mcfg.n_layers}L zero-init identity)" if mcfg.n_layers > ckpt_n_layers else ""
                print(
                    f"[afterstate] Warm-started from {args.init_checkpoint}{ext_msg}"
                    + (f" (new keys: {len(incompat.missing_keys)})" if incompat.missing_keys else ""),
                    flush=True,
                )
        elif model.playable_cs_proj is not None:
            # From-scratch training: normal-init playable_cs_proj (zero-init is only for warm-starts!)
            nn.init.normal_(model.playable_cs_proj.weight, std=0.02)
            if is_main:
                print("[afterstate] Training from scratch with normal-init playable_cs_proj (std=0.02)", flush=True)

        if is_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)
        # Differentiate per-rank RNG AFTER weight init/broadcast so each rank gets
        # independent transpose augmentation patterns.
        torch.manual_seed(args.seed + rank * 7919)

        ema = _ModelEMA(model, decay=args.ema_decay)
        use_bf16 = bool((not args.no_bf16) and device.type == "cuda")
        train_model: nn.Module = model
        if (not args.no_compile) and device.type == "cuda":
            train_model = torch.compile(model, dynamic=False)

        steps_per_epoch = max(1, n_sim_min_local // args.sim_batch_size)
        total_steps = (
            int(args.max_steps)
            if args.max_steps is not None
            else max(1, int(round(steps_per_epoch * args.epochs)))
        )
        warmup_steps = max(10, int(0.05 * total_steps))
        eval_every = max(100, total_steps // 4) if args.eval_val_pairs > 0 else 0

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

        def _lr_for_step(step: int) -> float:
            if step < warmup_steps:
                return args.lr * float(step + 1) / float(warmup_steps)
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

        if is_main:
            cfg_dump = {
                "run_id": args.run_id,
                "rung": args.rung,
                "gen": args.gen,
                "model_type": "ZeroBerryASNet",
                "model_config": mcfg.to_dict(),
                "num_parameters": model.num_parameters,
                "proposal_checkpoint": args.proposal_checkpoint,
                "as_top_k": args.as_top_k,
                "sim_samples_global": n_sim_global,
                "top_k": k_cands,
                "sim_batch_size_per_rank": args.sim_batch_size,
                "global_sim_batch_size": args.sim_batch_size * world_size,
                "world_size": world_size,
                "total_steps": total_steps,
                "lr": args.lr,
                "ema_decay": args.ema_decay,
                "git_sha": git_short_sha(),
            }
            (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg_dump, sort_keys=False))
            print(
                f"[afterstate:{args.run_id}] params={model.num_parameters:,} "
                f"sim={n_sim_global:,} (local={n_sim_local:,}, K={k_cands}) "
                f"world_size={world_size} global_bs={args.sim_batch_size * world_size} "
                f"(x{k_cands}={args.sim_batch_size * world_size * k_cands} afterstates/step) "
                f"steps={total_steps:,}",
                flush=True,
            )

        wb_run = None
        if is_main:
            wb_run = init_wandb_safe(
                args.run_id,
                {"model_type": "ZeroBerryASNet", "model_config": mcfg.to_dict(), "args": vars(args)},
                tags=["rung4", "afterstate", "crn_distill"],
                enabled=not args.no_wandb,
            )

        def _save_ckpt(path: Path, step: int, use_ema: bool = True) -> None:
            sd = ema.state_dict_for_model(model) if use_ema else model.state_dict()
            torch.save(
                {
                    "run_id": args.run_id,
                    "step": step,
                    "model_type": "ZeroBerryASNet",
                    "model_config": mcfg.to_dict(),
                    "model_state_dict": {k: v.detach().cpu() for k, v in sd.items()},
                    "train_config": {
                        "rank_mode": args.rank_mode,
                        "hybrid_bag_threshold": args.hybrid_bag_threshold,
                        "proposal_checkpoint": args.proposal_checkpoint,
                        "as_top_k": args.as_top_k,
                    },
                    "git_sha": git_short_sha(),
                },
                path,
            )

        # Preload proposal policy and persistent AS reranker on rank 0 so EMA model is compiled ONCE
        val_prop_pol = None
        val_as_pol = None
        eval_as_model = None
        if is_main and (args.eval_val_pairs > 0 or args.final_eval_split != "none"):
            val_prop_pol = NeuralQPolicy.from_checkpoint(
                args.proposal_checkpoint,
                ctx=ctx,
                device=device,
                use_bf16=use_bf16,
                rank_mode=args.rank_mode,
                hybrid_bag_threshold=args.hybrid_bag_threshold,
                seed=args.seed + 555,
                compile_model=not args.no_compile,
            )
            if args.eval_val_pairs > 0:
                eval_as_model = ZeroBerryASNet(
                    config=mcfg,
                    bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
                    tile_counts=ctx.tile_counts,
                    tile_scores=ctx.tile_scores,
                ).to(device).eval()
                val_as_pol = AfterStateRerankerPolicy(
                    ctx=ctx,
                    proposal_policy=val_prop_pol,
                    as_model=eval_as_model,
                    top_k=args.as_top_k,
                    num_threads=args.num_threads,
                    device=device,
                    use_bf16=use_bf16,
                    rank_mode=args.rank_mode,
                    hybrid_bag_threshold=args.hybrid_bag_threshold,
                    seed=args.seed + 777,
                    compile_as=not args.no_compile,
                )

        sq_perm = get_transpose_sq_perm(device)
        rng_np = np.random.default_rng(args.seed + rank * 7919)
        sim_perm = rng_np.permutation(n_sim_local)
        sim_ptr = 0
        rep_perm = rng_np.permutation(n_rep_local) if replay_ds is not None else None
        rep_ptr = 0

        # Precompute parent index mapping [B*K] -> [0..B-1]
        bs = int(args.sim_batch_size)
        rbs = int(args.replay_batch_size) if replay_ds is not None else 0
        parent_idx_bk = np.repeat(np.arange(bs, dtype=np.int32), k_cands)
        parent_idx_rep = np.arange(rbs, dtype=np.int32) if rbs > 0 else None

        # Thread pool per rank: divide host CPUs cleanly across ranks
        total_cpus = os.cpu_count() or 28
        pool_threads = min(args.num_threads, max(2, total_cpus // max(1, world_size)))

        metrics_f = (run_dir / "metrics.jsonl").open("a") if is_main else None
        best_val_wr = -1.0
        best_val_sp = -1e9
        best_ckpt = ckpt_dir / "ckpt_best.pt"
        final_ckpt = ckpt_dir / "ckpt_final.pt"
        t_start = time.perf_counter()
        t_eval_total = 0.0
        last_loss = 0.0

        def _to_dev(arr: np.ndarray) -> torch.Tensor:
            if not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr)
            return torch.from_numpy(arr).to(device, non_blocking=True)

        with AfterstatePool(ctx, num_threads=pool_threads, initial_capacity=max(bs * k_cands, rbs)) as as_pool:
            for step in range(1, total_steps + 1):
                lr_now = _lr_for_step(step - 1)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                if sim_ptr + bs > n_sim_local:
                    sim_perm = rng_np.permutation(n_sim_local)
                    sim_ptr = 0
                idx = sim_perm[sim_ptr : sim_ptr + bs]
                sim_ptr += bs

                # Slice host NumPy batch
                pre_bt = sim_ds.data["board_tiles"][idx]          # [B, 225]
                pre_bb = sim_ds.data["board_is_blank"][idx]       # [B, 225]
                pre_rack = sim_ds.data["my_rack"][idx]            # [B, 27]
                pre_unseen = sim_ds.data["unseen_counts"][idx]    # [B, 27]
                pre_sc = sim_ds.data["scalars"][idx]              # [B, 6]
                nc_np = sim_ds.data["num_cands"][idx]             # [B]

                mt_np = sim_ds.data["move_type"][idx]             # [B, K]
                rw_np = sim_ds.data["row"][idx]
                cl_np = sim_ds.data["col"][idx]
                dr_np = sim_ds.data["dir"][idx]
                tl_np = sim_ds.data["tiles_length"][idx]
                tp_np = sim_ds.data["tiles_played"][idx]
                ti_np = sim_ds.data["tiles"][idx]                 # [B, K, 15]
                tb_np = sim_ds.data["tile_is_blank"][idx]         # [B, K, 15]
                ms_np = sim_ds.data["score"][idx]                 # [B, K]
                lv_np = sim_ds.data["leave_counts"][idx]          # [B, K, 27]
                bg_np = sim_ds.data["is_bingo"][idx]              # [B, K]

                # Mask unused padding slots (k >= num_cands) to PASS (move_type=2) so C skips placement
                k_grid = np.arange(k_cands, dtype=np.int32)[None, :]
                pad_mask = k_grid >= nc_np[:, None]
                if np.any(pad_mask):
                    mt_safe = mt_np.copy()
                    mt_safe[pad_mask] = 2
                else:
                    mt_safe = mt_np

                # Exact deterministic C post-move boards for all B*K candidates
                as_v = as_pool.compute(
                    pre_board_tiles=pre_bt,
                    pre_board_is_blank=pre_bb,
                    parent_idx=parent_idx_bk,
                    move_type=mt_safe.reshape(-1),
                    row=rw_np.reshape(-1),
                    col=cl_np.reshape(-1),
                    direction=dr_np.reshape(-1),
                    tiles_length=tl_np.reshape(-1),
                    tiles=ti_np.reshape(-1, 15),
                    tile_is_blank=tb_np.reshape(-1, 15),
                    copy_output=False,
                )

                lv_flat = lv_np.reshape(-1, 27)
                mt_flat = mt_safe.reshape(-1)
                un_after_flat = np.repeat(pre_unseen, k_cands, axis=0)
                exch_m = mt_flat == 1
                if np.any(exch_m):
                    rack_rep = np.repeat(pre_rack, k_cands, axis=0)
                    returned = rack_rep[exch_m].astype(np.int16) - lv_flat[exch_m].astype(np.int16)
                    un_after_flat[exch_m] = np.clip(
                        un_after_flat[exch_m].astype(np.int16) + returned, 0, 255
                    ).astype(np.uint8)

                # Upload to GPU
                bt_t = _to_dev(as_v.board_tiles)
                bb_t = _to_dev(as_v.board_is_blank)
                cs_t = _to_dev(as_v.cross_sets.astype(np.int32, copy=False))
                csc_t = _to_dev(as_v.cross_scores)
                anc_t = _to_dev(as_v.anchors)
                np_t = _to_dev(as_v.newly_placed)
                lv_t = _to_dev(lv_flat)
                un_t = _to_dev(un_after_flat)
                sc_t = _to_dev(np.repeat(pre_sc, k_cands, axis=0))
                mt_t = _to_dev(mt_flat)
                ms_t = _to_dev(ms_np.reshape(-1))
                tp_t = _to_dev(tp_np.reshape(-1))
                bg_t = _to_dev(bg_np.reshape(-1))

                # Exact main-diagonal transpose augmentation per parent state (50%)
                flip_parent = torch.rand((bs,), device=device) < 0.5
                flip_bk = flip_parent.repeat_interleave(k_cands)
                if torch.any(flip_bk):
                    bt_t = torch.where(flip_bk.unsqueeze(1), bt_t[:, sq_perm], bt_t)
                    bb_t = torch.where(flip_bk.unsqueeze(1), bb_t[:, sq_perm], bb_t)
                    np_t = torch.where(flip_bk.unsqueeze(1), np_t[:, sq_perm], np_t)
                    cs_t = torch.where(flip_bk.view(-1, 1, 1), cs_t[:, sq_perm].flip(-1), cs_t)
                    csc_t = torch.where(flip_bk.view(-1, 1, 1), csc_t[:, sq_perm].flip(-1), csc_t)
                    anc_t = torch.where(flip_bk.view(-1, 1, 1), anc_t[:, sq_perm].flip(-1), anc_t)

                nc_t = _to_dev(nc_np)
                sim_sp_t = _to_dev(sim_ds.data["sim_spread"][idx])
                sim_wdl_t = _to_dev(sim_ds.data["sim_wdl"][idx])
                sim_opp_t = _to_dev(sim_ds.data["sim_opp_reply_score"][idx])
                sim_has_opp_t = _to_dev(sim_ds.data["sim_has_opp_reply"][idx])

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    wdl_flat, sp_flat, opp_flat = train_model(
                        bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t
                    )
                    wdl_bk = wdl_flat.view(bs, k_cands, 3)
                    sp_bk = sp_flat.view(bs, k_cands)
                    opp_bk = opp_flat.view(bs, k_cands) if opp_flat is not None else None

                    losses = compute_sim_distill_losses(
                        wdl_logits=wdl_bk,
                        spread_pred=sp_bk,
                        opp_reply_pred=opp_bk,
                        num_cands=nc_t,
                        sim_spread=sim_sp_t,
                        sim_wdl=sim_wdl_t,
                        sim_opp_reply_score=sim_opp_t,
                        sim_has_opp_reply=sim_has_opp_t,
                    )
                    loss = (
                        args.crn_wdl_weight * losses["wdl"]
                        + args.distill_spread_weight * losses["spread"]
                        + args.pair_spread_weight * losses["pair_spread"]
                        + args.pair_wp_weight * losses["pair_wp"]
                    )
                    if "opp_reply" in losses:
                        loss = loss + args.opp_reply_weight * losses["opp_reply"]

                # Optional real-outcome replay batch (grounds WDL head in real terminal game outcomes
                # and widens move-rank coverage beyond CRN top-K to eliminate OOD tail exploitation)
                rep_wdl_loss: torch.Tensor | None = None
                rep_sp_loss: torch.Tensor | None = None
                if replay_ds is not None and rbs > 0:
                    assert rep_perm is not None and parent_idx_rep is not None
                    if rep_ptr + rbs > n_rep_local:
                        rep_perm = rng_np.permutation(n_rep_local)
                        rep_ptr = 0
                    ridx = rep_perm[rep_ptr : rep_ptr + rbs]
                    rep_ptr += rbs

                    r_pre_bt = replay_ds.data["board_tiles"][ridx]
                    r_pre_bb = replay_ds.data["board_is_blank"][ridx]
                    r_pre_rack = replay_ds.data["my_rack"][ridx]
                    r_pre_unseen = replay_ds.data["unseen_counts"][ridx]
                    r_pre_sc = replay_ds.data["scalars"][ridx]
                    r_mt = replay_ds.data["move_type"][ridx]
                    r_rw = replay_ds.data["row"][ridx]
                    r_cl = replay_ds.data["col"][ridx]
                    r_dr = replay_ds.data["dir"][ridx]
                    r_tl = replay_ds.data["tiles_length"][ridx]
                    r_tp = replay_ds.data["tiles_played"][ridx]
                    r_ti = replay_ds.data["tiles"][ridx]
                    r_tb = replay_ds.data["tile_is_blank"][ridx]
                    r_ms = replay_ds.data["score"][ridx]
                    r_lv = replay_ds.data["leave_counts"][ridx]
                    r_bg = replay_ds.data["is_bingo"][ridx]

                    r_as = as_pool.compute(
                        pre_board_tiles=r_pre_bt,
                        pre_board_is_blank=r_pre_bb,
                        parent_idx=parent_idx_rep,
                        move_type=r_mt,
                        row=r_rw,
                        col=r_cl,
                        direction=r_dr,
                        tiles_length=r_tl,
                        tiles=r_ti,
                        tile_is_blank=r_tb,
                        copy_output=False,
                    )
                    r_un_after = r_pre_unseen.copy()
                    r_exch = r_mt == 1
                    if np.any(r_exch):
                        ret = r_pre_rack[r_exch].astype(np.int16) - r_lv[r_exch].astype(np.int16)
                        r_un_after[r_exch] = np.clip(
                            r_un_after[r_exch].astype(np.int16) + ret, 0, 255
                        ).astype(np.uint8)

                    r_bt_t = _to_dev(r_as.board_tiles)
                    r_bb_t = _to_dev(r_as.board_is_blank)
                    r_cs_t = _to_dev(r_as.cross_sets.astype(np.int32, copy=False))
                    r_csc_t = _to_dev(r_as.cross_scores)
                    r_anc_t = _to_dev(r_as.anchors)
                    r_np_t = _to_dev(r_as.newly_placed)
                    r_lv_t = _to_dev(r_lv)
                    r_un_t = _to_dev(r_un_after)
                    r_sc_t = _to_dev(r_pre_sc)
                    r_mt_t = _to_dev(r_mt)
                    r_ms_t = _to_dev(r_ms)
                    r_tp_t = _to_dev(r_tp)
                    r_bg_t = _to_dev(r_bg)

                    r_flip = torch.rand((rbs,), device=device) < 0.5
                    if torch.any(r_flip):
                        r_bt_t = torch.where(r_flip.unsqueeze(1), r_bt_t[:, sq_perm], r_bt_t)
                        r_bb_t = torch.where(r_flip.unsqueeze(1), r_bb_t[:, sq_perm], r_bb_t)
                        r_np_t = torch.where(r_flip.unsqueeze(1), r_np_t[:, sq_perm], r_np_t)
                        r_cs_t = torch.where(r_flip.view(-1, 1, 1), r_cs_t[:, sq_perm].flip(-1), r_cs_t)
                        r_csc_t = torch.where(r_flip.view(-1, 1, 1), r_csc_t[:, sq_perm].flip(-1), r_csc_t)
                        r_anc_t = torch.where(r_flip.view(-1, 1, 1), r_anc_t[:, sq_perm].flip(-1), r_anc_t)

                    r_wdl_y = _to_dev(replay_ds.data["wdl"][ridx]).long()
                    r_sp_y = _to_dev(replay_ds.data["spread"][ridx]).float() / 100.0
                    has_opp_fields = (
                        "opp_reply_score" in replay_ds.data and "has_opp_reply" in replay_ds.data
                    )
                    r_opp_y = (
                        _to_dev(replay_ds.data["opp_reply_score"][ridx]).float() / 50.0
                        if has_opp_fields
                        else None
                    )
                    r_has_opp = (
                        _to_dev(replay_ds.data["has_opp_reply"][ridx]).float()
                        if has_opp_fields
                        else None
                    )

                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        r_wdl_log, r_sp_pred, r_opp_pred = train_model(
                            r_bt_t, r_bb_t, r_cs_t, r_csc_t, r_anc_t, r_np_t,
                            r_lv_t, r_un_t, r_sc_t, r_mt_t, r_ms_t, r_tp_t, r_bg_t,
                        )
                        if args.replay_phase_weight:
                            r_bag = r_sc_t[:, 2].float()
                            ph_w = 0.25 + 0.75 * ((28.0 - r_bag) / 20.0).clamp(0.0, 1.0)
                            rep_wdl_elem = F.cross_entropy(r_wdl_log.float(), r_wdl_y, reduction="none")
                            rep_wdl_loss = (rep_wdl_elem * ph_w).mean()
                        else:
                            rep_wdl_loss = F.cross_entropy(r_wdl_log.float(), r_wdl_y)
                        rep_sp_loss = F.smooth_l1_loss(r_sp_pred.float(), r_sp_y, beta=1.0)
                        rep_loss = (
                            args.replay_wdl_weight * rep_wdl_loss
                            + args.replay_spread_weight * rep_sp_loss
                        )
                        if (
                            r_opp_pred is not None
                            and r_opp_y is not None
                            and r_has_opp is not None
                        ):
                            opp_elem = F.smooth_l1_loss(
                                r_opp_pred.float(), r_opp_y, beta=0.5, reduction="none"
                            )
                            rep_opp_loss = (opp_elem * r_has_opp).sum() / r_has_opp.sum().clamp_min(1.0)
                            rep_loss = rep_loss + args.opp_reply_weight * rep_opp_loss
                        loss = loss + rep_loss

                loss.backward()

                if is_ddp:
                    grads = []
                    for p in model.parameters():
                        if p.requires_grad:
                            if p.grad is None:
                                p.grad = torch.zeros_like(p.data)
                            grads.append(p.grad)
                    flat_g = torch._utils._flatten_dense_tensors(grads)
                    dist.all_reduce(flat_g, op=dist.ReduceOp.SUM)
                    flat_g.div_(float(world_size))
                    for g_dst, g_src in zip(grads, torch._utils._unflatten_dense_tensors(flat_g, grads)):
                        g_dst.copy_(g_src)

                gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                optimizer.step()
                ema.update(model, step)
                last_loss = float(loss.item())

                if is_main and (step == 1 or step % 50 == 0 or step == total_steps):
                    with torch.no_grad():
                        k_idx_t = torch.arange(k_cands, device=device).unsqueeze(0)
                        v_mask = k_idx_t < nc_t.long().unsqueeze(1)
                        probs_d = torch.softmax(wdl_bk.float(), dim=-1)
                        pred_wp = probs_d[:, :, 2] + 0.5 * probs_d[:, :, 1]
                        targ_wp = sim_wdl_t.float()[:, :, 2] + 0.5 * sim_wdl_t.float()[:, :, 1]
                        bag_gt = _to_dev(pre_sc[:, 2] > args.hybrid_bag_threshold).unsqueeze(1)
                        pred_rk = torch.where(
                            bag_gt,
                            sp_bk.float(),
                            compute_rank_score_from_wp(pred_wp, sp_bk.float()),
                        )
                        targ_rk = torch.where(
                            bag_gt,
                            sim_sp_t.float() / 100.0,
                            compute_rank_score_from_wp(targ_wp, sim_sp_t.float() / 100.0),
                        )
                        top1_agree = float(
                            (
                                pred_rk.masked_fill(~v_mask, -1e9).argmax(dim=-1)
                                == targ_rk.masked_fill(~v_mask, -1e9).argmax(dim=-1)
                            )
                            .float()
                            .mean()
                            .item()
                        )
                    wall = time.perf_counter() - t_start - t_eval_total
                    sps = step / max(wall, 1e-6)
                    rep_wdl_val = float(rep_wdl_loss.item()) if rep_wdl_loss is not None else 0.0
                    rep_sp_val = float(rep_sp_loss.item()) if rep_sp_loss is not None else 0.0
                    rep_ep = (
                        round((step * rbs) / max(n_rep_local, 1), 3)
                        if replay_ds is not None and rbs > 0
                        else 0.0
                    )
                    rec = {
                        "step": step,
                        "epoch": round(step / steps_per_epoch, 3),
                        "replay_epoch": rep_ep,
                        "wall_sec": round(wall, 2),
                        "steps_per_sec": round(sps, 2),
                        "lr": lr_now,
                        "loss": last_loss,
                        "loss_wdl": float(losses["wdl"].item()),
                        "loss_spread": float(losses["spread"].item()),
                        "loss_pair_spread": float(losses["pair_spread"].item()),
                        "loss_pair_wp": float(losses["pair_wp"].item()),
                        "loss_opp_reply": float(losses["opp_reply"].item()) if "opp_reply" in losses else 0.0,
                        "loss_rep_wdl": rep_wdl_val,
                        "loss_rep_spread": rep_sp_val,
                        "distill_top1_acc": top1_agree,
                        "grad_norm": gnorm,
                    }
                    assert metrics_f is not None
                    metrics_f.write(json.dumps(rec) + "\n")
                    metrics_f.flush()
                    if wb_run is not None:
                        wb_run.log(rec, step=step)
                    if step == 1 or step % 200 == 0 or step == total_steps:
                        rep_str = (
                            f" rep_wdl={rep_wdl_val:.3f} rep_sp={rep_sp_val:.3f}"
                            if replay_ds is not None and rbs > 0
                            else ""
                        )
                        print(
                            f"[as:{args.run_id}] step {step:5d}/{total_steps} (ep {rec['epoch']:.2f}) "
                            f"loss={last_loss:.4f} (wdl={rec['loss_wdl']:.3f} sp={rec['loss_spread']:.3f} "
                            f"psp={rec['loss_pair_spread']:.4f} pwp={rec['loss_pair_wp']:.4f}{rep_str}) "
                            f"top1={top1_agree*100:.1f}% {sps:.1f} step/s",
                            flush=True,
                        )

                if eval_every > 0 and (
                    (step % eval_every == 0 and (total_steps - step) >= (eval_every // 2))
                    or step == total_steps
                ):
                    if is_ddp:
                        dist.barrier()
                    if is_main:
                        te0 = time.perf_counter()
                        assert val_as_pol is not None and eval_as_model is not None
                        ema.apply_to(eval_as_model)
                        r_h = evaluate_python_policy_paired_csr(
                            ctx,
                            val_as_pol,
                            opponent_policy=Policy.HASTY,
                            num_pairs=args.eval_val_pairs,
                            master_seed=VAL_SEED,
                            batch_size=args.eval_batch_size,
                            num_threads=args.num_threads,
                            include_diagnostics=False,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        t_eval_total += time.perf_counter() - te0
                        print(
                            f"[as:{args.run_id} VAL@{step}] vs Hasty ({args.eval_val_pairs}p): "
                            f"{r_h.win_rate*100:.2f}% ± {1.96*r_h.win_rate_se*100:.2f}% "
                            f"sp={r_h.mean_spread:+.2f} ({r_h.games_per_sec:.1f} g/s) "
                            f"exch={r_h.behavior.exchange_rate*100:.2f}% bingo={r_h.behavior.bingo_rate*100:.2f}%",
                            flush=True,
                        )
                        if wb_run is not None:
                            wb_run.log(
                                {
                                    "val_wr_hasty": r_h.win_rate,
                                    "val_spread_hasty": r_h.mean_spread,
                                },
                                step=step,
                            )
                        if (r_h.win_rate > best_val_wr) or (
                            r_h.win_rate == best_val_wr and r_h.mean_spread > best_val_sp
                        ):
                            best_val_wr = r_h.win_rate
                            best_val_sp = r_h.mean_spread
                            _save_ckpt(best_ckpt, step, use_ema=True)
                    if is_ddp:
                        dist.barrier()

        elapsed_train = time.perf_counter() - t_start - t_eval_total
        if val_as_pol is not None:
            val_as_pol.close()
        if is_main:
            _save_ckpt(final_ckpt, total_steps, use_ema=True)
            if not best_ckpt.exists():
                _save_ckpt(best_ckpt, total_steps, use_ema=True)
            if metrics_f is not None:
                metrics_f.close()
            if wb_run is not None:
                wb_run.finish()

        if is_ddp:
            dist.barrier()

        # Final confirm/screen evaluation on rank 0
        if is_main and args.final_eval_split != "none":
            eval_ckpt = best_ckpt if best_ckpt.exists() else final_ckpt
            master_seed, def_pairs = get_eval_split_config(args.final_eval_split)
            pairs = int(args.final_eval_pairs) if args.final_eval_pairs is not None else def_pairs
            split_label = (
                args.final_eval_split
                if args.final_eval_pairs is None
                else f"{args.final_eval_split}_custom_{pairs}"
            )
            with AfterStateRerankerPolicy.from_checkpoints(
                proposal_ckpt=args.proposal_checkpoint,
                as_ckpt=eval_ckpt,
                ctx=ctx,
                top_k=args.as_top_k,
                num_threads=args.num_threads,
                device=device,
                use_bf16=use_bf16,
                rank_mode=args.rank_mode,
                hybrid_bag_threshold=args.hybrid_bag_threshold,
                seed=args.seed + 999,
                compile_models=not args.no_compile,
            ) as as_pol:
                r_g = evaluate_python_policy_paired_csr(
                    ctx, as_pol, opponent_policy=Policy.GREEDY, num_pairs=pairs, master_seed=master_seed,
                    batch_size=args.eval_batch_size, num_threads=args.num_threads,
                    include_diagnostics=False, sort_by_equity=False, sort_moves=False,
                )
                r_h = evaluate_python_policy_paired_csr(
                    ctx, as_pol, opponent_policy=Policy.HASTY, num_pairs=pairs, master_seed=master_seed,
                    batch_size=args.eval_batch_size, num_threads=args.num_threads,
                    include_diagnostics=False, sort_by_equity=False, sort_moves=False,
                )
                print(r_g.format_summary(f"{args.run_id} vs greedy"), flush=True)
                print(r_h.format_summary(f"{args.run_id} vs hasty"), flush=True)

                r_prev = None
                if args.prev_checkpoint is not None:
                    prev_meta = torch.load(args.prev_checkpoint, map_location="cpu", weights_only=False)
                    tc_prev = prev_meta.get("train_config", {}) if isinstance(prev_meta, dict) else {}
                    prev_pol = NeuralQPolicy.from_checkpoint(
                        args.prev_checkpoint,
                        ctx=ctx,
                        device=device,
                        use_bf16=use_bf16,
                        rank_mode=tc_prev.get("rank_mode", "hybrid"),
                        hybrid_bag_threshold=tc_prev.get("hybrid_bag_threshold", 21),
                        seed=args.seed + 1999,
                        compile_model=not args.no_compile,
                    )
                    r_prev = evaluate_python_vs_python_paired_csr(
                        ctx, as_pol, prev_pol, num_pairs=pairs, master_seed=master_seed,
                        batch_size=args.eval_batch_size, num_threads=args.num_threads,
                        include_diagnostics=False, sort_by_equity=False, sort_moves=False,
                    )
                    print(r_prev.format_summary(f"{args.run_id} vs prev"), flush=True)

            try:
                ckpt_rel = str(eval_ckpt.resolve().relative_to(root))
            except ValueError:
                ckpt_rel = str(eval_ckpt)
            eval_payload: dict = {
                "run_id": args.run_id,
                "checkpoint": ckpt_rel,
                "proposal_checkpoint": args.proposal_checkpoint,
                "as_top_k": args.as_top_k,
                "git_sha": git_short_sha(),
                "lexicon": "NWL23",
                "hasty_config": "classic_klv2_no_pat_no_pegadjust",
                "rank_mode": args.rank_mode,
                "hybrid_bag_threshold": args.hybrid_bag_threshold,
                "split": split_label,
                "seed": master_seed,
                "pairs": pairs,
                "vs_greedy": r_g.to_dict(split=split_label, seed=master_seed),
                "vs_hasty": r_h.to_dict(split=split_label, seed=master_seed),
            }
            if r_prev is not None:
                pd = r_prev.to_dict(split=split_label, seed=master_seed)
                pd["opponent_checkpoint"] = args.prev_checkpoint
                eval_payload["vs_prev"] = pd
            (run_dir / "eval.json").write_text(json.dumps(eval_payload, indent=2) + "\n")

            eval_sec = r_g.elapsed_sec + r_h.elapsed_sec + (r_prev.elapsed_sec if r_prev else 0.0)
            wall_hours = round((elapsed_train + t_eval_total + eval_sec) / 3600.0, 4)
            gpu_hours = round((elapsed_train * world_size + t_eval_total + eval_sec) / 3600.0, 4)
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
                    f"ZeroBerry-AS (top-{args.as_top_k}, {total_steps} steps): "
                    f"{r_h.win_rate * 100:.2f}% vs Hasty ({r_h.mean_spread:+.1f} pts), "
                    f"{r_g.win_rate * 100:.2f}% vs Greedy."
                ),
            }
            if r_prev is not None:
                idx_row["win_rate_vs_prev"] = eval_payload["vs_prev"]["win_rate"]
                idx_row["ci95_vs_prev"] = eval_payload["vs_prev"]["ci95"]
            append_run_index(idx_row)

        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
