#!/usr/bin/env python3
"""Train ZeroBerry-Belief (exact DP-normalized constrained multiset mixture) on 8xH100 DDP."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from zeroberry.env import GameContext
from zeroberry.models.belief import (
    BeliefModelConfig,
    ZeroBerryBeliefNet,
    dp_multiset_log_prob,
)
from zeroberry.models.policy import encode_bonus_types


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _load_dirs_npz(dir_paths: list[str | Path]) -> dict[str, np.ndarray]:
    files: list[Path] = []
    for dp in dir_paths:
        files.extend(sorted(Path(dp).glob("*.npz")))
    if not files:
        raise FileNotFoundError(f"No .npz shards found in {dir_paths}")
    keys = [
        "board_tiles",
        "board_is_blank",
        "last_placed_mask",
        "unseen",
        "my_rack",
        "scalars",
        "hist",
        "cf_feats",
        "true_kept_leave",
        "true_exchanged",
        "k_keep",
        "k_exch",
        "mtype",
        "bag_size",
    ]
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    pid_list: list[np.ndarray] = []
    for f in files:
        with np.load(f) as d:
            for k in keys:
                buckets[k].append(d[k])
            if "policy_id" in d.files:
                pid_list.append(d["policy_id"].astype(np.int32))
            else:
                pid_list.append(np.full((len(d["k_keep"]),), -1, dtype=np.int32))
    out = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    out["policy_id"] = np.concatenate(pid_list, axis=0)
    return out


@torch.no_grad()
def _eval_val(
    model: ZeroBerryBeliefNet,
    val_data: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    model.eval()
    N = len(val_data["k_keep"])
    log2 = math.log(2.0)

    d_keep_all = np.zeros((N,), dtype=np.float64)
    d_exch_all = np.zeros((N,), dtype=np.float64)
    nll_keep_all = np.zeros((N,), dtype=np.float64)
    nll_unif_all = np.zeros((N,), dtype=np.float64)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        bt = torch.from_numpy(val_data["board_tiles"][start:end]).to(device)
        bb = torch.from_numpy(val_data["board_is_blank"][start:end]).to(device)
        lpm = torch.from_numpy(val_data["last_placed_mask"][start:end]).to(device)
        u = torch.from_numpy(val_data["unseen"][start:end]).to(device)
        mr = torch.from_numpy(val_data["my_rack"][start:end]).to(device)
        sc = torch.from_numpy(val_data["scalars"][start:end]).float().to(device)
        h = torch.from_numpy(val_data["hist"][start:end]).float().to(device)
        cf = torch.from_numpy(val_data["cf_feats"][start:end]).float().to(device)
        lv = torch.from_numpy(val_data["true_kept_leave"][start:end]).to(device)
        ex = torch.from_numpy(val_data["true_exchanged"][start:end]).to(device)
        kk = torch.from_numpy(val_data["k_keep"][start:end]).to(device)
        ke = torch.from_numpy(val_data["k_exch"][start:end]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, bb, lpm, u, mr, sc, h, cf)

        lp_k, lpu_k = dp_multiset_log_prob(
            out["pi_logits"], out["f_keep"], u, lv, kk, model.log_comb_table
        )
        d_keep_all[start:end] = ((lp_k - lpu_k) / log2).cpu().numpy()
        nll_keep_all[start:end] = (-lp_k / log2).cpu().numpy()
        nll_unif_all[start:end] = (-lpu_k / log2).cpu().numpy()

        ex_mask = ke > 0
        if bool(ex_mask.any()):
            u_rem = (u.long() - lv.long()).clamp(min=0)
            lp_e, lpu_e = dp_multiset_log_prob(
                out["pi_logits"][ex_mask],
                out["f_exch"][ex_mask],
                u_rem[ex_mask],
                ex[ex_mask],
                ke[ex_mask],
                model.log_comb_table,
            )
            de = np.zeros((end - start,), dtype=np.float64)
            de[ex_mask.cpu().numpy()] = ((lp_e - lpu_e) / log2).cpu().numpy()
            d_exch_all[start:end] = de

    kk_np = val_data["k_keep"]
    ke_np = val_data["k_exch"]
    mt_np = val_data["mtype"]
    bag_np = val_data["bag_size"]

    mk = kk_np > 0
    me = ke_np > 0

    def _mean_where(arr: np.ndarray, m: np.ndarray) -> float:
        return float(arr[m].mean()) if np.any(m) else 0.0

    out_stats: dict[str, float] = {
        "val_bits_keep_all": _mean_where(d_keep_all, mk),
        "val_nll_bits_keep": _mean_where(nll_keep_all, mk),
        "val_unif_bits_keep": _mean_where(nll_unif_all, mk),
        "val_bits_keep_place": _mean_where(d_keep_all, mk & (mt_np == 0)),
        "val_bits_keep_exch": _mean_where(d_keep_all, mk & (mt_np == 1)),
        "val_bits_exch_tiles": _mean_where(d_exch_all, me),
        "val_bits_bag_ge35": _mean_where(d_keep_all, mk & (bag_np >= 35)),
        "val_bits_bag_15_34": _mean_where(d_keep_all, mk & (bag_np >= 15) & (bag_np <= 34)),
        "val_bits_bag_8_14": _mean_where(d_keep_all, mk & (bag_np >= 8) & (bag_np <= 14)),
        "val_bits_bag_1_7": _mean_where(d_keep_all, mk & (bag_np >= 1) & (bag_np <= 7)),
        "val_bits_k1_2": _mean_where(d_keep_all, mk & (kk_np <= 2)),
        "val_bits_k3_4": _mean_where(d_keep_all, mk & (kk_np >= 3) & (kk_np <= 4)),
        "val_bits_k5_7": _mean_where(d_keep_all, mk & (kk_np >= 5)),
    }
    pid_np = val_data.get("policy_id")
    if pid_np is not None:
        uniq = sorted(int(x) for x in np.unique(pid_np) if int(x) >= 0)
        if len(uniq) > 1:
            fam_vals = []
            for fid in uniq:
                fm = mk & (mt_np == 0) & (pid_np == fid)
                if np.any(fm):
                    fv = float(d_keep_all[fm].mean())
                    out_stats[f"val_bits_place_fam{fid}"] = fv
                    fam_vals.append(fv)
            if fam_vals:
                out_stats["val_bits_place_worst_fam"] = float(min(fam_vals))
    return out_stats


def main() -> int:
    p = argparse.ArgumentParser(description="Train ZeroBerry-Belief on 8xH100 DDP.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--train-dir", nargs="+", required=True)
    p.add_argument("--val-dir", required=True)
    p.add_argument("--val-search-dir", default=None, help="Optional held-out search/PEG self-play val directory.")
    p.add_argument("--d-board", type=int, default=128)
    p.add_argument("--n-board-blocks", type=int, default=6)
    p.add_argument("--d-tile", type=int, default=192)
    p.add_argument("--n-tile-layers", type=int, default=3)
    p.add_argument("--n-tile-heads", type=int, default=6)
    p.add_argument("--n-mix", type=int, default=4)
    p.add_argument("--use-unif-component", action="store_true", help="Include fixed exact-uniform hypergeometric prior as component 0 with learned state-dependent gate.")
    p.add_argument("--no-cf", action="store_true")
    p.add_argument("--head-init-std", type=float, default=0.01, help="Small symmetry-breaking init std for mixture heads (Astra A01).")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=256, help="Per-GPU batch size.")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--init-checkpoint", default=None, help="Optional warm-start Belief checkpoint (loads ema_state_dict or model_state_dict).")
    p.add_argument("--cf-dropout", type=float, default=0.0, help="Per-sample probability of zeroing cf_feats during training for cross-actor calibration.")
    p.add_argument("--late-bag-weight", type=float, default=1.0, help="Loss upweight factor for bag_size <= 14 samples.")
    p.add_argument("--exch-loss-weight", type=float, default=0.25, help="Weight on exchanged-tile NLL (set 1.0 for neutral loss).")
    p.add_argument("--exch-per-sample-norm", action="store_true", help="Normalize exchange NLL by total batch size B (true unweighted joint per-sample NLL) instead of n_exch.")
    p.add_argument("--aux-pres-weight", type=float, default=0.05, help="Weight on auxiliary presence BCE (set 0.0 for neutral loss).")
    p.add_argument("--exclude-family", type=int, nargs="*", default=None, help="Optional policy_id(s) to exclude from training (for rotated LOO folds).")
    p.add_argument("--max-train-samples", type=int, default=0, help="If >0, deterministically subsample training set to this size (for matched-N ablations).")
    p.add_argument("--no-index", action="store_true", help="Do not append this run to runs/index.jsonl (e.g. intermediate LOO fold checkpoints).")
    p.add_argument("--rung", type=int, default=7)
    p.add_argument("--gen", type=int, default=10)
    p.add_argument("--seed", type=int, default=8501)
    p.add_argument("--takeaway", default="")
    args = p.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    train_all = _load_dirs_npz(args.train_dir)
    if args.exclude_family:
        excl = set(int(x) for x in args.exclude_family)
        keep_mask = ~np.isin(train_all["policy_id"], list(excl))
        train_all = {k: v[keep_mask] for k, v in train_all.items()}
    n_total = len(train_all["k_keep"])
    # Deterministic global permutation so every DDP rank gets a balanced mix of all policies/search shards
    shuf_rng = np.random.default_rng(args.seed)
    gperm = shuf_rng.permutation(n_total)
    if args.max_train_samples > 0 and args.max_train_samples < n_total:
        gperm = gperm[: args.max_train_samples]
        n_total = args.max_train_samples
    n_local = n_total // world_size
    loc_idx = gperm[rank * n_local : (rank + 1) * n_local]
    train_data = {k: v[loc_idx] for k, v in train_all.items()}
    del train_all, gperm, loc_idx

    val_data = _load_dirs_npz([args.val_dir]) if is_main else {}
    val_search_data = _load_dirs_npz([args.val_search_dir]) if (is_main and args.val_search_dir) else {}

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)

    hist_len = int(train_data["hist"].shape[1])
    cf_dim = int(train_data["cf_feats"].shape[2])
    if args.init_checkpoint:
        ck_init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        mcfg = BeliefModelConfig.from_dict(ck_init["model_config"])
        if mcfg.cf_dim != cf_dim or mcfg.hist_len != hist_len:
            raise ValueError(
                f"Warm-start checkpoint (cf_dim={mcfg.cf_dim}, hist_len={mcfg.hist_len}) "
                f"incompatible with dataset (cf_dim={cf_dim}, hist_len={hist_len})"
            )
        model = ZeroBerryBeliefNet(mcfg, bonus_types=bonus_types).to(device)
        sd_init = ck_init.get("ema_state_dict") or ck_init["model_state_dict"]
        model.load_state_dict(sd_init, strict=True)
        if is_main:
            print(f"[belief:{args.run_id}] Warm-started from {args.init_checkpoint}", flush=True)
    else:
        mcfg = BeliefModelConfig(
            d_board=args.d_board,
            n_board_blocks=args.n_board_blocks,
            d_tile=args.d_tile,
            n_tile_layers=args.n_tile_layers,
            n_tile_heads=args.n_tile_heads,
            n_mix=args.n_mix,
            use_cf=not args.no_cf,
            cf_dim=cf_dim,
            hist_len=hist_len,
            use_unif_component=bool(args.use_unif_component),
            dropout=args.dropout,
            head_init_std=float(args.head_init_std),
        )
        model = ZeroBerryBeliefNet(mcfg, bonus_types=bonus_types).to(device)
    ema_model = copy.deepcopy(model).eval() if is_main else None
    n_params = sum(p.numel() for p in model.parameters())

    steps_per_epoch = n_local // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(500, total_steps // 10)

    if world_size > 1:
        ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    else:
        ddp_model = model

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_dir = Path("runs") / args.run_id
    ckpt_dir = Path("artifacts/checkpoints") / args.run_id
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[belief:{args.run_id}] params={n_params:,} train={n_total:,} (local={n_local:,}) "
            f"val={len(val_data['k_keep']):,} world_size={world_size} global_bs={args.batch_size*world_size} "
            f"steps={total_steps:,} (use_cf={mcfg.use_cf}, M={mcfg.n_mix})",
            flush=True,
        )
        (run_dir / "config.yaml").write_text(json.dumps({**vars(args), "model_config": mcfg.to_dict()}, indent=2) + "\n")

    wandb_run = None
    if is_main and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            wandb_run = wandb.init(project="zeroberry", name=args.run_id, config={**vars(args), "params": n_params})
        except Exception as e:
            print(f"[warn] wandb init failed: {e}", flush=True)

    rng = np.random.default_rng(args.seed + 17 * rank)
    t0 = time.perf_counter()
    step = 0
    best_bits = -1e9
    metrics_f = open(run_dir / "metrics.jsonl", "w") if is_main else None

    try:
        for ep in range(1, args.epochs + 1):
            perm = rng.permutation(n_local)
            ddp_model.train()
            for bi in range(steps_per_epoch):
                step += 1
                if step <= warmup_steps:
                    lr_now = args.lr * (step / max(warmup_steps, 1))
                else:
                    prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                    lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                idx = perm[bi * args.batch_size : (bi + 1) * args.batch_size]
                bt = torch.from_numpy(train_data["board_tiles"][idx]).to(device, non_blocking=True)
                bb = torch.from_numpy(train_data["board_is_blank"][idx]).to(device, non_blocking=True)
                lpm = torch.from_numpy(train_data["last_placed_mask"][idx]).to(device, non_blocking=True)
                u = torch.from_numpy(train_data["unseen"][idx]).to(device, non_blocking=True)
                mr = torch.from_numpy(train_data["my_rack"][idx]).to(device, non_blocking=True)
                sc = torch.from_numpy(train_data["scalars"][idx]).float().to(device, non_blocking=True)
                h = torch.from_numpy(train_data["hist"][idx]).float().to(device, non_blocking=True)
                cf = torch.from_numpy(train_data["cf_feats"][idx]).float().to(device, non_blocking=True)
                lv = torch.from_numpy(train_data["true_kept_leave"][idx]).to(device, non_blocking=True)
                ex = torch.from_numpy(train_data["true_exchanged"][idx]).to(device, non_blocking=True)
                kk = torch.from_numpy(train_data["k_keep"][idx]).to(device, non_blocking=True)
                ke = torch.from_numpy(train_data["k_exch"][idx]).to(device, non_blocking=True)
                bg = torch.from_numpy(train_data["bag_size"][idx]).to(device, non_blocking=True)

                if args.cf_dropout > 0.0:
                    drop_m = (torch.rand(cf.shape[0], device=device) < float(args.cf_dropout)).view(-1, 1, 1)
                    cf = cf.masked_fill(drop_m, 0.0)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = ddp_model(bt, bb, lpm, u, mr, sc, h, cf)

                mk = kk > 0
                sw = torch.where(bg <= 14, float(args.late_bag_weight), 1.0)
                lp_k, lpu_k = dp_multiset_log_prob(
                    out["pi_logits"], out["f_keep"], u, lv, kk, model.log_comb_table
                )
                w_keep = mk.float() * sw
                loss_keep = (-lp_k * w_keep).sum() / w_keep.sum().clamp(min=1.0)
                bits_tr = (((lp_k - lpu_k) / math.log(2.0)) * mk.float()).sum() / mk.float().sum().clamp(min=1.0)

                me = ke > 0
                if bool(me.any()):
                    u_rem = (u.long() - lv.long()).clamp(min=0)
                    lp_e, _ = dp_multiset_log_prob(
                        out["pi_logits"][me],
                        out["f_exch"][me],
                        u_rem[me],
                        ex[me],
                        ke[me],
                        model.log_comb_table,
                    )
                    if args.exch_per_sample_norm:
                        loss_exch = (-lp_e).sum() / float(len(ke))
                    else:
                        loss_exch = (-lp_e).mean()
                else:
                    # Keep f_exch in graph with 0 weight for DDP consistency
                    loss_exch = out["f_exch"].sum() * 0.0

                # Auxiliary per-tile presence BCE (masked to unseen > 0 & k_keep > 0)
                if args.aux_pres_weight > 0.0:
                    pres_tgt = (lv > 0).float()
                    pres_mask = ((u > 0) & mk.unsqueeze(1)).float()
                    bce_raw = F.binary_cross_entropy_with_logits(
                        out["aux_pres_logits"].float(), pres_tgt, reduction="none"
                    )
                    loss_pres = (bce_raw * pres_mask).sum() / pres_mask.sum().clamp(min=1.0)
                else:
                    # Keep aux_pres_logits in graph with 0 weight for DDP consistency
                    loss_pres = out["aux_pres_logits"].sum() * 0.0

                loss = loss_keep + float(args.exch_loss_weight) * loss_exch + float(args.aux_pres_weight) * loss_pres
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
                opt.step()

                if is_main and ema_model is not None:
                    with torch.no_grad():
                        d = args.ema_decay
                        for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                            p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
                        for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                            b_ema.copy_(b_cur)

                if is_main and (step == 1 or step % 200 == 0 or step == total_steps):
                    elapsed = time.perf_counter() - t0
                    rec = {
                        "step": step,
                        "epoch": round(step / max(steps_per_epoch, 1), 3),
                        "lr": lr_now,
                        "loss": float(loss.item()),
                        "loss_keep": float(loss_keep.item()),
                        "loss_exch": float(loss_exch.item()),
                        "loss_pres": float(loss_pres.item()),
                        "train_bits_keep": float(bits_tr.item()),
                        "grad_norm": grad_norm,
                        "steps_per_sec": round(step / max(elapsed, 1e-6), 2),
                    }
                    if metrics_f is not None:
                        metrics_f.write(json.dumps(rec) + "\n")
                        metrics_f.flush()
                    if wandb_run is not None:
                        wandb_run.log(rec, step=step)
                    print(
                        f"[belief:{args.run_id}] step {step:5d}/{total_steps} (ep {rec['epoch']:.2f}) "
                        f"loss={rec['loss']:.4f} keep={rec['loss_keep']:.4f} exch={rec['loss_exch']:.4f} "
                        f"dI={rec['train_bits_keep']:+.4f} bits gn={grad_norm:.2f} {rec['steps_per_sec']:.1f} step/s",
                        flush=True,
                    )

            # End-of-epoch held-out cross-policy validation
            if world_size > 1:
                dist.barrier()
            if is_main and ema_model is not None:
                vstats = _eval_val(ema_model, val_data, device)
                sel_metric = vstats["val_bits_keep_all"]
                if val_search_data:
                    vs = _eval_val(ema_model, val_search_data, device)
                    for k, v in vs.items():
                        vstats["search_" + k] = v
                    sel_metric = 0.5 * vstats["val_bits_keep_all"] + 0.5 * vs["val_bits_keep_all"]
                vstats["val_select_bits"] = sel_metric
                vstats["step"] = step
                vstats["epoch"] = ep
                if metrics_f is not None:
                    metrics_f.write(json.dumps(vstats) + "\n")
                    metrics_f.flush()
                if wandb_run is not None:
                    wandb_run.log(vstats, step=step)
                print(
                    f"[belief:{args.run_id} VAL-ZS ep={ep}] dI_all={vstats['val_bits_keep_all']:+.4f} bits "
                    f"(place={vstats['val_bits_keep_place']:+.4f}, exch_keep={vstats['val_bits_keep_exch']:+.4f}, "
                    f"exch_tiles={vstats['val_bits_exch_tiles']:+.4f}) | "
                    f"bag>=35:{vstats['val_bits_bag_ge35']:+.4f} 15..34:{vstats['val_bits_bag_15_34']:+.4f} "
                    f"8..14:{vstats['val_bits_bag_8_14']:+.4f} 1..7:{vstats['val_bits_bag_1_7']:+.4f}",
                    flush=True,
                )
                if val_search_data:
                    print(
                        f"[belief:{args.run_id} VAL-SRCH ep={ep}] dI_all={vstats['search_val_bits_keep_all']:+.4f} bits "
                        f"(place={vstats['search_val_bits_keep_place']:+.4f}, exch_keep={vstats['search_val_bits_keep_exch']:+.4f}) | "
                        f"bag>=35:{vstats['search_val_bits_bag_ge35']:+.4f} 15..34:{vstats['search_val_bits_bag_15_34']:+.4f} "
                        f"8..14:{vstats['search_val_bits_bag_8_14']:+.4f} 1..7:{vstats['search_val_bits_bag_1_7']:+.4f} | "
                        f"sel={sel_metric:+.4f}",
                        flush=True,
                    )
                payload = {
                    "model_config": mcfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_model.state_dict(),
                    "step": step,
                    "epoch": ep,
                    "val_stats": vstats,
                }
                if sel_metric > best_bits:
                    best_bits = sel_metric
                    torch.save(payload, ckpt_dir / "ckpt_best.pt")
                if ep == args.epochs:
                    torch.save(payload, ckpt_dir / "ckpt_final.pt")
                    (run_dir / "eval.json").write_text(json.dumps(vstats, indent=2) + "\n")
            if world_size > 1:
                dist.barrier()

        if is_main:
            wall_h = (time.perf_counter() - t0) / 3600.0
            parent_id = (
                Path(args.init_checkpoint).parent.name
                if args.init_checkpoint
                else "h100-r7-diag-oracle-leave-ceiling"
            )
            rec_idx = {
                "run_id": args.run_id,
                "rung": int(args.rung),
                "gen": int(args.gen),
                "git_sha": _git_sha(),
                "parent_run": parent_id,
                "eval_split": "val_heldout_actor_family",
                "val_bits_keep_all": round(best_bits, 4),
                "gpu_hours": round(wall_h * world_size, 3),
                "wall_hours": round(wall_h, 4),
                "status": "complete",
                "takeaway": args.takeaway or f"ZeroBerry-Belief ({n_params/1e6:.2f}M, M={mcfg.n_mix}, cf={mcfg.use_cf}): held-out cross-policy dI={best_bits:+.4f} bits over uniform hypergeometric.",
            }
            if not args.no_index:
                with open("runs/index.jsonl", "a") as f:
                    f.write(json.dumps(rec_idx) + "\n")
    finally:
        if metrics_f is not None:
            metrics_f.close()
        if wandb_run is not None:
            wandb_run.finish()
        if world_size > 1:
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
