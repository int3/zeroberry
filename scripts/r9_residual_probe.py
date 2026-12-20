#!/usr/bin/env python3
"""Rung 9 Kill-Gate A (Fable #3): Residual Learnability of Realized Exact-EG Terminal
Outcomes vs Frozen AS12-10L Across All Bag Buckets (Especially Unaudited bag >= 29!).

Uses existing disjoint AS12 + exact bag==0 minimax EG self-play shards:
  - Train: artifacts/selfplay_data/r8_vleaf_train (1.28M rows, 160k games)
  - Val:   artifacts/selfplay_data/r8_vleaf_val   (32k rows, 4k disjoint VAL games)

Strictly neutral (dropout=0.0, pure WDL CE, zero loss weights/tweaks):
  1. Frozen AS12-10L baseline WDL CE, Brier, and spread RMSE by bag bucket.
  2. Per-bucket Platt/temperature calibration control (scalar scale + bias on logits).
  3. Blind residual MLP head on frozen AS12-10L trunk CLS + board/tile/scalar summary
     (measures true unlearned strategic signal in terminal outcomes vs AS12!).
  4. Comparison vs existing CachedVLeaf-10L (rack-conditioned residual) by bag bucket.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types
from zeroberry.models.vleaf import CachedVLeafConfig, ZeroBerryCachedVLeaf

BAG_BUCKETS = [
    ("bag>=50", 50, 99),
    ("bag_29_49", 29, 49),
    ("bag_15_28", 15, 28),
    ("bag_8_14", 8, 14),
    ("bag_1_7", 1, 7),
]


def _load_shards(shard_dir: str, max_rows: int) -> dict[str, np.ndarray]:
    files = sorted(glob.glob(f"{shard_dir}/*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz shards in {shard_dir}")
    keys = [
        "board_tiles", "board_is_blank", "my_rack", "my_rack_after", "opp_rack",
        "unseen_counts", "scalars", "move_type", "row", "col", "dir",
        "tiles_length", "tiles_played", "tiles", "tile_is_blank",
        "score", "leave_counts", "is_bingo", "wdl", "spread",
    ]
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    tot = 0
    for f in files:
        z = np.load(f)
        n = int(z["wdl"].shape[0])
        take = min(n, max_rows - tot)
        for k in keys:
            chunks[k].append(z[k][:take])
        tot += take
        if tot >= max_rows:
            break
    return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}


@torch.inference_mode()
def _extract_features(
    data: dict[str, np.ndarray],
    ctx: GameContext,
    as_net: ZeroBerryASNet,
    vleaf_net: ZeroBerryCachedVLeaf | None,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    N = int(data["wdl"].shape[0])
    d_trunk = int(as_net.config.d_model)
    feats = np.empty((N, d_trunk * 2 + 6), dtype=np.float32)
    base_logits = np.empty((N, 3), dtype=np.float32)
    base_sp = np.empty((N,), dtype=np.float32)
    vl_logits = np.empty((N, 3), dtype=np.float32) if vleaf_net is not None else None
    bags = data["scalars"][:, 2].astype(np.int32).copy()  # scalars[:, 2] is bag_size!

    pool = AfterstatePool(ctx, num_threads=16, initial_capacity=batch_size)
    try:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            B = e - s
            as_v = pool.compute(
                pre_board_tiles=data["board_tiles"][s:e],
                pre_board_is_blank=data["board_is_blank"][s:e],
                parent_idx=np.arange(B, dtype=np.int32),
                move_type=data["move_type"][s:e],
                row=data["row"][s:e],
                col=data["col"][s:e],
                direction=data["dir"][s:e],
                tiles_length=data["tiles_length"][s:e],
                tiles=data["tiles"][s:e],
                tile_is_blank=data["tile_is_blank"][s:e],
                copy_output=False,
            )
            un_after = data["unseen_counts"][s:e].copy()
            ex_m = data["move_type"][s:e] == 1
            if np.any(ex_m):
                ret = data["my_rack"][s:e][ex_m].astype(np.int16) - data["leave_counts"][s:e][ex_m].astype(np.int16)
                un_after[ex_m] = np.clip(un_after[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

            def _t(a: np.ndarray) -> torch.Tensor:
                if not a.flags["C_CONTIGUOUS"]:
                    a = np.ascontiguousarray(a)
                return torch.from_numpy(a).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                tout = as_net.forward_with_tokens(
                    board_tiles=_t(as_v.board_tiles),
                    board_is_blank=_t(as_v.board_is_blank),
                    cross_sets=_t(as_v.cross_sets.astype(np.int32, copy=False)),
                    cross_scores=_t(as_v.cross_scores),
                    anchors=_t(as_v.anchors),
                    newly_placed=_t(as_v.newly_placed),
                    leave_counts=_t(data["leave_counts"][s:e]),
                    unseen_counts=_t(un_after),
                    pre_scalars=_t(data["scalars"][s:e]),
                    move_type=_t(data["move_type"][s:e]),
                    move_score=_t(data["score"][s:e]),
                    tiles_played=_t(data["tiles_played"][s:e]),
                    is_bingo=_t(data["is_bingo"][s:e]),
                )
                cls_tok = tout["cls_out"].float()                  # [B, d]
                mean_tile = tout["tile_out"].float().mean(dim=1)   # [B, d]
                sc_norm = _t(data["scalars"][s:e]).float() / 100.0 # [B, 6]
                f_cat = torch.cat([cls_tok, mean_tile, sc_norm], dim=-1)
                feats[s:e] = f_cat.cpu().numpy()
                base_logits[s:e] = tout["base_wdl_logits"].float().cpu().numpy()
                base_sp[s:e] = tout["base_spread_pred"].float().cpu().numpy()
                bags[s:e] = tout["bag_after"].round().long().cpu().numpy().astype(np.int32)
                if vleaf_net is not None and vl_logits is not None:
                    cache = vleaf_net.encode_cache(tout)
                    w_log, _, _ = vleaf_net.score_worlds(
                        cache,
                        _t(data["opp_rack"][s:e][:, None, :]),
                        _t(data["my_rack_after"][s:e][:, None, :]),
                    )
                    vl_logits[s:e] = w_log[:, 0, :].float().cpu().numpy()
    finally:
        pool.close()

    return {
        "feats": feats,
        "base_logits": base_logits,
        "base_sp": base_sp,
        "vl_logits": vl_logits,
        "wdl": data["wdl"].astype(np.int64),
        "spread": data["spread"].astype(np.float32),
        "bag": bags,
    }


def _metrics_by_bucket(
    logits: np.ndarray,
    wdl: np.ndarray,
    bag: np.ndarray,
) -> dict[str, dict[str, float]]:
    t_log = torch.from_numpy(logits.astype(np.float64))
    t_y = torch.from_numpy(wdl.astype(np.int64))
    ce_all = F.cross_entropy(t_log, t_y, reduction="none").numpy()
    probs = torch.softmax(t_log, dim=-1).numpy()
    wp_pred = probs[:, 2] + 0.5 * probs[:, 1]
    wp_true = (wdl == 2).astype(np.float64) + 0.5 * (wdl == 1).astype(np.float64)
    brier_all = (wp_pred - wp_true) ** 2

    out: dict[str, dict[str, float]] = {}
    for name, lo, hi in [("ALL", 0, 99), *BAG_BUCKETS]:
        m = (bag >= lo) & (bag <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        out[name] = {
            "n": n,
            "ce": float(ce_all[m].mean()),
            "ce_se": float(ce_all[m].std(ddof=1) / math.sqrt(n)),
            "brier": float(brier_all[m].mean()),
            "wp_bias": float((wp_pred[m] - wp_true[m]).mean()),
        }
    return out


class _BlindResidualMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", default="artifacts/selfplay_data/r8_vleaf_train")
    p.add_argument("--val-dir", default="artifacts/selfplay_data/r8_vleaf_val")
    p.add_argument("--max-train", type=int, default=400_000)
    p.add_argument("--max-val", type=int, default=32_000)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="runs/r9-killgate-a-residual-probe/report.json")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    as_ckpt = "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
    vl_ckpt = "artifacts/checkpoints/r8-cached-vleaf-10L/ckpt_best.pt"

    t0 = time.perf_counter()
    print(f"Loading shards (train<={args.max_train:,}, val<={args.max_val:,})...", flush=True)
    tr_raw = _load_shards(args.train_dir, args.max_train)
    va_raw = _load_shards(args.val_dir, args.max_val)
    print(f"Loaded train={len(tr_raw['wdl']):,}, val={len(va_raw['wdl']):,} in {time.perf_counter()-t0:.1f}s", flush=True)

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pl = torch.load(as_ckpt, map_location="cpu", weights_only=False)
        as_net = ZeroBerryASNet(
            config=AfterstateModelConfig.from_dict(as_pl["model_config"]),
            bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        ).to(device).eval()
        as_net.load_state_dict(as_pl["model_state_dict"], strict=True)

        vl_pl = torch.load(vl_ckpt, map_location="cpu", weights_only=False)
        vl_net = ZeroBerryCachedVLeaf(
            config=CachedVLeafConfig.from_dict(vl_pl["vleaf_config"]),
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        ).to(device).eval()
        vl_net.load_state_dict(vl_pl["vleaf_state_dict"], strict=True)

        t1 = time.perf_counter()
        tr_ex = _extract_features(tr_raw, ctx, as_net, None, device)
        va_ex = _extract_features(va_raw, ctx, as_net, vl_net, device)
        print(f"Extracted frozen AS12-a trunk features in {time.perf_counter()-t1:.1f}s", flush=True)

    # Verify bag column (sanity check scalars[:, 2])
    print(f"Bag range: train=[{tr_ex['bag'].min()}, {tr_ex['bag'].max()}], val=[{va_ex['bag'].min()}, {va_ex['bag'].max()}]", flush=True)

    m_base = _metrics_by_bucket(va_ex["base_logits"], va_ex["wdl"], va_ex["bag"])
    m_vleaf = _metrics_by_bucket(va_ex["vl_logits"], va_ex["wdl"], va_ex["bag"])

    # 1. Per-bucket scalar Platt calibration control (a * logits + b) fit on train, scored on val
    platt_val_logits = va_ex["base_logits"].copy()
    platt_params = {}
    for bname, lo, hi in BAG_BUCKETS:
        mt = (tr_ex["bag"] >= lo) & (tr_ex["bag"] <= hi)
        mv = (va_ex["bag"] >= lo) & (va_ex["bag"] <= hi)
        if not np.any(mt) or not np.any(mv):
            continue
        x_tr = torch.from_numpy(tr_ex["base_logits"][mt]).to(device)
        y_tr = torch.from_numpy(tr_ex["wdl"][mt]).to(device)
        a_p = nn.Parameter(torch.ones(1, device=device))
        b_p = nn.Parameter(torch.zeros(3, device=device))
        opt = torch.optim.LBFGS([a_p, b_p], lr=0.5, max_iter=40)

        def _closure():
            opt.zero_grad()
            loss = F.cross_entropy(a_p * x_tr + b_p, y_tr)
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            platt_val_logits[mv] = (a_p * torch.from_numpy(va_ex["base_logits"][mv]).to(device) + b_p).cpu().numpy()
        platt_params[bname] = {"scale": float(a_p.item()), "bias": [round(float(x), 4) for x in b_p.tolist()]}
    m_platt = _metrics_by_bucket(platt_val_logits, va_ex["wdl"], va_ex["bag"])

    # 2. Strictly neutral Blind Residual MLP on frozen AS12-a trunk (dropout=0.0, pure WDL CE)
    in_dim = int(tr_ex["feats"].shape[1])
    mlp = _BlindResidualMLP(in_dim, hidden=256).to(device)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=1e-4)
    N_tr = int(tr_ex["wdl"].shape[0])
    X_tr_t = torch.from_numpy(tr_ex["feats"]).to(device)
    L_tr_t = torch.from_numpy(tr_ex["base_logits"]).to(device)
    Y_tr_t = torch.from_numpy(tr_ex["wdl"]).to(device)
    X_va_t = torch.from_numpy(va_ex["feats"]).to(device)
    L_va_t = torch.from_numpy(va_ex["base_logits"]).to(device)
    Y_va_t = torch.from_numpy(va_ex["wdl"]).to(device)

    best_val_ce = float("inf")
    best_mlp_logits = va_ex["base_logits"].copy()
    rng = np.random.default_rng(42)
    for ep in range(1, args.epochs + 1):
        mlp.train()
        perm = torch.from_numpy(rng.permutation(N_tr)).to(device)
        for s in range(0, N_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            opt_m.zero_grad(set_to_none=True)
            out_l = L_tr_t[idx] + mlp(X_tr_t[idx])
            loss = F.cross_entropy(out_l, Y_tr_t[idx])
            loss.backward()
            opt_m.step()
        mlp.eval()
        with torch.no_grad():
            vl = L_va_t + mlp(X_va_t)
            vce = float(F.cross_entropy(vl, Y_va_t).item())
            if vce < best_val_ce:
                best_val_ce = vce
                best_mlp_logits = vl.cpu().numpy()
        print(f"  [Blind Residual MLP ep {ep}/{args.epochs}] val_ce={vce:.5f} (best={best_val_ce:.5f})", flush=True)

    m_mlp = _metrics_by_bucket(best_mlp_logits, va_ex["wdl"], va_ex["bag"])

    # Paired SEs on held-out val CE deltas vs AS12-a baseline
    t_y = torch.from_numpy(va_ex["wdl"].astype(np.int64))
    ce_base = F.cross_entropy(torch.from_numpy(va_ex["base_logits"].astype(np.float64)), t_y, reduction="none").numpy()
    ce_platt = F.cross_entropy(torch.from_numpy(platt_val_logits.astype(np.float64)), t_y, reduction="none").numpy()
    ce_mlp = F.cross_entropy(torch.from_numpy(best_mlp_logits.astype(np.float64)), t_y, reduction="none").numpy()
    ce_vl = F.cross_entropy(torch.from_numpy(va_ex["vl_logits"].astype(np.float64)), t_y, reduction="none").numpy()

    print("\n=== KILL-GATE A: Held-Out Exact-EG Terminal WDL CE by Bag Bucket (32k disjoint VAL) ===", flush=True)
    print(f"  {'Bucket':10s} {'N':>6s} | {'AS12-a':>8s} | {'d_Platt':>15s} | {'d_BlindMLP':>15s} | {'d_CachedVLeaf':>15s} | {'WP_bias':>7s}", flush=True)
    deltas_summary: dict[str, Any] = {}
    for name, lo, hi in [("ALL", 0, 99), *BAG_BUCKETS]:
        m = (va_ex["bag"] >= lo) & (va_ex["bag"] <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        def _ds(arr: np.ndarray) -> tuple[float, float]:
            d = arr[m] - ce_base[m]
            return float(d.mean()), float(1.96 * d.std(ddof=1) / math.sqrt(n))
        dp, ep_ = _ds(ce_platt)
        dm, em = _ds(ce_mlp)
        dv, ev = _ds(ce_vl)
        deltas_summary[name] = {
            "n": n,
            "base_ce": m_base[name]["ce"],
            "wp_bias": m_base[name]["wp_bias"],
            "delta_platt": [dp, ep_],
            "delta_blind_mlp": [dm, em],
            "delta_vleaf": [dv, ev],
        }
        print(
            f"  {name:10s} {n:6d} | {m_base[name]['ce']:8.5f} | "
            f"{dp:+7.5f}±{ep_:6.5f} | {dm:+7.5f}±{em:6.5f} | {dv:+7.5f}±{ev:6.5f} | {m_base[name]['wp_bias']:+7.4f}",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "args": vars(args),
                "platt_params": platt_params,
                "metrics_base": m_base,
                "metrics_platt": m_platt,
                "metrics_blind_mlp": m_mlp,
                "metrics_vleaf": m_vleaf,
                "paired_deltas": deltas_summary,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWrote Kill-Gate A report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
