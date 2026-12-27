#!/usr/bin/env python3
"""Rung 21 Gate 0 (Step 2) — Materialize Cache & Train Matched Gate 0 Arms.

Supports all 5 strictly matched neutral Gate 0 arms on the EXACT same solver dataset:
  1. `blind_as4_wdl`      : Matched-data blind ZeroBerry-AS (4L160) reconstructed from `drawn` tiles
  2. `eg0_as4_wdl`        : Open-hands ZeroBerryEG0Net (4L160, mode="wdl", lead-conditioned WDL CE)
  3. `eg0_as4_delta`      : Open-hands ZeroBerryEG0Net (4L160, mode="delta", lead-invariant 361-bin Δ CE)
  4. `eg0_as4_delta_half` : Same as `eg0_as4_delta` on 50% of train `game_seed`s (data scaling check)
  5. `eg0_as10_delta`     : Open-hands ZeroBerryEG0Net (10L256, mode="delta", capacity check)

Zero magic constants, zero bundled non-neutral loss weights, strict game_seed-grouped 90/10 split,
50% exact board-transpose symmetry augmentation, EMA 0.995, bf16 AMP.
"""

from __future__ import annotations

import argparse
import copy
import glob
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet  # noqa: E402
from zeroberry.models.eg0 import (  # noqa: E402
    EG0ModelConfig,
    ZeroBerryEG0Net,
    delta_logits_to_expected_delta,
    delta_logits_to_mover_wp,
    delta_to_bin,
    transpose_eg0_board_tensors,
    wdl_logits_to_mover_wp,
)
from zeroberry.models.qnet import get_transpose_sq_perm  # noqa: E402
from zeroberry.train import _ModelEMA  # noqa: E402


def _mat_worker(args_t: tuple[int, list[str]]) -> dict[str, np.ndarray]:
    wid, paths = args_t
    os.environ["OMP_NUM_THREADS"] = "1"
    raw: list[dict[str, Any]] = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            for ln in f:
                if ln.strip():
                    raw.append(json.loads(ln))
    n = len(raw)
    out = {
        "board_tiles": np.zeros((n, BOARD_SQUARES), dtype=np.uint8),
        "board_is_blank": np.zeros((n, BOARD_SQUARES), dtype=np.uint8),
        "cross_sets": np.zeros((n, BOARD_SQUARES, 2), dtype=np.uint32),
        "cross_scores": np.zeros((n, BOARD_SQUARES, 2), dtype=np.int16),
        "anchors": np.zeros((n, BOARD_SQUARES, 2), dtype=np.uint8),
        "mover_rack": np.zeros((n, ALPHABET_SIZE), dtype=np.uint8),
        "opp_rack": np.zeros((n, ALPHABET_SIZE), dtype=np.uint8),
        "my_score": np.zeros((n,), dtype=np.int16),
        "opp_score": np.zeros((n,), dtype=np.int16),
        "consec": np.zeros((n,), dtype=np.int16),
        "turn": np.zeros((n,), dtype=np.int16),
        "game_seed": np.zeros((n,), dtype=np.int64),
        "parent_bag": np.zeros((n,), dtype=np.uint8),
        "is_cf": np.zeros((n,), dtype=np.uint8),
        "ply_in_eg": np.zeros((n,), dtype=np.uint8),
        "exact_delta": np.zeros((n,), dtype=np.int16),
        "solved_ply": np.zeros((n,), dtype=np.int8),
        "movegens_ply0": np.zeros((n,), dtype=np.int32),
        "drawn": np.full((n, 2), -1, dtype=np.int8),
        "move_score": np.zeros((n,), dtype=np.int16),
        "tiles_played": np.zeros((n,), dtype=np.uint8),
        "is_bingo": np.zeros((n,), dtype=np.uint8),
        "np_sqs": np.full((n, 7), -1, dtype=np.int16),
    }
    B = 64
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=B, num_threads=2, include_diagnostics=False) as vec:
        for off in range(0, n, B):
            ch = raw[off : off + B]
            nu = len(ch)
            for j, rec in enumerate(ch):
                vec.load_cgp(rec["cgp"], slot=j, turn_number=int(rec["turn"]))
            lm = np.zeros((B,), dtype=np.uint8)
            lm[:nu] = 1
            obs, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False, env_mask=lm)
            sl = slice(off, off + nu)
            out["board_tiles"][sl] = obs.board_tiles[:nu].reshape(nu, BOARD_SQUARES)
            out["board_is_blank"][sl] = obs.board_is_blank[:nu].reshape(nu, BOARD_SQUARES)
            out["cross_sets"][sl] = obs.cross_sets[:nu].reshape(nu, BOARD_SQUARES, 2)
            out["cross_scores"][sl] = obs.cross_scores[:nu].reshape(nu, BOARD_SQUARES, 2)
            out["anchors"][sl] = obs.anchors[:nu].reshape(nu, BOARD_SQUARES, 2)
            out["mover_rack"][sl] = obs.my_rack[:nu]
            out["opp_rack"][sl] = obs.unseen_counts[:nu]
            out["my_score"][sl] = obs.my_score[:nu]
            out["opp_score"][sl] = obs.opp_score[:nu]
            out["consec"][sl] = obs.consecutive_scoreless[:nu]
            for j, rec in enumerate(ch):
                idx = off + j
                out["turn"][idx] = int(rec["turn"])
                out["game_seed"][idx] = int(rec["game_seed"])
                out["parent_bag"][idx] = int(rec["parent_bag"])
                out["is_cf"][idx] = 1 if rec.get("is_cf") else 0
                out["ply_in_eg"][idx] = int(rec.get("ply_in_eg", 0))
                out["exact_delta"][idx] = int(rec["exact_delta"])
                out["solved_ply"][idx] = int(rec["solved_ply"])
                out["movegens_ply0"][idx] = int(min(2_000_000_000, int(rec["movegens_ply0"])))
                dr = rec.get("drawn", [])
                for di, dv in enumerate(dr[:2]):
                    out["drawn"][idx, di] = int(dv)
                out["move_score"][idx] = int(rec.get("move_score", 0))
                out["tiles_played"][idx] = int(rec.get("tiles_played", 0))
                out["is_bingo"][idx] = int(rec.get("is_bingo", 0))
                nps = rec.get("np_sqs", [])
                for ni, nv in enumerate(nps[:7]):
                    out["np_sqs"][idx, ni] = int(nv)
    return out


def materialize_cache(shard_dir: str, cache_path: Path, workers: int = 16) -> dict[str, np.ndarray]:
    if cache_path.exists():
        print(f"[Gate0] Loading cached arrays from {cache_path}...", flush=True)
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}
    paths = sorted(glob.glob(str(ROOT_DIR / shard_dir / "*.jsonl.gz")))
    if not paths:
        raise FileNotFoundError(f"No shards found in {shard_dir}")
    t0 = time.perf_counter()
    nw = min(workers, len(paths))
    chunks: list[list[str]] = [[] for _ in range(nw)]
    for i, p in enumerate(paths):
        chunks[i % nw].append(p)
    print(f"[Gate0] Materializing {len(paths)} shards across {nw} workers into {cache_path}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(nw) as pool:
        parts = pool.map(_mat_worker, [(wi, chunks[wi]) for wi in range(nw)])
    merged = {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in parts[0].keys()}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **merged)
    n = int(merged["game_seed"].shape[0])
    print(f"[Gate0] Materialized {n:,} rows in {time.perf_counter()-t0:.1f}s -> {cache_path}", flush=True)
    return merged


def _make_split(game_seeds: np.ndarray, train_frac: float = 1.0, dev_frac: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(game_seeds)
    rng = np.random.default_rng(21000)
    rng.shuffle(uniq)
    n_dev = max(1, int(round(len(uniq) * dev_frac)))
    dev_seeds = set(int(x) for x in uniq[:n_dev])
    tr_all = uniq[n_dev:]
    n_tr = max(1, int(round(len(tr_all) * train_frac)))
    tr_seeds = set(int(x) for x in tr_all[:n_tr])
    tr_idx = np.array([i for i, s in enumerate(game_seeds) if int(s) in tr_seeds], dtype=np.int64)
    dv_idx = np.array([i for i, s in enumerate(game_seeds) if int(s) in dev_seeds], dtype=np.int64)
    return tr_idx, dv_idx


def _wp_bce(pred_wp: torch.Tensor, target_wp: torch.Tensor) -> torch.Tensor:
    p = pred_wp.float().clamp(1e-6, 1.0 - 1e-6)
    y = target_wp.float()
    return -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p))


def _prep_blind_batch(
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
    sq_perm: torch.Tensor | None,
    do_aug: bool,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Reconstruct exact pre-draw blind ZeroBerryASNet inputs from `(opp_rack, mover_rack, drawn)`."""
    n = len(idx)
    bt = torch.from_numpy(data["board_tiles"][idx]).to(device, non_blocking=True)
    bb = torch.from_numpy(data["board_is_blank"][idx]).to(device, non_blocking=True)
    cs = torch.from_numpy(data["cross_sets"][idx].astype(np.int32)).to(device, non_blocking=True)
    csc = torch.from_numpy(data["cross_scores"][idx]).to(device, non_blocking=True)
    anc = torch.from_numpy(data["anchors"][idx]).to(device, non_blocking=True)

    # Reconstruct newly_placed [N, 225]
    np_sqs = data["np_sqs"][idx]  # [N, 7]
    np_arr = np.zeros((n, BOARD_SQUARES), dtype=np.uint8)
    for k in range(7):
        v = np_sqs[:, k]
        m = v >= 0
        if np.any(m):
            np_arr[m, v[m]] = 1
    np_mask = torch.from_numpy(np_arr).to(device, non_blocking=True)

    # Reconstruct pre-draw leave = opp_rack - drawn, unseen = mover_rack + drawn
    leave_arr = data["opp_rack"][idx].astype(np.int16).copy()
    unseen_arr = data["mover_rack"][idx].astype(np.int16).copy()
    dr = data["drawn"][idx]
    pb = data["parent_bag"][idx]
    for k in range(2):
        v = dr[:, k]
        m = (k < pb) & (v >= 0)
        if np.any(m):
            rows_m = np.flatnonzero(m)
            tids = v[m]
            leave_arr[rows_m, tids] -= 1
            unseen_arr[rows_m, tids] += 1
    assert leave_arr.min() >= 0, "Invalid leave reconstruction!"

    leave_t = torch.from_numpy(leave_arr.astype(np.uint8)).to(device, non_blocking=True)
    unseen_t = torch.from_numpy(unseen_arr.astype(np.uint8)).to(device, non_blocking=True)

    ms = data["move_score"][idx].astype(np.int32)
    tp = data["tiles_played"][idx]
    ib = data["is_bingo"][idx]
    # Root mover's score after move = data["opp_score"]; opponent's score = data["my_score"]
    my_sc_pre = data["opp_score"][idx].astype(np.int32) - ms
    opp_sc_pre = data["my_score"][idx].astype(np.int32)
    opp_rk_sz = data["mover_rack"][idx].sum(axis=1).astype(np.int32)
    turn_pre = np.maximum(0, data["turn"][idx].astype(np.int32) - 1)
    pre_sc = np.stack([my_sc_pre, opp_sc_pre, pb.astype(np.int32), opp_rk_sz, np.zeros((n,), dtype=np.int32), turn_pre], axis=1)

    if do_aug and sq_perm is not None:
        flip = torch.rand((n,), device=device) < 0.5
        if flip.any():
            bt = torch.where(flip[:, None], bt.index_select(1, sq_perm), bt)
            bb = torch.where(flip[:, None], bb.index_select(1, sq_perm), bb)
            np_mask = torch.where(flip[:, None], np_mask.index_select(1, sq_perm), np_mask)
            cs = torch.where(flip[:, None, None], cs.index_select(1, sq_perm).flip(-1), cs)
            csc = torch.where(flip[:, None, None], csc.index_select(1, sq_perm).flip(-1), csc)
            anc = torch.where(flip[:, None, None], anc.index_select(1, sq_perm).flip(-1), anc)

    # Exact final spread from ROOT MOVER's (`us`'s) perspective:
    # fin_us = after_lead_us - exact_delta_opp = (opp_score - my_score) - exact_delta
    fin_us = (data["opp_score"][idx].astype(np.int32) - data["my_score"][idx].astype(np.int32)) - data["exact_delta"][idx].astype(np.int32)
    wdl_cls = np.where(fin_us > 0, 2, np.where(fin_us == 0, 1, 0)).astype(np.int64)
    wp_tgt = np.where(fin_us > 0, 1.0, np.where(fin_us == 0, 0.5, 0.0)).astype(np.float32)

    inp = {
        "board_tiles": bt,
        "board_is_blank": bb,
        "cross_sets": cs,
        "cross_scores": csc,
        "anchors": anc,
        "newly_placed": np_mask,
        "leave_counts": leave_t,
        "unseen_counts": unseen_t,
        "pre_scalars": torch.from_numpy(pre_sc).to(device, non_blocking=True),
        "move_type": torch.zeros((n,), device=device, dtype=torch.uint8),
        "move_score": torch.from_numpy(ms).to(device, non_blocking=True),
        "tiles_played": torch.from_numpy(tp).to(device, non_blocking=True),
        "is_bingo": torch.from_numpy(ib).to(device, non_blocking=True),
    }
    return inp, torch.from_numpy(wdl_cls).to(device, non_blocking=True), torch.from_numpy(wp_tgt).to(device, non_blocking=True)


def _prep_eg0_batch(
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
    sq_perm: torch.Tensor | None,
    do_aug: bool,
    mode: str,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(idx)
    bt = torch.from_numpy(data["board_tiles"][idx]).to(device, non_blocking=True)
    bb = torch.from_numpy(data["board_is_blank"][idx]).to(device, non_blocking=True)
    cs = torch.from_numpy(data["cross_sets"][idx].astype(np.int32)).to(device, non_blocking=True)
    csc = torch.from_numpy(data["cross_scores"][idx]).to(device, non_blocking=True)
    anc = torch.from_numpy(data["anchors"][idx]).to(device, non_blocking=True)
    mr = torch.from_numpy(data["mover_rack"][idx]).to(device, non_blocking=True)
    or_ = torch.from_numpy(data["opp_rack"][idx]).to(device, non_blocking=True)
    consec = torch.from_numpy(data["consec"][idx]).to(device, non_blocking=True)
    turn = torch.from_numpy(data["turn"][idx]).to(device, non_blocking=True)
    my_sc = torch.from_numpy(data["my_score"][idx]).to(device, non_blocking=True)
    opp_sc = torch.from_numpy(data["opp_score"][idx]).to(device, non_blocking=True)

    if do_aug and sq_perm is not None:
        flip = torch.rand((n,), device=device) < 0.5
        if flip.any():
            bt_t, bb_t, cs_t, csc_t, anc_t = transpose_eg0_board_tensors(bt, bb, cs, csc, anc, sq_perm)
            bt = torch.where(flip[:, None], bt_t, bt)
            bb = torch.where(flip[:, None], bb_t, bb)
            cs = torch.where(flip[:, None, None], cs_t, cs)
            csc = torch.where(flip[:, None, None], csc_t, csc)
            anc = torch.where(flip[:, None, None], anc_t, anc)

    ed = torch.from_numpy(data["exact_delta"][idx].astype(np.int32)).to(device, non_blocking=True)
    cur_lead = my_sc.int() - opp_sc.int()
    fin_mover = cur_lead + ed
    wp_mover = torch.where(fin_mover > 0, 1.0, torch.where(fin_mover == 0, 0.5, 0.0))

    inp: dict[str, torch.Tensor] = {
        "board_tiles": bt,
        "board_is_blank": bb,
        "cross_sets": cs,
        "cross_scores": csc,
        "anchors": anc,
        "mover_rack": mr,
        "opp_rack": or_,
        "consec": consec,
        "turn": turn,
    }
    if mode == "wdl":
        inp["my_score"] = my_sc
        inp["opp_score"] = opp_sc
        target = torch.where(fin_mover > 0, 2, torch.where(fin_mover == 0, 1, 0)).long()
    else:
        target = delta_to_bin(ed)
    return inp, target, cur_lead, wp_mover


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["cache_only", "blind_as4_wdl", "eg0_as4_wdl", "eg0_as4_delta", "eg0_as4_delta_half", "eg0_as10_delta"], required=True)
    ap.add_argument("--shard-dir", default="artifacts/tmp/r21_gate0_eg0_shards")
    ap.add_argument("--cache-path", default="artifacts/tmp/r21_gate0_eg0_cache.npz")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--out-dir", default="artifacts/tmp/r21_gate0_ckpts")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--train-frac", type=float, default=0.0, help="Optional override for train fraction (0=arm default)")
    ap.add_argument("--out-name", default="", help="Optional checkpoint filename stem (default: arm name)")
    ap.add_argument("--seed", type=int, default=21001)
    args = ap.parse_args()

    cache_p = ROOT_DIR / args.cache_path
    data = materialize_cache(args.shard_dir, cache_p, workers=16)
    if args.arm == "cache_only":
        return 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    sq_perm = get_transpose_sq_perm(device)
    rel = load_release_defaults(args.weights_dir, preset="search")

    train_frac = float(args.train_frac) if args.train_frac > 0.0 else (0.5 if args.arm == "eg0_as4_delta_half" else 1.0)
    run_tag = args.out_name if args.out_name else args.arm
    tr_idx, dv_idx = _make_split(data["game_seed"], train_frac=train_frac, dev_frac=0.10)

    is_blind = args.arm == "blind_as4_wdl"
    if is_blind:
        # Matched blind control uses exact parent_bag ∈ {1, 2} transitions where drawn tiles exist
        tr_idx = tr_idx[data["parent_bag"][tr_idx] > 0]
        dv_idx = dv_idx[data["parent_bag"][dv_idx] > 0]

    # Build & warm-start model
    if is_blind:
        ck = torch.load(rel["rollout_as_checkpoint"], map_location="cpu", weights_only=False)
        cfg_as = AfterstateModelConfig.from_dict(ck["model_config"])
        model: nn.Module = ZeroBerryASNet(cfg_as).to(device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        default_lr = 1.5e-4
        eg0_mode = "blind"
        model_cfg_dict = cfg_as.to_dict()
    else:
        is_10l = args.arm == "eg0_as10_delta"
        eg0_mode = "wdl" if args.arm == "eg0_as4_wdl" else "delta"
        as_ckpt = rel["as_checkpoint"] if is_10l else rel["rollout_as_checkpoint"]
        ck = torch.load(as_ckpt, map_location="cpu", weights_only=False)
        mc = ck["model_config"]
        cfg_eg0 = EG0ModelConfig(
            d_model=int(mc["d_model"]),
            n_heads=int(mc["n_heads"]),
            n_layers=int(mc["n_layers"]),
            d_ff=int(mc["d_ff"]),
            d_head_hidden=int(mc["d_head_hidden"]),
            dropout=0.0,
            mode=eg0_mode,
        )
        model = ZeroBerryEG0Net(cfg_eg0).to(device)
        loaded_keys = model.load_warmstart_from_as(as_ckpt)
        print(f"[{args.arm}] Warm-started {len(loaded_keys)} tensors from {Path(as_ckpt).name} ({model.num_parameters/1e6:.2f}M params)", flush=True)
        default_lr = 1.5e-4 if is_10l else 3.0e-4
        model_cfg_dict = cfg_eg0.to_dict()

    lr = args.lr if args.lr > 0 else default_lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    ema = _ModelEMA(model, decay=args.ema_decay)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    steps_per_ep = max(1, (len(tr_idx) + args.batch_size - 1) // args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_mult(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{run_tag}.pt"
    log_path = out_dir / f"{run_tag}.metrics.jsonl"

    print(f"[{run_tag}] train={len(tr_idx):,} dev={len(dv_idx):,} epochs={args.epochs} bs={args.batch_size} lr={lr:.1e} dev={device}", flush=True)

    @torch.inference_mode()
    def _eval_dev(eval_model: nn.Module) -> dict[str, float]:
        eval_model.eval()
        tot_loss = 0.0
        tot_wp_bce = 0.0
        tot_wp_acc = 0.0
        tot_mae = 0.0
        tot_n = 0
        tot_b12_bce = 0.0
        tot_b12_n = 0
        tot_p1_bce = 0.0
        tot_p1_n = 0
        pb_dv = data["parent_bag"][dv_idx]
        p1_dv = data["ply_in_eg"][dv_idx]
        for off in range(0, len(dv_idx), 512):
            sub = dv_idx[off : off + 512]
            nb = len(sub)
            is_b12 = torch.from_numpy((pb_dv[off : off + 512] > 0)).to(device)
            is_p1 = torch.from_numpy((p1_dv[off : off + 512] >= 1)).to(device)
            if is_blind:
                inp, tgt_cls, wp_tgt = _prep_blind_batch(data, sub, device, None, False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    wdl_l, _, _ = eval_model(**inp)
                loss_v = F.cross_entropy(wdl_l.float(), tgt_cls, reduction="sum").item()
                wp_p = wdl_logits_to_mover_wp(wdl_l)
                bce_v = _wp_bce(wp_p, wp_tgt)
                acc_v = ((wp_p > 0.5) == (wp_tgt > 0.5)).float().sum().item()
                mae_v = 0.0
            else:
                inp, tgt, cur_l, wp_tgt = _prep_eg0_batch(data, sub, device, None, False, eg0_mode)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = eval_model(**inp)
                loss_v = F.cross_entropy(logits.float(), tgt, reduction="sum").item()
                if eg0_mode == "delta":
                    wp_p = delta_logits_to_mover_wp(logits, cur_l)
                    ed_p = delta_logits_to_expected_delta(logits)
                    ed_t = torch.from_numpy(data["exact_delta"][sub].astype(np.float32)).to(device)
                    mae_v = (ed_p - ed_t).abs().sum().item()
                else:
                    wp_p = wdl_logits_to_mover_wp(logits)
                    mae_v = 0.0
                bce_v = _wp_bce(wp_p, wp_tgt)
                acc_v = ((wp_p > 0.5) == (wp_tgt > 0.5)).float().sum().item()
            tot_loss += loss_v
            tot_wp_bce += float(bce_v.sum().item())
            tot_wp_acc += acc_v
            tot_mae += mae_v
            tot_n += nb
            if is_b12.any():
                tot_b12_bce += float(bce_v[is_b12].sum().item())
                tot_b12_n += int(is_b12.sum().item())
            if is_p1.any():
                tot_p1_bce += float(bce_v[is_p1].sum().item())
                tot_p1_n += int(is_p1.sum().item())
        return {
            "dev_loss": tot_loss / max(1, tot_n),
            "dev_wp_bce": tot_wp_bce / max(1, tot_n),
            "dev_b12_wp_bce": tot_b12_bce / max(1, tot_b12_n),
            "dev_p1_wp_bce": tot_p1_bce / max(1, tot_p1_n),
            "dev_wp_acc": tot_wp_acc / max(1, tot_n),
            "dev_delta_mae": tot_mae / max(1, tot_n),
        }

    rng = np.random.default_rng(args.seed)
    best_metric = float("inf")
    best_ep = -1
    t0 = time.perf_counter()

    # Baseline epoch 0 eval (warm-start)
    m0 = _eval_dev(model)
    print(f"[{args.arm}] ep=00 (init) loss={m0['dev_loss']:.4f} wp_bce={m0['dev_wp_bce']:.4f} b12_bce={m0['dev_b12_wp_bce']:.4f} acc={100*m0['dev_wp_acc']:.2f}% mae={m0['dev_delta_mae']:.2f}", flush=True)

    with open(log_path, "w") as lf:
        lf.write(json.dumps({"epoch": 0, **m0}) + "\n")
        gstep = 0
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = tr_idx[rng.permutation(len(tr_idx))]
            tr_loss_sum = 0.0
            tr_n = 0
            for off in range(0, len(perm), args.batch_size):
                sub = perm[off : off + args.batch_size]
                opt.zero_grad(set_to_none=True)
                if is_blind:
                    inp, tgt_cls, _ = _prep_blind_batch(data, sub, device, sq_perm, True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        wdl_l, _, _ = model(**inp)
                        loss = F.cross_entropy(wdl_l.float(), tgt_cls)
                else:
                    inp, tgt, _, _ = _prep_eg0_batch(data, sub, device, sq_perm, True, eg0_mode)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(**inp)
                        loss = F.cross_entropy(logits.float(), tgt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                gstep += 1
                ema.update(model, gstep)
                tr_loss_sum += float(loss.item()) * len(sub)
                tr_n += len(sub)

            # Evaluate EMA weights on dev
            ema.apply_to(ema_model)
            md = _eval_dev(ema_model)

            tr_loss = tr_loss_sum / max(1, tr_n)
            sel = md["dev_loss"]
            is_best = sel < best_metric
            if is_best:
                best_metric = sel
                best_ep = ep
                torch.save(
                    {
                        "arm": args.arm,
                        "model_type": "as_blind" if is_blind else "eg0",
                        "model_config": model_cfg_dict,
                        "epoch": ep,
                        "step": gstep,
                        "dev_metrics": md,
                        "model_state_dict": {k: v.cpu() for k, v in ema_model.state_dict().items()},
                    },
                    ckpt_path,
                )

            rec = {"epoch": ep, "tr_loss": tr_loss, "elapsed_s": round(time.perf_counter() - t0, 1), "best": is_best, **md}
            lf.write(json.dumps(rec) + "\n")
            lf.flush()
            if ep % 5 == 0 or ep == 1 or ep == args.epochs or is_best:
                mark = "*" if is_best else " "
                print(
                    f"[{run_tag}] ep={ep:02d}{mark} tr={tr_loss:.4f} dv={md['dev_loss']:.4f} "
                    f"wp_bce={md['dev_wp_bce']:.4f} p0={md['dev_b12_wp_bce']:.4f} p1={md['dev_p1_wp_bce']:.4f} "
                    f"acc={100*md['dev_wp_acc']:.2f}% mae={md['dev_delta_mae']:.2f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

    print(f"[{run_tag}] DONE in {time.perf_counter()-t0:.1f}s! Best ep={best_ep} dev_loss={best_metric:.4f} -> {ckpt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
