#!/usr/bin/env python3
"""Rung 20 Gate 1 (Step 2) — Train Exact bag ∈ {1, 2} Distillation Specialists (AS-4L160, AS-10L, Q-Full, Q-Head).

Strictly follows Fable + Astra 6.3 anti-eyeballing rules:
  - Strict game_seed-grouped 90% / 10% train/dev split (zero sibling leakage; VAL offset=300k is 100% untouched!).
  - Pure neutral exact-WP binary cross-entropy (strictly proper scoring rule on exact unpruned bag 1/2 WP;
    preserves all optimal ties; WP-only, zero `first_win` spread-bound corruption; zero hand-picked temperatures!).
  - Exact 50% board-transpose symmetry augmentation (`get_transpose_sq_perm`).
  - Supports `--train-frac` (e.g. 0.5 vs 1.0) for Fable's data-scaling learning curve check.
  - Saves drop-in checkpoints compatible with `AfterStateRerankerPolicy` and `NeuralQPolicy`.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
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
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroberryASNet  # noqa: E402
from zeroberry.models.qnet import (  # noqa: E402
    CoarseQHead,
    ModelConfig,
    ZeroberryQNet,
    get_transpose_sq_perm,
    q_trunk_fingerprint,
)
from zeroberry.train import _ModelEMA  # noqa: E402

MAX_K = 24


def _load_and_materialize_dataset(shard_dir: str, ctx: GameContext) -> dict[str, np.ndarray]:
    """Load JSONL.GZ shards and materialize compact pre-move & CSR arrays once in C (~15s for 20k states)."""
    paths = sorted(glob.glob(str(ROOT_DIR / shard_dir / "*.jsonl.gz")))
    if not paths:
        raise FileNotFoundError(f"No shards in {shard_dir}")
    raw: list[dict[str, Any]] = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            for ln in f:
                if ln.strip():
                    raw.append(json.loads(ln))
    N = len(raw)
    t0 = time.perf_counter()
    print(f"[Gate1 Train] Materializing {N:,} states from {len(paths)} shards in C...", flush=True)

    data = {
        "game_seed": np.zeros((N,), dtype=np.int64),
        "bag_size": np.zeros((N,), dtype=np.uint8),
        "is_cf": np.zeros((N,), dtype=np.uint8),
        "board_tiles": np.zeros((N, BOARD_SQUARES), dtype=np.uint8),
        "board_is_blank": np.zeros((N, BOARD_SQUARES), dtype=np.uint8),
        "cross_sets": np.zeros((N, BOARD_SQUARES, 2), dtype=np.uint32),
        "cross_scores": np.zeros((N, BOARD_SQUARES, 2), dtype=np.int16),
        "anchors": np.zeros((N, BOARD_SQUARES, 2), dtype=np.uint8),
        "my_rack": np.zeros((N, ALPHABET_SIZE), dtype=np.uint8),
        "unseen_counts": np.zeros((N, ALPHABET_SIZE), dtype=np.uint8),
        "scalars": np.zeros((N, 6), dtype=np.int16),
        "num_cands": np.zeros((N,), dtype=np.int32),
        "move_type": np.full((N, MAX_K), 2, dtype=np.uint8),  # pad as PASS
        "row": np.zeros((N, MAX_K), dtype=np.uint8),
        "col": np.zeros((N, MAX_K), dtype=np.uint8),
        "dir": np.zeros((N, MAX_K), dtype=np.uint8),
        "tiles_length": np.zeros((N, MAX_K), dtype=np.uint8),
        "tiles_played": np.zeros((N, MAX_K), dtype=np.uint8),
        "tiles": np.zeros((N, MAX_K, 15), dtype=np.uint8),
        "tile_is_blank": np.zeros((N, MAX_K, 15), dtype=np.uint8),
        "score": np.zeros((N, MAX_K), dtype=np.int16),
        "leave_counts": np.zeros((N, MAX_K, ALPHABET_SIZE), dtype=np.uint8),
        "is_bingo": np.zeros((N, MAX_K), dtype=np.uint8),
        "exact_wp": np.zeros((N, MAX_K), dtype=np.float32),
    }

    with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec:
        for i, rec in enumerate(raw):
            vec.load_cgp(rec["cgp"], slot=0, turn_number=20)
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo = int(csr.move_offsets[0])
            mls = rec["cand_locals"][:MAX_K]
            wps = rec["exact_wp"][:MAX_K]
            k = len(mls)
            data["game_seed"][i] = int(rec["game_seed"])
            data["bag_size"][i] = int(rec["bag_size"])
            data["is_cf"][i] = 1 if rec.get("is_cf") else 0
            data["board_tiles"][i] = obs.board_tiles[0].reshape(BOARD_SQUARES)
            data["board_is_blank"][i] = obs.board_is_blank[0].reshape(BOARD_SQUARES)
            data["cross_sets"][i] = obs.cross_sets[0].reshape(BOARD_SQUARES, 2)
            data["cross_scores"][i] = obs.cross_scores[0].reshape(BOARD_SQUARES, 2)
            data["anchors"][i] = obs.anchors[0].reshape(BOARD_SQUARES, 2)
            data["my_rack"][i] = obs.my_rack[0]
            data["unseen_counts"][i] = obs.unseen_counts[0]
            data["scalars"][i] = obs.scalars[0, :6]
            data["num_cands"][i] = k
            for j, ml in enumerate(mls):
                g = lo + int(ml)
                data["move_type"][i, j] = csr.move_type[g]
                data["row"][i, j] = csr.row[g]
                data["col"][i, j] = csr.col[g]
                data["dir"][i, j] = csr.dir[g]
                data["tiles_length"][i, j] = csr.tiles_length[g]
                data["tiles_played"][i, j] = csr.tiles_played[g]
                data["tiles"][i, j] = csr.tiles[g]
                data["tile_is_blank"][i, j] = csr.tile_is_blank[g]
                data["score"][i, j] = csr.score[g]
                data["leave_counts"][i, j] = csr.leave_counts[g]
                data["is_bingo"][i, j] = csr.is_bingo[g]
                data["exact_wp"][i, j] = float(wps[j])
    print(f"  Materialized {N:,} states cleanly in {time.perf_counter()-t0:.1f}s.", flush=True)
    return data


def _game_grouped_split(game_seeds: np.ndarray, dev_frac: float = 0.10, seed: int = 20261226) -> tuple[np.ndarray, np.ndarray]:
    uniq = np.unique(game_seeds)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_dev = max(1, int(round(dev_frac * perm.size)))
    dev_set = set(int(x) for x in perm[:n_dev])
    is_dev = np.array([int(g) in dev_set for g in game_seeds], dtype=bool)
    return np.flatnonzero(~is_dev), np.flatnonzero(is_dev)


def _wp_bce_loss(wp_pred: torch.Tensor, wp_tgt: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Strictly proper neutral Bernoulli cross-entropy on exact WP (zero magic constants!)."""
    p = wp_pred.float().clamp(1e-6, 1.0 - 1e-6)
    y = wp_tgt.float().clamp(0.0, 1.0)
    bce = -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p))
    m = valid_mask.float()
    return (bce * m).sum() / m.sum().clamp_min(1.0)


def _eval_as(
    model: ZeroberryASNet,
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    as_pool: AfterstatePool,
    device: torch.device,
    bs: int = 64,
) -> dict[str, float]:
    model.eval()
    tot_bce = 0.0
    tot_cnt = 0.0
    regrets = []
    b1_regs, b2_regs = [], []
    with torch.inference_mode():
        for s in range(0, idx.size, bs):
            sub = idx[s : s + bs]
            nb = int(sub.size)
            pre_bt = data["board_tiles"][sub]
            pre_bb = data["board_is_blank"][sub]
            pre_rack = data["my_rack"][sub]
            pre_un = data["unseen_counts"][sub]
            pre_sc = data["scalars"][sub]
            nc = data["num_cands"][sub]
            mt = data["move_type"][sub]
            parent_bk = np.repeat(np.arange(nb, dtype=np.int32), MAX_K)
            as_v = as_pool.compute(
                pre_board_tiles=pre_bt, pre_board_is_blank=pre_bb, parent_idx=parent_bk,
                move_type=mt.reshape(-1), row=data["row"][sub].reshape(-1), col=data["col"][sub].reshape(-1),
                direction=data["dir"][sub].reshape(-1), tiles_length=data["tiles_length"][sub].reshape(-1),
                tiles=data["tiles"][sub].reshape(-1, 15), tile_is_blank=data["tile_is_blank"][sub].reshape(-1, 15),
                copy_output=False,
            )
            lv_flat = data["leave_counts"][sub].reshape(-1, ALPHABET_SIZE)
            mt_flat = mt.reshape(-1)
            un_flat = np.repeat(pre_un, MAX_K, axis=0)
            em = mt_flat == 1
            if np.any(em):
                rk_rep = np.repeat(pre_rack, MAX_K, axis=0)
                ret = rk_rep[em].astype(np.int16) - lv_flat[em].astype(np.int16)
                un_flat[em] = np.clip(un_flat[em].astype(np.int16) + ret, 0, 255).astype(np.uint8)

            def _t(a):
                return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wdl, _, _ = model(
                    _t(as_v.board_tiles), _t(as_v.board_is_blank),
                    _t(as_v.cross_sets.astype(np.int32, copy=False)), _t(as_v.cross_scores),
                    _t(as_v.anchors), _t(as_v.newly_placed), _t(lv_flat), _t(un_flat),
                    _t(np.repeat(pre_sc, MAX_K, axis=0)), _t(mt_flat),
                    _t(data["score"][sub].reshape(-1)), _t(data["tiles_played"][sub].reshape(-1)),
                    _t(data["is_bingo"][sub].reshape(-1)),
                )
            probs = torch.softmax(wdl.float(), dim=-1)
            wp_p = (probs[:, 2] + 0.5 * probs[:, 1]).view(nb, MAX_K)
            wp_y = _t(data["exact_wp"][sub])
            vm = torch.arange(MAX_K, device=device)[None, :] < _t(nc)[:, None]
            p_cl = wp_p.clamp(1e-6, 1.0 - 1e-6)
            bce = -(wp_y * torch.log(p_cl) + (1.0 - wp_y) * torch.log(1.0 - p_cl))
            tot_bce += float((bce * vm.float()).sum().item())
            tot_cnt += float(vm.float().sum().item())

            wp_p_np = wp_p.cpu().numpy()
            wp_y_np = data["exact_wp"][sub]
            bags = data["bag_size"][sub]
            for j in range(nb):
                k = int(nc[j])
                pick = int(np.argmax(wp_p_np[j, :k]))
                reg = float(np.max(wp_y_np[j, :k]) - wp_y_np[j, pick])
                regrets.append(reg)
                if int(bags[j]) == 1:
                    b1_regs.append(reg)
                else:
                    b2_regs.append(reg)
    return {
        "dev_bce": round(tot_bce / max(1.0, tot_cnt), 5),
        "dev_regret_pct": round(100.0 * float(np.mean(regrets)), 3),
        "dev_bag1_regret_pct": round(100.0 * float(np.mean(b1_regs)), 3) if b1_regs else 0.0,
        "dev_bag2_regret_pct": round(100.0 * float(np.mean(b2_regs)), 3) if b2_regs else 0.0,
    }


def _train_as(args: argparse.Namespace, data: dict[str, np.ndarray], tr_idx: np.ndarray, dev_idx: np.ndarray, ctx: GameContext, device: torch.device) -> dict[str, Any]:
    rel = load_release_defaults(args.weights_dir, preset="search")
    init_ckpt = rel["rollout_as_checkpoint"] if args.arch == "as4" else rel["as_checkpoint"]
    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    mcfg = AfterstateModelConfig(**payload["model_config"])
    model = ZeroberryASNet(mcfg).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)

    bs = int(args.batch_size)
    as_pool = AfterstatePool(ctx, num_threads=12, initial_capacity=bs * MAX_K)
    sq_perm = get_transpose_sq_perm().to(device)
    ema = _ModelEMA(model, decay=args.ema_decay)

    base_metrics = _eval_as(model, data, dev_idx, as_pool, device, bs=bs)
    print(f"[{args.arch}] Init (epoch 0): {base_metrics}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, tr_idx.size // bs)
    tot_steps = int(round(steps_per_ep * args.epochs))
    warmup = max(10, int(0.05 * tot_steps))
    rng = np.random.default_rng(args.seed)
    parent_bk = np.repeat(np.arange(bs, dtype=np.int32), MAX_K)
    k_grid = torch.arange(MAX_K, device=device)[None, :]

    best_reg = base_metrics["dev_regret_pct"]
    best_bce = base_metrics["dev_bce"]
    ckpt_dir = ROOT_DIR / "artifacts/checkpoints" / args.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "ckpt_best.pt"

    def _save(p: Path, step: int, use_ema: bool = True):
        sd = ema.state_dict_for_model(model) if use_ema else model.state_dict()
        torch.save({
            "run_id": args.run_id, "step": step, "model_type": "ZeroberryASNet",
            "model_config": mcfg.to_dict(),
            "model_state_dict": {k: v.detach().cpu() for k, v in sd.items()},
        }, p)

    _save(best_path, 0, use_ema=False)
    perm = rng.permutation(tr_idx)
    ptr = 0
    history = [{"epoch": 0.0, **base_metrics}]
    t0 = time.perf_counter()

    for step in range(1, tot_steps + 1):
        model.train()
        if step <= warmup:
            lr_now = args.lr * float(step) / float(warmup)
        else:
            prog = (step - warmup) / max(1, tot_steps - warmup)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if ptr + bs > perm.size:
            perm = rng.permutation(tr_idx)
            ptr = 0
        sub = perm[ptr : ptr + bs]
        ptr += bs

        pre_bt = data["board_tiles"][sub]
        pre_bb = data["board_is_blank"][sub]
        pre_rack = data["my_rack"][sub]
        pre_un = data["unseen_counts"][sub]
        pre_sc = data["scalars"][sub]
        nc = data["num_cands"][sub]
        mt = data["move_type"][sub]
        as_v = as_pool.compute(
            pre_board_tiles=pre_bt, pre_board_is_blank=pre_bb, parent_idx=parent_bk,
            move_type=mt.reshape(-1), row=data["row"][sub].reshape(-1), col=data["col"][sub].reshape(-1),
            direction=data["dir"][sub].reshape(-1), tiles_length=data["tiles_length"][sub].reshape(-1),
            tiles=data["tiles"][sub].reshape(-1, 15), tile_is_blank=data["tile_is_blank"][sub].reshape(-1, 15),
            copy_output=False,
        )
        lv_flat = data["leave_counts"][sub].reshape(-1, ALPHABET_SIZE)
        mt_flat = mt.reshape(-1)
        un_flat = np.repeat(pre_un, MAX_K, axis=0)
        em = mt_flat == 1
        if np.any(em):
            rk_rep = np.repeat(pre_rack, MAX_K, axis=0)
            ret = rk_rep[em].astype(np.int16) - lv_flat[em].astype(np.int16)
            un_flat[em] = np.clip(un_flat[em].astype(np.int16) + ret, 0, 255).astype(np.uint8)

        def _t(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

        bt_t, bb_t = _t(as_v.board_tiles), _t(as_v.board_is_blank)
        cs_t, csc_t = _t(as_v.cross_sets.astype(np.int32, copy=False)), _t(as_v.cross_scores)
        anc_t, np_t = _t(as_v.anchors), _t(as_v.newly_placed)
        # 50% exact board-transpose augmentation
        flip_p = torch.rand((bs,), device=device) < 0.5
        flip_bk = flip_p.repeat_interleave(MAX_K)
        if torch.any(flip_bk):
            bt_t = torch.where(flip_bk.unsqueeze(1), bt_t[:, sq_perm], bt_t)
            bb_t = torch.where(flip_bk.unsqueeze(1), bb_t[:, sq_perm], bb_t)
            np_t = torch.where(flip_bk.unsqueeze(1), np_t[:, sq_perm], np_t)
            cs_t = torch.where(flip_bk.view(-1, 1, 1), cs_t[:, sq_perm].flip(-1), cs_t)
            csc_t = torch.where(flip_bk.view(-1, 1, 1), csc_t[:, sq_perm].flip(-1), csc_t)
            anc_t = torch.where(flip_bk.view(-1, 1, 1), anc_t[:, sq_perm].flip(-1), anc_t)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wdl, _, _ = model(
                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, _t(lv_flat), _t(un_flat),
                _t(np.repeat(pre_sc, MAX_K, axis=0)), _t(mt_flat),
                _t(data["score"][sub].reshape(-1)), _t(data["tiles_played"][sub].reshape(-1)),
                _t(data["is_bingo"][sub].reshape(-1)),
            )
            probs = torch.softmax(wdl.float(), dim=-1)
            wp_p = (probs[:, 2] + 0.5 * probs[:, 1]).view(bs, MAX_K)
            vm = k_grid < _t(nc)[:, None]
            loss = _wp_bce_loss(wp_p, _t(data["exact_wp"][sub]), vm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model, step)

        if step % steps_per_ep == 0 or step == tot_steps:
            ep = round(step / steps_per_ep, 2)
            # Evaluate EMA weights cleanly
            orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema.state_dict_for_model(model))
            ev = _eval_as(model, data, dev_idx, as_pool, device, bs=bs)
            model.load_state_dict(orig_sd)
            history.append({"epoch": ep, **ev})
            mark = ""
            if ev["dev_bce"] < best_bce:
                best_bce = ev["dev_bce"]
                best_reg = ev["dev_regret_pct"]
                _save(best_path, step, use_ema=True)
                mark = " *BEST*"
            print(f"[{args.arch}] ep={ep:4.1f}/{args.epochs:4.1f} ({time.perf_counter()-t0:.1f}s) lr={lr_now:.2e} {ev}{mark}", flush=True)

    as_pool.close()
    return {"arch": args.arch, "run_id": args.run_id, "n_train": int(tr_idx.size), "n_dev": int(dev_idx.size), "best_path": str(best_path), "init": base_metrics, "best_bce": best_bce, "best_regret_pct": best_reg, "history": history}


def _eval_q(model: ZeroberryQNet, data: dict[str, np.ndarray], idx: np.ndarray, device: torch.device, bs: int = 128, coarse_head: CoarseQHead | None = None) -> dict[str, float]:
    model.eval()
    if coarse_head is not None:
        coarse_head.eval()
    tot_bce = tot_cnt = 0.0
    regrets, top4_regs, top8_regs = [], [], []
    with torch.inference_mode():
        for s in range(0, idx.size, bs):
            sub = idx[s : s + bs]
            nb = int(sub.size)
            def _t(a): return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
            bt, bb = _t(data["board_tiles"][sub]), _t(data["board_is_blank"][sub])
            cs, csc = _t(data["cross_sets"][sub].astype(np.int32, copy=False)), _t(data["cross_scores"][sub])
            anc, rk, un, sca = _t(data["anchors"][sub]), _t(data["my_rack"][sub]), _t(data["unseen_counts"][sub]), _t(data["scalars"][sub])
            cur_lead = (sca[:, 0].float() - sca[:, 1].float())
            nc = data["num_cands"][sub]
            ei = torch.arange(nb, device=device, dtype=torch.int32).repeat_interleave(MAX_K)
            mt = _t(data["move_type"][sub].reshape(-1))
            rw = _t(data["row"][sub].reshape(-1))
            cl = _t(data["col"][sub].reshape(-1))
            dr = _t(data["dir"][sub].reshape(-1))
            tl = _t(data["tiles_length"][sub].reshape(-1))
            tp = _t(data["tiles_played"][sub].reshape(-1))
            ti = _t(data["tiles"][sub].reshape(-1, 15))
            tb = _t(data["tile_is_blank"][sub].reshape(-1, 15))
            sc = _t(data["score"][sub].reshape(-1))
            lv = _t(data["leave_counts"][sub].reshape(-1, ALPHABET_SIZE))
            bg = _t(data["is_bingo"][sub].reshape(-1))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cls_h, sq_q, tile_ctx, _, _ = model.encode_board_with_perim(bt, bb, cs, csc, anc, rk, un, sca)
                if coarse_head is not None:
                    scores = coarse_head(cls_h, sq_q, tile_ctx, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg).float().view(nb, MAX_K)
                    wp_p = torch.sigmoid(scores)
                else:
                    sq_if, tb_b, tb_i = model.precompute_move_tables(sq_q)
                    wdl, _ = model._score_moves_chunk(
                        cls_h, sq_q, tile_ctx, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg,
                        cur_lead=cur_lead, sq_inter_flat=sq_if, tb_base_lut=tb_b, tb_inter_lut=tb_i, max_move_len=15,
                    )
                    probs = torch.softmax(wdl.float(), dim=-1)
                    wp_p = (probs[:, 2] + 0.5 * probs[:, 1]).view(nb, MAX_K)
            wp_y = _t(data["exact_wp"][sub])
            vm = torch.arange(MAX_K, device=device)[None, :] < _t(nc)[:, None]
            p_cl = wp_p.clamp(1e-6, 1.0 - 1e-6)
            bce = -(wp_y * torch.log(p_cl) + (1.0 - wp_y) * torch.log(1.0 - p_cl))
            tot_bce += float((bce * vm.float()).sum().item())
            tot_cnt += float(vm.float().sum().item())

            wp_p_np = wp_p.cpu().numpy()
            wp_y_np = data["exact_wp"][sub]
            for j in range(nb):
                k = int(nc[j])
                ord_p = np.argsort(-wp_p_np[j, :k])
                mx = float(np.max(wp_y_np[j, :k]))
                regrets.append(mx - float(wp_y_np[j, ord_p[0]]))
                top4_regs.append(mx - float(np.max(wp_y_np[j, ord_p[:min(4, k)]])))
                top8_regs.append(mx - float(np.max(wp_y_np[j, ord_p[:min(8, k)]])))
    return {
        "dev_bce": round(tot_bce / max(1.0, tot_cnt), 5),
        "dev_top1_regret_pct": round(100.0 * float(np.mean(regrets)), 3),
        "dev_top4_prop_regret_pct": round(100.0 * float(np.mean(top4_regs)), 3),
        "dev_top8_prop_regret_pct": round(100.0 * float(np.mean(top8_regs)), 3),
    }


def _train_q(args: argparse.Namespace, data: dict[str, np.ndarray], tr_idx: np.ndarray, dev_idx: np.ndarray, device: torch.device) -> dict[str, Any]:
    rel = load_release_defaults(args.weights_dir, preset="search")
    payload = torch.load(rel["agent"], map_location="cpu", weights_only=False)
    qcfg = ModelConfig(**payload["model_config"])
    model = ZeroberryQNet(qcfg).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)

    is_head = (args.arch == "q_head")
    coarse_head = None
    if is_head:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        coarse_head = CoarseQHead(d_q_hidden=qcfg.d_q_hidden, n_lv=8).to(device)
        train_params = list(coarse_head.parameters())
        ema = _ModelEMA(coarse_head, decay=args.ema_decay)
    else:
        train_params = list(model.parameters())
        ema = _ModelEMA(model, decay=args.ema_decay)

    bs = int(args.batch_size)
    sq_perm = get_transpose_sq_perm().to(device)
    base_metrics = _eval_q(model, data, dev_idx, device, bs=bs, coarse_head=coarse_head)
    print(f"[{args.arch}] Init (epoch 0): {base_metrics}", flush=True)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-4)
    steps_per_ep = max(1, tr_idx.size // bs)
    tot_steps = int(round(steps_per_ep * args.epochs))
    warmup = max(10, int(0.05 * tot_steps))
    rng = np.random.default_rng(args.seed)
    k_grid = torch.arange(MAX_K, device=device)[None, :]

    best_bce = base_metrics["dev_bce"]
    best_top4 = base_metrics["dev_top4_prop_regret_pct"]
    ckpt_dir = ROOT_DIR / "artifacts/checkpoints" / args.run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "ckpt_best.pt"

    def _save(p: Path, step: int, use_ema: bool = True):
        if is_head:
            assert coarse_head is not None
            sd = ema.state_dict_for_model(coarse_head) if use_ema else coarse_head.state_dict()
            torch.save({
                "run_id": args.run_id, "step": step, "model_type": "CoarseQHead",
                "d_q_hidden": qcfg.d_q_hidden, "n_lv": 8,
                "q_trunk_sha256": q_trunk_fingerprint(model),
                "state_dict": {k: v.detach().cpu() for k, v in sd.items()},
            }, p)
        else:
            sd = ema.state_dict_for_model(model) if use_ema else model.state_dict()
            torch.save({
                "run_id": args.run_id, "step": step, "model_type": "ZeroberryQNet",
                "model_config": qcfg.to_dict(),
                "model_state_dict": {k: v.detach().cpu() for k, v in sd.items()},
            }, p)

    _save(best_path, 0, use_ema=False)
    perm = rng.permutation(tr_idx)
    ptr = 0
    history = [{"epoch": 0.0, **base_metrics}]
    t0 = time.perf_counter()

    for step in range(1, tot_steps + 1):
        if is_head:
            assert coarse_head is not None
            coarse_head.train()
        else:
            model.train()
        if step <= warmup:
            lr_now = args.lr * float(step) / float(warmup)
        else:
            prog = (step - warmup) / max(1, tot_steps - warmup)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        if ptr + bs > perm.size:
            perm = rng.permutation(tr_idx)
            ptr = 0
        sub = perm[ptr : ptr + bs]
        ptr += bs
        def _t(a): return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

        bt, bb = _t(data["board_tiles"][sub]), _t(data["board_is_blank"][sub])
        cs, csc = _t(data["cross_sets"][sub].astype(np.int32, copy=False)), _t(data["cross_scores"][sub])
        anc, rk, un, sca = _t(data["anchors"][sub]), _t(data["my_rack"][sub]), _t(data["unseen_counts"][sub]), _t(data["scalars"][sub])
        rw = _t(data["row"][sub])
        cl = _t(data["col"][sub])
        dr = _t(data["dir"][sub])
        # 50% exact board-transpose augmentation (swap row<->col and flip dir 0<->1!)
        flip_p = torch.rand((bs,), device=device) < 0.5
        if torch.any(flip_p):
            bt = torch.where(flip_p.unsqueeze(1), bt[:, sq_perm], bt)
            bb = torch.where(flip_p.unsqueeze(1), bb[:, sq_perm], bb)
            cs = torch.where(flip_p.view(-1, 1, 1), cs[:, sq_perm].flip(-1), cs)
            csc = torch.where(flip_p.view(-1, 1, 1), csc[:, sq_perm].flip(-1), csc)
            anc = torch.where(flip_p.view(-1, 1, 1), anc[:, sq_perm].flip(-1), anc)
            rw_new = torch.where(flip_p.unsqueeze(1), cl, rw)
            cl_new = torch.where(flip_p.unsqueeze(1), rw, cl)
            dr_new = torch.where(flip_p.unsqueeze(1), 1 - dr, dr)
            rw, cl, dr = rw_new, cl_new, dr_new

        cur_lead = (sca[:, 0].float() - sca[:, 1].float())
        nc = _t(data["num_cands"][sub])
        ei = torch.arange(bs, device=device, dtype=torch.int32).repeat_interleave(MAX_K)
        mt = _t(data["move_type"][sub].reshape(-1))
        tl = _t(data["tiles_length"][sub].reshape(-1))
        tp = _t(data["tiles_played"][sub].reshape(-1))
        ti = _t(data["tiles"][sub].reshape(-1, 15))
        tb = _t(data["tile_is_blank"][sub].reshape(-1, 15))
        sc = _t(data["score"][sub].reshape(-1))
        lv = _t(data["leave_counts"][sub].reshape(-1, ALPHABET_SIZE))
        bg = _t(data["is_bingo"][sub].reshape(-1))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_head:
                with torch.no_grad():
                    cls_h, sq_q, tile_ctx, _, _ = model.encode_board_with_perim(bt, bb, cs, csc, anc, rk, un, sca)
                assert coarse_head is not None
                scores = coarse_head(cls_h, sq_q, tile_ctx, ei, mt, rw.reshape(-1), cl.reshape(-1), dr.reshape(-1), tl, tp, ti, tb, sc, lv, bg).float().view(bs, MAX_K)
                wp_p = torch.sigmoid(scores)
            else:
                cls_h, sq_q, tile_ctx, _, _ = model.encode_board_with_perim(bt, bb, cs, csc, anc, rk, un, sca)
                sq_if, tb_b, tb_i = model.precompute_move_tables(sq_q)
                wdl, _ = model._score_moves_chunk(
                    cls_h, sq_q, tile_ctx, ei, mt, rw.reshape(-1), cl.reshape(-1), dr.reshape(-1), tl, tp, ti, tb, sc, lv, bg,
                    cur_lead=cur_lead, sq_inter_flat=sq_if, tb_base_lut=tb_b, tb_inter_lut=tb_i, max_move_len=15,
                )
                probs = torch.softmax(wdl.float(), dim=-1)
                wp_p = (probs[:, 2] + 0.5 * probs[:, 1]).view(bs, MAX_K)
            vm = k_grid < nc[:, None]
            loss = _wp_bce_loss(wp_p, _t(data["exact_wp"][sub]), vm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        ema.update(coarse_head if is_head else model, step)

        if step % steps_per_ep == 0 or step == tot_steps:
            ep = round(step / steps_per_ep, 2)
            tgt_m = coarse_head if is_head else model
            assert tgt_m is not None
            orig_sd = {k: v.detach().clone() for k, v in tgt_m.state_dict().items()}
            tgt_m.load_state_dict(ema.state_dict_for_model(tgt_m))
            ev = _eval_q(model, data, dev_idx, device, bs=bs, coarse_head=coarse_head)
            tgt_m.load_state_dict(orig_sd)
            history.append({"epoch": ep, **ev})
            mark = ""
            if ev["dev_bce"] < best_bce:
                best_bce = ev["dev_bce"]
                best_top4 = ev["dev_top4_prop_regret_pct"]
                _save(best_path, step, use_ema=True)
                mark = " *BEST*"
            print(f"[{args.arch}] ep={ep:4.1f}/{args.epochs:4.1f} ({time.perf_counter()-t0:.1f}s) lr={lr_now:.2e} {ev}{mark}", flush=True)

    return {"arch": args.arch, "run_id": args.run_id, "n_train": int(tr_idx.size), "n_dev": int(dev_idx.size), "best_path": str(best_path), "init": base_metrics, "best_bce": best_bce, "best_top4_regret_pct": best_top4, "history": history}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["as4", "as10", "q_full", "q_head"], required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--shard-dir", default="artifacts/tmp/r20_gate1_bag12_shards")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--train-frac", type=float, default=1.0, help="Fraction of train games to use (e.g. 0.5 vs 1.0 for learning curve).")
    ap.add_argument("--epochs", type=float, default=8.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.gpu)

    with GameContext() as ctx:
        data = _load_and_materialize_dataset(args.shard_dir, ctx)
        tr_idx, dev_idx = _game_grouped_split(data["game_seed"], dev_frac=0.10, seed=20261226)
        if args.train_frac < 1.0:
            # Game-grouped subsampling of training games for clean learning curve!
            tr_games = np.unique(data["game_seed"][tr_idx])
            rng_s = np.random.default_rng(args.seed + 77)
            keep_g = set(int(g) for g in rng_s.permutation(tr_games)[: max(1, int(round(args.train_frac * tr_games.size)))])
            tr_idx = np.array([i for i in tr_idx if int(data["game_seed"][i]) in keep_g], dtype=np.int64)
        print(f"[Gate1 Train:{args.run_id}] arch={args.arch} train={tr_idx.size:,} dev={dev_idx.size:,} (train_frac={args.train_frac})", flush=True)

        if args.arch in ("as4", "as10"):
            summary = _train_as(args, data, tr_idx, dev_idx, ctx, device)
        else:
            summary = _train_q(args, data, tr_idx, dev_idx, device)

    out_dir = ROOT_DIR / "runs/r20-bag12-rollout"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"gate1_train_{args.run_id}.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
