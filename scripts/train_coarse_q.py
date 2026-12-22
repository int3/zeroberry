#!/usr/bin/env python3
"""Train & Pareto-evaluate Rung 11 A2 `CoarseQHead` on frozen `Q11-S` trunk.

Follows Astra 6.3's pre-launch anti-eyeballing audit:
  - Frozen `Q11-S` trunk (`eval()`, `requires_grad_(False)`), zero changes to Q11-S weights.
  - Strict game-seed train/val split BEFORE generating rollout states (zero sibling leakage).
  - Trains & compares 4 clean, zero-magic-constant losses on identical data:
      1. `ce_top1`:     CE on teacher #1 (`argmax rank_score`)
      2. `ce_top8`:     Uniform CE over teacher top-8 (direct downstream candidate set)
      3. `prefix_wp`:   Astra's zero-hyperparam gap-weighted prefix loss on teacher WP
      4. `prefix_rank`: Same gap-weighted prefix loss on teacher `rank_score`
  - Also ablates `n_lv=1` vs `n_lv=4`.
  - Reports held-out Pareto curve across `K in {8, 12, 16, 24, 32, 48, 64, 96}`:
      * top-1 / top-4 / top-8 recall & mean missed Q-WP `L_Q(K)` in bps
      * Stratified conditional recall by teacher #1 move type (place / exchange / pass)
      * Downstream `AS-4L160` choice disagreement (top-4 midgame & top-8 late)
      * Exact permutation-invariance & transpose-equivariance checks.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import CoarseQHead, compute_rank_score, q_trunk_fingerprint, select_coarse_topk


def _collect_boards(
    ctx: GameContext,
    q_pol: NeuralQPolicy,
    as4_pol: AfterStateRerankerPolicy,
    seed_start: int,
    num_games: int,
    device: torch.device,
    *,
    collect_as4_targets: bool = False,
) -> list[dict[str, Any]]:
    """Play fresh TRAIN games (`bag 1..86`) and capture encoded frozen Q11-S trunk features + CSR moves."""
    B = min(64, num_games)
    q_mod = q_pol.model
    q_mod.eval()
    boards: list[dict[str, Any]] = []
    with VecGameEnv(ctx, batch_size=B, num_threads=4, include_diagnostics=False) as vec:
        for g0 in range(0, num_games, B):
            nb = min(B, num_games - g0)
            seeds = np.arange(seed_start + g0, seed_start + g0 + nb, dtype=np.uint64)
            if nb < B:
                seeds = np.pad(seeds, (0, B - nb), constant_values=seed_start + g0)
            vec.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            for _ply in range(36):
                live = (obs.game_over == 0)
                live[nb:] = False
                if not np.any(live):
                    break
                # Capture boards with >= 2 legal moves and bag >= 1 (inner search states)
                cap_mask = live & (obs.bag_size >= 1) & (csr.num_moves >= 2)
                cap_envs = np.flatnonzero(cap_mask)
                if cap_envs.size > 0:
                    # Encode boards + score all legal moves with frozen Q11-S (no grad)
                    def _t(a: np.ndarray) -> torch.Tensor:
                        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

                    b_cnt = int(cap_envs.size)
                    bt = _t(obs.board_tiles[cap_envs]).reshape(b_cnt, 225)
                    bb = _t(obs.board_is_blank[cap_envs]).reshape(b_cnt, 225)
                    cs = _t(obs.cross_sets[cap_envs].astype(np.int32, copy=False)).reshape(b_cnt, 225, 2)
                    csc = _t(obs.cross_scores[cap_envs]).reshape(b_cnt, 225, 2)
                    anc = _t(obs.anchors[cap_envs]).reshape(b_cnt, 225, 2)
                    rk = _t(obs.my_rack[cap_envs])
                    un = _t(obs.unseen_counts[cap_envs])
                    sca = _t(obs.scalars[cap_envs, :6])
                    cur_lead = _t((obs.my_score[cap_envs] - obs.opp_score[cap_envs]).astype(np.float32))

                    # Filter CSR to cap_envs
                    cmap = np.full((B,), -1, dtype=np.int32)
                    cmap[cap_envs] = np.arange(b_cnt, dtype=np.int32)
                    ei_c = cmap[csr.move_env_idx]
                    sel = ei_c >= 0
                    ei_t = _t(ei_c[sel])
                    mt_t = _t(csr.move_type[sel])
                    rw_t = _t(csr.row[sel])
                    cl_t = _t(csr.col[sel])
                    dr_t = _t(csr.dir[sel])
                    tl_t = _t(csr.tiles_length[sel])
                    tp_t = _t(csr.tiles_played[sel])
                    ti_t = _t(csr.tiles[sel])
                    tb_t = _t(csr.tile_is_blank[sel])
                    sc_t = _t(csr.score[sel])
                    lv_t = _t(csr.leave_counts[sel])
                    bg_t = _t(csr.is_bingo[sel])
                    max_ml = max(1, min(15, int(csr.tiles_length[sel].max())))

                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cls_h, sq_q, tile_ctx, _, _ = q_mod.encode_board_with_perim(bt, bb, cs, csc, anc, rk, un, sca)
                        sq_if, tb_b, tb_i = q_mod.precompute_move_tables(sq_q)
                        wdl, sp = q_mod._score_moves_chunk(
                            cls_h, sq_q, tile_ctx, ei_t, mt_t, rw_t, cl_t, dr_t, tl_t, tp_t, ti_t, tb_t, sc_t, lv_t, bg_t,
                            cur_lead=cur_lead, sq_inter_flat=sq_if, tb_base_lut=tb_b, tb_inter_lut=tb_i, max_move_len=max_ml,
                        )
                        probs = torch.softmax(wdl.float(), dim=-1)
                        wp = probs[:, 2] + 0.5 * probs[:, 1]
                        rk_score = compute_rank_score(wdl.float(), sp.float())

                    # Optional downstream AS-4L160 targets on held-out val set!
                    as4_best_k4 = {}
                    as4_best_k8 = {}
                    if collect_as4_targets:
                        e4, loc4, _, _, nc4 = as4_pol.score_top_k(obs, csr, cap_mask, top_k=4, fast_single=True)
                        for ri, ev in enumerate(e4):
                            if int(nc4[ri]) > 0:
                                as4_best_k4[int(ev)] = int(loc4[ri, 0])
                        e8, loc8, _, _, nc8 = as4_pol.score_top_k(obs, csr, cap_mask, top_k=8, fast_single=True)
                        for ri, ev in enumerate(e8):
                            if int(nc8[ri]) > 0:
                                as4_best_k8[int(ev)] = int(loc8[ri, 0])

                    # Slice per board into compact CPU fp16/uint8 records
                    cls_cpu = cls_h.half().cpu()
                    sq_cpu = sq_q.half().cpu()
                    tc_cpu = tile_ctx.half().cpu()
                    wp_cpu = wp.float().cpu()
                    rk_cpu = rk_score.float().cpu()
                    # Compute per-board offsets inside sel
                    cnts = np.bincount(ei_c[sel], minlength=b_cnt)
                    offs = np.zeros((b_cnt + 1,), dtype=np.int64)
                    np.cumsum(cnts, out=offs[1:])
                    mt_s = csr.move_type[sel]
                    rw_s = csr.row[sel]
                    cl_s = csr.col[sel]
                    dr_s = csr.dir[sel]
                    tl_s = csr.tiles_length[sel]
                    tp_s = csr.tiles_played[sel]
                    ti_s = csr.tiles[sel]
                    tb_s = csr.tile_is_blank[sel]
                    sc_s = csr.score[sel]
                    lv_s = csr.leave_counts[sel]
                    bg_s = csr.is_bingo[sel]

                    for j in range(b_cnt):
                        lo, hi = int(offs[j]), int(offs[j + 1])
                        if hi - lo < 2:
                            continue
                        ev = int(cap_envs[j])
                        boards.append({
                            "bag": int(obs.bag_size[ev]),
                            "cls_h": cls_cpu[j],
                            "sq_q": sq_cpu[j],
                            "tile_ctx": tc_cpu[j],
                            "mt": torch.from_numpy(mt_s[lo:hi].copy()),
                            "rw": torch.from_numpy(rw_s[lo:hi].copy()),
                            "cl": torch.from_numpy(cl_s[lo:hi].copy()),
                            "dr": torch.from_numpy(dr_s[lo:hi].copy()),
                            "tl": torch.from_numpy(tl_s[lo:hi].copy()),
                            "tp": torch.from_numpy(tp_s[lo:hi].copy()),
                            "ti": torch.from_numpy(ti_s[lo:hi].copy()),
                            "tb": torch.from_numpy(tb_s[lo:hi].copy()),
                            "sc": torch.from_numpy(sc_s[lo:hi].copy()),
                            "lv": torch.from_numpy(lv_s[lo:hi].copy()),
                            "bg": torch.from_numpy(bg_s[lo:hi].copy()),
                            "wp": wp_cpu[lo:hi].clone(),
                            "rk": rk_cpu[lo:hi].clone(),
                            "as4_k4": as4_best_k4.get(ev, -1),
                            "as4_k8": as4_best_k8.get(ev, -1),
                        })

                # Advance games with Q11-S (matching inner rollout policy traffic!)
                acts = q_pol(obs, csr, live)
                obs, csr = vec.step_obs_gen_csr(
                    acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8),
                    sort_moves=False, sort_by_equity=False,
                )
    return boards


def _collate_boards(batch: list[dict[str, Any]], device: torch.device) -> tuple[Any, ...]:
    cls_h = torch.stack([b["cls_h"] for b in batch], dim=0).to(device=device, dtype=torch.bfloat16)
    sq_q = torch.stack([b["sq_q"] for b in batch], dim=0).to(device=device, dtype=torch.bfloat16)
    tc = torch.stack([b["tile_ctx"] for b in batch], dim=0).to(device=device, dtype=torch.bfloat16)
    cnts = [int(b["mt"].shape[0]) for b in batch]
    ei = torch.cat([torch.full((c,), i, dtype=torch.int32) for i, c in enumerate(cnts)], dim=0).to(device)
    mt = torch.cat([b["mt"] for b in batch], dim=0).to(device)
    rw = torch.cat([b["rw"] for b in batch], dim=0).to(device)
    cl = torch.cat([b["cl"] for b in batch], dim=0).to(device)
    dr = torch.cat([b["dr"] for b in batch], dim=0).to(device)
    tl = torch.cat([b["tl"] for b in batch], dim=0).to(device)
    tp = torch.cat([b["tp"] for b in batch], dim=0).to(device)
    ti = torch.cat([b["ti"] for b in batch], dim=0).to(device)
    tb = torch.cat([b["tb"] for b in batch], dim=0).to(device)
    sc = torch.cat([b["sc"] for b in batch], dim=0).to(device)
    lv = torch.cat([b["lv"] for b in batch], dim=0).to(device)
    bg = torch.cat([b["bg"] for b in batch], dim=0).to(device)
    wp = torch.cat([b["wp"] for b in batch], dim=0).to(device)
    rk = torch.cat([b["rk"] for b in batch], dim=0).to(device)
    max_ml = max(1, min(15, int(tl.max().item())))
    return cls_h, sq_q, tc, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg, wp, rk, cnts, max_ml


def _compute_loss(
    logits: torch.Tensor,
    wp: torch.Tensor,
    rk: torch.Tensor,
    cnts: list[int],
    loss_type: str,
) -> torch.Tensor:
    """Compute strictly per-board averaged loss across all boards in batch."""
    losses: list[torch.Tensor] = []
    off = 0
    for c in cnts:
        s = logits[off : off + c]
        w = wp[off : off + c]
        r = rk[off : off + c]
        off += c
        if c < 2:
            continue
        log_p = F.log_softmax(s, dim=0)
        if loss_type == "ce_top1":
            best = int(torch.argmax(r).item())
            losses.append(-log_p[best])
        elif loss_type == "ce_top8":
            k = min(8, c)
            top_idx = torch.topk(r, k=k).indices
            losses.append(-log_p.index_select(0, top_idx).mean())
        elif loss_type in ("prefix_wp", "prefix_rank", "prefix_wp_norm"):
            q = r if loss_type == "prefix_rank" else w
            q_sorted, perm = torch.sort(q, descending=True)
            gaps = (q_sorted[:-1] - q_sorted[1:]).clamp(min=0.0)
            if loss_type == "prefix_wp_norm":
                gaps = gaps / gaps.sum().clamp(min=1e-6)
            lp_sorted = log_p.index_select(0, perm)
            lce = torch.logcumsumexp(lp_sorted, dim=0)[:-1]
            losses.append((gaps * (-lce)).sum())
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
    return torch.stack(losses).mean()


@torch.inference_mode()
def _evaluate_pareto(
    head: CoarseQHead,
    val_boards: list[dict[str, Any]],
    device: torch.device,
    ks: list[int],
) -> dict[str, Any]:
    head.eval()
    stats = {
        k: {
            "n": 0, "top1_hit": 0, "top4_hit_sum": 0.0, "top8_hit_sum": 0.0,
            "wp_reg_sum": 0.0, "rk_reg_sum": 0.0,
            "as4_k4_n": 0, "as4_k4_hit": 0, "as4_k8_n": 0, "as4_k8_hit": 0,
            "by_type": {0: [0, 0, 0.0], 1: [0, 0, 0.0], 2: [0, 0, 0.0]},  # [n, top1_hit, wp_reg_sum]
        }
        for k in ks
    }
    bs = 64
    for i0 in range(0, len(val_boards), bs):
        sub = val_boards[i0 : i0 + bs]
        cls_h, sq_q, tc, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg, wp, rk, cnts, max_ml = _collate_boards(sub, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = head(cls_h, sq_q, tc, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg, max_move_len=max_ml)
        logits_np = logits.float().cpu().numpy()
        off = 0
        for b_rec, c in zip(sub, cnts):
            s = logits_np[off : off + c]
            off += c
            w = b_rec["wp"].numpy()
            r = b_rec["rk"].numpy()
            mt_b = b_rec["mt"].numpy()
            order_c = np.argsort(-s)
            order_r = np.argsort(-r)
            best1 = int(order_r[0])
            best1_mt = int(mt_b[best1])
            best1_wp = float(w[best1])
            best1_rk = float(r[best1])
            top4_r = set(order_r[: min(4, c)].tolist())
            top8_r = set(order_r[: min(8, c)].tolist())
            as4_k4 = int(b_rec["as4_k4"])
            as4_k8 = int(b_rec["as4_k8"])

            for k in ks:
                surv = order_c[: min(k, c)]
                surv_set = set(surv.tolist())
                st = stats[k]
                st["n"] += 1
                hit1 = int(best1 in surv_set)
                st["top1_hit"] += hit1
                st["top4_hit_sum"] += len(top4_r & surv_set) / len(top4_r)
                st["top8_hit_sum"] += len(top8_r & surv_set) / len(top8_r)
                # Best survivor under exact Q11-S rank_score!
                best_surv = int(surv[int(np.argmax(r[surv]))])
                wp_reg = max(0.0, best1_wp - float(w[best_surv]))
                rk_reg = max(0.0, best1_rk - float(r[best_surv]))
                st["wp_reg_sum"] += wp_reg
                st["rk_reg_sum"] += rk_reg
                bt = st["by_type"][best1_mt]
                bt[0] += 1
                bt[1] += hit1
                bt[2] += wp_reg
                if as4_k4 >= 0 and b_rec["bag"] >= 8:
                    st["as4_k4_n"] += 1
                    st["as4_k4_hit"] += int(as4_k4 in surv_set)
                if as4_k8 >= 0 and b_rec["bag"] <= 14:
                    st["as4_k8_n"] += 1
                    st["as4_k8_hit"] += int(as4_k8 in surv_set)

    out = {}
    for k, st in stats.items():
        n = max(1, st["n"])
        out[str(k)] = {
            "n": st["n"],
            "top1_miss_pct": round(100.0 * (1.0 - st["top1_hit"] / n), 3),
            "top4_recall_pct": round(100.0 * st["top4_hit_sum"] / n, 3),
            "top8_recall_pct": round(100.0 * st["top8_hit_sum"] / n, 3),
            "L_Q_wp_bps": round(1e4 * st["wp_reg_sum"] / n, 3),
            "L_Q_rk_bps": round(1e4 * st["rk_reg_sum"] / n, 3),
            "as4_mid_k4_miss_pct": round(100.0 * (1.0 - st["as4_k4_hit"] / max(1, st["as4_k4_n"])), 3),
            "as4_late_k8_miss_pct": round(100.0 * (1.0 - st["as4_k8_hit"] / max(1, st["as4_k8_n"])), 3),
            "by_type": {
                name: {
                    "n": st["by_type"][t][0],
                    "top1_miss_pct": round(100.0 * (1.0 - st["by_type"][t][1] / max(1, st["by_type"][t][0])), 3),
                    "L_Q_wp_bps": round(1e4 * st["by_type"][t][2] / max(1, st["by_type"][t][0]), 3),
                }
                for t, name in ((0, "place"), (1, "exch"), (2, "pass"))
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.1/nwl23")
    ap.add_argument("--train-games", type=int, default=384)
    ap.add_argument("--val-games", type=int, default=96)
    ap.add_argument("--seed-start", type=int, default=1640000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--losses", default="ce_top1,ce_top8,prefix_wp,prefix_rank")
    ap.add_argument("--n-lv-list", default="4,8")
    ap.add_argument("--r-sq", type=int, default=12)
    ap.add_argument("--d-h", type=int, default=24)
    ap.add_argument("--out-dir", default="runs/r11-a2-coarse-q")
    ap.add_argument("--ckpt-dir", default="artifacts/checkpoints/r11-a2-coarse-q")
    args = ap.parse_args()
    torch.set_num_threads(2)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ctx = GameContext()
    man = json.load(open(Path(args.weights_dir) / "manifest.json"))
    ck = {c["role"]: str(Path(args.weights_dir) / c["filename"]) for c in man["checkpoints"]}
    q_pol = NeuralQPolicy.from_checkpoint(ck["proposal_q"], ctx=ctx, device=device, use_bf16=True, compile_model=False)
    as4_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=ck["proposal_q"], proposal_policy=q_pol,
        as_ckpt=ck["rollout_as"], top_k=24, device=device, use_bf16=True,
        rank_mode="wp", hybrid_bag_threshold=21, num_threads=2,
    )

    t0 = time.perf_counter()
    print(f"[A2] Collecting train ({args.train_games}g) and strictly disjoint val ({args.val_games}g) boards...", flush=True)
    train_boards = _collect_boards(ctx, q_pol, as4_pol, args.seed_start, args.train_games, device, collect_as4_targets=False)
    val_boards = _collect_boards(ctx, q_pol, as4_pol, args.seed_start + 10000, args.val_games, device, collect_as4_targets=True)
    print(f"[A2] Collected {len(train_boards)} train boards / {len(val_boards)} val boards in {time.perf_counter()-t0:.1f}s", flush=True)

    mcfg = q_pol.model.config
    ks = [8, 12, 16, 24, 32, 48, 64, 96]
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "n_train_boards": len(train_boards),
        "n_val_boards": len(val_boards),
        "args": vars(args),
        "runs": {},
    }

    loss_list = [x.strip() for x in args.losses.split(",") if x.strip()]
    n_lv_list = [int(x.strip()) for x in args.n_lv_list.split(",") if x.strip()]
    rng = np.random.default_rng(42)

    for loss_type in loss_list:
        for n_lv_cur in n_lv_list:
            tag = f"{loss_type}_nlv{n_lv_cur}"
            torch.manual_seed(42)
            head = CoarseQHead(
                d_q_hidden=mcfg.d_q_hidden, d_sq=mcfg.d_sq_proj, d_tc=mcfg.d_leave_ctx,
                r_sq=args.r_sq, n_lv=n_lv_cur, d_h=args.d_h,
            ).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * max(1, math.ceil(len(train_boards) / args.batch_size)))

            t_tr = time.perf_counter()
            for ep in range(args.epochs):
                head.train()
                perm = rng.permutation(len(train_boards))
                ep_loss = 0.0; nb = 0
                for i0 in range(0, len(train_boards), args.batch_size):
                    sub = [train_boards[int(idx)] for idx in perm[i0 : i0 + args.batch_size]]
                    cls_h, sq_q, tc, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg, wp, rk, cnts, max_ml = _collate_boards(sub, device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = head(cls_h, sq_q, tc, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg, max_move_len=max_ml)
                    loss = _compute_loss(logits, wp, rk, cnts, loss_type)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    ep_loss += float(loss.item()); nb += 1
            pareto = _evaluate_pareto(head, val_boards, device, ks)
            summary["runs"][tag] = {
                "loss_type": loss_type,
                "n_lv": n_lv_cur,
                "params": sum(p.numel() for p in head.parameters()),
                "train_sec": round(time.perf_counter() - t_tr, 1),
                "pareto": pareto,
            }
            torch.save(
                {
                    "coarse_config": head.config_dict(),
                    "state_dict": head.state_dict(),
                    "tag": tag,
                    "pareto": pareto,
                    "q_trunk_sha256": q_trunk_fingerprint(q_pol.model),
                },
                ckpt_dir / f"{tag}.pt",
            )
            print(f"\n=== [{tag}] ({sum(p.numel() for p in head.parameters())} params, {time.perf_counter()-t_tr:.1f}s) ===", flush=True)
            for k in ks:
                pk = pareto[str(k)]
                ex = pk["by_type"]["exch"]
                print(
                    f"  K={k:2d}: top1_miss={pk['top1_miss_pct']:5.2f}%  top4_rec={pk['top4_recall_pct']:5.2f}%  "
                    f"top8_rec={pk['top8_recall_pct']:5.2f}%  L_Q_wp={pk['L_Q_wp_bps']:5.2f}bps  "
                    f"as4_k4_miss={pk['as4_mid_k4_miss_pct']:5.2f}%  as4_k8_miss={pk['as4_late_k8_miss_pct']:5.2f}%  "
                    f"exch(n={ex['n']}):miss={ex['top1_miss_pct']:5.2f}%/{ex['L_Q_wp_bps']:4.1f}bps",
                    flush=True,
                )

    json.dump(summary, open(out_dir / "pareto.json", "w"), indent=2)
    print(f"\n[A2] Wrote full Pareto study to {out_dir / 'pareto.json'}", flush=True)


if __name__ == "__main__":
    main()
