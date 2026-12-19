#!/usr/bin/env python3
"""Generate blind-policy self-play trajectories with exact `(my_rack_after, opp_rack)` and
train the frozen-trunk board-cached late-fusion `ZeroBerryCachedVLeaf` via DDP.

Zero-prior & zero strategy fusion:
  - Trajectories are played by 100% blind `ZeroBerry-AS` (+ exact `bag==0` solver).
  - For every captured post-move after-state `(s, a)`, records:
      * exact `opp_rack` (opponent's rack immediately after `a`)
      * exact `my_rack_after` (mover's refilled rack immediately after `a`)
      * exact terminal WDL/spread AND zero-cost 2-ply `AS` bootstrap WDL/spread
        (evaluated on mover's turn `t+2`, dramatically reducing midgame target variance!)
      * exact `opp_reply_score` on turn `t+1` (auxiliary supervision forcing cross-attention
        to localize high-scoring opponent hooks/lanes).
  - The base `ZeroBerryASNet` trunk is 100% FROZEN during training; only `ZeroBerryCachedVLeaf`
    (with strictly zero-init residual heads) is trained!
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import glob
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import (
    AfterStateRerankerPolicy,
    AfterstateModelConfig,
    ZeroBerryASNet,
)
from zeroberry.models.qnet import encode_bonus_types, get_transpose_sq_perm
from zeroberry.models.vleaf import CachedVLeafConfig, ZeroBerryCachedVLeaf


def _gen_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)

    wid = int(cfg["worker_id"])
    num_games = int(cfg["num_games"])
    samples_per_game = int(cfg["samples_per_game"])
    batch_size = int(cfg["batch_size"])
    base_seed = int(cfg["base_seed"])
    out_path = Path(cfg["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(base_seed + wid * 7919 + 41)

    target_n = num_games * samples_per_game
    buf_bt = np.empty((target_n, BOARD_SQUARES), dtype=np.uint8)
    buf_bb = np.empty((target_n, BOARD_SQUARES), dtype=np.uint8)
    buf_mr = np.empty((target_n, ALPHABET_SIZE), dtype=np.uint8)
    buf_mra = np.empty((target_n, ALPHABET_SIZE), dtype=np.uint8)
    buf_or = np.empty((target_n, ALPHABET_SIZE), dtype=np.uint8)
    buf_un = np.empty((target_n, ALPHABET_SIZE), dtype=np.uint8)
    buf_sc = np.empty((target_n, 6), dtype=np.int16)
    buf_mt = np.empty((target_n,), dtype=np.uint8)
    buf_row = np.empty((target_n,), dtype=np.uint8)
    buf_col = np.empty((target_n,), dtype=np.uint8)
    buf_dir = np.empty((target_n,), dtype=np.uint8)
    buf_tl = np.empty((target_n,), dtype=np.uint8)
    buf_tp = np.empty((target_n,), dtype=np.uint8)
    buf_tiles = np.empty((target_n, 15), dtype=np.uint8)
    buf_tib = np.empty((target_n, 15), dtype=np.uint8)
    buf_ms = np.empty((target_n,), dtype=np.int16)
    buf_lv = np.empty((target_n, ALPHABET_SIZE), dtype=np.uint8)
    buf_bg = np.empty((target_n,), dtype=np.uint8)
    buf_wdl = np.empty((target_n,), dtype=np.uint8)
    buf_sp = np.empty((target_n,), dtype=np.int16)
    buf_has_p2 = np.empty((target_n,), dtype=np.uint8)
    buf_p2_wdl = np.empty((target_n, 3), dtype=np.float32)
    buf_p2_sp = np.empty((target_n,), dtype=np.float32)
    buf_has_opp = np.empty((target_n,), dtype=np.uint8)
    buf_opp_sc = np.empty((target_n,), dtype=np.int16)

    n_written = 0
    games_done = 0
    t0 = time.perf_counter()

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=str(cfg["q_ckpt"]),
            as_ckpt=str(cfg["as_ckpt"]),
            top_k=int(cfg["as_top_k"]),
            device=device,
            use_bf16=device.startswith("cuda"),
            rank_mode="wp",
            tta_transpose=False,
            compile_models=bool(cfg["compile"]),
            num_threads=int(cfg["num_threads"]),
            seed=base_seed + wid * 131,
        )
        eps_open = float(cfg["eps_open"])
        open_plies = int(cfg["open_plies"])
        try:
            with VecGameEnv(
                ctx, batch_size=batch_size, num_threads=int(cfg["num_threads"]), include_diagnostics=False
            ) as vec:
                seed_cursor = base_seed
                while games_done < num_games:
                    B = min(batch_size, num_games - games_done)
                    seeds = np.arange(seed_cursor, seed_cursor + batch_size, dtype=np.uint64)
                    seed_cursor += B
                    starts = (seeds & 1).astype(np.int32)
                    vec.reset_paired(seeds, starts)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

                    # Each traj entry: [mover, opp_rep_sc, p2_wdl, p2_sp, my_rack_after, snap]
                    traj: list[list[list[Any]]] = [[] for _ in range(B)]
                    live_slots = np.zeros((batch_size,), dtype=bool)
                    live_slots[:B] = True

                    ply = 0
                    while True:
                        live = live_slots & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        acts = np.full((batch_size,), -1, dtype=np.int32)
                        pol_wdl = np.zeros((batch_size, 3), dtype=np.float32)
                        pol_sp = np.zeros((batch_size,), dtype=np.float32)
                        has_pol_val = np.zeros((batch_size,), dtype=bool)
                        need_pol = live.copy()

                        eg_m = live & (obs.bag_size == 0)
                        if np.any(eg_m):
                            eb_i, _, eb_d = vec.solve_endgame(
                                env_mask=eg_m.astype(np.uint8),
                                soft_time_limit=0.015,
                                hard_time_limit=0.040,
                                first_win=True,
                            )
                            for bi in np.flatnonzero(eg_m):
                                if int(eb_i[bi]) >= 0 and int(eb_d[bi]) >= 2:
                                    acts[bi] = int(eb_i[bi])
                                    need_pol[bi] = False

                        if np.any(need_pol):
                            p_acts, p_wdl, p_sp = pol.best_move_values(obs, csr, need_pol)
                            acts[need_pol] = p_acts[need_pol]
                            pol_wdl[need_pol] = p_wdl[need_pol]
                            pol_sp[need_pol] = p_sp[need_pol]
                            has_pol_val[need_pol] = True
                            if ply < open_plies and eps_open > 0.0:
                                for bi in np.flatnonzero(need_pol):
                                    if rng.random() < eps_open:
                                        lo_b, hi_b = int(csr.move_offsets[bi]), int(csr.move_offsets[bi + 1])
                                        if hi_b > lo_b:
                                            acts[bi] = int(rng.integers(0, hi_b - lo_b))
                                            has_pol_val[bi] = False

                        opp_racks = vec.get_opp_racks()
                        stepped_indices: list[int] = []
                        for bi in np.flatnonzero(live):
                            bi_i = int(bi)
                            lo_b = int(csr.move_offsets[bi_i])
                            mi = lo_b + int(acts[bi_i])
                            mover_i = int(obs.player_on_turn[bi_i])
                            m_score_i = int(csr.score[mi])
                            # Patch turn t-1's opp_reply_score
                            if traj[bi_i]:
                                prev = traj[bi_i][-1]
                                if prev[0] != mover_i and prev[1] is None:
                                    prev[1] = m_score_i
                            # Patch turn t-2's ply-2 AS bootstrap value (same mover!)
                            if len(traj[bi_i]) >= 2 and has_pol_val[bi_i]:
                                prev2 = traj[bi_i][-2]
                                if prev2[0] == mover_i and prev2[2] is None:
                                    prev2[2] = pol_wdl[bi_i].copy()
                                    prev2[3] = float(pol_sp[bi_i])
                            snap = (
                                obs.board_tiles[bi_i].reshape(-1).copy(),
                                obs.board_is_blank[bi_i].reshape(-1).copy(),
                                obs.my_rack[bi_i].copy(),
                                opp_racks[bi_i].copy(),
                                obs.unseen_counts[bi_i].copy(),
                                obs.scalars[bi_i, :6].astype(np.int16).copy(),
                                np.uint8(csr.move_type[mi]),
                                np.uint8(csr.row[mi]),
                                np.uint8(csr.col[mi]),
                                np.uint8(csr.dir[mi]),
                                np.uint8(csr.tiles_length[mi]),
                                np.uint8(csr.tiles_played[mi]),
                                csr.tiles[mi].copy(),
                                csr.tile_is_blank[mi].copy(),
                                np.int16(m_score_i),
                                csr.leave_counts[mi].copy(),
                                np.uint8(csr.is_bingo[mi]),
                            )
                            traj[bi_i].append([mover_i, None, None, 0.0, csr.leave_counts[mi].copy(), snap])
                            stepped_indices.append(bi_i)

                        obs, csr = vec.step_obs_gen_csr(
                            move_indices=acts,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live.astype(np.uint8),
                            sort_moves=False,
                            sort_by_equity=False,
                        )
                        # Immediately after stepping move `a`, the previous mover is now the non-turn player,
                        # so `vec.get_opp_racks()` gives their EXACT refilled 7-tile rack `my_rack_after`!
                        post_opp_racks = vec.get_opp_racks()
                        for bi_i in stepped_indices:
                            if int(obs.game_over[bi_i]) == 0:
                                traj[bi_i][-1][4] = post_opp_racks[bi_i].copy()
                        ply += 1

                    s0, s1 = vec.get_scores()
                    for bi_i in range(B):
                        rows = traj[bi_i]
                        if not rows:
                            continue
                        k_take = min(samples_per_game, len(rows), target_n - n_written)
                        if k_take <= 0:
                            continue
                        picks = rng.choice(len(rows), size=k_take, replace=False)
                        sc0, sc1 = int(s0[bi_i]), int(s1[bi_i])
                        for p_i in picks:
                            mover_i, opp_rep, p2_w, p2_s, my_ra, snap = rows[int(p_i)]
                            sp_m = (sc0 - sc1) if mover_i == 0 else (sc1 - sc0)
                            wdl_m = 2 if sp_m > 0 else (1 if sp_m == 0 else 0)
                            idx = n_written
                            buf_bt[idx] = snap[0]
                            buf_bb[idx] = snap[1]
                            buf_mr[idx] = snap[2]
                            buf_mra[idx] = my_ra
                            buf_or[idx] = snap[3]
                            buf_un[idx] = snap[4]
                            buf_sc[idx] = snap[5]
                            buf_mt[idx] = snap[6]
                            buf_row[idx] = snap[7]
                            buf_col[idx] = snap[8]
                            buf_dir[idx] = snap[9]
                            buf_tl[idx] = snap[10]
                            buf_tp[idx] = snap[11]
                            buf_tiles[idx] = snap[12]
                            buf_tib[idx] = snap[13]
                            buf_ms[idx] = snap[14]
                            buf_lv[idx] = snap[15]
                            buf_bg[idx] = snap[16]
                            buf_wdl[idx] = np.uint8(wdl_m)
                            buf_sp[idx] = np.int16(np.clip(sp_m, -32767, 32767))
                            if p2_w is not None:
                                buf_has_p2[idx] = 1
                                buf_p2_wdl[idx] = p2_w
                                buf_p2_sp[idx] = float(p2_s)
                            else:
                                buf_has_p2[idx] = 0
                                buf_p2_wdl[idx] = 0.0
                                buf_p2_sp[idx] = 0.0
                            buf_has_opp[idx] = np.uint8(1 if opp_rep is not None else 0)
                            buf_opp_sc[idx] = np.int16(opp_rep if opp_rep is not None else 0)
                            n_written += 1
                    games_done += B
        finally:
            pol.close()

    np.savez(
        out_path,
        board_tiles=buf_bt[:n_written],
        board_is_blank=buf_bb[:n_written],
        my_rack=buf_mr[:n_written],
        my_rack_after=buf_mra[:n_written],
        opp_rack=buf_or[:n_written],
        unseen_counts=buf_un[:n_written],
        scalars=buf_sc[:n_written],
        move_type=buf_mt[:n_written],
        row=buf_row[:n_written],
        col=buf_col[:n_written],
        dir=buf_dir[:n_written],
        tiles_length=buf_tl[:n_written],
        tiles_played=buf_tp[:n_written],
        tiles=buf_tiles[:n_written],
        tile_is_blank=buf_tib[:n_written],
        score=buf_ms[:n_written],
        leave_counts=buf_lv[:n_written],
        is_bingo=buf_bg[:n_written],
        wdl=buf_wdl[:n_written],
        spread=buf_sp[:n_written],
        has_p2=buf_has_p2[:n_written],
        p2_wdl=buf_p2_wdl[:n_written],
        p2_spread=buf_p2_sp[:n_written],
        has_opp_reply=buf_has_opp[:n_written],
        opp_reply_score=buf_opp_sc[:n_written],
    )
    dt = time.perf_counter() - t0
    return {"worker": wid, "games": games_done, "samples": n_written, "sec": round(dt, 1), "path": str(out_path)}


def _load_shards(paths: list[Path], rank: int = 0, world_size: int = 1) -> dict[str, np.ndarray]:
    keys = [
        "board_tiles", "board_is_blank", "my_rack", "my_rack_after", "opp_rack", "unseen_counts",
        "scalars", "move_type", "row", "col", "dir", "tiles_length", "tiles_played", "tiles",
        "tile_is_blank", "score", "leave_counts", "is_bingo", "wdl", "spread",
        "has_p2", "p2_wdl", "p2_spread", "has_opp_reply", "opp_reply_score",
    ]
    counts = []
    for p in paths:
        with np.load(p) as z:
            counts.append(int(z["wdl"].shape[0]))
    tot_all = sum(counts)
    keep = np.arange(rank, tot_all, world_size, dtype=np.int64)
    n_loc = int(keep.size)
    out: dict[str, np.ndarray] = {}
    with np.load(paths[0]) as z0:
        for k in keys:
            out[k] = np.empty((n_loc, *z0[k].shape[1:]), dtype=z0[k].dtype)
    src_off = 0
    dst_cur = 0
    for p, cnt in zip(paths, counts):
        lo_i = int(np.searchsorted(keep, src_off, side="left"))
        hi_i = int(np.searchsorted(keep, src_off + cnt, side="left"))
        if hi_i > lo_i:
            loc = keep[lo_i:hi_i] - src_off
            take = hi_i - lo_i
            with np.load(p) as z:
                for k in keys:
                    out[k][dst_cur : dst_cur + take] = z[k][loc]
            dst_cur += take
        src_off += cnt
    return out


def _batch_tensors(
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    pool: AfterstatePool,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    b = int(idx.size)
    p_idx = np.arange(b, dtype=np.int32)
    pre_bt = data["board_tiles"][idx]
    pre_bb = data["board_is_blank"][idx]
    mt = data["move_type"][idx]
    as_v = pool.compute(
        pre_board_tiles=pre_bt,
        pre_board_is_blank=pre_bb,
        parent_idx=p_idx,
        move_type=mt,
        row=data["row"][idx],
        col=data["col"][idx],
        direction=data["dir"][idx],
        tiles_length=data["tiles_length"][idx],
        tiles=data["tiles"][idx],
        tile_is_blank=data["tile_is_blank"][idx],
        copy_output=False,
    )
    lv = data["leave_counts"][idx]
    un_after = data["unseen_counts"][idx].copy()
    exch_m = mt == 1
    if np.any(exch_m):
        returned = data["my_rack"][idx][exch_m].astype(np.int16) - lv[exch_m].astype(np.int16)
        un_after[exch_m] = np.clip(un_after[exch_m].astype(np.int16) + returned, 0, 255).astype(np.uint8)

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    as_in = {
        "board_tiles": _t(as_v.board_tiles),
        "board_is_blank": _t(as_v.board_is_blank),
        "cross_sets": _t(as_v.cross_sets.astype(np.int32, copy=False)),
        "cross_scores": _t(as_v.cross_scores),
        "anchors": _t(as_v.anchors),
        "newly_placed": _t(as_v.newly_placed),
        "leave_counts": _t(lv),
        "unseen_counts": _t(un_after),
        "pre_scalars": _t(data["scalars"][idx]),
        "move_type": _t(mt),
        "move_score": _t(data["score"][idx]),
        "tiles_played": _t(data["tiles_played"][idx]),
        "is_bingo": _t(data["is_bingo"][idx]),
    }
    world_tgt = {
        "opp_rack": _t(data["opp_rack"][idx]).unsqueeze(1),        # [B, 1, 27]
        "my_rack_after": _t(data["my_rack_after"][idx]).unsqueeze(1),  # [B, 1, 27]
        "wdl": _t(data["wdl"][idx]).long(),
        "spread": _t(data["spread"][idx]).float() / 100.0,
        "has_p2": _t(data["has_p2"][idx]).bool(),
        "p2_wdl": _t(data["p2_wdl"][idx]).float(),
        "p2_spread": _t(data["p2_spread"][idx]).float() / 100.0,
        "has_opp": _t(data["has_opp_reply"][idx]).bool(),
        "opp_reply": _t(data["opp_reply_score"][idx]).float() / 50.0,
    }
    return as_in, world_tgt


@torch.inference_mode()
def _eval_val(
    as_net: ZeroBerryASNet,
    vleaf: ZeroBerryCachedVLeaf,
    pool: AfterstatePool,
    val_data: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, float]:
    vleaf.eval()
    n = int(val_data["wdl"].shape[0])
    base_ce = np.empty((n,), dtype=np.float64)
    vleaf_ce = np.empty((n,), dtype=np.float64)
    base_sp_sq = np.empty((n,), dtype=np.float64)
    vleaf_sp_sq = np.empty((n,), dtype=np.float64)
    opp_sq = np.empty((n,), dtype=np.float64)
    has_opp = val_data["has_opp_reply"].astype(bool)
    bag = val_data["scalars"][:, 2].astype(np.int32)
    use_bf16 = device.type == "cuda"

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        idx = np.arange(s, e, dtype=np.int64)
        as_in, wt = _batch_tensors(val_data, idx, pool, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            tout = as_net.forward_with_tokens(**as_in)
            cache = vleaf.encode_cache(tout)
            w_log, sp_p, opp_p = vleaf.score_worlds(cache, wt["opp_rack"], wt["my_rack_after"])
        b_ce = F.cross_entropy(tout["base_wdl_logits"].float(), wt["wdl"], reduction="none")
        v_ce = F.cross_entropy(w_log[:, 0].float(), wt["wdl"], reduction="none")
        base_ce[s:e] = b_ce.cpu().numpy()
        vleaf_ce[s:e] = v_ce.cpu().numpy()
        base_sp_sq[s:e] = ((tout["base_spread_pred"].float() - wt["spread"]) * 100.0).square().cpu().numpy()
        vleaf_sp_sq[s:e] = ((sp_p[:, 0].float() - wt["spread"]) * 100.0).square().cpu().numpy()
        if opp_p is not None:
            opp_sq[s:e] = ((opp_p[:, 0].float() - wt["opp_reply"]) * 50.0).square().cpu().numpy()

    mid = bag >= 15
    late = (bag >= 1) & (bag <= 14)
    return {
        "n": n,
        "base_wdl_ce": float(base_ce.mean()),
        "vleaf_wdl_ce": float(vleaf_ce.mean()),
        "delta_ce": float(vleaf_ce.mean() - base_ce.mean()),
        "mid_delta_ce": float((vleaf_ce[mid] - base_ce[mid]).mean()) if np.any(mid) else 0.0,
        "late_delta_ce": float((vleaf_ce[late] - base_ce[late]).mean()) if np.any(late) else 0.0,
        "base_sp_rmse": float(math.sqrt(base_sp_sq.mean())),
        "vleaf_sp_rmse": float(math.sqrt(vleaf_sp_sq.mean())),
        "opp_reply_rmse": float(math.sqrt(opp_sq[has_opp].mean())) if np.any(has_opp) else 0.0,
    }


def _cmd_gen(args: argparse.Namespace) -> int:
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_w = int(args.workers)
    g_per_w = int(args.games) // n_w
    cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "num_games": g_per_w,
            "samples_per_game": int(args.samples_per_game),
            "batch_size": int(args.batch_size),
            "base_seed": int(args.base_seed) + w * 200_000,
            "q_ckpt": str(args.q_ckpt),
            "as_ckpt": str(args.as_ckpt),
            "as_top_k": int(args.as_top_k),
            "eps_open": float(args.eps_open),
            "open_plies": int(args.open_plies),
            "compile": bool(args.compile),
            "num_threads": int(args.num_threads),
            "out_path": str(out_dir / f"vleaf_w{w:02d}.npz"),
        }
        for w in range(n_w)
    ]
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_w) as pool:
        res = pool.map(_gen_worker, cfgs)
    tot_s = sum(r["samples"] for r in res)
    tot_g = sum(r["games"] for r in res)
    dt = time.perf_counter() - t0
    print(f"[gen] Generated {tot_s:,} cached-vleaf samples from {tot_g:,} games in {dt:.1f}s ({tot_g/dt:.1f} g/s) -> {out_dir}", flush=True)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank * 7919)

    train_paths = sorted(Path(p) for pat in args.train_shards for p in (glob.glob(str(Path(pat) / "*.npz")) if Path(pat).is_dir() else glob.glob(pat)))
    val_paths = sorted(Path(p) for pat in args.val_shards for p in (glob.glob(str(Path(pat) / "*.npz")) if Path(pat).is_dir() else glob.glob(pat)))
    if not train_paths or not val_paths:
        raise SystemExit("Missing train_shards or val_shards")

    train_data = _load_shards(train_paths, rank=rank if is_ddp else 0, world_size=world_size if is_ddp else 1)
    val_data = _load_shards(val_paths, rank=0, world_size=1) if is_main else None
    n_loc = int(train_data["wdl"].shape[0])

    ckpt_dir = Path("artifacts/checkpoints") / args.run_id
    run_dir = Path("runs") / args.run_id
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)

    as_pl = torch.load(args.base_as_ckpt, map_location="cpu", weights_only=False)
    as_cfg = AfterstateModelConfig.from_dict(as_pl["model_config"])
    vcfg = CachedVLeafConfig(
        d_trunk=as_cfg.d_model,
        d_leaf=int(args.d_leaf),
        n_heads=int(args.n_heads),
        n_layers=int(args.n_layers),
        d_ff=int(args.d_ff),
        dropout=float(args.dropout),
        use_opp_reply_aux=True,
    )
    sq_perm = get_transpose_sq_perm(device)

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        as_net = ZeroBerryASNet(
            config=as_cfg, bonus_types=bonus_types, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores
        ).to(device).eval()
        as_net.load_state_dict(as_pl["model_state_dict"], strict=True)
        for p in as_net.parameters():
            p.requires_grad_(False)

        vleaf = ZeroBerryCachedVLeaf(
            config=vcfg, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores
        ).to(device)
        if is_ddp:
            vleaf_ddp = DDP(vleaf, device_ids=[local_rank], output_device=local_rank)
        else:
            vleaf_ddp = vleaf

        bs = int(args.batch_size)
        steps_per_ep = max(1, n_loc // bs)
        total_steps = int(round(steps_per_ep * float(args.epochs)))
        opt = torch.optim.AdamW(vleaf_ddp.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
        use_bf16 = device.type == "cuda"

        if is_main:
            print(
                f"[train_cached_vleaf] run_id={args.run_id} base_as={args.base_as_ckpt} "
                f"vleaf_params={vleaf.num_parameters:,} n_loc={n_loc:,} world={world_size} total_steps={total_steps}",
                flush=True,
            )

        with AfterstatePool(ctx, num_threads=int(args.num_threads), initial_capacity=max(bs, 1024)) as pool:
            if is_main and val_data is not None:
                v0 = _eval_val(as_net, vleaf, pool, val_data, device)
                print(f"  [step 0] {v0}", flush=True)

            best_ce = 1e9
            step = 0
            rng = np.random.default_rng(args.seed + rank * 131)
            t_start = time.perf_counter()
            ep = 0
            while step < total_steps:
                ep += 1
                perm_idx = rng.permutation(n_loc)
                for s in range(0, n_loc - bs + 1, bs):
                    if step >= total_steps:
                        break
                    step += 1
                    prog = step / max(total_steps, 1)
                    if prog < 0.05:
                        cur_lr = float(args.lr) * (prog / 0.05)
                    else:
                        cur_lr = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (
                            1.0 + math.cos(math.pi * (prog - 0.05) / 0.95)
                        )
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

                    idx = perm_idx[s : s + bs]
                    as_in, wt = _batch_tensors(train_data, idx, pool, device)
                    # Exact main-diagonal transpose augmentation (50%)
                    if rng.random() < 0.5:
                        as_in["board_tiles"] = as_in["board_tiles"][:, sq_perm]
                        as_in["board_is_blank"] = as_in["board_is_blank"][:, sq_perm]
                        as_in["cross_sets"] = as_in["cross_sets"][:, sq_perm].flip(-1)
                        as_in["cross_scores"] = as_in["cross_scores"][:, sq_perm].flip(-1)
                        as_in["anchors"] = as_in["anchors"][:, sq_perm].flip(-1)
                        as_in["newly_placed"] = as_in["newly_placed"][:, sq_perm]

                    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        tout = as_net.forward_with_tokens(**as_in)

                    vleaf_ddp.train()
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        w_log, sp_p, opp_p = vleaf_ddp(tout, wt["opp_rack"], wt["my_rack_after"])

                    w_log_f = w_log[:, 0].float()
                    sp_f = sp_p[:, 0].float()
                    # Blend exact terminal WDL/spread with low-variance ply-2 AS bootstrap when available
                    p2_alpha = float(args.p2_blend)
                    term_one_hot = F.one_hot(wt["wdl"], num_classes=3).float()
                    has_p2 = wt["has_p2"].unsqueeze(-1)
                    tgt_wdl = torch.where(
                        has_p2 & (p2_alpha > 0.0),
                        (1.0 - p2_alpha) * term_one_hot + p2_alpha * wt["p2_wdl"],
                        term_one_hot,
                    )
                    tgt_sp = torch.where(
                        wt["has_p2"] & (p2_alpha > 0.0),
                        (1.0 - p2_alpha) * wt["spread"] + p2_alpha * wt["p2_spread"],
                        wt["spread"],
                    )
                    log_p = F.log_softmax(w_log_f, dim=-1)
                    loss_wdl = -(tgt_wdl * log_p).sum(dim=-1).mean()
                    loss_sp = F.smooth_l1_loss(sp_f, tgt_sp, beta=0.25)
                    loss_opp = torch.zeros((), device=device)
                    if opp_p is not None and torch.any(wt["has_opp"]):
                        m_o = wt["has_opp"]
                        loss_opp = F.smooth_l1_loss(opp_p[:, 0].float()[m_o], wt["opp_reply"][m_o], beta=0.25)

                    loss = loss_wdl + float(args.spread_weight) * loss_sp + float(args.opp_weight) * loss_opp
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(vleaf_ddp.parameters(), 1.0)
                    opt.step()

                    if is_main and (step % int(args.eval_every) == 0 or step == total_steps):
                        vm = _eval_val(as_net, vleaf, pool, val_data, device)
                        dt = time.perf_counter() - t_start
                        print(
                            f"  [step {step:5d}/{total_steps} ep={ep} {dt:5.0f}s lr={cur_lr:.2e}] "
                            f"CE={vm['vleaf_wdl_ce']:.5f} (dCE={vm['delta_ce']:+.5f}, mid={vm['mid_delta_ce']:+.5f}, late={vm['late_delta_ce']:+.5f}) "
                            f"spRMSE={vm['vleaf_sp_rmse']:.2f} (base={vm['base_sp_rmse']:.2f}) oppRMSE={vm['opp_reply_rmse']:.2f}",
                            flush=True,
                        )
                        payload = {
                            "vleaf_config": vcfg.to_dict(),
                            "vleaf_state_dict": vleaf.state_dict(),
                            "base_as_ckpt": str(args.base_as_ckpt),
                            "base_as_config": as_cfg.to_dict(),
                            "step": step,
                            "val_metrics": vm,
                        }
                        if vm["vleaf_wdl_ce"] < best_ce:
                            best_ce = vm["vleaf_wdl_ce"]
                            torch.save(payload, ckpt_dir / "ckpt_best.pt")
                        if step == total_steps:
                            torch.save(payload, ckpt_dir / "ckpt_final.pt")
                            (run_dir / "eval.json").write_text(json.dumps(vm, indent=2) + "\n")
    if is_ddp:
        dist.destroy_process_group()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("gen")
    pg.add_argument("--q-ckpt", required=True)
    pg.add_argument("--as-ckpt", required=True)
    pg.add_argument("--out-dir", required=True)
    pg.add_argument("--games", type=int, default=400000)
    pg.add_argument("--samples-per-game", type=int, default=4)
    pg.add_argument("--batch-size", type=int, default=128)
    pg.add_argument("--as-top-k", type=int, default=12)
    pg.add_argument("--eps-open", type=float, default=0.15)
    pg.add_argument("--open-plies", type=int, default=4)
    pg.add_argument("--base-seed", type=int, default=4_000_000)
    pg.add_argument("--workers", type=int, default=16)
    pg.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    pg.add_argument("--num-threads", type=int, default=6)
    pg.add_argument("--compile", action="store_true")

    pt = sub.add_parser("train")
    pt.add_argument("--run-id", required=True)
    pt.add_argument("--base-as-ckpt", required=True)
    pt.add_argument("--train-shards", nargs="+", required=True)
    pt.add_argument("--val-shards", nargs="+", required=True)
    pt.add_argument("--d-leaf", type=int, default=128)
    pt.add_argument("--n-heads", type=int, default=4)
    pt.add_argument("--n-layers", type=int, default=2)
    pt.add_argument("--d-ff", type=int, default=256)
    pt.add_argument("--dropout", type=float, default=0.05)
    pt.add_argument("--batch-size", type=int, default=512)
    pt.add_argument("--epochs", type=float, default=4.0)
    pt.add_argument("--lr", type=float, default=6e-4)
    pt.add_argument("--min-lr", type=float, default=2e-5)
    pt.add_argument("--weight-decay", type=float, default=1e-4)
    pt.add_argument("--p2-blend", type=float, default=0.40)
    pt.add_argument("--spread-weight", type=float, default=1.0)
    pt.add_argument("--opp-weight", type=float, default=0.5)
    pt.add_argument("--eval-every", type=int, default=400)
    pt.add_argument("--num-threads", type=int, default=12)
    pt.add_argument("--seed", type=int, default=8101)
    pt.add_argument("--device", default="cuda")

    args = p.parse_args(argv)
    if args.cmd == "gen":
        return _cmd_gen(args)
    return _cmd_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
