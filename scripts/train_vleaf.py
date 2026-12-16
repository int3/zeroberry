#!/usr/bin/env python3
"""Generate strong blind-policy self-play outcomes with exact `opp_rack` and train
world-conditioned simulated-leaf evaluator `V_leaf(after-state, my_rack, opp_rack)`.

Strictly zero-prior & zero strategy fusion (Fable Bombshell B):
  - Data generation plays 100% blind `ZeroBerry-AS` (+ exact `bag==0` solver) self-play
    so targets are exact blind-policy continuation outcomes E[WDL, spread | s', r_me, r_opp].
  - `V_leaf` warm-starts bit-identically from a blind `ZeroBerry-AS` checkpoint via zero-init
    `opp_rack` residual projections (`use_opp_rack=True`).
  - Used ONLY at simulated CRN search leaves inside `OnlineASSearchPolicy` (where `opp_rack`
    is sampled strictly from public `ZeroBerry-Belief` / public bag), NEVER at root!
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
    rng = np.random.default_rng(base_seed + wid * 7919 + 31)

    target_n = num_games * samples_per_game
    buf_bt = np.empty((target_n, BOARD_SQUARES), dtype=np.uint8)
    buf_bb = np.empty((target_n, BOARD_SQUARES), dtype=np.uint8)
    buf_mr = np.empty((target_n, ALPHABET_SIZE), dtype=np.uint8)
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

                    # Per-game trajectory buffers for the B active slots
                    traj: list[list[tuple]] = [[] for _ in range(B)]
                    live_slots = np.zeros((batch_size,), dtype=bool)
                    live_slots[:B] = True

                    ply = 0
                    while True:
                        live = live_slots & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        acts = np.full((batch_size,), -1, dtype=np.int32)
                        need_pol = live.copy()

                        # Exact pure-rules bag==0 endgame solver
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
                            pol_acts = pol(obs, csr, need_pol)
                            acts[need_pol] = pol_acts[need_pol]
                            # Mild opening diversity so training boards span diverse openings
                            if ply < open_plies and eps_open > 0.0:
                                for bi in np.flatnonzero(need_pol):
                                    if rng.random() < eps_open:
                                        lo_b, hi_b = int(csr.move_offsets[bi]), int(csr.move_offsets[bi + 1])
                                        if hi_b > lo_b:
                                            acts[bi] = int(rng.integers(0, hi_b - lo_b))

                        # Capture exact opp_rack for every live slot with bag >= 1 BEFORE stepping
                        opp_racks = vec.get_opp_racks()
                        for bi in np.flatnonzero(live):
                            bi_i = int(bi)
                            lo_b = int(csr.move_offsets[bi_i])
                            mi = lo_b + int(acts[bi_i])
                            mover_i = int(obs.player_on_turn[bi_i])
                            m_score_i = int(csr.score[mi])
                            # Patch previous turn's opp_reply_score if it belongs to the other player
                            if traj[bi_i]:
                                prev = traj[bi_i][-1]
                                if prev[0] != mover_i and prev[1] is None:
                                    traj[bi_i][-1] = (prev[0], m_score_i, prev[2])
                            # Capture all turns (bag >= 0) so V_leaf never extrapolates on bag==0 ply-2 leaves (Opus #3)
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
                            traj[bi_i].append((mover_i, None, snap))

                        obs, csr = vec.step_obs_gen_csr(
                            move_indices=acts,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live.astype(np.uint8),
                            sort_moves=False,
                            sort_by_equity=False,
                        )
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
                            mover_i, opp_rep, snap = rows[int(p_i)]
                            sp_m = (sc0 - sc1) if mover_i == 0 else (sc1 - sc0)
                            wdl_m = 2 if sp_m > 0 else (1 if sp_m == 0 else 0)
                            idx = n_written
                            buf_bt[idx] = snap[0]
                            buf_bb[idx] = snap[1]
                            buf_mr[idx] = snap[2]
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
        has_opp_reply=buf_has_opp[:n_written],
        opp_reply_score=buf_opp_sc[:n_written],
    )
    dt = time.perf_counter() - t0
    return {"worker": wid, "games": games_done, "samples": n_written, "sec": round(dt, 1), "path": str(out_path)}


def _load_shards(paths: list[Path], rank: int = 0, world_size: int = 1) -> dict[str, np.ndarray]:
    keys = [
        "board_tiles", "board_is_blank", "my_rack", "opp_rack", "unseen_counts", "scalars",
        "move_type", "row", "col", "dir", "tiles_length", "tiles_played", "tiles",
        "tile_is_blank", "score", "leave_counts", "is_bingo", "wdl", "spread",
        "has_opp_reply", "opp_reply_score",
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


def _eval_val(
    model: ZeroBerryASNet,
    pool: AfterstatePool,
    val_data: dict[str, np.ndarray],
    device: torch.device,
    *,
    use_opp_rack_input: bool,
    batch_size: int = 1024,
) -> dict[str, Any]:
    model.eval()
    N = int(val_data["wdl"].shape[0])
    ce_all = np.empty((N,), dtype=np.float64)
    sp_sq_all = np.empty((N,), dtype=np.float64)
    opp_sq_all = np.empty((N,), dtype=np.float64)
    has_opp_all = val_data["has_opp_reply"].astype(bool)
    bag_all = val_data["scalars"][:, 2].astype(np.int32)

    with torch.inference_mode():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            B = e - s
            p_idx = np.arange(B, dtype=np.int32)
            as_v = pool.compute(
                pre_board_tiles=val_data["board_tiles"][s:e],
                pre_board_is_blank=val_data["board_is_blank"][s:e],
                parent_idx=p_idx,
                move_type=val_data["move_type"][s:e],
                row=val_data["row"][s:e],
                col=val_data["col"][s:e],
                direction=val_data["dir"][s:e],
                tiles_length=val_data["tiles_length"][s:e],
                tiles=val_data["tiles"][s:e],
                tile_is_blank=val_data["tile_is_blank"][s:e],
                copy_output=False,
            )
            mt = val_data["move_type"][s:e]
            lv = val_data["leave_counts"][s:e]
            un = val_data["unseen_counts"][s:e].copy()
            ex_m = mt == 1
            if np.any(ex_m):
                ret = val_data["my_rack"][s:e][ex_m].astype(np.int16) - lv[ex_m].astype(np.int16)
                un[ex_m] = np.clip(un[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

            def _t(a: np.ndarray) -> torch.Tensor:
                return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

            or_t = _t(val_data["opp_rack"][s:e]) if use_opp_rack_input else torch.zeros((B, ALPHABET_SIZE), dtype=torch.uint8, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                w_log, sp_p, opp_p = model(
                    _t(as_v.board_tiles),
                    _t(as_v.board_is_blank),
                    _t(as_v.cross_sets.astype(np.int32, copy=False)),
                    _t(as_v.cross_scores),
                    _t(as_v.anchors),
                    _t(as_v.newly_placed),
                    _t(lv),
                    _t(un),
                    _t(val_data["scalars"][s:e]),
                    _t(mt),
                    _t(val_data["score"][s:e]),
                    _t(val_data["tiles_played"][s:e]),
                    _t(val_data["is_bingo"][s:e]),
                    or_t if model.config.use_opp_rack else None,
                )
            y_wdl = torch.from_numpy(val_data["wdl"][s:e].astype(np.int64)).to(device)
            y_sp = torch.from_numpy(val_data["spread"][s:e].astype(np.float32)).to(device)
            ce = F.cross_entropy(w_log.float(), y_wdl, reduction="none")
            ce_all[s:e] = ce.cpu().numpy()
            sp_sq_all[s:e] = ((sp_p.float() * 100.0 - y_sp) ** 2).cpu().numpy()
            if opp_p is not None:
                y_opp = torch.from_numpy(val_data["opp_reply_score"][s:e].astype(np.float32)).to(device)
                opp_sq_all[s:e] = ((opp_p.float() * 50.0 - y_opp) ** 2).cpu().numpy()
            else:
                opp_sq_all[s:e] = 0.0

    res: dict[str, Any] = {
        "n": N,
        "wdl_ce": float(ce_all.mean()),
        "spread_rmse": float(math.sqrt(sp_sq_all.mean())),
        "opp_reply_rmse": float(math.sqrt(opp_sq_all[has_opp_all].mean())) if np.any(has_opp_all) else 0.0,
        "buckets": {},
    }
    for name, lo, hi in [("bag>=35", 35, 99), ("bag 15..34", 15, 34), ("bag 8..14", 8, 14), ("bag 1..7", 1, 7)]:
        m = (bag_all >= lo) & (bag_all <= hi)
        if np.any(m):
            hm = m & has_opp_all
            res["buckets"][name] = {
                "n": int(m.sum()),
                "wdl_ce": float(ce_all[m].mean()),
                "spread_rmse": float(math.sqrt(sp_sq_all[m].mean())),
                "opp_reply_rmse": float(math.sqrt(opp_sq_all[hm].mean())) if np.any(hm) else 0.0,
            }
    return res


def cmd_generate(args: argparse.Namespace) -> int:
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    n_w = int(args.workers)
    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_mp = mp.get_context("spawn")

    # Train split (disjoint seeds >= 55_000_000)
    games_per_w = (int(args.train_games) + n_w - 1) // n_w
    tr_cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "num_games": games_per_w,
            "samples_per_game": int(args.samples_per_game),
            "batch_size": int(args.gen_batch_size),
            "num_threads": int(args.num_threads),
            "base_seed": int(args.train_seed_base) + w * 200_000,
            "q_ckpt": args.q_ckpt,
            "as_ckpt": args.as_ckpt,
            "as_top_k": int(args.as_top_k),
            "eps_open": float(args.eps_open),
            "open_plies": int(args.open_plies),
            "compile": bool(args.compile),
            "out_path": str(out_dir / f"train_w{w:02d}.npz"),
        }
        for w in range(n_w)
    ]
    print(f"[vleaf-gen] Generating {args.train_games:,} train games ({n_w} workers, {args.samples_per_game} samp/g)...", flush=True)
    t0 = time.perf_counter()
    with ctx_mp.Pool(processes=n_w) as pool:
        tr_res = pool.map(_gen_worker, tr_cfgs)
    tot_tr = sum(r["samples"] for r in tr_res)
    print(f"[vleaf-gen] Train done: {tot_tr:,} samples in {time.perf_counter()-t0:.1f}s", flush=True)

    # Disjoint VAL split (VAL_SEED + 500_000 .. < 1_000_000, strictly disjoint from VAL eval offsets 0..20000!)
    n_vw = min(len(gpu_ids), 8)
    vg_per_w = (int(args.val_games) + n_vw - 1) // n_vw
    va_cfgs = [
        {
            "worker_id": w,
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "num_games": vg_per_w,
            "samples_per_game": int(args.samples_per_game),
            "batch_size": min(int(args.gen_batch_size), vg_per_w),
            "num_threads": int(args.num_threads),
            "base_seed": VAL_SEED + 500_000 + w * 20_000,
            "q_ckpt": args.q_ckpt,
            "as_ckpt": args.as_ckpt,
            "as_top_k": int(args.as_top_k),
            "eps_open": 0.0,
            "open_plies": 0,
            "compile": bool(args.compile),
            "out_path": str(out_dir / f"val_w{w:02d}.npz"),
        }
        for w in range(n_vw)
    ]
    t1 = time.perf_counter()
    with ctx_mp.Pool(processes=n_vw) as pool:
        va_res = pool.map(_gen_worker, va_cfgs)
    tot_va = sum(r["samples"] for r in va_res)
    print(f"[vleaf-gen] Val done: {tot_va:,} samples in {time.perf_counter()-t1:.1f}s", flush=True)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank * 7919)

    data_dir = Path(args.data_dir)
    tr_paths = sorted(Path(p) for p in glob.glob(str(data_dir / "train_w*.npz")))
    va_paths = sorted(Path(p) for p in glob.glob(str(data_dir / "val_w*.npz")))
    assert tr_paths and va_paths, f"Missing train/val shards in {data_dir}"

    tr_data = _load_shards(tr_paths, rank=rank if is_ddp else 0, world_size=world_size if is_ddp else 1)
    va_data = _load_shards(va_paths, rank=0, world_size=1) if is_main else None
    n_tr = int(tr_data["wdl"].shape[0])
    # Synchronize exact step count across DDP ranks to prevent NCCL hang (Opus #4)
    if is_ddp:
        min_t = torch.tensor([n_tr], device=device, dtype=torch.int64)
        dist.all_reduce(min_t, op=dist.ReduceOp.MIN)
        n_tr_sync = int(min_t.item())
    else:
        n_tr_sync = n_tr

    run_dir = Path("runs") / args.run_id
    ckpt_dir = Path("artifacts/checkpoints") / args.run_id
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        pl = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        mcfg_d = dict(pl["model_config"])
        mcfg_d["use_opp_rack"] = True
        mcfg = AfterstateModelConfig.from_dict(mcfg_d)
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        model = ZeroBerryASNet(
            config=mcfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores
        ).to(device)
        incompat = model.load_state_dict(pl["model_state_dict"], strict=False)
        allowed = {"opp_rack_pcs_proj.weight", "opp_rack_tile_proj.weight", "opp_pool_proj.weight"}
        bad_miss = set(incompat.missing_keys) - allowed
        if bad_miss or incompat.unexpected_keys:
            raise RuntimeError(f"Warm-start key mismatch: miss={bad_miss} unexp={incompat.unexpected_keys}")

        ema_model = ZeroBerryASNet(
            config=mcfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores
        ).to(device)
        ema_model.load_state_dict(model.state_dict())
        ema_model.eval()

        pool = AfterstatePool(ctx, num_threads=12, initial_capacity=max(4096, args.batch_size * 2))
        sq_perm = get_transpose_sq_perm(device)

        # Gate 0: measure exact step-0 blind baseline on held-out VAL!
        baseline_val = None
        if is_main and va_data is not None:
            baseline_val = _eval_val(ema_model, pool, va_data, device, use_opp_rack_input=False)
            print(
                f"[vleaf] Step-0 BLIND baseline (AS12): wdl_ce={baseline_val['wdl_ce']:.5f} "
                f"sp_rmse={baseline_val['spread_rmse']:.2f} opp_rmse={baseline_val['opp_reply_rmse']:.2f}",
                flush=True,
            )
            for bname, bstat in baseline_val["buckets"].items():
                print(
                    f"  blind {bname:10s} (n={bstat['n']:6d}): ce={bstat['wdl_ce']:.5f} "
                    f"sp_rmse={bstat['spread_rmse']:.2f} opp_rmse={bstat['opp_reply_rmse']:.2f}",
                    flush=True,
                )

        train_mod: torch.nn.Module = model
        if args.compile:
            train_mod = torch.compile(model)
        if is_ddp:
            train_mod = DDP(train_mod, device_ids=[local_rank])

        steps_per_ep = n_tr_sync // args.batch_size
        tot_steps = steps_per_ep * args.epochs
        opt = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda")
        )
        warmup = max(1, int(0.05 * tot_steps))

        def _lr_mult(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = (step - warmup) / max(1, tot_steps - warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
        best_ce = float("inf")
        t_start = time.perf_counter()

        try:
            for ep in range(1, args.epochs + 1):
                train_mod.train()
                perm = rng.permutation(n_tr)
                loss_acc = torch.zeros((), device=device)
                n_st = 0
                t_ep = time.perf_counter()
                for st in range(steps_per_ep):
                    idx = perm[st * args.batch_size : (st + 1) * args.batch_size]
                    B = int(idx.size)
                    p_idx = np.arange(B, dtype=np.int32)
                    as_v = pool.compute(
                        pre_board_tiles=tr_data["board_tiles"][idx],
                        pre_board_is_blank=tr_data["board_is_blank"][idx],
                        parent_idx=p_idx,
                        move_type=tr_data["move_type"][idx],
                        row=tr_data["row"][idx],
                        col=tr_data["col"][idx],
                        direction=tr_data["dir"][idx],
                        tiles_length=tr_data["tiles_length"][idx],
                        tiles=tr_data["tiles"][idx],
                        tile_is_blank=tr_data["tile_is_blank"][idx],
                        copy_output=False,
                    )
                    mt = tr_data["move_type"][idx]
                    lv = tr_data["leave_counts"][idx]
                    un = tr_data["unseen_counts"][idx].copy()
                    ex_m = mt == 1
                    if np.any(ex_m):
                        ret = tr_data["my_rack"][idx][ex_m].astype(np.int16) - lv[ex_m].astype(np.int16)
                        un[ex_m] = np.clip(un[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

                    def _t(a: np.ndarray) -> torch.Tensor:
                        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

                    bt_t = _t(as_v.board_tiles)
                    bb_t = _t(as_v.board_is_blank)
                    cs_t = _t(as_v.cross_sets.astype(np.int32, copy=False))
                    csc_t = _t(as_v.cross_scores)
                    anc_t = _t(as_v.anchors)
                    np_t = _t(as_v.newly_placed)
                    lv_t = _t(lv)
                    un_t = _t(un)
                    sc_t = _t(tr_data["scalars"][idx])
                    mt_t = _t(mt)
                    ms_t = _t(tr_data["score"][idx])
                    tp_t = _t(tr_data["tiles_played"][idx])
                    bg_t = _t(tr_data["is_bingo"][idx])
                    or_t = _t(tr_data["opp_rack"][idx])

                    # 50% transpose symmetry augmentation
                    if rng.random() < 0.5:
                        bt_t = bt_t[:, sq_perm]
                        bb_t = bb_t[:, sq_perm]
                        cs_t = cs_t[:, sq_perm].flip(-1)
                        csc_t = csc_t[:, sq_perm].flip(-1)
                        anc_t = anc_t[:, sq_perm].flip(-1)
                        np_t = np_t[:, sq_perm]

                    # Optional mild opp_rack dropout (e.g. 5%) so model stays calibrated when opp_rack is zeroed
                    if args.opp_rack_dropout > 0.0:
                        drop_m = (torch.rand((B, 1), device=device) < args.opp_rack_dropout)
                        or_t = torch.where(drop_m, torch.zeros_like(or_t), or_t)

                    y_wdl = _t(tr_data["wdl"][idx].astype(np.int64))
                    y_sp = _t(tr_data["spread"][idx].astype(np.float32)) / 100.0
                    y_has_opp = _t(tr_data["has_opp_reply"][idx].astype(np.float32))
                    y_opp_sc = _t(tr_data["opp_reply_score"][idx].astype(np.float32)) / 50.0

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        w_log, sp_p, opp_p = train_mod(
                            bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t, or_t
                        )
                    loss_wdl = F.cross_entropy(w_log.float(), y_wdl)
                    loss_sp = F.smooth_l1_loss(sp_p.float(), y_sp, beta=0.5)
                    loss = loss_wdl + 2.0 * loss_sp
                    if opp_p is not None:
                        denom = y_has_opp.sum().clamp(min=1.0)
                        loss_opp = (F.smooth_l1_loss(opp_p.float(), y_opp_sc, beta=0.5, reduction="none") * y_has_opp).sum() / denom
                        loss = loss + 0.15 * loss_opp
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.parameters(), model.parameters()):
                            pe.mul_(0.998).add_(pm, alpha=0.002)
                    loss_acc += loss.detach()
                    n_st += 1

                if is_ddp:
                    dist.barrier()
                if is_main and va_data is not None:
                    ev = _eval_val(ema_model, pool, va_data, device, use_opp_rack_input=True)
                    tr_loss = float((loss_acc / max(n_st, 1)).item())
                    dt_ep = time.perf_counter() - t_ep
                    d_ce = ev["wdl_ce"] - baseline_val["wdl_ce"]
                    d_sp = ev["spread_rmse"] - baseline_val["spread_rmse"]
                    d_op = ev["opp_reply_rmse"] - baseline_val["opp_reply_rmse"]
                    print(
                        f"[vleaf] ep={ep}/{args.epochs} ({dt_ep:.1f}s) tr_loss={tr_loss:.4f} | "
                        f"val wdl_ce={ev['wdl_ce']:.5f} ({d_ce:+.5f}) "
                        f"sp_rmse={ev['spread_rmse']:.2f} ({d_sp:+.2f}) "
                        f"opp_rmse={ev['opp_reply_rmse']:.2f} ({d_op:+.2f})",
                        flush=True,
                    )
                    for bname, bstat in ev["buckets"].items():
                        b0 = baseline_val["buckets"][bname]
                        print(
                            f"  vleaf {bname:10s}: ce={bstat['wdl_ce']:.5f} ({bstat['wdl_ce']-b0['wdl_ce']:+.5f}) "
                            f"sp_rmse={bstat['spread_rmse']:.2f} ({bstat['spread_rmse']-b0['spread_rmse']:+.2f}) "
                            f"opp_rmse={bstat['opp_reply_rmse']:.2f} ({bstat['opp_reply_rmse']-b0['opp_reply_rmse']:+.2f})",
                            flush=True,
                        )
                    payload_out = {
                        "model_config": mcfg.to_dict(),
                        "model_state_dict": ema_model.state_dict(),
                        "raw_state_dict": model.state_dict(),
                        "epoch": ep,
                        "init_checkpoint": str(args.init_checkpoint),
                        "val_metrics": ev,
                        "baseline_val_metrics": baseline_val,
                    }
                    torch.save(payload_out, ckpt_dir / "ckpt_final.pt")
                    if ev["wdl_ce"] < best_ce:
                        best_ce = ev["wdl_ce"]
                        torch.save(payload_out, ckpt_dir / "ckpt_best.pt")
                    with (run_dir / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps({"epoch": ep, "tr_loss": tr_loss, "val": ev, "baseline": baseline_val}) + "\n")
                    (run_dir / "eval.json").write_text(
                        json.dumps({"elapsed_sec": round(time.perf_counter() - t_start, 1), "baseline": baseline_val, "final": ev}, indent=2) + "\n"
                    )
                if is_ddp:
                    dist.barrier()
        finally:
            pool.close()
            if is_ddp:
                dist.destroy_process_group()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("generate")
    pg.add_argument("--data-dir", required=True)
    pg.add_argument("--q-ckpt", required=True)
    pg.add_argument("--as-ckpt", required=True)
    pg.add_argument("--as-top-k", type=int, default=16)
    pg.add_argument("--train-games", type=int, default=500_000)
    pg.add_argument("--val-games", type=int, default=25_000)
    pg.add_argument("--samples-per-game", type=int, default=8)
    pg.add_argument("--gen-batch-size", type=int, default=512)
    pg.add_argument("--workers", type=int, default=16)
    pg.add_argument("--num-threads", type=int, default=10)
    pg.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    pg.add_argument("--train-seed-base", type=int, default=55_000_000)
    pg.add_argument("--eps-open", type=float, default=0.10)
    pg.add_argument("--open-plies", type=int, default=4)
    pg.add_argument("--compile", action="store_true")

    pt = sub.add_parser("train")
    pt.add_argument("--run-id", required=True)
    pt.add_argument("--data-dir", required=True)
    pt.add_argument("--init-checkpoint", required=True)
    pt.add_argument("--epochs", type=int, default=4)
    pt.add_argument("--batch-size", type=int, default=512)
    pt.add_argument("--lr", type=float, default=1.5e-4)
    pt.add_argument("--opp-rack-dropout", type=float, default=0.05)
    pt.add_argument("--seed", type=int, default=20261216)
    pt.add_argument("--compile", action="store_true")

    args = p.parse_args(argv)
    return cmd_generate(args) if args.cmd == "generate" else cmd_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
