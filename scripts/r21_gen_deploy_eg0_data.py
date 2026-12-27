#!/usr/bin/env python3
"""Rung 21 Track A — Generate Scaled Deployment-Matched Exact `bag == 0` Dataset (`ply_in_eg == 0` + 1-ply Children).

Directly addresses Astra 6.3 + Fable Gate 0 findings:
  - Fresh strictly disjoint self-play seeds (`seed >= 40_000_000`; disjoint from Gate 0 30M, VAL_R21 35M, VAL_R21_CONFIRM 45M).
  - Fixes Gate 0's `chosen[:3]` candidate bug so candidate sampling covers Q11 top-2, AS4 top-1, AND uniform-random
    bag-emptying moves (exposing spatial/blocking plays like 8K.(YE)TI, not just Q11 top-12!).
  - For every sampled `(ply_in_eg == 0)` exact `bag == 0` state, ALSO applies our actual deployed 1-ply opponent
    reply policy (`score`-ordered top-8 non-going-out moves + `PASS`) and labels 1 searched child (`ply_in_eg == 1`),
    keeping parent + child grouped under the exact same `game_seed` for zero-leakage grouped splitting!
  - Solves EVERY state to exact terminal via retry-to-exact (`first_win=False, bud=32k`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue as _queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r21_gate0_gen_eg0_data import _retry_solve_exact_delta_batch, _slot_exact_bag0_cgp  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402


def _worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    seed_start: int,
    target_rows: int,
    eg_budget: int,
    out_path: str,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    torch.cuda.set_device(gpu_id)
    dev = f"cuda:{gpu_id}"
    try:
        rel = load_release_defaults(weights_dir, preset="search")
        rng = np.random.default_rng(40_000_000 + wid * 7919)
        records: list[dict[str, Any]] = []
        next_seed = int(seed_start)
        B_play = 32
        B_solve = 64
        pending: list[dict[str, Any]] = []

        with GameContext() as ctx:
            q11 = NeuralQPolicy.from_checkpoint(
                rel["agent"], device=dev, use_bf16=True, compile_model=False,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11,
                as_ckpt=rel["rollout_as_checkpoint"],
                top_k=16, device=dev, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )

            with VecGameEnv(ctx, batch_size=B_play, num_threads=4, include_diagnostics=False) as play_v, \
                 VecGameEnv(ctx, batch_size=B_solve, num_threads=8, include_diagnostics=False) as solve_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as cf_v, \
                 VecGameEnv(ctx, batch_size=B_solve, num_threads=4, include_diagnostics=False) as child_v:

                def _flush_pending() -> None:
                    nonlocal pending
                    if not pending:
                        return
                    for off in range(0, len(pending), B_solve):
                        chunk = pending[off : off + B_solve]
                        nu = len(chunk)
                        for j, it in enumerate(chunk):
                            solve_v.load_cgp(it["cgp"], slot=j, turn_number=int(it["turn"]))
                        lm = np.zeros((B_solve,), dtype=bool)
                        lm[:nu] = True
                        obs_s, _ = solve_v.observe_and_gen_csr(
                            sort_moves=False, sort_by_equity=False, env_mask=lm.astype(np.uint8)
                        )
                        ok, ed, sply, mg0, _ = _retry_solve_exact_delta_batch(
                            solve_v, obs_s, lm, eg_budget=eg_budget
                        )
                        for j, it in enumerate(chunk):
                            if bool(ok[j]):
                                it["exact_delta"] = int(ed[j])
                                it["solved_ply"] = int(sply[j])
                                it["movegens_ply0"] = int(mg0[j])
                                records.append(it)
                    pending = []

                while len(records) < target_rows:
                    seeds_b = np.arange(next_seed, next_seed + B_play, dtype=np.uint64)
                    next_seed += B_play
                    play_v.reset_paired(seeds_b, np.zeros((B_play,), dtype=np.int32))
                    obs, csr = play_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    captured = np.zeros((B_play,), dtype=bool)
                    cf_done = np.zeros((B_play,), dtype=bool)

                    for _ply in range(55):
                        live = obs.game_over == 0
                        if not np.any(live):
                            break
                        b_arr = obs.bag_size

                        def _extract_from_vec(src_v: VecGameEnv, src_obs: Any, src_csr: Any, sl: int, gseed: int, is_cf: bool) -> None:
                            bg = int(src_obs.bag_size[sl])
                            if bg not in (1, 2):
                                return
                            lo, hi = int(src_csr.move_offsets[sl]), int(src_csr.move_offsets[sl + 1])
                            if (hi - lo) < 2:
                                return
                            mt = src_csr.move_type[lo:hi]
                            tp = src_csr.tiles_played[lo:hi]
                            emp_idx = np.flatnonzero((mt == 0) & (tp >= bg))
                            if emp_idx.size == 0:
                                return
                            with torch.inference_mode():
                                _, wq, _, _, _, _ = q11._score_csr_tensors_with_probs(
                                    src_obs, src_csr, np.array([sl], dtype=np.int32), use_coarse_filter=False
                                )
                            wq_emp = wq[emp_idx].cpu().numpy()
                            ord_e = emp_idx[np.argsort(-wq_emp, kind="stable")]
                            # Diverse 3-candidate mix: Q11 top-1, Q11 #2..#8, and 50/50 uniform-random vs Q11 #2..#24
                            chosen: list[int] = [int(ord_e[0])]
                            if ord_e.size >= 2:
                                chosen.append(int(rng.choice(ord_e[1 : min(8, ord_e.size)])))
                            if ord_e.size >= 3:
                                if rng.random() < 0.5:
                                    chosen.append(int(rng.choice(ord_e)))  # truly uniform random bag-emptying move!
                                else:
                                    chosen.append(int(rng.choice(ord_e[2 : min(24, ord_e.size)])))
                            chosen = list(dict.fromkeys(chosen))[:3]

                            unseen = src_obs.unseen_counts[sl]
                            un_tiles = []
                            for t in range(ALPHABET_SIZE):
                                un_tiles.extend([t] * int(unseen[t]))
                            if len(un_tiles) < bg:
                                return
                            n_c = len(chosen)
                            src_b = np.full((B_solve,), -1, dtype=np.int32)
                            src_b[:n_c] = sl
                            cnd_b = np.zeros((B_solve,), dtype=np.int32)
                            cnd_b[:n_c] = np.asarray(chosen, dtype=np.int32)
                            drawn_list: list[list[int]] = []
                            if bg == 1:
                                t0_b = np.zeros((B_solve,), dtype=np.uint8)
                                for ci in range(n_c):
                                    dt = int(un_tiles[int(rng.integers(0, len(un_tiles)))])
                                    t0_b[ci] = dt
                                    drawn_list.append([dt])
                                obs_f, csr_f = child_v.fork_bag1_exact_csr(
                                    src_v, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False
                                )
                            else:
                                t0_b = np.zeros((B_solve,), dtype=np.uint8)
                                t1_b = np.zeros((B_solve,), dtype=np.uint8)
                                for ci in range(n_c):
                                    i0, i1 = rng.choice(len(un_tiles), size=2, replace=False)
                                    dt0, dt1 = int(un_tiles[int(i0)]), int(un_tiles[int(i1)])
                                    t0_b[ci] = dt0
                                    t1_b[ci] = dt1
                                    drawn_list.append([dt0, dt1])
                                obs_f, csr_f = child_v.fork_bag2_exact_csr(
                                    src_v, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False
                                )

                            # Record ply_in_eg == 0 AND select 1 deployment-matched 1-ply opponent reply per slot!
                            step_mask = np.zeros((B_solve,), dtype=np.uint8)
                            step_acts = np.zeros((B_solve,), dtype=np.int32)
                            step_meta: dict[int, tuple[int, int]] = {}  # ci -> (reply_rank, bg)

                            for ci in range(n_c):
                                if int(obs_f.game_over[ci]) == 0 and int(obs_f.bag_size[ci]) == 0:
                                    cur_l = int(obs_f.my_score[ci]) - int(obs_f.opp_score[ci])
                                    c_loc = chosen[ci]
                                    np_sqs = np.flatnonzero(obs_f.board_tiles[ci] != src_obs.board_tiles[sl]).tolist()
                                    pending.append({
                                        "cgp": _slot_exact_bag0_cgp(obs_f, ci),
                                        "turn": int(obs_f.turn_number[ci]),
                                        "game_seed": gseed,
                                        "parent_bag": bg,
                                        "is_cf": is_cf,
                                        "ply_in_eg": 0,
                                        "cur_lead": cur_l,
                                        "drawn": drawn_list[ci],
                                        "move_score": int(src_csr.score[lo + c_loc]),
                                        "tiles_played": int(src_csr.tiles_played[lo + c_loc]),
                                        "is_bingo": int(src_csr.tiles_played[lo + c_loc] >= 7),
                                        "np_sqs": [int(x) for x in np_sqs],
                                    })
                                    # Sample 1 deployment-matched 1-ply reply (score-ordered top-8 non-going-out + PASS)
                                    rlo, rhi = int(csr_f.move_offsets[ci]), int(csr_f.move_offsets[ci + 1])
                                    if rhi > rlo:
                                        opp_sz = int(obs_f.my_rack[ci].sum())
                                        rmt = csr_f.move_type[rlo:rhi]
                                        rtp = csr_f.tiles_played[rlo:rhi]
                                        rsc = csr_f.score[rlo:rhi]
                                        go_m = (rmt == 0) & (rtp == opp_sz)
                                        non_go = np.flatnonzero(~go_m)
                                        if non_go.size > 0:
                                            ord_r = [int(x) for x in non_go[np.argsort(-rsc[non_go], kind="stable")][:8]]
                                            pass_i = np.flatnonzero(rmt == 2)
                                            if pass_i.size > 0 and int(pass_i[0]) not in ord_r:
                                                ord_r.append(int(pass_i[0]))
                                            pick_rk = int(rng.integers(0, len(ord_r)))
                                            step_acts[ci] = ord_r[pick_rk]
                                            step_mask[ci] = 1
                                            step_meta[ci] = (pick_rk, bg)

                            if np.any(step_mask):
                                obs_c, _ = child_v.step_obs_gen_csr(
                                    step_acts, Policy.NONE, env_mask=step_mask, sort_by_equity=False, sort_moves=False
                                )
                                for ci, (pick_rk, p_bg) in step_meta.items():
                                    if int(obs_c.game_over[ci]) == 0 and int(obs_c.bag_size[ci]) == 0:
                                        pending.append({
                                            "cgp": _slot_exact_bag0_cgp(obs_c, ci),
                                            "turn": int(obs_c.turn_number[ci]),
                                            "game_seed": gseed,
                                            "parent_bag": 0,  # marks ply_in_eg==1 child (not pre-draw blind)
                                            "is_cf": is_cf,
                                            "ply_in_eg": 1,
                                            "reply_rank": pick_rk,
                                            "orig_bag": p_bg,
                                            "cur_lead": int(obs_c.my_score[ci]) - int(obs_c.opp_score[ci]),
                                            "drawn": [],
                                        })

                        for sl in np.flatnonzero(live & (~captured) & ((b_arr == 1) | (b_arr == 2))):
                            sli = int(sl)
                            _extract_from_vec(play_v, obs, csr, sli, int(seeds_b[sli]), False)
                            captured[sli] = True

                        for sl in np.flatnonzero(live & (~cf_done) & (b_arr >= 3) & (b_arr <= 7)):
                            sli = int(sl)
                            if rng.random() > 0.45:
                                cf_done[sli] = True
                                continue
                            lo_e, hi_e = int(csr.move_offsets[sli]), int(csr.move_offsets[sli + 1])
                            mt_e = csr.move_type[lo_e:hi_e]
                            tp_e = csr.tiles_played[lo_e:hi_e]
                            nb_e = int(b_arr[sli]) - tp_e
                            drops = np.flatnonzero((mt_e == 0) & ((nb_e == 1) | (nb_e == 2)))
                            if drops.size > 0:
                                sc_d = csr.score[lo_e + drops]
                                top_d = drops[np.argsort(-sc_d)[: min(8, drops.size)]]
                                ch = int(rng.choice(top_d))
                                cf_v.copy_slot_from(play_v, 0, sli)
                                cf_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                obs_cf, csr_cf = cf_v.step_obs_gen_csr(
                                    np.array([ch], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False
                                )
                                if int(obs_cf.game_over[0]) == 0 and int(obs_cf.bag_size[0]) in (1, 2):
                                    _extract_from_vec(cf_v, obs_cf, csr_cf, 0, int(seeds_b[sli]), True)
                            cf_done[sli] = True

                        if len(pending) >= B_solve * 2:
                            _flush_pending()
                            if len(records) >= target_rows:
                                break

                        e_as, l_as, _, _, nc_as = as4.score_top_k(
                            obs, csr, live, top_k=4, fast_single=True, proposal_policy=q11, use_coarse_filter=True
                        )
                        acts = np.zeros((B_play,), dtype=np.int32)
                        for ri, ei in enumerate(e_as):
                            acts[int(ei)] = int(l_as[ri, 0]) if int(nc_as[ri]) > 0 else 0
                        obs, csr = play_v.step_obs_gen_csr(
                            acts, Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False
                        )
                    _flush_pending()
            as4.close()

        records = records[:target_rows]
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_path, "wt") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        ply0_ex = sum(1 for r in records if r["solved_ply"] == 0)
        n_ch = sum(1 for r in records if r["ply_in_eg"] == 1)
        res_q.put(("ok", {"wid": wid, "n": len(records), "ply0_exact": ply0_ex, "n_child": n_ch, "out": out_path}))
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--out-dir", default="artifacts/tmp/r21_deploy_eg0_shards")
    ap.add_argument("--target-rows", type=int, default=480000)
    ap.add_argument("--eg-budget", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed-base", type=int, default=40_000_000)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rpw = (args.target_rows + args.workers - 1) // args.workers
    seed_stride = 200_000

    print(f"[R21 Deploy EG0 DataGen] Generating {args.target_rows:,} deployment-matched exact bag==0 states across {args.workers} workers (seed >= {args.seed_base:,})...", flush=True)
    ctx_mp = mp.get_context("spawn")
    res_q: mp.Queue = ctx_mp.Queue()
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wi, wi % 8, args.weights_dir, args.seed_base + wi * seed_stride, rpw, args.eg_budget, str(out_dir / f"shard_{wi:02d}.jsonl.gz"), res_q),
        )
        for wi in range(args.workers)
    ]
    for pr in procs: pr.start()

    tot_n = tot_p0 = tot_ch = 0
    done = 0
    while done < args.workers:
        try:
            k, pl = res_q.get(timeout=15.0)
        except _queue.Empty:
            bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            if bad or all(not pr.is_alive() for pr in procs):
                for pr in procs:
                    if pr.is_alive(): pr.terminate()
                raise RuntimeError(f"Workers died! done={done}/{args.workers} bad={bad}")
            continue
        if k != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(f"Worker failed:\n{pl}")
        tot_n += int(pl["n"]); tot_p0 += int(pl["ply0_exact"]); tot_ch += int(pl["n_child"])
        done += 1
        print(f"  shard {pl['wid']:02d} done ({done}/{args.workers}, {tot_n:,} rows, child={100*tot_ch/max(1,tot_n):.1f}%, {time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    dt = time.perf_counter() - t0
    print(f"[R21 Deploy EG0 DataGen] COMPLETE: {tot_n:,} states in {dt:.1f}s ({tot_n/dt:.1f} states/s, ply0_exact={100*tot_p0/max(1,tot_n):.1f}%, ply1_child={100*tot_ch/max(1,tot_n):.1f}%).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
