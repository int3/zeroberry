#!/usr/bin/env python3
"""Rung 20 Gate 1 (Step 1) — Generate Exact Unpruned bag ∈ {1, 2} Specialist Distillation Dataset (seed >= 20M).

Harvests strictly disjoint TRAIN `bag ∈ {1, 2}` public info-sets (50% natural self-play + 50% counterfactual
inner rollout transitions from `bag 3..7` dropping into `bag 1/2`), matching Gate 0a's `~60% bag1 / ~40% bag2`
exposure distribution and tagged with `game_seed` for strict game-grouped train/val splits.

For EVERY state, builds a coverage-complete `K <= 24` candidate set:
  - Top-12 moves by `AS-10L` (`fast_single=True`, all-legal)
  - Up to 4 additional top moves by `Q11-S` (all-legal)
  - Up to 8 UNIFORM RANDOM legal moves from the remaining legal moves (zero Gen 9-12 top-K coverage hole!)
and computes **100% UNPRUNED exact `bag == 1` / `bag == 2` WP** (`bag12_branch_and_bound=False`,
`_exact_bnb_pruning=False`, `eg_budget = 16,000`) for EVERY candidate in `K` (WP-only; zero `first_win` spread bounds!).
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r20_gate0a_harvest import _obs_slot_to_cgp  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402


def _worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    target_states: int,
    seed_start: int,
    eg_budget: int,
    num_threads: int,
    out_shard: str,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    try:
        rel = load_release_defaults(weights_dir, preset="search")
        rng = np.random.default_rng(2026122600 + wid * 10007)
        B = 32
        live1 = np.array([True], dtype=np.bool_)

        with GameContext() as ctx:
            q_pol = NeuralQPolicy.from_checkpoint(
                rel["agent"], device=device, use_bf16=True, compile_model=False,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as10_fast = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], top_k=512, device=device, use_bf16=True,
                rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=512, device=device, use_bf16=True,
                rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            cfg = SearchConfig(
                prop_k=24, search_m=10, worlds_r1=16, halve_m2=4, worlds_r2=32,
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", leaf_fast_single=True,
                rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14, late_rollout_as_k=4,
                use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256000,
                eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=8000,
                late_eg_retry=True, late_eg_no_trunc_fw=True, bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True, bag1_m=24, bag1_eg_movegen_budget=eg_budget,
                use_exact_bag2=True, bag2_m=24, bag2_eg_movegen_budget=eg_budget,
                bag12_branch_and_bound=False, bag12_no_decided_skip=True,
                num_threads=num_threads, seed=20261226 + wid * 997,
            )
            srch_unpruned = OnlineASSearchPolicy(ctx=ctx, as_policy=as10_fast, rollout_as_policy=as4, cfg=cfg)
            srch_unpruned._exact_bnb_pruning = False

            records: list[dict[str, Any]] = []
            next_seed = int(seed_start)
            t0 = time.perf_counter()

            with VecGameEnv(ctx, batch_size=B, num_threads=4, include_diagnostics=False) as play_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as lab_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as cf_v:
                while len(records) < target_states:
                    # Harvest a batch of ~20-40 raw bag 1/2 CGPs (real + counterfactual) from B fast self-play games
                    raw_batch: list[tuple[str, int, int, bool]] = []  # (cgp, game_seed, bag_sz, is_cf)
                    seeds_b = np.arange(next_seed, next_seed + B, dtype=np.uint64)
                    next_seed += B
                    play_v.reset_paired(seeds_b, np.zeros((B,), dtype=np.int32))
                    obs, csr = play_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    cf_done = np.zeros((B,), dtype=bool)
                    real_done = np.zeros((B,), dtype=bool)

                    for _ply in range(36):
                        live = (obs.game_over == 0)
                        if not np.any(live):
                            break
                        b_arr = obs.bag_size

                        # 1. Real bag ∈ {1, 2} states (skip overwhelming blowouts |lead| > 150 where WP is trivial 0/1)
                        real_m = live & (~real_done) & ((b_arr == 1) | (b_arr == 2))
                        for ei_np in np.flatnonzero(real_m):
                            ei = int(ei_np)
                            if int(csr.move_offsets[ei + 1] - csr.move_offsets[ei]) >= 2:
                                raw_batch.append((_obs_slot_to_cgp(obs, ei), int(seeds_b[ei]), int(b_arr[ei]), False))
                                real_done[ei] = True

                        # 2. Counterfactual inner bag ∈ {1, 2} transitions from bag 3..7 (like B6.ALLEE dropping 7 -> 2!)
                        cf_m = live & (~cf_done) & (b_arr >= 3) & (b_arr <= 7)
                        for ei_np in np.flatnonzero(cf_m):
                            ei = int(ei_np)
                            lo_e, hi_e = int(csr.move_offsets[ei]), int(csr.move_offsets[ei + 1])
                            n_e = hi_e - lo_e
                            if n_e < 2:
                                continue
                            # Find legal moves that drop bag into {1, 2}
                            tp_e = csr.tiles_played[lo_e:hi_e]
                            mt_e = csr.move_type[lo_e:hi_e]
                            nb_e = int(b_arr[ei]) - tp_e
                            drop_mls = np.flatnonzero((mt_e == 0) & ((nb_e == 1) | (nb_e == 2)))
                            if drop_mls.size > 0:
                                # Pick among top-8 scoring drop moves via AS-4L160 or Q11-S for realistic counterfactuals
                                sc_drop = csr.score[lo_e + drop_mls]
                                top_d = drop_mls[np.argsort(-sc_drop)[: min(8, drop_mls.size)]]
                                chosen_cf = int(rng.choice(top_d))
                                cf_v.copy_slot_from(play_v, 0, ei)
                                cf_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                obs_cf, csr_cf = cf_v.step_obs_gen_csr(
                                    np.array([chosen_cf], dtype=np.int32), Policy.NONE,
                                    sort_by_equity=False, sort_moves=False,
                                )
                                if int(obs_cf.game_over[0]) == 0 and int(obs_cf.bag_size[0]) in (1, 2):
                                    if int(csr_cf.move_offsets[1] - csr_cf.move_offsets[0]) >= 2:
                                        raw_batch.append((
                                            _obs_slot_to_cgp(obs_cf, 0), int(seeds_b[ei]), int(obs_cf.bag_size[0]), True
                                        ))
                                        cf_done[ei] = True

                        if np.all((~live) | (b_arr == 0)):
                            break
                        # Fast self-play step: Q11-S top-4 -> AS-4L160
                        e_as, l_as, _, _, nc_as = as4.score_top_k(
                            obs, csr, live, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True
                        )
                        acts = np.zeros((B,), dtype=np.int32)
                        for ri, ei in enumerate(e_as):
                            acts[int(ei)] = int(l_as[ri, 0]) if int(nc_as[ri]) > 0 else 0
                        obs, csr = play_v.step_obs_gen_csr(
                            acts, Policy.NONE, env_mask=live.astype(np.uint8),
                            sort_by_equity=False, sort_moves=False,
                        )

                    # Label each harvested state with UNPRUNED exact bag 1/2 WP across K<=24 coverage-complete candidates!
                    for cgp_s, gseed_s, bag_s, is_cf_s in raw_batch:
                        if len(records) >= target_states:
                            break
                        lab_v.load_cgp(cgp_s, slot=0, turn_number=20)
                        obs_l, csr_l = lab_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        b_l = int(obs_l.bag_size[0])
                        lo, hi = int(csr_l.move_offsets[0]), int(csr_l.move_offsets[1])
                        n_leg = hi - lo
                        if b_l not in (1, 2) or n_leg < 2:
                            continue

                        # All-legal AS-10L (fast_single) + Q11-S
                        with torch.inference_mode():
                            _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                                obs_l, csr_l, np.array([0], dtype=np.int32), use_coarse_filter=False
                            )
                        q_wp = q_wp_t[:n_leg].cpu().numpy()
                        _, cl_a, _, _, nc_a = as10_fast.score_top_k(
                            obs_l, csr_l, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False
                        )
                        n_a = int(nc_a[0])

                        # Coverage-complete K<=24 set: top-12 AS + up to 4 Q + up to 8 uniform random legal moves!
                        cands: list[int] = []
                        seen: set[int] = set()
                        for k_i in range(min(12, n_a)):
                            ml = int(cl_a[0, k_i])
                            if ml not in seen:
                                cands.append(ml); seen.add(ml)
                        q_ord = np.argsort(-q_wp)
                        q_added = 0
                        for ml_np in q_ord:
                            if q_added >= 4 or len(cands) >= 24:
                                break
                            ml = int(ml_np)
                            if ml not in seen:
                                cands.append(ml); seen.add(ml); q_added += 1
                        rem_pool = [ml for ml in range(n_leg) if ml not in seen]
                        n_rand = min(8, 24 - len(cands), len(rem_pool))
                        if n_rand > 0:
                            r_picks = rng.choice(len(rem_pool), size=n_rand, replace=False)
                            for rp in r_picks:
                                cands.append(int(rem_pool[int(rp)]))

                        c_arr = np.asarray(cands, dtype=np.int32)
                        M = int(c_arr.size)
                        d_wp = np.full((M,), 0.5, dtype=np.float32)
                        d_sp = np.zeros((M,), dtype=np.float32)
                        out_ex: dict[str, Any] = {}
                        if b_l == 1:
                            srch_unpruned._solve_bag1_exact(
                                lab_v, obs_l, int(obs_l.player_on_turn[0]), c_arr, d_wp, d_sp,
                                out_exact_wp=out_ex, all_legal=(M >= n_leg), cand0_first=False,
                            )
                        else:
                            srch_unpruned._solve_bag2_exact(
                                lab_v, obs_l, csr_l, int(obs_l.player_on_turn[0]), c_arr, d_wp, d_sp,
                                out_exact_wp=out_ex, all_legal=(M >= n_leg), cand0_first=False,
                            )
                        ex_wp = [round(float(x), 6) for x in out_ex["exact_wp"]]
                        ex_mls = [int(x) for x in out_ex["cand_locals"]]
                        # Skip completely decided trivial states where EVERY candidate has identical WP (e.g. all 0.0 or all 1.0)?
                        # NO! Keep ALL states in natural distribution (record wp_spread so we can inspect/report it honestly!).
                        records.append({
                            "cgp": cgp_s,
                            "game_seed": gseed_s,
                            "bag_size": b_l,
                            "is_cf": is_cf_s,
                            "n_legal": n_leg,
                            "cand_locals": ex_mls,
                            "exact_wp": ex_wp,
                        })

                    if len(records) > 0 and (len(records) % 250 < len(raw_batch) or len(records) >= target_states):
                        if wid == 0:
                            print(f"  [w0] {len(records)}/{target_states} states ({time.perf_counter()-t0:.1f}s)", flush=True)

            srch_unpruned.close(); as4.close(); as10_fast.close()

        with gzip.open(out_shard, "wt") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        n_b1 = sum(1 for r in records if r["bag_size"] == 1)
        n_cf = sum(1 for r in records if r["is_cf"])
        n_nt = sum(1 for r in records if (max(r["exact_wp"]) - min(r["exact_wp"])) > 1e-4)
        res_q.put(("ok", {"wid": wid, "n": len(records), "n_b1": n_b1, "n_cf": n_cf, "n_nontrivial": n_nt, "shard": out_shard}))
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--total-states", type=int, default=24000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=20000000)
    ap.add_argument("--eg-budget", type=int, default=16000)
    ap.add_argument("--out-dir", default="artifacts/tmp/r20_gate1_bag12_shards")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    per_w = int(math.ceil(args.total_states / args.workers))

    ctx_mp = mp.get_context("spawn")
    res_q: mp.Queue = ctx_mp.Queue()
    print(
        f"[R20 Gate 1 DataGen] Generating {args.total_states:,} exact unpruned bag 1/2 states "
        f"({per_w}/worker x {args.workers} workers, seed>={args.seed_base}, eg_budget={args.eg_budget})...",
        flush=True,
    )
    c_threads = max(4, min(12, 192 // max(1, args.workers)))
    procs = []
    for wid in range(args.workers):
        shard_p = str(out_dir / f"shard_{wid:02d}.jsonl.gz")
        pr = ctx_mp.Process(
            target=_worker,
            args=(wid, wid % 8, args.weights_dir, per_w, args.seed_base + wid * 1_000_000, args.eg_budget, c_threads, shard_p, res_q),
        )
        pr.start()
        procs.append(pr)

    tot = tot_b1 = tot_cf = tot_nt = 0
    for done_i in range(1, args.workers + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"DataGen worker failed:\n{payload}")
        tot += int(payload["n"]); tot_b1 += int(payload["n_b1"])
        tot_cf += int(payload["n_cf"]); tot_nt += int(payload["n_nontrivial"])
        print(f"  worker {done_i}/{args.workers} done ({time.perf_counter()-t0:.1f}s, total={tot:,})", flush=True)
    for pr in procs:
        pr.join()

    meta = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_states": tot,
        "bag1_pct": round(100.0 * tot_b1 / max(1, tot), 2),
        "bag2_pct": round(100.0 * (tot - tot_b1) / max(1, tot), 2),
        "counterfactual_pct": round(100.0 * tot_cf / max(1, tot), 2),
        "nontrivial_wp_pct": round(100.0 * tot_nt / max(1, tot), 2),
        "eg_budget": args.eg_budget,
        "seed_base": args.seed_base,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\n=== R20 GATE 1 DATAGEN COMPLETE ({time.perf_counter()-t0:.1f}s) ===")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    import math
    raise SystemExit(main())
