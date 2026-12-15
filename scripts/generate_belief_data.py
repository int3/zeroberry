#!/usr/bin/env python3
"""Generate strictly zero-prior diverse-policy self-play dataset for ZeroBerry-Belief.

Runs batched games across all 8xH100s using a diverse mix of ZeroBerry policies
(AS10-M-blend, AS10-10L-blend, AS10-M-4ply, AS9-M-blend, plus mild softmax exploration)
and records strictly public observations + 27-tile counterfactual movegen features +
exact ground-truth kept leaves & exchanged tiles.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import (
    CF_FEAT_DIM,
    HIST_FEAT_DIM,
    HIST_LEN,
    PublicHistoryTracker,
    SCALAR_DIM,
    build_belief_scalars,
)
from zeroberry.rack_infer import PublicOppMove, extract_public_opp_move


TRAIN_POLICIES: list[dict[str, Any]] = [
    {
        "name": "as10_blend",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as10_10l",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as10_4ply",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-4ply-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as9_blend",
        "q": "artifacts/checkpoints/h100-r7-gen9-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen9-as-4.50M-blend-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as10_blend_t012",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt",
        "temp": 0.012,
    },
]

# Held-out validation policy (NEVER in TRAIN_POLICIES!) for cross-policy generalization check
VAL_POLICIES: list[dict[str, Any]] = [
    {
        "name": "as9_warm_heldout",
        "q": "artifacts/checkpoints/h100-r7-gen9-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen9-as-4.50M-warm/ckpt_best.pt",
        "temp": 0.0,
    },
]


def _batch_counterfactual_27(
    cf_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    env_ids: list[int],
    pub_moves: list[PublicOppMove],
    actual_scores: list[int],
    unseen_after_list: list[np.ndarray],
) -> np.ndarray:
    """Compute `[len(env_ids), 27, 4]` counterfactual movegen features in ONE C batch call."""
    K = len(env_ids)
    out = np.zeros((K, ALPHABET_SIZE, CF_FEAT_DIM), dtype=np.float32)
    if K == 0:
        return out
    S = cf_vec.batch_size
    assert S >= K * ALPHABET_SIZE, f"cf_vec batch_size {S} < {K * ALPHABET_SIZE}"

    src_idx = np.full((S,), -1, dtype=np.int32)
    racks = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)
    slot_meta: list[tuple[int, int, int, int]] = []  # (row_k, tile_c, p, actual_score)

    for row_k in range(K):
        pub = pub_moves[row_k]
        if (
            pub.move_type != 0
            or pub.placed_counts is None
            or pub.tiles_played <= 0
            or pub.tiles_played >= 7
        ):
            continue
        p = int(pub.tiles_played)
        placed = pub.placed_counts.astype(np.uint8)
        u_after = unseen_after_list[row_k]
        sc_act = actual_scores[row_k]
        env_b = env_ids[row_k]
        base_slot = row_k * ALPHABET_SIZE
        for c in np.flatnonzero(u_after > 0):
            ci = int(c)
            sl = base_slot + ci
            src_idx[sl] = env_b
            racks[sl] = placed
            racks[sl, ci] += 1
            slot_meta.append((row_k, ci, p, sc_act))

    if not slot_meta:
        return out

    _, csr_cf = cf_vec.fork_set_mover_rack_csr(
        prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False
    )
    offsets = csr_cf.move_offsets
    scores = csr_cf.score
    tplays = csr_cf.tiles_played
    mtypes = csr_cf.move_type

    for row_k, ci, p, sc_act in slot_meta:
        sl = row_k * ALPHABET_SIZE + ci
        lo = int(offsets[sl])
        hi = int(offsets[sl + 1])
        if hi <= lo:
            continue
        pm = mtypes[lo:hi] == 0
        if not np.any(pm):
            continue
        sc = scores[lo:hi][pm]
        tp = tplays[lo:hi][pm]
        max_sc = int(sc.max())
        max_tp = int(tp.max())
        n_higher = int(np.sum(sc > sc_act))
        out[row_k, ci, 0] = float(np.clip((max_sc - sc_act) / 50.0, -1.0, 3.0))
        out[row_k, ci, 1] = float(np.clip((max_tp - p) / 7.0, 0.0, 1.0))
        out[row_k, ci, 2] = float(math.log1p(n_higher) / 5.0)
        out[row_k, ci, 3] = 1.0 if (p == 6 and max_tp == 7) else 0.0
    return out


def _worker(cfg: dict[str, Any]) -> dict[str, Any]:
    gpu_id = int(cfg["gpu_id"])
    w_id = int(cfg["worker_id"])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    pol_spec: dict[str, Any] = cfg["policy_spec"]
    pol_id = int(cfg["policy_id"])
    target_samples = int(cfg["target_samples"])
    batch_games = int(cfg["batch_games"])
    base_seed = int(cfg["base_seed"])
    out_path = Path(cfg["out_path"])
    top_k = int(cfg["top_k"])
    temp = float(pol_spec["temp"])

    rng = np.random.default_rng(base_seed + w_id * 1000003)

    # Preallocate exact output arrays
    buf_bt = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_bb = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_lpm = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_u = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_mr = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_sc = np.empty((target_samples, SCALAR_DIM), dtype=np.float16)
    buf_hist = np.empty((target_samples, HIST_LEN, HIST_FEAT_DIM), dtype=np.float16)
    buf_cf = np.empty((target_samples, ALPHABET_SIZE, CF_FEAT_DIM), dtype=np.float16)
    buf_lv = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_ex = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_kk = np.empty((target_samples,), dtype=np.uint8)
    buf_ke = np.empty((target_samples,), dtype=np.uint8)
    buf_mt = np.empty((target_samples,), dtype=np.uint8)
    buf_bag = np.empty((target_samples,), dtype=np.uint8)
    buf_pid = np.full((target_samples,), pol_id, dtype=np.uint8)

    n_written = 0
    n_games = 0
    t0 = time.perf_counter()

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            pol_spec["q"],
            pol_spec["as"],
            ctx=ctx,
            top_k=top_k,
            num_threads=4,
            device="cuda:0",
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            seed=base_seed + w_id,
        )
        vec = VecGameEnv(ctx, batch_size=batch_games, num_threads=4, include_diagnostics=False)
        prev_vec = VecGameEnv(ctx, batch_size=batch_games, num_threads=2, include_diagnostics=False)
        cf_vec = VecGameEnv(
            ctx, batch_size=batch_games * ALPHABET_SIZE, num_threads=4, include_diagnostics=False
        )

        try:
            game_seed_cursor = base_seed + w_id * 100000
            while n_written < target_samples:
                seeds = np.arange(game_seed_cursor, game_seed_cursor + batch_games, dtype=np.uint64)
                game_seed_cursor += batch_games
                vec.reset_paired(seeds, np.zeros((batch_games,), dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                # Separate PublicHistoryTracker per (env, player) for moves made by THAT player
                hist_by_player = [
                    [PublicHistoryTracker(), PublicHistoryTracker()] for _ in range(batch_games)
                ]

                while n_written < target_samples:
                    live = obs.game_over == 0
                    if not np.any(live):
                        break

                    # Pick moves with AS policy (or mild softmax over AS WP when temp > 0)
                    acts = np.zeros((batch_games,), dtype=np.int32)
                    a_envs, a_loc, a_wp, _, a_nc = as_pol.score_top_k(obs, csr, live, top_k=top_k)
                    for row_i, env_i in enumerate(a_envs):
                        eb = int(env_i)
                        nc = int(a_nc[row_i])
                        if nc <= 0:
                            acts[eb] = 0
                        elif temp <= 0.0 or nc == 1:
                            acts[eb] = int(a_loc[row_i, 0])
                        else:
                            w_v = a_wp[row_i, :nc].astype(np.float64)
                            logits = (w_v - w_v.max()) / temp
                            probs = np.exp(np.clip(logits, -30.0, 0.0))
                            probs /= probs.sum()
                            pick = int(rng.choice(nc, p=probs))
                            acts[eb] = int(a_loc[row_i, pick])

                    # Snapshot pre-move state for all live envs BEFORE stepping
                    prev_bt = obs.board_tiles.copy()
                    prev_bag = obs.bag_size.copy()
                    prev_mover = obs.player_on_turn.copy()
                    prev_rack = obs.my_rack.copy()
                    prev_sp_mover = (obs.my_score.astype(np.int32) - obs.opp_score.astype(np.int32)).copy()
                    offsets = csr.move_offsets

                    pub_by_env: dict[int, PublicOppMove] = {}
                    sc_by_env: dict[int, int] = {}
                    lv_by_env: dict[int, np.ndarray] = {}
                    ex_by_env: dict[int, np.ndarray] = {}

                    for eb in np.flatnonzero(live):
                        b = int(eb)
                        prev_vec.copy_slot_from(vec, b, b)
                        g_idx = int(offsets[b]) + int(acts[b])
                        pub = extract_public_opp_move(prev_bt[b], int(prev_bag[b]), csr, g_idx)
                        sc_mv = int(csr.score[g_idx])
                        mt = int(pub.move_type)
                        if mt == 0:
                            lv = csr.leave_counts[g_idx].astype(np.uint8).copy()
                            ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                        elif mt == 1:
                            lv = csr.leave_counts[g_idx].astype(np.uint8).copy()
                            ex = (prev_rack[b].astype(np.int32) - lv.astype(np.int32)).clip(0).astype(np.uint8)
                        else:
                            lv = prev_rack[b].astype(np.uint8).copy()
                            ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                        pub_by_env[b] = pub
                        sc_by_env[b] = sc_mv
                        lv_by_env[b] = lv
                        ex_by_env[b] = ex

                    # Advance batch one ply
                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=acts,
                        auto_reply_policy=Policy.NONE,
                        env_mask=live.astype(np.uint8),
                        sort_by_equity=False,
                        sort_moves=False,
                    )

                    # Collect valid belief examples (bag_after >= 1, game not over, k_keep + k_exch > 0)
                    rec_envs: list[int] = []
                    rec_pubs: list[PublicOppMove] = []
                    rec_scs: list[int] = []
                    rec_unseen: list[np.ndarray] = []
                    rec_meta: list[tuple[int, int, int, int, np.ndarray]] = []  # (b, k_keep, k_exch, mt, hist_arr)

                    for b, pub in pub_by_env.items():
                        mover_p = int(prev_mover[b])
                        mt = int(pub.move_type)
                        opp_rs_after = int(obs.opp_rack_size[b])
                        if mt == 0:
                            drawn = min(int(pub.bag_before), int(pub.tiles_played))
                            k_keep = max(0, opp_rs_after - drawn)
                            k_exch = 0
                        elif mt == 1:
                            k_exch = int(pub.tiles_played)
                            k_keep = max(0, 7 - k_exch)
                        else:
                            k_keep = opp_rs_after
                            k_exch = 0

                        # Always update public move history for `mover_p` (even on bingos!)
                        hist_by_player[b][mover_p].push(pub, sc_by_env[b], int(prev_sp_mover[b]), k_keep)

                        if bool(obs.game_over[b]) or int(obs.bag_size[b]) <= 0:
                            continue
                        if k_keep <= 0 and k_exch <= 0:
                            continue

                        u_after = obs.unseen_counts[b].astype(np.uint8)
                        lv = lv_by_env[b]
                        ex = ex_by_env[b]
                        # Strict consistency invariant
                        assert int(lv.sum()) == k_keep, f"lv sum {int(lv.sum())} != k_keep {k_keep} (mt={mt})"
                        assert int(ex.sum()) == k_exch, f"ex sum {int(ex.sum())} != k_exch {k_exch}"
                        assert np.all(lv.astype(np.int32) + ex.astype(np.int32) <= u_after.astype(np.int32)), (
                            "lv + ex exceeds unseen_after!"
                        )

                        rec_envs.append(b)
                        rec_pubs.append(pub)
                        rec_scs.append(sc_by_env[b])
                        rec_unseen.append(u_after.copy())
                        rec_meta.append((b, k_keep, k_exch, mt, hist_by_player[b][mover_p].copy_array()))

                    if rec_envs:
                        cf_batch = _batch_counterfactual_27(
                            cf_vec, prev_vec, rec_envs, rec_pubs, rec_scs, rec_unseen
                        )
                        for idx_r, (b, k_keep, k_exch, mt, h_arr) in enumerate(rec_meta):
                            if n_written >= target_samples:
                                break
                            bt_now = obs.board_tiles[b].reshape(-1)
                            lpm = ((bt_now != 0) & (prev_bt[b].reshape(-1) == 0)).astype(np.uint8)
                            opp_sp_now = int(obs.opp_score[b]) - int(obs.my_score[b])
                            sc_vec = build_belief_scalars(
                                bag_size=int(obs.bag_size[b]),
                                opp_rack_size=int(obs.opp_rack_size[b]),
                                k_keep=k_keep,
                                k_exch=k_exch,
                                opp_spread=opp_sp_now,
                                turn_number=int(obs.turn_number[b]),
                                scoreless_turns=int(obs.consecutive_scoreless[b]),
                                last_mtype=mt,
                                last_score=rec_scs[idx_r],
                            )
                            buf_bt[n_written] = bt_now
                            buf_bb[n_written] = obs.board_is_blank[b].reshape(-1)
                            buf_lpm[n_written] = lpm
                            buf_u[n_written] = rec_unseen[idx_r]
                            buf_mr[n_written] = obs.my_rack[b]
                            buf_sc[n_written] = sc_vec.astype(np.float16)
                            buf_hist[n_written] = h_arr.astype(np.float16)
                            buf_cf[n_written] = cf_batch[idx_r].astype(np.float16)
                            buf_lv[n_written] = lv_by_env[b]
                            buf_ex[n_written] = ex_by_env[b]
                            buf_kk[n_written] = k_keep
                            buf_ke[n_written] = k_exch
                            buf_mt[n_written] = mt
                            buf_bag[n_written] = int(obs.bag_size[b])
                            n_written += 1

                n_games += batch_games
        finally:
            cf_vec.close()
            prev_vec.close()
            vec.close()
            as_pol.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        board_tiles=buf_bt[:n_written],
        board_is_blank=buf_bb[:n_written],
        last_placed_mask=buf_lpm[:n_written],
        unseen=buf_u[:n_written],
        my_rack=buf_mr[:n_written],
        scalars=buf_sc[:n_written],
        hist=buf_hist[:n_written],
        cf_feats=buf_cf[:n_written],
        true_kept_leave=buf_lv[:n_written],
        true_exchanged=buf_ex[:n_written],
        k_keep=buf_kk[:n_written],
        k_exch=buf_ke[:n_written],
        mtype=buf_mt[:n_written],
        bag_size=buf_bag[:n_written],
        policy_id=buf_pid[:n_written],
    )
    elapsed = time.perf_counter() - t0
    return {
        "worker_id": w_id,
        "policy": pol_spec["name"],
        "samples": n_written,
        "games": n_games,
        "elapsed_sec": elapsed,
        "path": str(out_path),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Generate zero-prior ZeroBerry-Belief self-play dataset.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", choices=["train", "val"], default="train")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--samples-per-worker", type=int, default=50000)
    p.add_argument("--batch-games", type=int, default=16)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--base-seed", type=int, default=0, help="0=auto (4500000 for train, 130000 for val).")
    args = p.parse_args()
    if args.base_seed <= 0:
        args.base_seed = 4500000 if args.mode == "train" else 130000
    if args.mode == "train" and args.base_seed < 1_000_000:
        raise ValueError(f"Training base_seed ({args.base_seed}) must be >= 1_000_000 (disjoint from VAL/TEST)")
    if args.mode == "val" and args.base_seed >= 1_000_000:
        raise ValueError(f"VAL base_seed ({args.base_seed}) must be < 1_000_000 (disjoint from training)")

    t0 = time.perf_counter()
    pols = TRAIN_POLICIES if args.mode == "train" else VAL_POLICIES
    n_gpus = max(1, torch.cuda.device_count())
    cfgs = []
    for w in range(args.workers):
        pi = w % len(pols)
        cfgs.append(
            {
                "gpu_id": w % n_gpus,
                "worker_id": w,
                "policy_spec": pols[pi],
                "policy_id": pi,
                "target_samples": args.samples_per_worker,
                "batch_games": args.batch_games,
                "base_seed": args.base_seed,
                "top_k": args.top_k,
                "out_path": str(Path(args.out_dir) / f"belief_{args.mode}_w{w:02d}.npz"),
            }
        )

    ctx_mp = mp.get_context("spawn")
    tot_samples = 0
    tot_games = 0
    with ctx_mp.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(_worker, cfgs):
            tot_samples += res["samples"]
            tot_games += res["games"]
            print(
                f"[belief-gen:{args.mode} w{res['worker_id']:02d} {res['policy']:<16}] "
                f"{res['samples']:,} samples ({res['games']:,} games) in {res['elapsed_sec']:.1f}s "
                f"({res['samples']/max(res['elapsed_sec'],1e-6):.0f} samp/s)",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    print(
        f"\nDONE belief-gen ({args.mode}): {tot_samples:,} samples ({tot_games:,} games) in {elapsed:.1f}s "
        f"({tot_samples/max(elapsed,1e-6):.0f} samp/s) -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
