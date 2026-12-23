#!/usr/bin/env python3
"""Generate strictly zero-prior 6-family diverse opponent league dataset for Belief v5 (V1a).

Follows every Fable + Astra 6.3 pre-launch anti-eyeballing requirement:
  1. Equal turns per behavioral family (`family_id` 0..5):
       0: `greedy`    (score-only + 50% log-uniform score softmax `beta_sc ~ LogUniform(0.05, 0.5)`)
       1: `q_2l128`   (`r8-q-fast-2L128-distill`)
       2: `q_3l160`   (`r8-q-fast-3L160-distill`)
       3: `q_18m`     (`v1.2 zeroberry-q-1.8m`)
       4: `as_4l160`  (`r8-as-4L160-leaf-distill` + `leaf-b`)
       5: `as_10l`    (`v1.2 zeroberry-as-7.2m-{a,b,c}` + `r8-as-6L192-student-distill`)
  2. Per-game temperature sampling: 50% deterministic (`T=0`) + 50% log-uniform `beta_logit ~ LogUniform(2, 64)`
     over `logit(WP)` (matching Gate 2b's exact log-odds rationality scale), recording `(family_id, inv_temp)`
     on every sample for rotated leave-one-family-out (LOO) folds!
  3. Exact `v2` feature parity (`hist_len=12`, `cf_dim=6`, `zeroberry-belief-observer-q-1.8m.pt`) so `V1a`
     isolates the diverse zero-prior league as a single clean factor.
  4. Strictly disjoint seed ranges (`train = 5_100_000..5_699_999`, `val = 800_000..999_999`, `calib_ood = 7_100_000..7_199_999`; zero TEST/VAL-H2H/r10_tau/vleaf overlap!).
  5. AS families use `top_k=48` (cutting omitted mass from 16.5% at K=16 down to ~6%).
  6. Includes an optional 7th calibration-only mechanism family (`id=6`, `vocab_gap_lapse`) with strictly zero-prior random per-game word-hash masking (simulating vocabulary gaps) + per-turn lapse/temperature switching, used ONLY for non-degenerate `(gamma, defensive_eps)` calibration (never trained on!).
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_belief_data as gbd  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    HIST_FEAT_DIM,
    PublicHistoryTracker,
    SCALAR_DIM,
    build_belief_scalars,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

OBSERVER_Q_CKPT = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"
ANCHOR_US_Q = "artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt"
ANCHOR_US_AS = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"

FAMILIES: list[dict[str, Any]] = [
    {"id": 0, "name": "greedy", "kind": "greedy", "ckpts": []},
    {"id": 1, "name": "q_2l128", "kind": "q", "ckpts": ["artifacts/checkpoints/r8-q-fast-2L128-distill/ckpt_final.pt"]},
    {"id": 2, "name": "q_3l160", "kind": "q", "ckpts": ["artifacts/checkpoints/r8-q-fast-3L160-distill/ckpt_final.pt"]},
    {"id": 3, "name": "q_18m", "kind": "q", "ckpts": ["artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt"]},
    {
        "id": 4, "name": "as_4l160", "kind": "as",
        "q": "artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt",
        "ckpts": [
            "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt",
            "artifacts/checkpoints/r8-as-4L160-leaf-b-distill/ckpt_final.pt",
        ],
    },
    {
        "id": 5, "name": "as_10l", "kind": "as",
        "q": "artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt",
        "ckpts": [
            "artifacts/weights/v1.2/nwl23/zeroberry-as-7.2m-a.pt",
            "artifacts/weights/v1.2/nwl23/zeroberry-as-7.2m-b.pt",
            "artifacts/weights/v1.2/nwl23/zeroberry-as-7.2m-c.pt",
            "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_final.pt",
        ],
    },
]


def _sample_softmax_idx(vals: np.ndarray, beta: float, rng: np.random.Generator) -> int:
    if beta <= 0.0 or vals.size <= 1:
        return int(np.argmax(vals))
    x = (vals.astype(np.float64) - float(vals.max())) * beta
    x = np.clip(x, -60.0, 0.0)
    p = np.exp(x)
    s = float(p.sum())
    if s <= 0.0 or not math.isfinite(s):
        return int(np.argmax(vals))
    p /= s
    return int(rng.choice(vals.size, p=p))


def _worker(cfg: dict[str, Any]) -> dict[str, Any]:
    gpu_id = int(cfg["gpu_id"])
    fam = cfg["family"]
    fam_id = int(fam["id"])
    fam_name = str(fam["name"])
    kind = str(fam["kind"])
    ckpt_idx = int(cfg["ckpt_idx"])
    target_samples = int(cfg["target_samples"])
    batch_games = int(cfg["batch_games"])
    base_seed = int(cfg["base_seed"])
    out_path = Path(cfg["out_path"])
    hist_len = int(cfg["hist_len"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    t0 = time.perf_counter()
    device = "cuda:0"
    ctx = GameContext()
    obs_q = NeuralQPolicy.from_checkpoint(OBSERVER_Q_CKPT, device=device, use_bf16=True)
    us_as = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=ANCHOR_US_Q, as_ckpt=ANCHOR_US_AS,
        top_k=12, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False, num_threads=1,
    )

    opp_q: NeuralQPolicy | None = None
    opp_as: AfterStateRerankerPolicy | None = None
    if kind == "q":
        opp_q = NeuralQPolicy.from_checkpoint(fam["ckpts"][ckpt_idx % len(fam["ckpts"])], device=device, use_bf16=True)
    elif kind == "as":
        opp_as = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=fam["q"], as_ckpt=fam["ckpts"][ckpt_idx % len(fam["ckpts"])],
            top_k=48, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False, num_threads=1,
        )
    elif kind == "vocab_gap_lapse":
        opp_q = NeuralQPolicy.from_checkpoint(fam["ckpts"][0], device=device, use_bf16=True)

    N = target_samples
    buf_bt = np.zeros((N, BOARD_SQUARES), dtype=np.uint8)
    buf_bb = np.zeros((N, BOARD_SQUARES), dtype=np.uint8)
    buf_lpm = np.zeros((N, BOARD_SQUARES), dtype=np.uint8)
    buf_u = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
    buf_mr = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
    buf_sc = np.zeros((N, SCALAR_DIM), dtype=np.float32)
    buf_h = np.zeros((N, hist_len, HIST_FEAT_DIM), dtype=np.float32)
    buf_cf = np.zeros((N, ALPHABET_SIZE, 6), dtype=np.float32)
    buf_lv = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
    buf_ex = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
    buf_kk = np.zeros((N,), dtype=np.uint8)
    buf_ke = np.zeros((N,), dtype=np.uint8)
    buf_mt = np.zeros((N,), dtype=np.uint8)
    buf_bg = np.zeros((N,), dtype=np.uint8)
    buf_pid = np.full((N,), fam_id, dtype=np.int32)
    buf_beta = np.zeros((N,), dtype=np.float32)

    rng = np.random.default_rng(base_seed * 131 + fam_id * 17 + 7)
    written = 0
    games_done = 0
    B = batch_games
    next_seed = base_seed

    try:
        with VecGameEnv(ctx, batch_size=B, num_threads=2) as vec, \
             VecGameEnv(ctx, batch_size=B, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=B * ALPHABET_SIZE, num_threads=2) as cf_vec:
            while written < N:
                seeds = np.arange(next_seed, next_seed + B, dtype=np.uint64)
                next_seed += B
                starts = (np.arange(B, dtype=np.int32) + games_done) & 1
                vec.reset_paired(seeds, starts)
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                hts = [PublicHistoryTracker(hist_len=hist_len) for _ in range(B)]

                # Per-game rationality parameter: 50% deterministic (0.0), 50% log-uniform beta
                game_betas = np.zeros((B,), dtype=np.float64)
                game_mask_salt = rng.integers(1, 2**31 - 1, size=(B,), dtype=np.int64)
                game_vocab_keep = rng.uniform(0.35, 0.85, size=(B,))
                for b in range(B):
                    if rng.random() < 0.5:
                        if kind == "greedy":
                            game_betas[b] = float(math.exp(rng.uniform(math.log(0.05), math.log(0.5))))
                        else:
                            game_betas[b] = float(math.exp(rng.uniform(math.log(2.0), math.log(64.0))))

                live = obs.game_over == 0
                ply = 0
                while bool(np.any(live)) and ply < 80 and written < N:
                    seat0_m = live & (obs.player_on_turn == 0)
                    seat1_m = live & (obs.player_on_turn == 1)
                    acts = np.zeros((B,), dtype=np.int32)

                    if bool(np.any(seat0_m)):
                        _, cl0, _, _, _ = us_as.score_top_k(obs, csr, seat0_m, top_k=12)
                        for row_i, bi in enumerate(np.flatnonzero(seat0_m)):
                            acts[int(bi)] = int(cl0[row_i, 0])

                    opp_ids = np.flatnonzero(seat1_m)
                    opp_meta: list[tuple[int, Any, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
                    if opp_ids.size > 0:
                        # Snapshot pre-move states for counterfactuals
                        for bi in opp_ids:
                            prev_vec.copy_slot_from(vec, int(bi), int(bi))
                        if kind == "greedy":
                            for bi in opp_ids:
                                b = int(bi)
                                lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                                scs = csr.score[lo:hi].astype(np.float64)
                                acts[b] = _sample_softmax_idx(scs, game_betas[b], rng)
                        elif kind == "q":
                            assert opp_q is not None
                            with torch.inference_mode():
                                _, qwp_t, _, _, ei_c, _ = opp_q._score_csr_tensors_with_probs(obs, csr, opp_ids.astype(np.int32))
                                qwp = qwp_t.cpu().numpy().astype(np.float64)
                                ei_np = ei_c.cpu().numpy()
                            for row_i, bi in enumerate(opp_ids):
                                b = int(bi)
                                seg_q = qwp[ei_np == row_i]
                                wpc = np.clip(seg_q, 1e-4, 1.0 - 1e-4)
                                lgt = np.log(wpc / (1.0 - wpc))
                                acts[b] = _sample_softmax_idx(lgt, game_betas[b], rng)
                        elif kind == "vocab_gap_lapse":
                            # Strictly zero-prior OOD mechanism family: random per-game word-hash vocabulary mask
                            # (always keeping passes/exchanges/1-2 tile plays/highest-score fallback) + per-turn lapse
                            # (20% score-greedy lapse or low-beta Q) + per-turn beta variation.
                            assert opp_q is not None
                            with torch.inference_mode():
                                _, qwp_t, _, _, ei_c, _ = opp_q._score_csr_tensors_with_probs(obs, csr, opp_ids.astype(np.int32))
                                qwp = qwp_t.cpu().numpy().astype(np.float64)
                                ei_np = ei_c.cpu().numpy()
                            for row_i, bi in enumerate(opp_ids):
                                b = int(bi)
                                lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                                n_m = hi - lo
                                if n_m <= 1:
                                    acts[b] = 0
                                    continue
                                seg_q = qwp[ei_np == row_i]
                                # Deterministic per-game word-identity hash mask (strictly zero-prior, no frequency lists!)
                                tiles_seg = csr.tiles[lo:hi].astype(np.int64)
                                h_w = ((tiles_seg * np.arange(1, tiles_seg.shape[1] + 1, dtype=np.int64)[None, :]).sum(axis=1) * 2654435761 + int(game_mask_salt[b])) & 0xFFFFFFFF
                                known = (h_w.astype(np.float64) / float(0xFFFFFFFF)) < float(game_vocab_keep[b])
                                known |= (csr.move_type[lo:hi] != 0) | (csr.tiles_played[lo:hi] <= 2)
                                if not np.any(known):
                                    known[:] = True
                                k_idx = np.flatnonzero(known)
                                u_lapse = rng.random()
                                if u_lapse < 0.20:
                                    # Per-turn greedy score lapse
                                    scs = csr.score[lo + k_idx].astype(np.float64)
                                    beta_sc = float(math.exp(rng.uniform(math.log(0.05), math.log(0.4))))
                                    acts[b] = int(k_idx[_sample_softmax_idx(scs, beta_sc, rng)])
                                else:
                                    # Per-turn varying rationality on logit(Q)
                                    wpc = np.clip(seg_q[k_idx], 1e-4, 1.0 - 1e-4)
                                    lgt = np.log(wpc / (1.0 - wpc))
                                    beta_t = float(math.exp(rng.uniform(math.log(1.0), math.log(32.0))))
                                    acts[b] = int(k_idx[_sample_softmax_idx(lgt, beta_t, rng)])
                        else:
                            assert opp_as is not None
                            _, cl1, cw1, _, nc1 = opp_as.score_top_k(obs, csr, seat1_m, top_k=48)
                            for row_i, bi in enumerate(opp_ids):
                                b = int(bi)
                                k_i = int(nc1[row_i])
                                wpc = np.clip(cw1[row_i, :k_i].astype(np.float64), 1e-4, 1.0 - 1e-4)
                                lgt = np.log(wpc / (1.0 - wpc))
                                pick_k = _sample_softmax_idx(lgt, game_betas[b], rng)
                                acts[b] = int(cl1[row_i, pick_k])

                        for bi in opp_ids:
                            b = int(bi)
                            lo = int(csr.move_offsets[b])
                            mi = lo + int(acts[b])
                            bt_bef = obs.board_tiles[b].copy()
                            rk_bef = obs.my_rack[b].copy()
                            pub = extract_public_opp_move(bt_bef, int(obs.bag_size[b]), csr, mi)
                            lsc = int(csr.score[mi])
                            lsp = int(obs.my_score[b]) - int(obs.opp_score[b])
                            if pub.move_type == 0 and pub.placed_counts is not None:
                                lv_true = (rk_bef.astype(np.int32) - pub.placed_counts.astype(np.int32)).clip(min=0).astype(np.uint8)
                                ex_true = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                            elif pub.move_type == 1:
                                lv_true = csr.leave_counts[mi].astype(np.uint8).copy()
                                ex_true = (rk_bef.astype(np.int32) - lv_true.astype(np.int32)).clip(min=0).astype(np.uint8)
                            else:
                                lv_true = rk_bef.copy()
                                ex_true = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                            opp_meta.append((b, pub, lsc, lsp, bt_bef, lv_true, ex_true))

                    obs, csr = vec.step_obs_gen_csr(
                        acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8),
                        sort_by_equity=False, sort_moves=False,
                    )
                    live = obs.game_over == 0

                    if opp_meta:
                        valid_recs = []
                        cf_env_ids: list[int] = []
                        cf_pubs = []
                        cf_scs: list[int] = []
                        cf_unseens: list[np.ndarray] = []
                        for (b, pub, lsc, lsp, bt_bef, lv_true, ex_true) in opp_meta:
                            if bool(obs.game_over[b]):
                                continue
                            bag_sz = int(obs.bag_size[b])
                            opp_rs = int(obs.opp_rack_size[b])
                            unseen = obs.unseen_counts[b].copy()
                            mt = int(pub.move_type)
                            if mt == 0:
                                kk = max(0, opp_rs - min(int(pub.bag_before), int(pub.tiles_played)))
                                ke = 0
                            elif mt == 1:
                                ke = int(pub.tiles_played)
                                kk = max(0, 7 - ke)
                            else:
                                kk = opp_rs
                                ke = 0
                            hist_copy = hts[b].copy_array()
                            hts[b].push(pub, lsc, lsp, kk)
                            if bag_sz < 1 or (kk <= 0 and ke <= 0):
                                continue
                            if int(lv_true.sum()) != kk or int(ex_true.sum()) != ke:
                                continue
                            if np.any(lv_true + ex_true > unseen):
                                continue
                            valid_recs.append((b, pub, lsc, bt_bef, lv_true, ex_true, kk, ke, mt, bag_sz, opp_rs, unseen, hist_copy))
                            cf_env_ids.append(b); cf_pubs.append(pub); cf_scs.append(lsc); cf_unseens.append(unseen)

                        if valid_recs:
                            cf_arr = gbd._batch_counterfactual_27(
                                cf_vec, prev_vec, cf_env_ids, cf_pubs, cf_scs, cf_unseens,
                                q_policy=obs_q, cf_dim=6,
                            )
                            for r_i, (b, pub, lsc, bt_bef, lv_true, ex_true, kk, ke, mt, bag_sz, opp_rs, unseen, hist_copy) in enumerate(valid_recs):
                                if written >= N:
                                    break
                                bt_now = obs.board_tiles[b].reshape(-1)
                                bb_now = obs.board_is_blank[b].reshape(-1)
                                lpm = ((bt_now != 0) & (bt_bef.reshape(-1) == 0)).astype(np.uint8)
                                opp_sp = int(obs.opp_score[b]) - int(obs.my_score[b])
                                sc_v = build_belief_scalars(
                                    bag_size=bag_sz, opp_rack_size=opp_rs, k_keep=kk, k_exch=ke,
                                    opp_spread=opp_sp, turn_number=int(obs.turn_number[b]),
                                    scoreless_turns=int(obs.consecutive_scoreless[b]),
                                    last_mtype=mt, last_score=lsc,
                                )
                                buf_bt[written] = bt_now
                                buf_bb[written] = bb_now
                                buf_lpm[written] = lpm
                                buf_u[written] = unseen
                                buf_mr[written] = obs.my_rack[b]
                                buf_sc[written] = sc_v
                                buf_h[written] = hist_copy
                                buf_cf[written] = cf_arr[r_i]
                                buf_lv[written] = lv_true
                                buf_ex[written] = ex_true
                                buf_kk[written] = kk
                                buf_ke[written] = ke
                                buf_mt[written] = mt
                                buf_bg[written] = bag_sz
                                buf_beta[written] = float(game_betas[b])
                                written += 1
                    ply += 1
                games_done += B
    finally:
        if opp_as is not None: opp_as.close()
        us_as.close()
        ctx.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        board_tiles=buf_bt[:written], board_is_blank=buf_bb[:written], last_placed_mask=buf_lpm[:written],
        unseen=buf_u[:written], my_rack=buf_mr[:written], scalars=buf_sc[:written],
        hist=buf_h[:written], cf_feats=buf_cf[:written], true_kept_leave=buf_lv[:written],
        true_exchanged=buf_ex[:written], k_keep=buf_kk[:written], k_exch=buf_ke[:written],
        mtype=buf_mt[:written], bag_size=buf_bg[:written], policy_id=buf_pid[:written], inv_temp=buf_beta[:written],
    )
    return {"fam": fam_name, "out": str(out_path), "samples": written, "games": games_done, "sec": round(time.perf_counter() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "calib_ood"], default="train")
    ap.add_argument("--samples-per-family", type=int, default=200_000)
    ap.add_argument("--shards-per-family", type=int, default=4)
    ap.add_argument("--batch-games", type=int, default=16)
    ap.add_argument("--hist-len", type=int, default=12)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--families", default=None, help="Optional comma-separated family IDs to generate (e.g. 0,1,2).")
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--out-dir", default="artifacts/selfplay_data/r14_belief_v5/train")
    args = ap.parse_args()
    t0 = time.perf_counter()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    if args.split == "train":
        base_s, fam_stride, sh_stride = 5_100_000, 100_000, 10_000
        fams = FAMILIES
    elif args.split == "val":
        base_s, fam_stride, sh_stride = 800_000, 30_000, 3_000
        fams = FAMILIES
    else:
        base_s, fam_stride, sh_stride = 7_100_000, 100_000, 10_000
        fams = [{"id": 6, "name": "vocab_gap_lapse", "kind": "vocab_gap_lapse", "ckpts": ["artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt"]}]
    if args.families:
        want = {int(x) for x in args.families.split(",") if x.strip()}
        fams = [f for f in fams if int(f["id"]) in want]
    per_shard = max(1, args.samples_per_family // args.shards_per_family)
    cfgs = []
    idx = 0
    for fam in fams:
        for sh in range(args.shards_per_family):
            cfgs.append({
                "gpu_id": gpu_ids[idx % len(gpu_ids)],
                "family": fam,
                "ckpt_idx": sh,
                "target_samples": per_shard,
                "batch_games": args.batch_games,
                "base_seed": base_s + fam["id"] * fam_stride + sh * sh_stride,
                "out_path": str(Path(args.out_dir) / f"fam{fam['id']}_{fam['name']}_s{sh:02d}.npz"),
                "hist_len": args.hist_len,
            })
            idx += 1

    n_proc = min(len(cfgs), max(1, len(gpu_ids) * args.workers_per_gpu))
    print(f"[Belief v5 gen:{args.split}] Launching {len(cfgs)} shards ({len(fams)} families × {args.samples_per_family:,} = {len(fams)*args.samples_per_family:,} samples, procs={n_proc}) on GPUs {gpu_ids}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_proc) as pool:
        for res in pool.imap_unordered(_worker, cfgs):
            print(f"  done {res['fam']:10s} -> {res['samples']:,} samples ({res['games']}g, {res['sec']}s) {res['out']}", flush=True)
    print(f"[Belief v5 gen:{args.split}] COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
