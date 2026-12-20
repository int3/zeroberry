#!/usr/bin/env python3
"""Phase 2 Stage 3C: Pure-C Lookahead Computational Control Ladder (ZERO Neural Nets, ZERO Leak).

Measures how much of ZeroBerry v1.0's win delta over Classic HastyBot (score + KLV2) is
explained by pure prosaic lookahead (CRN sampling strictly from the public unseen pool,
`preserve_opp_leave=False`, classic HastyBot rollouts, ZERO neural nets).

Also evaluates the matched ZeroBerry v1.0 AS-a (+ TTA, zero search) reference on the EXACT
same VAL_SEED = 100_000 pairs and saves per-pair score arrays for exact paired bootstrap CIs!

Strictly VAL_SEED = 100_000 (NEVER touches TEST_SEED = 42).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED, summarize_paired_scores
from zeroberry.models.afterstate import AfterStateRerankerPolicy

PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")
Q_WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt")
AS_WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")


def calibrate_hasty_sigma_curve(ctx: GameContext, num_games: int = 400, seed: int = 1_500_000) -> tuple[float, float]:
    """Fit pure-prosaic 2-parameter remaining-spread std curve σ(bag) = sqrt(a + b * bag)
    from HastyBot-vs-HastyBot self-play on a strictly TRAIN seed (zero neural nets)."""
    batch = min(128, num_games)
    bags, rem_sq = [], []
    with VecGameEnv(ctx, batch_size=batch, num_threads=16, include_diagnostics=False) as vec:
        for off in range(0, num_games, batch):
            c = min(batch, num_games - off)
            seeds = np.arange(seed + off, seed + off + batch, dtype=np.uint64)
            starts = np.zeros(batch, dtype=np.int32)
            vec.reset_paired(seeds=seeds, starting_players=starts)
            active = np.zeros(batch, dtype=np.uint8)
            active[:c] = 1
            hist_bag = [[] for _ in range(c)]
            hist_lead = [[] for _ in range(c)]
            obs, _ = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=False, sort_moves=False)
            while True:
                live = (active == 1) & (obs.game_over == 0)
                if not np.any(live):
                    break
                for i in np.flatnonzero(live):
                    p = int(obs.player_on_turn[i])
                    lead0 = float(obs.my_score[i] - obs.opp_score[i]) if p == 0 else float(obs.opp_score[i] - obs.my_score[i])
                    hist_bag[i].append(int(obs.bag_size[i]))
                    hist_lead[i].append(lead0)
                vec.play_policy(policy=Policy.HASTY, env_mask=live.astype(np.uint8))
                obs, _ = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=False, sort_moves=False)
            s0, s1 = vec.get_scores()
            for i in range(c):
                final_sp0 = float(s0[i] - s1[i])
                for b_sz, l0 in zip(hist_bag[i], hist_lead[i]):
                    bags.append(b_sz)
                    rem_sq.append((final_sp0 - l0) ** 2)
    b_arr = np.asarray(bags, dtype=np.float64)
    y_arr = np.asarray(rem_sq, dtype=np.float64)
    # Ordinary least squares for E[(sp_final - lead)^2 | bag] = a + b * bag
    A = np.column_stack([np.ones_like(b_arr), b_arr])
    coef, *_ = np.linalg.lstsq(A, y_arr, rcond=None)
    a = max(float(coef[0]), 100.0)
    b = max(float(coef[1]), 10.0)
    return a, b


def _safe_leave_adj_scalar(eq: float, score: float, klv: float) -> float:
    d = eq - score
    return d if (np.isfinite(d) and abs(d) < 500.0) else klv


def _safe_leave_adj_vec(eq: np.ndarray, score: np.ndarray, klv: np.ndarray) -> np.ndarray:
    d = eq.astype(np.float64) - score.astype(np.float64)
    return np.where(np.isfinite(d) & (np.abs(d) < 500.0), d, klv.astype(np.float64))


def eval_pure_c_lookahead_vs_hasty(
    ctx: GameContext,
    *,
    total_plies: int,
    top_k: int,
    num_worlds: int,
    use_wp: bool,
    sigma_ab: tuple[float, float],
    num_pairs: int,
    batch_size: int = 32,
    sim_batch_size: int = 4096,
    num_threads: int = 20,
    seed: int = VAL_SEED,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Evaluate a pure-C CRN Hasty lookahead player against Classic HastyBot on paired seeds.

    `total_plies` must be even (2 = a->b*, 4 = a->b*->c*->d*, 6 = a->b*->c*->d*->e*->f*),
    so both players play the exact same number of moves and spread is strictly turn-balanced.
    Uses `preserve_opp_leave=False` everywhere (strictly public unseen pool, ZERO leakage!).
    """
    assert total_plies in (2, 4, 6), f"total_plies must be 2, 4, or 6; got {total_plies}"
    n_turns = total_plies // 2
    sig_a, sig_b = sigma_ab

    t0 = time.perf_counter()
    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    rng = np.random.default_rng(seed + 777_000 + total_plies * 1000 + (1 if use_wp else 0))

    eff_batch = min(batch_size, num_pairs)
    with (
        VecGameEnv(ctx, batch_size=eff_batch, num_threads=min(16, num_threads), include_diagnostics=True) as vec,
        VecGameEnv(ctx, batch_size=sim_batch_size, num_threads=num_threads, include_diagnostics=True) as sim_vec,
    ):
        zeros_sim = np.zeros((sim_batch_size,), dtype=np.int32)
        for start_p in (0, 1):
            for offset in range(0, num_pairs, eff_batch):
                chunk = min(eff_batch, num_pairs - offset)
                seeds = np.arange(seed + offset, seed + offset + eff_batch, dtype=np.uint64)
                starts = np.full((eff_batch,), start_p, dtype=np.int32)
                vec.reset_paired(seeds=seeds, starting_players=starts)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1
                if start_p == 1:
                    vec.play_policy(policy=Policy.HASTY, env_mask=active)

                obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=True, sort_moves=True)
                while True:
                    live = (active == 1) & (obs.game_over == 0)
                    if not np.any(live):
                        break
                    live_e = np.flatnonzero(live)
                    acts = np.zeros((eff_batch,), dtype=np.int32)

                    # Build list of (env_idx, cand_local_idx, world_idx, cand_klv, mover_id, world_seed)
                    slot_env = []
                    slot_cand = []
                    slot_w = []
                    slot_klv = []
                    slot_mover = []
                    slot_seed = []

                    # Track number of candidates & worlds per live env
                    env_k = {}
                    env_w = {}
                    for e in live_e:
                        s0_off = int(csr.move_offsets[e])
                        s1_off = int(csr.move_offsets[e + 1])
                        nm = s1_off - s0_off
                        if nm <= 1:
                            acts[e] = 0
                            continue
                        k_eff = min(top_k, nm)
                        w_eff = 1 if int(obs.bag_size[e]) == 0 else num_worlds
                        env_k[int(e)] = k_eff
                        env_w[int(e)] = w_eff
                        mover_id = int(obs.player_on_turn[e])
                        # Common Random Number world seeds shared across all k_eff candidates for env e!
                        w_seeds = rng.integers(1, (1 << 63) - 1, size=w_eff, dtype=np.uint64)
                        for k in range(k_eff):
                            klv_k = _safe_leave_adj_scalar(
                                float(csr.static_equity[s0_off + k]),
                                float(csr.score[s0_off + k]),
                                float(csr.klv_leave_value[s0_off + k]),
                            )
                            for w in range(w_eff):
                                slot_env.append(int(e))
                                slot_cand.append(k)
                                slot_w.append(w)
                                slot_klv.append(klv_k)
                                slot_mover.append(mover_id)
                                slot_seed.append(int(w_seeds[w]))

                    n_tot = len(slot_env)
                    if n_tot > 0:
                        slot_env_a = np.asarray(slot_env, dtype=np.int32)
                        slot_cand_a = np.asarray(slot_cand, dtype=np.int32)
                        slot_klv_a = np.asarray(slot_klv, dtype=np.float64)
                        slot_mover_a = np.asarray(slot_mover, dtype=np.int32)
                        slot_seed_a = np.asarray(slot_seed, dtype=np.uint64)

                        val_out = np.zeros((n_tot,), dtype=np.float64)
                        wp_out = np.zeros((n_tot,), dtype=np.float64)

                        for c0 in range(0, n_tot, sim_batch_size):
                            c1 = min(c0 + sim_batch_size, n_tot)
                            m = c1 - c0
                            se = np.full((sim_batch_size,), -1, dtype=np.int32)
                            cm = np.zeros((sim_batch_size,), dtype=np.int32)
                            ws = np.zeros((sim_batch_size,), dtype=np.uint64)
                            se[:m] = slot_env_a[c0:c1]
                            cm[:m] = slot_cand_a[c0:c1]
                            ws[:m] = slot_seed_a[c0:c1]

                            # Fork under CRN strictly from public unseen pool (preserve_opp_leave=False!)
                            s_obs, s_csr = sim_vec.fork_crn_csr(
                                vec, se, cm, ws,
                                sort_by_equity=True, sort_moves=True, preserve_opp_leave=False,
                            )
                            act_s = np.zeros((sim_batch_size,), dtype=bool)
                            act_s[:m] = True
                            done = np.zeros((sim_batch_size,), dtype=bool)
                            done[:m] = (s_obs.game_over[:m] == 1)

                            mover_klv = np.zeros((sim_batch_size,), dtype=np.float64)
                            mover_klv[:m] = slot_klv_a[c0:c1]
                            opp_klv = np.zeros((sim_batch_size,), dtype=np.float64)
                            leaf_bag = np.zeros((sim_batch_size,), dtype=np.float64)
                            leaf_bag[:m] = s_obs.bag_size[:m].astype(np.float64)

                            for t in range(n_turns):
                                if t > 0:
                                    live_s = act_s & (~done)
                                    if np.any(live_s):
                                        idx_l = np.flatnonzero(live_s)
                                        offs_l = s_csr.move_offsets[idx_l]
                                        mover_klv[idx_l] = _safe_leave_adj_vec(
                                            s_csr.static_equity[offs_l],
                                            s_csr.score[offs_l],
                                            s_csr.klv_leave_value[offs_l],
                                        )
                                        s_obs, s_csr = sim_vec.step_obs_gen_csr(
                                            zeros_sim, auto_reply_policy=Policy.NONE,
                                            env_mask=live_s.astype(np.uint8),
                                            sort_by_equity=True, sort_moves=True,
                                        )
                                        done[idx_l] |= (s_obs.game_over[idx_l] == 1)
                                        leaf_bag[idx_l] = s_obs.bag_size[idx_l].astype(np.float64)

                                live_s = act_s & (~done)
                                if np.any(live_s):
                                    idx_l = np.flatnonzero(live_s)
                                    offs_l = s_csr.move_offsets[idx_l]
                                    opp_klv[idx_l] = _safe_leave_adj_vec(
                                        s_csr.static_equity[offs_l],
                                        s_csr.score[offs_l],
                                        s_csr.klv_leave_value[offs_l],
                                    )
                                    need_next = (t + 1 < n_turns)
                                    s_obs, s_csr = sim_vec.step_obs_gen_csr(
                                        zeros_sim, auto_reply_policy=Policy.NONE,
                                        env_mask=live_s.astype(np.uint8),
                                        sort_by_equity=need_next, sort_moves=need_next,
                                    )
                                    done[idx_l] |= (s_obs.game_over[idx_l] == 1)
                                    leaf_bag[idx_l] = s_obs.bag_size[idx_l].astype(np.float64)

                            s0_s, s1_s = sim_vec.get_scores()
                            sp_m = np.where(slot_mover_a[c0:c1] == 0, s0_s[:m] - s1_s[:m], s1_s[:m] - s0_s[:m]).astype(np.float64)
                            d_m = done[:m]
                            val_m = np.where(d_m, sp_m, sp_m + mover_klv[:m] - opp_klv[:m])
                            val_out[c0:c1] = val_m
                            if use_wp:
                                term_wp = np.where(sp_m > 0, 1.0, np.where(sp_m == 0, 0.5, 0.0))
                                # Use bag_after_cand (or parent bag) without noisy leaf_bag distortion:
                                # actually use leaf_bag with exact variance calibration ONLY on terminal vs non-terminal
                                sig_m = np.sqrt(sig_a + sig_b * np.maximum(leaf_bag[:m], 0.0))
                                wp_m = np.where(d_m, term_wp, ndtr(val_m / sig_m))
                                wp_out[c0:c1] = wp_m

                        # Reduce over CRN worlds per (env, cand)
                        ptr = 0
                        for e in live_e:
                            ei = int(e)
                            if ei not in env_k:
                                continue
                            k_eff = env_k[ei]
                            w_eff = env_w[ei]
                            n_ew = k_eff * w_eff
                            v_kw = val_out[ptr : ptr + n_ew].reshape(k_eff, w_eff)
                            sp_mean = v_kw.mean(axis=1)
                            if use_wp:
                                wp_kw = wp_out[ptr : ptr + n_ew].reshape(k_eff, w_eff)
                                score_k = wp_kw.mean(axis=1) + 1e-4 * sp_mean
                            else:
                                score_k = sp_mean
                            acts[ei] = int(np.argmax(score_k))
                            ptr += n_ew

                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=acts, auto_reply_policy=Policy.HASTY,
                        env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=True,
                    )

                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    summary = summarize_paired_scores(
        p0_scores, p1_scores, elapsed_sec=time.perf_counter() - t0, total_turns=total_turns
    ).to_dict(split="val", seed=seed)
    return summary, p0_scores, p1_scores


def eval_zerobberry_as_tta_vs_hasty(
    ctx: GameContext,
    *,
    num_pairs: int,
    batch_size: int = 128,
    seed: int = VAL_SEED,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Matched VAL_SEED = 100_000 reference for ZeroBerry v1.0 AS-a (+ transpose TTA, zero search)."""
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    eff_batch = min(batch_size, num_pairs)
    with (
        AfterStateRerankerPolicy.from_checkpoints(
            proposal_ckpt=str(Q_WEIGHTS_PATH),
            as_ckpt=str(AS_WEIGHTS_PATH),
            ctx=ctx,
            top_k=48,
            num_threads=16,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=True,
        ) as policy,
        VecGameEnv(ctx, batch_size=eff_batch, num_threads=16, include_diagnostics=False) as vec,
    ):
        for start_p in (0, 1):
            for offset in range(0, num_pairs, eff_batch):
                chunk = min(eff_batch, num_pairs - offset)
                seeds = np.arange(seed + offset, seed + offset + eff_batch, dtype=np.uint64)
                starts = np.full((eff_batch,), start_p, dtype=np.int32)
                vec.reset_paired(seeds=seeds, starting_players=starts)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1
                if start_p == 1:
                    vec.play_policy(policy=Policy.HASTY, env_mask=active)
                obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=False, sort_moves=False)
                while True:
                    live = (active == 1) & (obs.game_over == 0)
                    if not np.any(live):
                        break
                    acts = policy(obs, csr, live)
                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=acts, auto_reply_policy=Policy.HASTY,
                        env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False,
                    )
                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    summary = summarize_paired_scores(
        p0_scores, p1_scores, elapsed_sec=time.perf_counter() - t0, total_turns=total_turns
    ).to_dict(split="val", seed=seed)
    return summary, p0_scores, p1_scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-pairs", type=int, default=2000)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--include-zb", action="store_true")
    ap.add_argument("--arms", type=str, default="S1_2ply_sp,S2_4ply_sp,S3_4ply_wp,S4_6ply_wp")
    ap.add_argument("--tag", type=str, default="stage3c_pure_c_lookahead")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_TMP.mkdir(parents=True, exist_ok=True)
    arms_req = [a.strip() for a in args.arms.split(",") if a.strip()]

    with GameContext() as ctx:
        sig_a, sig_b = calibrate_hasty_sigma_curve(ctx, num_games=400, seed=1_500_000)
        print(
            f"Calibrated pure-prosaic Hasty σ(bag)=sqrt({sig_a:.1f} + {sig_b:.2f}*bag) "
            f"[bag=0 -> {np.sqrt(sig_a):.1f}, bag=20 -> {np.sqrt(sig_a+20*sig_b):.1f}, bag=86 -> {np.sqrt(sig_a+86*sig_b):.1f}]",
            flush=True,
        )

        results = {}
        pair_arrays = {}

        if args.include_zb:
            print(f"\n[Z_as_tta] Running matched ZeroBerry v1.0 AS-a + TTA on VAL_SEED={VAL_SEED} ({args.num_pairs} pairs)...", flush=True)
            res_z, p0_z, p1_z = eval_zerobberry_as_tta_vs_hasty(ctx, num_pairs=args.num_pairs, batch_size=128, seed=VAL_SEED)
            results["Z_as_tta"] = res_z
            pair_arrays["Z_as_tta_p0"] = p0_z
            pair_arrays["Z_as_tta_p1"] = p1_z
            print(
                f"  -> [Z_as_tta] WR={res_z['win_rate']*100:.2f}% +- {res_z['ci95']*100:.2f}% | "
                f"spread={res_z['mean_spread']:+.2f} +- {res_z['spread_ci95']:.2f} ({res_z['elapsed_sec']:.1f}s)",
                flush=True,
            )

        arm_specs = {
            "S1_2ply_sp": (2, False),
            "S1_2ply_wp": (2, True),
            "S2_4ply_sp": (4, False),
            "S3_4ply_wp": (4, True),
            "S4_6ply_wp": (6, True),
        }
        for aname in arms_req:
            plies, uwp = arm_specs[aname]
            print(f"\n[{aname}] Running pure-C {plies}-ply CRN (K={args.top_k}, W={args.worlds}, wp={uwp}) on VAL_SEED={VAL_SEED} ({args.num_pairs} pairs)...", flush=True)
            res, p0, p1 = eval_pure_c_lookahead_vs_hasty(
                ctx, total_plies=plies, top_k=args.top_k, num_worlds=args.worlds,
                use_wp=uwp, sigma_ab=(sig_a, sig_b),
                num_pairs=args.num_pairs, batch_size=args.batch_size, seed=VAL_SEED,
            )
            results[aname] = res
            pair_arrays[f"{aname}_p0"] = p0
            pair_arrays[f"{aname}_p1"] = p1
            print(
                f"  -> [{aname}] WR={res['win_rate']*100:.2f}% +- {res['ci95']*100:.2f}% | "
                f"spread={res['mean_spread']:+.2f} +- {res['spread_ci95']:.2f} ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )

    out = {
        "val_seed": VAL_SEED,
        "num_pairs": args.num_pairs,
        "top_k": args.top_k,
        "worlds": args.worlds,
        "sigma_ab": {"a": round(sig_a, 2), "b": round(sig_b, 3)},
        "arms": results,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / f"{args.tag}.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(PHASE2_TMP / f"{args.tag}_pairs.npz", **pair_arrays)
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
