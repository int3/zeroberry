#!/usr/bin/env python3
"""Rung 12 Gate 3 — Endgame Solver Exactness & WP Sign-Flip Audit (CPU-only).

Collects real `bag == 0` endgame positions reached from:
  1. Late-game `bag 3..14` rollouts (audited at 8k -> 32k -> 64k -> 256k, first_win=True)
  2. Exact `bag == 1` and `bag == 2` PEG leaves (audited at 32k -> 64k -> 256k, first_win=True)
and measures exactness rate (`is_exact`), WP sign flips (`win/draw/loss` change vs 256k reference),
and unconditional WP error (bps per leaf!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED


def _wp_from_spread(lead_now: np.ndarray, eg_sp: np.ndarray) -> np.ndarray:
    fin = lead_now.astype(np.int64) + eg_sp.astype(np.int64)
    return np.where(fin > 0, 1.0, np.where(fin < 0, 0.0, 0.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-games", type=int, default=512)
    ap.add_argument("--seed-offset", type=int, default=48000)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--out", default="runs/r12-gates/gate3_eg_exactness.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ctx = GameContext()
    B = args.n_games
    seeds = np.arange(VAL_SEED + args.seed_offset, VAL_SEED + args.seed_offset + B, dtype=np.uint64)
    budgets = [8000, 32000, 64000, 256000]

    with VecGameEnv(ctx, batch_size=B, num_threads=args.threads, include_diagnostics=False) as vec:
        vec.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
        obs, _ = vec.observe_and_gen_csr(sort_moves=True, sort_by_equity=True)
        # Play with HastyBot until each env hits bag == 0 (first bag==0 turn reached naturally!)
        zeros = np.zeros((B,), dtype=np.int32)
        for _ in range(50):
            need = (obs.game_over == 0) & (obs.bag_size > 0)
            if not np.any(need):
                break
            obs, _ = vec.step_obs_gen_csr(
                move_indices=zeros, auto_reply_policy=Policy.NONE,
                env_mask=need.astype(np.uint8), sort_moves=True, sort_by_equity=True,
            )
        live0 = (obs.game_over == 0) & (obs.bag_size == 0)
        n_pos = int(live0.sum())
        lead0 = obs.my_score[live0].astype(np.int64) - obs.opp_score[live0].astype(np.int64)
        mask_u8 = live0.astype(np.uint8)

        # Solve identical bag==0 positions at 8k, 32k, 64k, 256k (first_win=True, matching late_eg & bag1/2!)
        res_by_b: dict[int, dict[str, np.ndarray]] = {}
        times_s: dict[int, float] = {}
        for b in budgets:
            ts = time.perf_counter()
            best_mv, best_sp, eff_pl, st = vec.solve_endgame(
                env_mask=mask_u8, plies=0, movegen_budget=b, first_win=True, return_stats=True,
            )
            times_s[b] = time.perf_counter() - ts
            res_by_b[b] = {
                "sp": best_sp[live0].copy(),
                "mv": best_mv[live0].copy(),
                "exact": st["is_exact"][live0].copy(),
                "mg": st["movegens_spent"][live0].copy(),
                "wp": _wp_from_spread(lead0, best_sp[live0]),
            }

    ref = res_by_b[256000]
    ref_exact = ref["exact"] == 1
    out_table: dict[str, dict[str, float]] = {}
    print(f"\n=== Rung 12 Gate 3: bag==0 EG Exactness & WP Sign-Flip Audit (n={n_pos} fresh VAL positions, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    for b in budgets:
        cur = res_by_b[b]
        ex_rate = float((cur["exact"] == 1).mean())
        cap_mask = cur["exact"] == 0
        wp_flip_all = float((cur["wp"] != ref["wp"]).mean())
        wp_flip_exref = float((cur["wp"][ref_exact] != ref["wp"][ref_exact]).mean()) if np.any(ref_exact) else 0.0
        wp_flip_on_cap = float((cur["wp"][cap_mask] != ref["wp"][cap_mask]).mean()) if np.any(cap_mask) else 0.0
        mae_wp_bps = float(np.abs(cur["wp"] - ref["wp"]).mean() * 1e4)
        mv_flip = float((cur["mv"] != ref["mv"]).mean())
        out_table[str(b)] = {
            "exact_pct": round(100.0 * ex_rate, 2),
            "cap_pct": round(100.0 * float(cap_mask.mean()), 2),
            "wp_flip_all_pct": round(100.0 * wp_flip_all, 2),
            "wp_flip_on_256k_exact_pct": round(100.0 * wp_flip_exref, 2),
            "wp_flip_given_capped_pct": round(100.0 * wp_flip_on_cap, 2),
            "wp_mae_bps": round(mae_wp_bps, 2),
            "mv_flip_pct": round(100.0 * mv_flip, 2),
            "mean_mg": round(float(cur["mg"].mean()), 1),
            "wall_ms_per_pos": round(1000.0 * times_s[b] / max(1, n_pos), 3),
        }
        print(
            f"  budget={b:6d}: exact={100*ex_rate:5.1f}%  wp_flip_vs_256k={100*wp_flip_all:4.2f}% "
            f"(on_cap={100*wp_flip_on_cap:4.2f}%)  wp_MAE={mae_wp_bps:5.1f} bps  "
            f"mv_flip={100*mv_flip:4.1f}%  mean_mg={cur['mg'].mean():7.0f}  {times_s[b]:.2f}s",
            flush=True,
        )

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"n_pos": n_pos, "ref_256k_exact_pct": round(100.0 * float(ref_exact.mean()), 2), "budgets": out_table}, out_p.open("w"), indent=2)
    print(f"[R12-Gate3] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
