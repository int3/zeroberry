#!/usr/bin/env python3
"""Offline strictly-zero-prior calibration & falsification benchmark for opponent-rack inference.

Plays held-out `VAL_SEED` self-play games (`ZeroBerry-AS` vs `ZeroBerry-AS` or search vs search)
where the true hidden kept leave is recorded for evaluation ONLY (never shown to the inferrer),
and compares:
  1. Exact hypergeometric prior (`beta=0`)
  2. Single-turn `ZeroBerry-Q` softmax (`beta`, `mix`)
  3. Single-turn `ZeroBerry-AS` top-K reranked softmax (`beta`, `mix`)
  4. Multi-turn Sequential SMC `ZeroBerry-AS` (`beta`, `mix`)

Reports marginal L1, L2, blank/S Brier error, mean ESS, and unmatched particle count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from zeroberry._lib import ALPHABET_SIZE
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.rack_infer import ZeroPriorRackInferrer, extract_public_opp_move


def _eval_config(
    ctx: GameContext,
    as_pol: AfterStateRerankerPolicy,
    *,
    games: int,
    use_as: bool,
    as_k: int,
    sequential: bool,
    beta: float,
    mix: float,
    particles: int,
    seed_offset: int,
) -> dict[str, float]:
    inferrer = ZeroPriorRackInferrer(
        ctx=ctx,
        q_policy=as_pol.proposal_policy,
        as_policy=as_pol if use_as else None,
        as_top_k=as_k,
        num_particles=particles,
        beta=beta,
        uniform_mix=mix,
        use_logsumexp=True,
        sequential=sequential,
        num_threads=2,
    )
    l1_list: list[float] = []
    l2_list: list[float] = []
    blank_brier: list[float] = []
    s_brier: list[float] = []
    ess_list: list[float] = []
    unmatched_tot = 0
    turns_eval = 0
    live1 = np.array([True], dtype=np.bool_)
    t0 = time.perf_counter()

    try:
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as prev_vec,
        ):
            for g in range(games):
                vec.reset_paired(
                    np.array([VAL_SEED + seed_offset + g], dtype=np.uint64),
                    np.array([g % 2], dtype=np.int32),
                )
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                prev_post = None
                prev_unseen = None
                ply = 0

                while not bool(obs.game_over[0]):
                    mover = int(obs.player_on_turn[0])
                    bag_sz = int(obs.bag_size[0])
                    lo = int(csr.move_offsets[0])
                    board_before = obs.board_tiles[0].copy()
                    # Snapshot before opponent (seat 1) moves
                    if mover == 1:
                        prev_vec.copy_slot_from(vec, 0, 0)
                        true_rack_before = obs.my_rack[0].copy()

                    acts = as_pol(obs, csr, live1)
                    move_local = int(acts[0])
                    move_idx = lo + move_local

                    if mover == 0 and int(csr.move_type[move_idx]) == 1:
                        prev_post = None
                        prev_unseen = None

                    if mover == 1:
                        pub_mv = extract_public_opp_move(board_before, bag_sz, csr, move_idx)
                        true_leave = csr.leave_counts[move_idx].copy()

                    obs, csr = vec.step_obs_gen_csr(
                        np.array([move_local], dtype=np.int32),
                        sort_moves=False,
                        sort_by_equity=False,
                    )
                    ply += 1

                    if mover == 1 and not bool(obs.game_over[0]):
                        post = inferrer.infer(
                            prev_vec,
                            pub_mv,
                            obs.unseen_counts[0],
                            int(obs.bag_size[0]),
                            np.random.default_rng(100000 + g * 1000 + ply),
                            prev_posterior=prev_post,
                            prev_unseen=prev_unseen,
                        )
                        prev_post = post
                        prev_unseen = obs.unseen_counts[0].copy() if post is not None else None
                        if post is not None:
                            pred_leave = (post.weights[:, None] * post.opp_leaves.astype(np.float64)).sum(axis=0)
                            tl = true_leave.astype(np.float64)
                            l1_list.append(float(np.abs(pred_leave - tl).sum()))
                            l2_list.append(float(np.sqrt(np.sum((pred_leave - tl) ** 2))))
                            # Blank (0) & S (19) presence Brier score
                            p_bl = float(np.sum(post.weights[post.opp_leaves[:, 0] > 0]))
                            y_bl = 1.0 if true_leave[0] > 0 else 0.0
                            blank_brier.append((p_bl - y_bl) ** 2)
                            p_s = float(np.sum(post.weights[post.opp_leaves[:, 19] > 0]))
                            y_s = 1.0 if true_leave[19] > 0 else 0.0
                            s_brier.append((p_s - y_s) ** 2)
                            ess_list.append(post.ess)
                            unmatched_tot += post.unmatched_count
                            turns_eval += 1
    finally:
        inferrer.close()

    return {
        "turns": turns_eval,
        "l1": float(np.mean(l1_list)) if l1_list else float("nan"),
        "l2": float(np.mean(l2_list)) if l2_list else float("nan"),
        "blank_brier": float(np.mean(blank_brier)) if blank_brier else float("nan"),
        "s_brier": float(np.mean(s_brier)) if s_brier else float("nan"),
        "ess": float(np.mean(ess_list)) if ess_list else float("nan"),
        "unmatched": unmatched_tot,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Offline calibration benchmark for ZeroPriorRackInferrer.")
    p.add_argument("--q-ckpt", required=True)
    p.add_argument("--as-ckpt", required=True)
    p.add_argument("--games", type=int, default=60)
    p.add_argument("--particles", type=int, default=64)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    configs = [
        ("prior_exact", False, 12, False, 0.0, 1.0),
        ("q_b25_m20", False, 12, False, 25.0, 0.20),
        ("q_b35_m15", False, 12, False, 35.0, 0.15),
        ("as_k12_b20_m15", True, 12, False, 20.0, 0.15),
        ("as_k12_b30_m15", True, 12, False, 30.0, 0.15),
        ("as_k12_b40_m10", True, 12, False, 40.0, 0.10),
        ("smc_as_k12_b20_m15", True, 12, True, 20.0, 0.15),
        ("smc_as_k12_b30_m15", True, 12, True, 30.0, 0.15),
        ("smc_as_k12_b40_m10", True, 12, True, 40.0, 0.10),
    ]

    results = {}
    with GameContext() as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=args.q_ckpt,
            as_ckpt=args.as_ckpt,
            top_k=16,
            device=args.device,
            use_bf16=True,
            rank_mode="wp",
            num_threads=2,
        )
        try:
            for name, use_as, as_k, seq, beta, mix in configs:
                r = _eval_config(
                    ctx,
                    as_pol,
                    games=args.games,
                    use_as=use_as,
                    as_k=as_k,
                    sequential=seq,
                    beta=beta,
                    mix=mix,
                    particles=args.particles,
                    seed_offset=50000,
                )
                results[name] = r
                print(
                    f"{name:20s} | turns={r['turns']:4d} | L1={r['l1']:.4f} | L2={r['l2']:.4f} | "
                    f"bl_Brier={r['blank_brier']:.4f} | S_Brier={r['s_brier']:.4f} | "
                    f"ESS={r['ess']:5.1f} | unm={r['unmatched']} | {r['elapsed_sec']:.1f}s",
                    flush=True,
                )
        finally:
            as_pol.close()

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
