#!/usr/bin/env python3
"""Rung 0 verification cross-check & DGX Spark throughput benchmark suite."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from zeroberry import (
    Policy,
    GameContext,
    VecGameEnv,
    evaluate_builtin_paired,
)


def run_cli_autoplay(num_pairs: int, threads: int, seed: int) -> dict:
    magpie_dir = Path(__file__).resolve().parent.parent / "third_party" / "MAGPIE"
    magpie_bin = magpie_dir / "bin" / "magpie"
    script = (
        "set -lex NWL23 -pat none -pegadjust none -poolshift 0 -book false "
        "-s1 equity -s2 score -r1 best -r2 best -numplays 1\n"
        f"autoplay games {num_pairs} -gp true -threads {threads} -seed {seed} -hr true\n"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(magpie_bin)],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(magpie_dir),
        check=True,
    )
    elapsed = time.perf_counter() - t0
    out = proc.stdout

    m_games = re.search(r"Games Played:\s+(\d+)", out)
    m_turns = re.search(r"Turns Played:\s+(\d+)", out)
    m_wins = re.search(r"Wins:\s+(\d+)\s+\([\d.]+%\)\s+(\d+)", out)
    m_ties = re.search(r"Ties:\s+(\d+)\s+\([\d.]+%\)", out)
    m_scores = re.search(r"Score:\s+([\d.]+)\s+[\d.]+\s+([\d.]+)", out)
    m_spread = re.search(
        r"Player 1 spread per mirrored pair:\s+mean\s+([-\d.]+),\s+SE\s+([\d.]+)", out
    )
    assert m_games and m_turns and m_wins and m_ties and m_scores and m_spread, out

    games = int(m_games.group(1))
    turns = int(m_turns.group(1))
    p1_wins = int(m_wins.group(1))
    p2_wins = int(m_wins.group(2))
    ties = int(m_ties.group(1))
    p1_wr = (p1_wins + 0.5 * ties) / games
    return {
        "num_pairs": num_pairs,
        "num_games": games,
        "total_turns": turns,
        "p1_wins": p1_wins,
        "p2_wins": p2_wins,
        "ties": ties,
        "p1_win_rate": p1_wr,
        "p1_mean_score": float(m_scores.group(1)),
        "p2_mean_score": float(m_scores.group(2)),
        "pair_spread_sum": float(m_spread.group(1)),
        "pair_spread_sum_se": float(m_spread.group(2)),
        "mean_spread_per_game": float(m_spread.group(1)) / 2.0,
        "mean_spread_se": float(m_spread.group(2)) / 2.0,
        "elapsed_sec": elapsed,
        "games_per_sec": games / elapsed,
        "turns_per_sec": turns / elapsed,
    }


def bench_vec_env(
    ctx: GameContext,
    batch_size: int,
    num_games: int,
    num_threads: int,
    policy: str = "greedy",
    sort_moves: bool = False,
    seed: int = 1234,
) -> dict:
    """Benchmark Python-in-the-loop VecGameEnv extracting full obs + all legal moves."""
    rng = np.random.default_rng(seed)
    total_turns = 0
    completed_games = 0
    c_time = 0.0
    py_time = 0.0

    seeds_all = ctx.xoshiro_seeds(seed, (num_games + 1) // 2)
    game_seeds = np.repeat(seeds_all, 2)[:num_games]
    game_starts = np.tile(np.array([0, 1], dtype=np.int32), (num_games + 1) // 2)[:num_games]

    t_start = time.perf_counter()
    with VecGameEnv(
        ctx,
        batch_size=batch_size,
        num_threads=num_threads,
        max_moves=4096,
        include_diagnostics=False,
    ) as vec:
        for offset in range(0, num_games, batch_size):
            chunk = min(batch_size, num_games - offset)
            active = np.zeros((batch_size,), dtype=np.uint8)
            active[:chunk] = 1
            s_chunk = np.zeros((batch_size,), dtype=np.uint64)
            st_chunk = np.zeros((batch_size,), dtype=np.int32)
            s_chunk[:chunk] = game_seeds[offset : offset + chunk]
            st_chunk[:chunk] = game_starts[offset : offset + chunk]

            tc0 = time.perf_counter()
            vec.reset_paired(s_chunk, st_chunk, env_mask=active)
            obs, moves, num_moves = vec.observe_and_gen(
                env_mask=active, sort_by_equity=False, sort_moves=sort_moves
            )
            c_time += time.perf_counter() - tc0

            while True:
                tp0 = time.perf_counter()
                live = (active == 1) & (obs.game_over == 0)
                if not np.any(live):
                    py_time += time.perf_counter() - tp0
                    break

                actions = np.full((batch_size,), -1, dtype=np.int32)
                live_idx = np.flatnonzero(live)
                if policy == "greedy":
                    if sort_moves:
                        actions[live_idx] = 0
                    else:
                        # Vectorized masked argmax over moves.score[:, :max_n]
                        max_n = int(num_moves[live_idx].max())
                        scores_slice = moves.score[live_idx, :max_n]
                        valid = np.arange(max_n)[None, :] < num_moves[live_idx, None]
                        masked = np.where(valid, scores_slice, -1_000_000)
                        actions[live_idx] = np.argmax(masked, axis=1).astype(np.int32)
                elif policy == "random":
                    actions[live_idx] = rng.integers(
                        0, num_moves[live_idx], dtype=np.int32
                    )
                else:
                    raise ValueError(f"Unknown policy {policy}")
                py_time += time.perf_counter() - tp0

                tc0 = time.perf_counter()
                obs, moves, num_moves = vec.step_obs_gen(
                    move_indices=actions,
                    auto_reply_policy=Policy.NONE,
                    env_mask=live.astype(np.uint8),
                    sort_by_equity=False,
                    sort_moves=sort_moves,
                )
                c_time += time.perf_counter() - tc0

            total_turns += int(obs.turn_number[:chunk].sum())
            completed_games += chunk

    elapsed = time.perf_counter() - t_start
    return {
        "use_wmp": ctx.use_wmp,
        "batch_size": batch_size,
        "num_threads": num_threads,
        "policy": policy,
        "sort_moves": sort_moves,
        "num_games": completed_games,
        "total_turns": total_turns,
        "elapsed_sec": elapsed,
        "c_time_sec": c_time,
        "py_time_sec": py_time,
        "games_per_sec": completed_games / elapsed,
        "turns_per_sec": total_turns / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Rung 0 verification & Spark benchmarks.")
    parser.add_argument("--cli-pairs", type=int, default=5000, help="Paired seeds for CLI cross-check")
    parser.add_argument("--c-pairs-1t", type=int, default=500, help="Paired seeds for 1-thread C bench")
    parser.add_argument("--c-pairs-20t", type=int, default=5000, help="Paired seeds for 20-thread C bench")
    parser.add_argument("--vec-games", type=int, default=1024, help="Games for VecGameEnv bench")
    parser.add_argument("--threads", type=int, default=20, help="Worker thread count")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed")
    parser.add_argument("--json-out", type=str, default="", help="Optional JSON output file")
    args = parser.parse_args()

    results: dict = {}

    print(f"=== 1. MAGPIE CLI autoplay ({args.cli_pairs} pairs = {2 * args.cli_pairs} games, {args.threads}T) ===")
    cli = run_cli_autoplay(args.cli_pairs, args.threads, args.seed)
    results["cli_hasty_vs_greedy"] = cli
    print(
        f"  CLI HastyBot vs Greedy: WR={cli['p1_win_rate']*100:.2f}% "
        f"({cli['p1_wins']}W/{cli['p2_wins']}L/{cli['ties']}D), "
        f"spread={cli['mean_spread_per_game']:+.2f} ± {1.96*cli['mean_spread_se']:.2f}, "
        f"scores={cli['p1_mean_score']:.2f} vs {cli['p2_mean_score']:.2f}, "
        f"turns={cli['total_turns']}, "
        f"{cli['games_per_sec']:,.1f} games/s ({cli['turns_per_sec']:,.1f} turns/s, {cli['elapsed_sec']:.2f}s)"
    )

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx_wmp:
        print("\n=== 2. Pure-C Wrapper Cross-Check & Benchmarks (use_wmp=True) ===")
        # Warm up TLS caches
        evaluate_builtin_paired(ctx_wmp, Policy.HASTY, Policy.GREEDY, num_pairs=20, num_threads=args.threads)

        c_hg_20t = evaluate_builtin_paired(
            ctx_wmp, Policy.HASTY, Policy.GREEDY, num_pairs=args.cli_pairs,
            master_seed=args.seed, num_threads=args.threads
        )
        print(c_hg_20t.format_summary(f"Pure-C HastyBot vs Greedy ({args.threads}T, BEST)"))
        assert c_hg_20t.total_turns == cli["total_turns"], "Turn count mismatch vs CLI!"
        assert c_hg_20t.p0_wins == cli["p1_wins"], "Win count mismatch vs CLI!"
        assert c_hg_20t.p0_losses == cli["p2_wins"], "Loss count mismatch vs CLI!"
        assert c_hg_20t.draws == cli["ties"], "Tie count mismatch vs CLI!"
        print("  [PASS] Bit-for-bit exact match with MAGPIE CLI autoplay!")

        c_hg_1t = evaluate_builtin_paired(
            ctx_wmp, Policy.HASTY, Policy.GREEDY, num_pairs=args.c_pairs_1t,
            master_seed=args.seed, num_threads=1
        )
        print(c_hg_1t.format_summary("Pure-C HastyBot vs Greedy (1T, BEST)"))

        c_gg_1t = evaluate_builtin_paired(
            ctx_wmp, Policy.GREEDY, Policy.GREEDY, num_pairs=args.c_pairs_1t,
            master_seed=args.seed, num_threads=1
        )
        print(c_gg_1t.format_summary("Pure-C Greedy vs Greedy (1T, BEST)"))

        c_gg_20t = evaluate_builtin_paired(
            ctx_wmp, Policy.GREEDY, Policy.GREEDY, num_pairs=args.c_pairs_20t,
            master_seed=args.seed, num_threads=args.threads
        )
        print(c_gg_20t.format_summary(f"Pure-C Greedy vs Greedy ({args.threads}T, BEST)"))

        c_hg_all_20t = evaluate_builtin_paired(
            ctx_wmp, Policy.HASTY, Policy.GREEDY, num_pairs=1000,
            master_seed=args.seed, num_threads=args.threads, record_all_moves=True
        )
        print(c_hg_all_20t.format_summary(f"Pure-C HastyBot vs Greedy ({args.threads}T, MOVE_RECORD_ALL)"))

        results["c_benchmarks"] = {
            "hasty_vs_greedy_20t_best": vars(c_hg_20t),
            "hasty_vs_greedy_1t_best": vars(c_hg_1t),
            "greedy_vs_greedy_1t_best": vars(c_gg_1t),
            "greedy_vs_greedy_20t_best": vars(c_gg_20t),
            "hasty_vs_greedy_20t_all": vars(c_hg_all_20t),
        }

        print(f"\n=== 3. Python-in-the-loop VecGameEnv Throughput ({args.vec_games} games, use_wmp=True) ===")
        vec_results = []
        for b, pol, sm in [
            (64, "greedy", False),
            (256, "greedy", False),
            (256, "random", False),
            (512, "greedy", False),
        ]:
            r = bench_vec_env(
                ctx_wmp, batch_size=b, num_games=args.vec_games,
                num_threads=args.threads, policy=pol, sort_moves=sm
            )
            vec_results.append(r)
            print(
                f"  WMP=True  B={b:3d} {pol:6s} sort={sm!s:5s}: "
                f"{r['games_per_sec']:7,.1f} games/s | {r['turns_per_sec']:9,.1f} turns/s "
                f"(C={r['c_time_sec']:.2f}s, Py={r['py_time_sec']:.2f}s)"
            )

    with GameContext(lexicon="NWL23", use_wmp=False, use_rit=False) as ctx_nowmp:
        print(f"\n=== 4. Python-in-the-loop VecGameEnv Throughput ({args.vec_games} games, use_wmp=False) ===")
        for b, pol, sm in [
            (256, "greedy", False),
            (256, "random", False),
        ]:
            r = bench_vec_env(
                ctx_nowmp, batch_size=b, num_games=args.vec_games,
                num_threads=args.threads, policy=pol, sort_moves=sm
            )
            vec_results.append(r)
            print(
                f"  WMP=False B={b:3d} {pol:6s} sort={sm!s:5s}: "
                f"{r['games_per_sec']:7,.1f} games/s | {r['turns_per_sec']:9,.1f} turns/s "
                f"(C={r['c_time_sec']:.2f}s, Py={r['py_time_sec']:.2f}s)"
            )

    results["vec_env_benchmarks"] = vec_results

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2, default=str))
        print(f"\nWrote JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
