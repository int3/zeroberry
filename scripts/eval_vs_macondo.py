#!/usr/bin/env python3
"""Paired-seed head-to-head evaluator: ZeroBerry vs Macondo (`macondo-zig` SIU).

Uses MAGPIE's exact `VecGameEnv(batch_size=1)` game engine and ZeroBerry's
canonical disjoint seed ranges (`VAL_SEED=100_000`, `TEST_SEED=42`), while
driving persistent `macondo-zig` SIU workers over pipes across multiple GPUs/CPUs.

Measures both exact paired win rate / spread (with 95% CIs) AND honest
single-game wall-clock latency (`ms/move`: mean, p50, p95) for both engines.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import TEST_SEED, VAL_SEED
from zeroberry.macondo_bridge import (
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    siu_move_to_csr_idx,
)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def _build_macondo_spec(args: argparse.Namespace, triton_url: str) -> MacondoBotSpec:
    bot = args.macondo_bot
    if bot == "macondo-hasty":
        return MacondoBotSpec(kind="hasty", threads=args.macondo_threads)
    if bot in ("macondo-tf", "macondo-tf-selfplay"):
        return MacondoBotSpec(
            kind="ml",
            model=bot,
            ml_candidates=args.macondo_ml_topn,
            quick_eg_plies=args.macondo_quick_eg_plies,
            quick_eg_margin=args.macondo_quick_eg_margin,
            threads=args.macondo_threads,
            triton_url=triton_url,
        )
    if bot == "macondo-sim2":
        return MacondoBotSpec(
            kind="sim",
            sim_depth=2,
            sim_candidates=args.macondo_sim_candidates or 50,
            sim_iterations=args.macondo_sim_iterations,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            quick_eg_plies=args.macondo_quick_eg_plies,
            quick_eg_margin=args.macondo_quick_eg_margin,
            sim_no_eg_leaves=args.macondo_no_eg_leaves,
            movetime_ms=args.macondo_movetime_ms,
            threads=args.macondo_threads,
        )
    if bot == "macondo-sim5":
        return MacondoBotSpec(
            kind="sim",
            sim_depth=5,
            sim_candidates=args.macondo_sim_candidates or 100,
            sim_iterations=args.macondo_sim_iterations,
            sim_cap=args.macondo_sim_cap,
            sim_bestcap=args.macondo_sim_bestcap,
            quick_eg_plies=args.macondo_quick_eg_plies,
            quick_eg_margin=args.macondo_quick_eg_margin,
            sim_no_eg_leaves=args.macondo_no_eg_leaves,
            movetime_ms=args.macondo_movetime_ms,
            threads=args.macondo_threads,
        )
    if bot == "macondo-auto":
        return MacondoBotSpec(
            kind="auto",
            movetime_ms=args.macondo_movetime_ms or 500,
            infer_budget=args.macondo_infer_budget,
            threads=args.macondo_threads,
        )
    raise ValueError(f"Unknown --macondo-bot: {bot!r}")


def _worker_main(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run assigned paired seeds on one GPU + one persistent `macondo-zig` client."""
    gpu_id = int(cfg["gpu_id"])
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    agent_str = str(cfg["agent"])
    as_ckpt = cfg["as_checkpoint"]
    device = f"cuda:{gpu_id}" if (gpu_id >= 0 and agent_str not in ("hasty", "greedy")) else "cpu"

    # Import torch lazily inside worker so parent doesn't initialize CUDA before fork/spawn
    policy_fn = None
    as_pol_ctx = None
    ctx_kwargs: dict[str, Any] = {}
    if agent_str == "hasty":
        # Need diagnostics (static_equity) only when evaluating HastyBot baseline
        use_hasty_diag = True
    else:
        use_hasty_diag = False

    with GameContext(**ctx_kwargs) as ctx:
        if agent_str == "hasty":
            def _hasty_fn(obs, csr, live):
                b = int(obs.board_tiles.shape[0])
                acts = np.full((b,), -1, dtype=np.int32)
                for i in np.flatnonzero(live):
                    lo, hi = int(csr.move_offsets[i]), int(csr.move_offsets[i + 1])
                    if hi > lo:
                        acts[i] = int(np.argmax(csr.static_equity[lo:hi]))
                return acts
            policy_fn = _hasty_fn
        elif agent_str == "greedy":
            def _greedy_fn(obs, csr, live):
                b = int(obs.board_tiles.shape[0])
                acts = np.full((b,), -1, dtype=np.int32)
                for i in np.flatnonzero(live):
                    lo, hi = int(csr.move_offsets[i]), int(csr.move_offsets[i + 1])
                    if hi > lo:
                        acts[i] = int(np.argmax(csr.score[lo:hi]))
                return acts
            policy_fn = _greedy_fn
        elif as_ckpt is not None:
            from zeroberry.models.afterstate import AfterStateRerankerPolicy

            as_pol_ctx = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=agent_str,
                as_ckpt=as_ckpt,
                top_k=int(cfg["as_top_k"]),
                device=device,
                use_bf16=True,
                compile_models=bool(cfg["compile"]),
                num_threads=2,
            )
            policy_fn = as_pol_ctx
        else:
            from zeroberry.models.policy import NeuralQPolicy

            policy_fn = NeuralQPolicy.from_checkpoint(
                agent_str,
                device=device,
                use_bf16=True,
                compile_model=bool(cfg["compile"]),
            )

        spec = MacondoBotSpec(**cfg["macondo_spec"])
        pair_indices: list[int] = cfg["pair_indices"]
        base_seed = int(cfg["base_seed"])

        # Per-pair accumulators (each pair has game0: agent=seat0, game1: agent=seat1)
        pair_wins: list[float] = []
        pair_spreads: list[float] = []
        agent_scores: list[int] = []
        mac_scores: list[int] = []
        agent_bingos = 0
        mac_bingos = 0
        agent_exchanges = 0
        mac_exchanges = 0
        agent_turns = 0
        mac_turns = 0
        agent_lat_ms: list[float] = []
        agent_policy_lat_ms: list[float] = []
        mac_lat_ms: list[float] = []

        live1 = np.array([True], dtype=np.bool_)

        try:
            with VecGameEnv(
                ctx, batch_size=1, num_threads=1, include_diagnostics=use_hasty_diag
            ) as vec, MacondoSIUClient(
                spec, macondo_dir=cfg["macondo_dir"]
            ) as mac:
                # Warm up both Macondo (wordmap/Triton) and ZeroBerry outside timed games, using VAL_SEED
                mac.warmup()
                if agent_str not in ("hasty", "greedy"):
                    vec.reset_paired(
                        np.array([VAL_SEED], dtype=np.uint64),
                        np.array([0], dtype=np.int32),
                    )
                    w_obs, w_csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    _ = policy_fn(w_obs, w_csr, live1)
                    if device.startswith("cuda"):
                        import torch
                        torch.cuda.synchronize(device)

                for p_idx in pair_indices:
                    seed = base_seed + p_idx
                    p_win_sum = 0.0
                    p_sp_sum = 0.0

                    # Player 0 is always Agent (ZeroBerry), Player 1 is always Macondo.
                    # start_seat=0 -> Agent goes first; start_seat=1 -> Macondo goes first (same bag/racks swapped).
                    for start_seat in (0, 1):
                        vec.reset_paired(
                            np.array([seed], dtype=np.uint64),
                            np.array([start_seat], dtype=np.int32),
                        )
                        mac.new_game()
                        t_mg0 = time.perf_counter()
                        obs, csr = vec.observe_and_gen_csr(
                            sort_moves=False, sort_by_equity=use_hasty_diag
                        )
                        last_movegen_ms = (time.perf_counter() - t_mg0) * 1000.0
                        last_move_siu: str | None = None
                        last_move_score: int | None = None
                        turns_since_bingo = [0, 0]
                        ply = 0

                        while not bool(obs.game_over[0]):
                            mover = int(obs.player_on_turn[0])
                            is_agent = mover == 0

                            lo = int(csr.move_offsets[0])
                            hi = int(csr.move_offsets[1])
                            assert hi > lo, "No legal moves on non-terminal state"

                            board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy()

                            if is_agent:
                                t0 = time.perf_counter()
                                acts = policy_fn(obs, csr, live1)
                                if device.startswith("cuda"):
                                    import torch
                                    torch.cuda.synchronize(device)
                                pol_ms = (time.perf_counter() - t0) * 1000.0
                                move_local = int(acts[0])
                                move_idx = lo + move_local
                                agent_policy_lat_ms.append(pol_ms)
                                agent_lat_ms.append(pol_ms + last_movegen_ms)
                                agent_turns += 1
                                if int(csr.is_bingo[move_idx]):
                                    agent_bingos += 1
                                if int(csr.move_type[move_idx]) == 1:
                                    agent_exchanges += 1
                            else:
                                opp_seat = 1 - mover
                                cgp = obs_to_cgp(
                                    obs,
                                    0,
                                    lexicon=spec.lexicon,
                                    last_move_siu=last_move_siu,
                                    last_move_score=last_move_score,
                                )
                                spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])
                                bag_sz = int(obs.bag_size[0])
                                det_sim_seed = ((seed * 1000003) ^ (start_seat * 9176) ^ (ply * 7919)) & 0x7FFFFFFF
                                siu_mv, dt_ms = mac.choose_move(
                                    cgp,
                                    spread_now=spread_now,
                                    bag_size=bag_sz,
                                    opp_turns_since_bingo=turns_since_bingo[opp_seat],
                                    sim_seed=max(1, det_sim_seed),
                                )
                                move_idx = siu_move_to_csr_idx(
                                    siu_mv, board_before, blank_before, csr, env_idx=0
                                )
                                move_local = move_idx - lo
                                mac_lat_ms.append(dt_ms)
                                mac_turns += 1
                                if int(csr.is_bingo[move_idx]):
                                    mac_bingos += 1
                                if int(csr.move_type[move_idx]) == 1:
                                    mac_exchanges += 1

                            # Record public last move & turns-since-bingo before stepping
                            last_move_siu = csr_move_to_siu(
                                board_before,
                                blank_before,
                                csr,
                                move_idx,
                                is_opponent_last_move=True,
                            )
                            last_move_score = int(csr.score[move_idx])
                            if int(csr.is_bingo[move_idx]):
                                turns_since_bingo[mover] = 0
                            else:
                                turns_since_bingo[mover] += 1
                            ply += 1

                            t_mg0 = time.perf_counter()
                            obs, csr = vec.step_obs_gen_csr(
                                np.array([move_local], dtype=np.int32),
                                sort_moves=False,
                                sort_by_equity=use_hasty_diag,
                            )
                            last_movegen_ms = (time.perf_counter() - t_mg0) * 1000.0

                        s0, s1 = vec.get_scores()
                        a_sc = int(s0[0])
                        m_sc = int(s1[0])
                        agent_scores.append(a_sc)
                        mac_scores.append(m_sc)
                        sp = a_sc - m_sc
                        w = 1.0 if sp > 0 else (0.5 if sp == 0 else 0.0)
                        p_win_sum += w
                        p_sp_sum += float(sp)

                    pair_wins.append(0.5 * p_win_sum)
                    pair_spreads.append(0.5 * p_sp_sum)
        finally:
            if as_pol_ctx is not None:
                as_pol_ctx.close()

    return {
        "pair_wins": pair_wins,
        "pair_spreads": pair_spreads,
        "agent_scores": agent_scores,
        "mac_scores": mac_scores,
        "agent_bingos": agent_bingos,
        "mac_bingos": mac_bingos,
        "agent_exchanges": agent_exchanges,
        "mac_exchanges": mac_exchanges,
        "agent_turns": agent_turns,
        "mac_turns": mac_turns,
        "agent_lat_ms": agent_lat_ms,
        "agent_policy_lat_ms": agent_policy_lat_ms,
        "mac_lat_ms": mac_lat_ms,
    }


def _start_triton_server(
    gpus: list[int], port: int, model_repo: str, model_name: str
) -> tuple[subprocess.Popen[str], Any]:
    cmd = [
        sys.executable,
        "scripts/serve_triton_onnx.py",
        "--model-repo",
        model_repo,
        "--port",
        str(port),
        "--gpus",
        ",".join(str(g) for g in gpus),
        "--models",
        model_name,
    ]
    log_dir = Path("artifacts/tmp")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"triton_onnx_{port}.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}/v2/health/ready"
    deadline = time.time() + 60.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            out = log_path.read_text() if log_path.exists() else ""
            raise RuntimeError(f"Triton ONNX server failed to start:\n{out}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return proc, log_f
        except Exception:
            time.sleep(0.25)
    proc.kill()
    log_f.close()
    raise RuntimeError("Timed out waiting for local Triton ONNX server")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired-seed ZeroBerry vs Macondo (`macondo-zig`) evaluator.")
    p.add_argument("--agent", required=True, help="'hasty', 'greedy', or path to ZeroBerry-Q .pt checkpoint.")
    p.add_argument("--as-checkpoint", default=None, help="Optional ZeroBerry-AS checkpoint to rerank --agent's top-K.")
    p.add_argument("--as-top-k", type=int, default=12, help="Top-K candidates for ZeroBerry-AS (default: 12).")
    p.add_argument(
        "--macondo-bot",
        required=True,
        choices=["macondo-hasty", "macondo-tf", "macondo-tf-selfplay", "macondo-sim2", "macondo-sim5", "macondo-auto"],
    )
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--pairs", type=int, default=500, help="Number of paired seeds (2 * pairs games).")
    p.add_argument("--workers", type=int, default=16, help="Parallel worker processes.")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs (or '-1' for CPU).")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on ZeroBerry policy.")
    p.add_argument("--triton-url", default="", help="Existing Triton URL; if empty and ML bot selected, auto-spawns one.")
    p.add_argument("--triton-port", type=int, default=8095)
    p.add_argument("--macondo-dir", default="artifacts/external/macondo")
    p.add_argument("--model-repo", default="artifacts/external/macondo-models")
    # Macondo compute/time knobs
    p.add_argument("--macondo-ml-topn", type=int, default=50)
    p.add_argument("--macondo-quick-eg-plies", type=int, default=0)
    p.add_argument("--macondo-quick-eg-margin", type=int, default=60)
    p.add_argument("--macondo-sim-candidates", type=int, default=0)
    p.add_argument("--macondo-sim-iterations", type=int, default=0, help="If >0, fixed iterations; else Stop99 best-arm.")
    p.add_argument("--macondo-sim-cap", type=int, default=1000)
    p.add_argument("--macondo-sim-bestcap", type=int, default=10000)
    p.add_argument("--macondo-no-eg-leaves", action="store_true")
    p.add_argument("--macondo-movetime-ms", type=int, default=0, help="Optional per-move time cap in ms for sim/auto.")
    p.add_argument("--macondo-infer-budget", type=int, default=200)
    p.add_argument("--macondo-threads", type=int, default=1)
    p.add_argument("--out", default=None, help="Optional output JSON path.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_seed = TEST_SEED if args.split == "test" else VAL_SEED
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    triton_proc = None
    triton_log_f = None
    triton_url = args.triton_url
    need_triton = args.macondo_bot in ("macondo-tf", "macondo-tf-selfplay")
    if need_triton and not triton_url:
        triton_gpus = [g for g in gpu_ids if g >= 0] or [-1]
        print(f"Starting local KServe v2 ONNX server on GPUs {triton_gpus}, port {args.triton_port}...", flush=True)
        triton_proc, triton_log_f = _start_triton_server(
            triton_gpus, args.triton_port, args.model_repo, args.macondo_bot
        )
        triton_url = f"http://127.0.0.1:{args.triton_port}"

    try:
        spec = _build_macondo_spec(args, triton_url)
        n_workers = min(int(args.workers), int(args.pairs))
        shards: list[list[int]] = [[] for _ in range(n_workers)]
        for p in range(int(args.pairs)):
            shards[p % n_workers].append(p)

        worker_cfgs = []
        for w in range(n_workers):
            worker_cfgs.append({
                "gpu_id": gpu_ids[w % len(gpu_ids)],
                "agent": args.agent,
                "as_checkpoint": args.as_checkpoint,
                "as_top_k": args.as_top_k,
                "compile": args.compile,
                "macondo_spec": spec.__dict__,
                "macondo_dir": args.macondo_dir,
                "base_seed": base_seed,
                "pair_indices": shards[w],
            })

        t0 = time.perf_counter()
        ctx_mp = mp.get_context("spawn")
        with ctx_mp.Pool(processes=n_workers) as pool:
            results = pool.map(_worker_main, worker_cfgs)
        elapsed = time.perf_counter() - t0

        pair_wins = np.concatenate([np.asarray(r["pair_wins"], dtype=np.float64) for r in results])
        pair_spreads = np.concatenate([np.asarray(r["pair_spreads"], dtype=np.float64) for r in results])
        agent_scores = np.concatenate([np.asarray(r["agent_scores"], dtype=np.float64) for r in results])
        mac_scores = np.concatenate([np.asarray(r["mac_scores"], dtype=np.float64) for r in results])
        agent_lat = np.concatenate([np.asarray(r["agent_lat_ms"], dtype=np.float64) for r in results])
        agent_pol_lat = np.concatenate([np.asarray(r["agent_policy_lat_ms"], dtype=np.float64) for r in results])
        mac_lat = np.concatenate([np.asarray(r["mac_lat_ms"], dtype=np.float64) for r in results])

        n_pairs = int(pair_wins.size)
        n_games = 2 * n_pairs
        wr = float(pair_wins.mean())
        wr_se = float(pair_wins.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0
        wr_z = (wr - 0.5) / wr_se if wr_se > 0 else 0.0
        sp = float(pair_spreads.mean())
        sp_se = float(pair_spreads.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0
        sp_z = sp / sp_se if sp_se > 0 else 0.0

        a_turns = sum(int(r["agent_turns"]) for r in results)
        m_turns = sum(int(r["mac_turns"]) for r in results)
        a_bingos = sum(int(r["agent_bingos"]) for r in results)
        m_bingos = sum(int(r["mac_bingos"]) for r in results)
        a_ex = sum(int(r["agent_exchanges"]) for r in results)
        m_ex = sum(int(r["mac_exchanges"]) for r in results)

        summary = {
            "git_sha": _git_sha(),
            "split": args.split,
            "base_seed": base_seed,
            "pairs": n_pairs,
            "games": n_games,
            "elapsed_sec": round(elapsed, 2),
            "games_per_sec": round(n_games / max(elapsed, 1e-6), 2),
            "agent": args.agent,
            "as_checkpoint": args.as_checkpoint,
            "as_top_k": args.as_top_k if args.as_checkpoint else 0,
            "macondo_bot": args.macondo_bot,
            "macondo_spec": spec.__dict__,
            "win_rate": wr,
            "win_rate_ci95": 1.96 * wr_se,
            "win_rate_z": wr_z,
            "spread": sp,
            "spread_ci95": 1.96 * sp_se,
            "spread_z": sp_z,
            "agent_mean_score": float(agent_scores.mean()),
            "macondo_mean_score": float(mac_scores.mean()),
            "agent_bingo_rate": a_bingos / max(a_turns, 1),
            "macondo_bingo_rate": m_bingos / max(m_turns, 1),
            "agent_exchange_rate": a_ex / max(a_turns, 1),
            "macondo_exchange_rate": m_ex / max(m_turns, 1),
            "agent_ms_per_move": {
                "mean": float(agent_lat.mean()),
                "p50": float(np.percentile(agent_lat, 50)),
                "p95": float(np.percentile(agent_lat, 95)),
            },
            "agent_policy_ms_per_move": {
                "mean": float(agent_pol_lat.mean()),
                "p50": float(np.percentile(agent_pol_lat, 50)),
                "p95": float(np.percentile(agent_pol_lat, 95)),
            },
            "macondo_ms_per_move": {
                "mean": float(mac_lat.mean()),
                "p50": float(np.percentile(mac_lat, 50)),
                "p95": float(np.percentile(mac_lat, 95)),
            },
        }

        print(
            f"\n[{args.split.upper()} {n_pairs} pairs = {n_games} games in {elapsed:.1f}s ({summary['games_per_sec']:.1f} g/s)]\n"
            f"  Agent:   {args.agent}" + (f" + AS({args.as_checkpoint}, K={args.as_top_k})" if args.as_checkpoint else "") + "\n"
            f"  Macondo: {args.macondo_bot}\n"
            f"  WinRate: {wr*100:.2f}% ± {1.96*wr_se*100:.2f}% ({wr_z:+.2f}σ)\n"
            f"  Spread:  {sp:+.2f} ± {1.96*sp_se:.2f} pts ({sp_z:+.2f}σ) "
            f"[{summary['agent_mean_score']:.2f} vs {summary['macondo_mean_score']:.2f}]\n"
            f"  Bingos:  agent={summary['agent_bingo_rate']*100:.2f}% vs macondo={summary['macondo_bingo_rate']*100:.2f}% | "
            f"Exch: agent={summary['agent_exchange_rate']*100:.2f}% vs macondo={summary['macondo_exchange_rate']*100:.2f}%\n"
            f"  Latency: agent_total={summary['agent_ms_per_move']['mean']:.2f} ms/mv (p50={summary['agent_ms_per_move']['p50']:.2f}, p95={summary['agent_ms_per_move']['p95']:.2f}) "
            f"[policy={summary['agent_policy_ms_per_move']['p50']:.2f}ms] | "
            f"macondo={summary['macondo_ms_per_move']['mean']:.2f} ms/mv (p50={summary['macondo_ms_per_move']['p50']:.2f}, p95={summary['macondo_ms_per_move']['p95']:.2f})",
            flush=True,
        )

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Wrote {out_path}", flush=True)
        return 0
    finally:
        if triton_proc is not None:
            triton_proc.terminate()
            try:
                triton_proc.wait(timeout=3.0)
            except Exception:
                triton_proc.kill()
        if triton_log_f is not None:
            triton_log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
