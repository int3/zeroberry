#!/usr/bin/env python3
"""Fast paired-seed head-to-head evaluator for two ZeroBerry search/policy configs.

Supports:
  - Full-game paired evaluation (`start_seat=0` A first, `start_seat=1` B first)
  - Optional `--peg-prefix-bag K` shared-prefix PEG benchmark: plays opening/midgame
    identically with a fast shared `ZeroBerry-AS` policy until `bag <= K`, then switches
    to Agent A vs Agent B for the paired pre-endgame + endgame finish (4x faster & much
    lower variance for isolating bag 1..7 PEG improvements!).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import TEST_SEED, VAL_SEED


def _build_side(ctx: GameContext, spec: dict[str, Any], device: str, gpu_id: int, side_tag: int):
    from zeroberry.models.afterstate import AfterStateRerankerPolicy
    from zeroberry.rack_infer import ZeroPriorRackInferrer
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig

    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=str(spec["agent"]),
        as_ckpt=str(spec["as_checkpoint"]),
        extra_as_ckpts=list(spec.get("as_extra_checkpoints") or []) or None,
        top_k=int(spec.get("as_top_k", 24)),
        device=device,
        use_bf16=True,
        rank_mode=str(spec.get("rank_mode", "wp")),
        hybrid_bag_threshold=int(spec.get("hybrid_bag_threshold", 21)),
        tta_transpose=bool(spec.get("tta_transpose", False)),
        compile_models=bool(spec.get("compile", False)),
        num_threads=2,
    )
    search_pol = None
    inferrer = None
    prev_vec = None
    if bool(spec.get("use_search", True)):
        s_cfg = SearchConfig(
            prop_k=int(spec.get("as_top_k", 24)),
            search_m=int(spec.get("search_m", 10)),
            worlds_r1=int(spec.get("search_r1", 64)),
            halve_m2=int(spec.get("search_halve_m2", 4)),
            worlds_r2=int(spec.get("search_r2", 256)),
            halve_m3=int(spec.get("search_halve_m3", 0)),
            worlds_r3=int(spec.get("search_r3", 0)),
            leaf_mode=str(spec.get("search_leaf_mode", "as_full_ply2")),
            stage1_leaf_mode=str(spec.get("search_stage1_leaf_mode", "as_ply2_k1")),
            stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "")),
            opp_as_k=int(spec.get("search_opp_as_k", 4)),
            late_bag_thresh=int(spec.get("search_late_bag", 7)),
            hybrid_bag_thresh=int(spec.get("search_hybrid_bag", 0)),
            late_worlds_cap=int(spec.get("search_late_worlds_cap", 0)),
            late_include_stick=bool(spec.get("search_late_include_stick", False)),
            late_diverse_peg_cands=bool(spec.get("search_late_diverse_peg", False)),
            late_peg_v2=bool(spec.get("search_late_peg_v2", False)),
            late_halve_m2=int(spec.get("search_late_halve_m2", 6)),
            late_worlds_r2=int(spec.get("search_late_worlds_r2", 256)),
            late_stage1_tau_wp=float(spec.get("search_late_stage1_tau_wp", 0.08)),
            late_search_m=int(spec.get("search_late_search_m", 0)),
            late_prior_tau_wp=float(spec.get("search_late_tau_wp", -1.0)),
            late_rollout_as_k=int(spec.get("search_late_rollout_as_k", 0)),
            prior_tau_wp=float(spec.get("search_tau_wp", 0.045)),
            q_early_exit_wp_gap=float(spec.get("search_q_early_gap", 0.0)),
            early_exit_wp_gap=float(spec.get("search_early_gap", 0.12)),
            prune_wp_gap=float(spec.get("search_prune_gap", 0.10)),
            adaptive_halve_z=float(spec.get("search_adaptive_halve_z", 2.5)),
            use_endgame_solver=bool(spec.get("endgame_solver", True)),
            eg_plies=int(spec.get("eg_plies", 0)),
            eg_soft_sec=float(spec.get("eg_soft_ms", 100.0)) / 1000.0,
            eg_hard_sec=float(spec.get("eg_hard_ms", 300.0)) / 1000.0,
            eg_first_win=bool(spec.get("eg_first_win", False)),
            eg_close_fw_margin=int(spec.get("eg_close_fw_margin", 35)),
            eg_margin=int(spec.get("eg_margin", 150)),
            late_eg_solve=bool(spec.get("search_late_eg_solve", True)),
            late_eg_soft_sec=float(spec.get("search_late_eg_soft_ms", 25.0)) / 1000.0,
            late_eg_hard_sec=float(spec.get("search_late_eg_hard_ms", 80.0)) / 1000.0,
            use_exact_bag1=bool(spec.get("search_exact_bag1", True)),
            bag1_m=int(spec.get("search_bag1_m", 12)),
            bag1_eg_soft_sec=float(spec.get("search_bag1_eg_soft_ms", 80.0)) / 1000.0,
            bag1_eg_hard_sec=float(spec.get("search_bag1_eg_hard_ms", 250.0)) / 1000.0,
            use_exact_bag2=bool(spec.get("search_exact_bag2", False)),
            bag2_m=int(spec.get("search_bag2_m", 14)),
            bag2_eg_soft_sec=float(spec.get("search_bag2_eg_soft_ms", 50.0)) / 1000.0,
            bag2_eg_hard_sec=float(spec.get("search_bag2_eg_hard_ms", 150.0)) / 1000.0,
            infer_importance_weight=bool(spec.get("search_infer_iw", False)),
            infer_max_bag=int(spec.get("search_infer_max_bag", 86)),
            use_draw_cv=bool(spec.get("search_draw_cv", False)),
            num_threads=int(spec.get("search_threads", 2)),
            seed=20261212 + gpu_id * 997 + side_tag * 7919,
        )
        search_pol = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=s_cfg)
        if bool(spec.get("search_rack_infer", False)):
            inferrer = ZeroPriorRackInferrer(
                ctx=ctx,
                q_policy=as_pol.proposal_policy,
                as_policy=as_pol if bool(spec.get("search_infer_use_as", False)) else None,
                as_top_k=int(spec.get("search_infer_as_k", 12)),
                num_particles=int(spec.get("search_infer_particles", 64)),
                beta=float(spec.get("search_infer_beta", 25.0)),
                uniform_mix=float(spec.get("search_infer_mix", 0.20)),
                sequential=bool(spec.get("search_infer_seq", False)),
                num_threads=int(spec.get("search_threads", 2)),
            )
            prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    return as_pol, search_pol, inferrer, prev_vec


def _worker_main(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from zeroberry.rack_infer import extract_public_opp_move

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)

    peg_prefix_bag = int(cfg["peg_prefix_bag"])
    pair_indices: list[int] = cfg["pair_indices"]
    base_seed = int(cfg["base_seed"])

    with GameContext() as ctx:
        a_as, a_srch, a_inf, a_prev = _build_side(ctx, cfg["a_spec"], device, gpu_id, 0)
        b_as, b_srch, b_inf, b_prev = _build_side(ctx, cfg["b_spec"], device, gpu_id, 1)
        sides_as = [a_as, b_as]
        sides_srch = [a_srch, b_srch]
        sides_inf = [a_inf, b_inf]
        sides_prev = [a_prev, b_prev]
        live1 = np.array([True], dtype=np.bool_)

        pair_wins: list[float] = []
        pair_spreads: list[float] = []
        a_lat_ms: list[float] = []
        b_lat_ms: list[float] = []
        bag0_leads: list[int] = []
        bag0_wins: list[float] = []

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for p_idx in pair_indices:
                    seed = base_seed + p_idx
                    p_win_sum = 0.0
                    p_sp_sum = 0.0
                    for start_seat in (0, 1):
                        vec.reset_paired(
                            np.array([seed], dtype=np.uint64),
                            np.array([start_seat], dtype=np.int32),
                        )
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ply = 0
                        seen_bag0 = False
                        game_bag0_lead: int | None = None
                        has_prev = [False, False]
                        last_pub = [None, None]
                        prev_post = [None, None]
                        prev_unseen = [None, None]

                        while not bool(obs.game_over[0]):
                            mover = int(obs.player_on_turn[0])  # 0 = Agent A, 1 = Agent B
                            opp = 1 - mover
                            bag_sz = int(obs.bag_size[0])
                            if not seen_bag0 and bag_sz == 0:
                                seen_bag0 = True
                                cur_my = int(obs.my_score[0])
                                cur_opp = int(obs.opp_score[0])
                                game_bag0_lead = (cur_my - cur_opp) if mover == 0 else (cur_opp - cur_my)

                            lo = int(csr.move_offsets[0])
                            board_before = obs.board_tiles[0].copy()
                            in_prefix = peg_prefix_bag > 0 and bag_sz > peg_prefix_bag

                            t0 = time.perf_counter()
                            if in_prefix:
                                # Shared fast AS opening/midgame prefix (identical for both sides!)
                                acts = a_as(obs, csr, live1)
                                move_local = int(acts[0])
                            elif sides_srch[mover] is not None:
                                det_s = (
                                    (0x5A42A6E7 if mover == 0 else 0x5A42B7F8)
                                    ^ (p_idx * 1000033)
                                    ^ (start_seat * 65537)
                                    ^ (ply * 8191)
                                ) & 0x7FFFFFFF
                                opp_post = None
                                if (
                                    sides_inf[mover] is not None
                                    and sides_prev[mover] is not None
                                    and has_prev[mover]
                                    and last_pub[mover] is not None
                                    and 1 <= bag_sz <= int(sides_srch[mover].cfg.infer_max_bag)
                                ):
                                    inf_s = (
                                        (0x5241434B if mover == 0 else 0x5241434C)
                                        ^ (p_idx * 1000033)
                                        ^ (start_seat * 65537)
                                        ^ (ply * 8191)
                                    ) & 0x7FFFFFFF
                                    opp_post = sides_inf[mover].infer(
                                        sides_prev[mover],
                                        last_pub[mover],
                                        obs.unseen_counts[0],
                                        bag_sz,
                                        np.random.default_rng(max(1, inf_s)),
                                        prev_posterior=prev_post[mover],
                                        prev_unseen=prev_unseen[mover],
                                    )
                                    prev_post[mover] = opp_post
                                    prev_unseen[mover] = (
                                        obs.unseen_counts[0].copy() if opp_post is not None else None
                                    )
                                move_local = sides_srch[mover].choose_move(
                                    vec, obs, csr, det_seed=max(1, det_s), opp_posterior=opp_post
                                )
                                has_prev[mover] = False
                                last_pub[mover] = None
                            else:
                                acts = sides_as[mover](obs, csr, live1)
                                move_local = int(acts[0])
                            dt_ms = (time.perf_counter() - t0) * 1000.0

                            if not in_prefix:
                                if mover == 0:
                                    a_lat_ms.append(dt_ms)
                                else:
                                    b_lat_ms.append(dt_ms)

                            move_idx = lo + move_local
                            if int(csr.move_type[move_idx]) == 1:
                                prev_post[mover] = None
                                prev_unseen[mover] = None

                            # Snapshot pre-move state for the OTHER player's rack inferrer
                            if sides_inf[opp] is not None and sides_prev[opp] is not None:
                                sides_prev[opp].copy_slot_from(vec, 0, 0)
                                last_pub[opp] = extract_public_opp_move(
                                    board_before, bag_sz, csr, move_idx
                                )
                                has_prev[opp] = True

                            obs, csr = vec.step_obs_gen_csr(
                                np.array([move_local], dtype=np.int32),
                                sort_moves=False,
                                sort_by_equity=False,
                            )
                            ply += 1

                        s0, s1 = vec.get_scores()
                        sp = int(s0[0]) - int(s1[0])
                        w = 1.0 if sp > 0 else (0.5 if sp == 0 else 0.0)
                        if game_bag0_lead is not None:
                            bag0_leads.append(game_bag0_lead)
                            bag0_wins.append(w)
                        p_win_sum += w
                        p_sp_sum += float(sp)

                    pair_wins.append(0.5 * p_win_sum)
                    pair_spreads.append(0.5 * p_sp_sum)
        finally:
            for x in (*sides_inf, *sides_prev, *sides_srch, *sides_as):
                if x is not None:
                    x.close()

    return {
        "pair_wins": pair_wins,
        "pair_spreads": pair_spreads,
        "a_lat_ms": a_lat_ms,
        "b_lat_ms": b_lat_ms,
        "bag0_leads": bag0_leads,
        "bag0_wins": bag0_wins,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fast paired H2H evaluator for two ZeroBerry search configs.")
    p.add_argument("--a-json", required=True, help="JSON string or path to JSON config for Agent A (challenger).")
    p.add_argument("--b-json", required=True, help="JSON string or path to JSON config for Agent B (baseline).")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--pairs", type=int, default=1024)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--peg-prefix-bag", type=int, default=0, help="If >0 (e.g. 7), share fast AS prefix until bag <= K.")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    def _load_spec(s: str) -> dict[str, Any]:
        pth = Path(s)
        if pth.exists():
            return json.loads(pth.read_text())
        return json.loads(s)

    a_spec = _load_spec(args.a_json)
    b_spec = _load_spec(args.b_json)
    base_seed = TEST_SEED if args.split == "test" else VAL_SEED
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    n_workers = min(int(args.workers), int(args.pairs))
    shards: list[list[int]] = [[] for _ in range(n_workers)]
    for i in range(int(args.pairs)):
        shards[i % n_workers].append(i)

    cfgs = [
        {
            "gpu_id": gpu_ids[w % len(gpu_ids)],
            "a_spec": a_spec,
            "b_spec": b_spec,
            "base_seed": base_seed,
            "pair_indices": shards[w],
            "peg_prefix_bag": int(args.peg_prefix_bag),
        }
        for w in range(n_workers)
    ]

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=n_workers) as pool:
        res = pool.map(_worker_main, cfgs)
    elapsed = time.perf_counter() - t0

    pw = np.concatenate([np.asarray(r["pair_wins"], dtype=np.float64) for r in res])
    ps = np.concatenate([np.asarray(r["pair_spreads"], dtype=np.float64) for r in res])
    a_lat = np.concatenate([np.asarray(r["a_lat_ms"], dtype=np.float64) for r in res])
    b_lat = np.concatenate([np.asarray(r["b_lat_ms"], dtype=np.float64) for r in res])
    b0_l = np.concatenate([np.asarray(r["bag0_leads"], dtype=np.float64) for r in res])
    b0_w = np.concatenate([np.asarray(r["bag0_wins"], dtype=np.float64) for r in res])

    n_p = int(pw.size)
    wr = float(pw.mean())
    wr_se = float(pw.std(ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
    wr_z = (wr - 0.5) / wr_se if wr_se > 0 else 0.0
    sp = float(ps.mean())
    sp_se = float(ps.std(ddof=1) / math.sqrt(n_p)) if n_p > 1 else 0.0
    sp_z = sp / sp_se if sp_se > 0 else 0.0

    summary = {
        "split": args.split,
        "pairs": n_p,
        "games": 2 * n_p,
        "peg_prefix_bag": int(args.peg_prefix_bag),
        "elapsed_sec": round(elapsed, 2),
        "win_rate": wr,
        "win_rate_ci95": 1.96 * wr_se,
        "win_rate_z": wr_z,
        "spread": sp,
        "spread_ci95": 1.96 * sp_se,
        "spread_z": sp_z,
        "a_ms_p50": float(np.median(a_lat)) if a_lat.size else 0.0,
        "a_ms_mean": float(a_lat.mean()) if a_lat.size else 0.0,
        "b_ms_p50": float(np.median(b_lat)) if b_lat.size else 0.0,
        "b_ms_mean": float(b_lat.mean()) if b_lat.size else 0.0,
        "bag0_mean_lead": float(b0_l.mean()) if b0_l.size else 0.0,
        "bag0_lead_frac": float((b0_l > 0).mean() + 0.5 * (b0_l == 0).mean()) if b0_l.size else float("nan"),
        "a_spec": a_spec,
        "b_spec": b_spec,
    }
    print(
        f"H2H A vs B ({n_p}p = {2*n_p}g, peg_prefix={args.peg_prefix_bag}, {elapsed:.1f}s): "
        f"WR={wr*100:.2f}% +/- {1.96*wr_se*100:.2f}% (z={wr_z:+.2f}), "
        f"Spread={sp:+.2f} +/- {1.96*sp_se:.2f} (z={sp_z:+.2f}) | "
        f"lat A={summary['a_ms_p50']:.0f}/{summary['a_ms_mean']:.0f}ms vs "
        f"B={summary['b_ms_p50']:.0f}/{summary['b_ms_mean']:.0f}ms | "
        f"bag0_lead={summary['bag0_mean_lead']:+.2f}",
        flush=True,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
