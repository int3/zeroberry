#!/usr/bin/env python3
"""Rung 11 High-Precision CRN Root-Decision Bank Evaluator (Fable + Astra sensitive instrument).

Evaluates isolated and combined Rung 11 speed levers on strictly independent VAL roots
(1 midgame bag 15..86 root + 1 late bag 3..14 root per game -> zero within-stratum game clustering!)
under identical `det_seed` and identical `Belief v2` posterior, then adjudicates ALL move flips
against the frozen `v1.1 + R10` baseline using fresh independent unbiased CRN worlds!

Reports per variant (midgame & late separately):
  - Decision flip rate (%) vs baseline
  - Unbiased mean WP delta (bps/turn) with 95% CI (and conditional regret on flipped turns)
  - Realized H100 wall-time speedup (mean, p50, p95)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{ply}".encode(), digest_size=4).digest()
    return max(1, int.from_bytes(h, "little") & 0x7FFFFFFF)


def _make_search_cfg(base_spec: dict[str, Any], overrides: dict[str, Any]) -> SearchConfig:
    spec = dict(base_spec)
    spec.update(overrides)
    return SearchConfig(
        prop_k=int(spec.get("as_top_k", 24)),
        search_m=int(spec.get("search_m", 18)),
        worlds_r1=int(spec.get("search_r1", 256)),
        halve_m2=int(spec.get("search_halve_m2", 6)),
        worlds_r2=int(spec.get("search_r2", 384)),
        halve_m3=int(spec.get("search_halve_m3", 3)),
        worlds_r3=int(spec.get("search_r3", 384)),
        leaf_mode=str(spec.get("search_leaf_mode", "as_ply2_k1")),
        stage1_leaf_mode=str(spec.get("search_stage1_leaf_mode", "cached_vleaf")),
        stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=bool(spec.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=int(spec.get("search_rollout_as_min_bag", 3)),
        opp_as_k=int(spec.get("search_opp_as_k", 4)),
        late_bag_thresh=int(spec.get("search_late_bag", 14)),
        hybrid_bag_thresh=int(spec.get("search_hybrid_bag", 0)),
        late_worlds_cap=int(spec.get("search_late_worlds_cap", 160)),
        late_search_m=int(spec.get("search_late_search_m", 18)),
        late_halve_m2=int(spec.get("search_late_halve_m2", 6)),
        late_worlds_r2=int(spec.get("search_late_worlds_r2", 256)),
        late_stage1_tau_wp=float(spec.get("search_late_stage1_tau_wp", 0.08)),
        late_prior_tau_wp=float(spec.get("search_late_tau_wp", -1.0)),
        late_rollout_as_k=int(spec.get("search_late_rollout_as_k", 8)),
        late_peg_v2=bool(spec.get("search_late_peg_v2", True)),
        late_peg_all_legal=bool(spec.get("search_late_peg_all_legal", True)),
        late_peg_prop_k=int(spec.get("search_late_peg_prop_k", 0)),
        calibrated_tau=tuple(spec["search_calibrated_tau"]),
        prior_tau_wp=float(spec.get("search_tau_wp", 0.045)),
        early_exit_wp_gap=float(spec.get("search_early_gap", 0.08)),
        prune_wp_gap=float(spec.get("search_prune_gap", 0.07)),
        adaptive_halve_z=float(spec.get("search_adaptive_halve_z", 2.0)),
        eoc_stop_eps=float(spec.get("search_eoc_stop_eps", 0.0)),
        eoc_chunk_worlds=int(spec.get("search_eoc_chunk_worlds", 96)),
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=int(spec.get("eg_movegen_budget", 256000)),
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8000)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32000)),
        bag12_branch_and_bound=True,
        num_threads=2,
    )


def _worker(
    gpu_id: int,
    game_seeds: list[int],
    base_spec: dict[str, Any],
    variants: list[tuple[str, dict[str, Any]]],
    coarse_ckpt: str,
    adj_r_mid: int,
    adj_r_late: int,
    out_q: mp.Queue,
) -> None:
    try:
        torch.set_num_threads(2)
        device = f"cuda:{gpu_id}"
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=base_spec["agent"],
            as_ckpt=base_spec["as_checkpoint"],
            extra_as_ckpts=base_spec["as_extra_checkpoints"],
            top_k=24, device=device, use_bf16=True, rank_mode="wp",
            hybrid_bag_threshold=21, tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=(coarse_ckpt if coarse_ckpt else None),
            coarse_filter_k=0,
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=base_spec["agent"], proposal_policy=as_pol.proposal_policy,
            as_ckpt=base_spec["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", hybrid_bag_threshold=21, tta_transpose=False, compile_models=False, num_threads=2,
        )
        cv_pol = CachedVLeafEvaluator.from_checkpoint(
            base_spec["cached_vleaf_checkpoint"], ctx=ctx,
            base_as_ckpt=base_spec["cached_vleaf_base_as_checkpoint"],
            device=device, use_bf16=True, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            base_spec["belief_checkpoint"],
            ctx=ctx,
            device=device,
            observer_q_ckpt=base_spec["belief_observer_q"],
            use_bf16=True,
            num_samples=1024,
            defensive_eps=0.15,
            logit_scale=1.0,
            max_bag=86,
            min_bag=1,
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )

        # Build one OnlineASSearchPolicy per variant (sharing models & sim_vec overhead is tiny)
        searchers: dict[str, tuple[OnlineASSearchPolicy, int]] = {}
        for vname, vov in variants:
            ck_k = int(vov.get("coarse_q_k", 0))
            scfg = _make_search_cfg(base_spec, vov)
            sp = OnlineASSearchPolicy(
                ctx, as_pol, scfg, cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
            )
            searchers[vname] = (sp, ck_k)
        base_search = searchers["base"][0]

        records: list[dict[str, Any]] = []
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as prev_vec:
            for gseed in game_seeds:
                rng_pick = np.random.default_rng(_dseed("pick_roots", gseed, 0))
                vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                hist_trackers = [
                    PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                    PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                ]
                prev_vecs = [prev_vec, VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)]
                has_prev = [False, False]
                last_pub = [None, None]
                last_board = [None, None]
                last_score = [0, 0]
                last_spread = [0, 0]
                # Play game with fast AS-a single-pass and collect candidate roots (1 mid, 1 late)
                mid_target_bag = int(rng_pick.integers(15, 76))
                late_target_bag = int(rng_pick.integers(3, 15))
                did_mid = False
                did_late = False

                try:
                  for ply in range(42):
                    if int(obs.game_over[0]) == 1:
                        break
                    mover = int(obs.player_on_turn[0])
                    opp = 1 - mover
                    bag = int(obs.bag_size[0])
                    is_mid_slot = (not did_mid) and (15 <= bag <= mid_target_bag) and int(csr.num_moves[0]) >= 3
                    is_late_slot = (not did_late) and (3 <= bag <= late_target_bag) and int(csr.num_moves[0]) >= 3

                    if is_mid_slot or is_late_slot:
                        stratum = "mid" if is_mid_slot else "late"
                        opp_post = None
                        if (
                            has_prev[mover]
                            and last_pub[mover] is not None
                            and last_board[mover] is not None
                            and 1 <= bag <= 86
                        ):
                            opp_post = belief_pol.infer(
                                obs,
                                prev_vecs[mover],
                                last_board[mover],
                                last_pub[mover],
                                last_score[mover],
                                hist_trackers[mover].copy_array(),
                                np.random.default_rng(_dseed("belief", gseed, ply)),
                            )

                        det_s = _dseed("search", gseed, ply)
                        choices: dict[str, int] = {}
                        lat_ms: dict[str, float] = {}
                        # Skip guaranteed bit-identical no-op variants on opposite stratum
                        mid_only_vars = {"c1_1bps", "c1_2bps", "b1b_ok2"}
                        late_only_vars = {"b1a_lk4"}
                        for vname, (sp, ck_k) in searchers.items():
                            if stratum == "late" and vname in mid_only_vars:
                                choices[vname] = choices["base"]
                                lat_ms[vname] = lat_ms["base"]
                                continue
                            if stratum == "mid" and vname in late_only_vars:
                                choices[vname] = choices["base"]
                                lat_ms[vname] = lat_ms["base"]
                                continue
                            as_pol.proposal_policy.coarse_filter_k = ck_k
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            mv = sp.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=det_s)
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            lat_ms[vname] = (time.perf_counter() - t0) * 1000.0
                            choices[vname] = int(mv)

                        # Unbiased CRN adjudication if ANY variant flipped vs base!
                        as_pol.proposal_policy.coarse_filter_k = 0
                        uniq_mvs = sorted(set(choices.values()))
                        adj_wp_map: dict[int, float] = {}
                        if len(uniq_mvs) > 1:
                            R_adj = adj_r_mid if stratum == "mid" else adj_r_late
                            adj_rng = np.random.default_rng(_dseed("adj", gseed, ply))
                            adj_seeds = adj_rng.integers(1, (1 << 63) - 1, size=R_adj, dtype=np.uint64)
                            lv_a = ex_a = None
                            if opp_post is not None and opp_post.weights.size > 0:
                                p_idx = adj_rng.choice(opp_post.weights.size, size=R_adj, replace=True, p=opp_post.weights)
                                lv_a = opp_post.opp_leaves[p_idx]
                                ex_a = opp_post.opp_exchanged[p_idx] if opp_post.opp_exchanged is not None else None
                            cand_arr = np.asarray(uniq_mvs, dtype=np.int32)
                            wp_mat = base_search._eval_worlds_for_cands(
                                vec, int(obs.player_on_turn[0]), bag, cand_arr, adj_seeds,
                                leaf_mode_override=("as_sym_de_ply2" if stratum == "mid" else "late_terminal"),
                                use_spread=False, world_opp_leaves=lv_a, world_opp_exch=ex_a,
                                parent_obs=obs, parent_csr=csr,
                            )
                            means = wp_mat.mean(axis=1)
                            for m_i, w_i in zip(uniq_mvs, means.tolist()):
                                adj_wp_map[int(m_i)] = float(w_i)

                        records.append({
                            "seed": int(gseed),
                            "ply": int(ply),
                            "bag": bag,
                            "stratum": stratum,
                            "choices": choices,
                            "lat_ms": lat_ms,
                            "adj_wp": adj_wp_map,
                        })
                        if is_mid_slot:
                            did_mid = True
                        if is_late_slot:
                            did_late = True
                        if did_mid and did_late:
                            break

                    # Advance game with fast AS-a single-pass
                    as_pol.proposal_policy.coarse_filter_k = 0
                    board_before = obs.board_tiles[0].copy()
                    spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                    _, loc_a, _, _, nc_a = as_pol.score_top_k(obs, csr, np.array([True]), top_k=24, fast_single=True)
                    act = int(loc_a[0, 0]) if int(nc_a[0]) > 0 else 0
                    move_idx = int(csr.move_offsets[0]) + act
                    prev_vecs[opp].copy_slot_from(vec, 0, 0)
                    last_board[opp] = board_before
                    last_pub[opp] = extract_public_opp_move(board_before, bag, csr, move_idx)
                    last_score[opp] = int(csr.score[move_idx])
                    last_spread[opp] = spread_before
                    has_prev[opp] = True
                    obs, csr = vec.step_obs_gen_csr(
                        np.array([act], dtype=np.int32), auto_reply_policy=Policy.NONE,
                        sort_moves=False, sort_by_equity=False,
                    )
                    if last_pub[opp] is not None:
                        mt_o = int(last_pub[opp].move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        if mt_o == 0:
                            dr_o = min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played))
                            kk_o = max(0, opp_rs_o - dr_o)
                        elif mt_o == 1:
                            kk_o = max(0, 7 - int(last_pub[opp].tiles_played))
                        else:
                            kk_o = opp_rs_o
                        hist_trackers[opp].push(last_pub[opp], last_score[opp], last_spread[opp], kk_o)
                finally:
                    prev_vecs[1].close()

        for sp, _ in searchers.values():
            sp.close()
        as_pol.close()
        ro_pol.close()
        cv_pol.close()
        belief_pol.close()
        out_q.put({"ok": True, "records": records})
    except BaseException as exc:
        import traceback
        out_q.put({"ok": False, "error": traceback.format_exc()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-spec", default="artifacts/tmp/r11_specs/base_v11_r10.json")
    ap.add_argument("--coarse-ckpt", required=True)
    ap.add_argument("--games", type=int, default=160)
    ap.add_argument("--seed-offset", type=int, default=30000)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--adj-r-mid", type=int, default=384)
    ap.add_argument("--adj-r-late", type=int, default=192)
    ap.add_argument("--out", default="runs/r11-decision-bank/bank.json")
    args = ap.parse_args()

    base_spec = json.load(open(args.base_spec))
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    variants: list[tuple[str, dict[str, Any]]] = [
        ("base", {}),
        ("a2_k32", {"coarse_q_k": 32}),
        ("a2_k48", {"coarse_q_k": 48}),
        ("a2_k64", {"coarse_q_k": 64}),
        ("c1_1bps", {"search_eoc_stop_eps": 1e-4, "search_eoc_chunk_worlds": 96}),
        ("c1_2bps", {"search_eoc_stop_eps": 2e-4, "search_eoc_chunk_worlds": 96}),
        ("b1a_lk4", {"search_late_rollout_as_k": 4}),
        ("b1b_ok2", {"search_opp_as_k": 2}),
        ("combo_safe", {"coarse_q_k": 48, "search_eoc_stop_eps": 1e-4, "search_eoc_chunk_worlds": 96, "search_opp_as_k": 2}),
        ("combo_fast", {"coarse_q_k": 32, "search_eoc_stop_eps": 2e-4, "search_eoc_chunk_worlds": 96, "search_opp_as_k": 2, "search_late_rollout_as_k": 4}),
    ]

    all_seeds = [int(VAL_SEED + args.seed_offset + i) for i in range(args.games)]
    shards = [all_seeds[i :: args.workers] for i in range(args.workers)]
    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    t0 = time.perf_counter()
    print(f"[R11-Bank] Running {len(variants)} variants on {args.games} independent VAL games ({args.workers} workers on GPUs {gpu_ids})...", flush=True)
    procs = []
    for w in range(args.workers):
        p = ctx_mp.Process(
            target=_worker,
            args=(gpu_ids[w % len(gpu_ids)], shards[w], base_spec, variants, args.coarse_ckpt, args.adj_r_mid, args.adj_r_late, out_q),
        )
        p.start()
        procs.append(p)

    records: list[dict[str, Any]] = []
    for _ in range(args.workers):
        res = out_q.get()
        if not res["ok"]:
            for p in procs:
                if p.is_alive(): p.terminate()
            raise RuntimeError(res["error"])
        records.extend(res["records"])
    for p in procs:
        p.join()

    elapsed = time.perf_counter() - t0
    summary: dict[str, Any] = {"elapsed_sec": round(elapsed, 1), "n_roots": len(records), "strata": {}}
    print(f"\n=== Rung 11 CRN Root-Decision Bank ({len(records)} roots in {elapsed:.1f}s) ===", flush=True)
    for stratum in ("mid", "late"):
        sub = [r for r in records if r["stratum"] == stratum]
        summary["strata"][stratum] = {"n": len(sub), "variants": {}}
        base_lat = np.array([r["lat_ms"]["base"] for r in sub], dtype=np.float64)
        print(f"\n  [{stratum.upper()} stratum: n={len(sub)} roots | base lat mean={base_lat.mean()/1000:.2f}s p50={np.median(base_lat)/1000:.2f}s]", flush=True)
        for vname, _ in variants:
            if vname == "base":
                continue
            flips = np.array([int(r["choices"][vname] != r["choices"]["base"]) for r in sub], dtype=np.int32)
            deltas = np.array([
                (r["adj_wp"][r["choices"][vname]] - r["adj_wp"][r["choices"]["base"]]) if r["choices"][vname] != r["choices"]["base"] else 0.0
                for r in sub
            ], dtype=np.float64)
            vlat = np.array([r["lat_ms"][vname] for r in sub], dtype=np.float64)
            mean_bps = float(deltas.mean() * 1e4)
            ci_bps = float(1.96 * deltas.std(ddof=1) / np.sqrt(max(1, len(sub))) * 1e4) if len(sub) > 1 else 0.0
            cond_bps = float(deltas[flips == 1].mean() * 1e4) if int(flips.sum()) > 0 else 0.0
            spdup = float(base_lat.mean() / max(vlat.mean(), 1e-6))
            summary["strata"][stratum]["variants"][vname] = {
                "flip_pct": round(100.0 * float(flips.mean()), 2),
                "n_flips": int(flips.sum()),
                "delta_wp_bps": round(mean_bps, 2),
                "delta_wp_ci95_bps": round(ci_bps, 2),
                "cond_delta_bps": round(cond_bps, 2),
                "lat_mean_s": round(float(vlat.mean() / 1000.0), 3),
                "lat_p50_s": round(float(np.median(vlat) / 1000.0), 3),
                "speedup": round(spdup, 3),
            }
            print(
                f"    {vname:12s}: flip={100*flips.mean():5.1f}% ({int(flips.sum()):3d})  "
                f"dWP={mean_bps:+6.2f} ± {ci_bps:5.2f} bps (cond={cond_bps:+6.1f})  "
                f"lat={vlat.mean()/1000:5.2f}s (p50={np.median(vlat)/1000:5.2f}s, {spdup:.2f}x)",
                flush=True,
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "records": records}, out_p.open("w"), indent=2)
    print(f"\n[R11-Bank] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
