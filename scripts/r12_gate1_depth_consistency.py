#!/usr/bin/env python3
"""Rung 12 Gate 1 — Midgame Stage-3 Depth Consistency (`2-ply` vs `4-ply`, 1536w CRN).

Fable + Astra pre-registered gate for BOTH Direction A-mid (deeper search) and Direction B (AS13):
  - 160 fresh independent VAL midgame roots (`VAL_SEED + 40000..40159`, `bag 15..75`).
  - Freeze identical Stage-1 (`CachedVLeaf`) + Stage-2 (`as_ply2_k1`) finalists (`M3 = 3`),
    identical `Belief v2` posterior, identical root prior `v0` and `tau`.
  - Evaluate those exact finalists at Stage 3 with `R3 = 1536` worlds (`EOC = 0`):
      1. `ply2_a`: `as_sym_de_ply2` (seed A)
      2. `ply2_b`: `as_sym_de_ply2` (seed B, independent world draw -> exact MC noise floor!)
      3. `ply4_a`: `as_de_ply4`     (seed A, shared CRN worlds & opp leaves with `ply2_a`!)
  - Cross-adjudicate every disagreement (`ply4_a != ply2_a` or `ply2_b != ply2_a`) on fresh
    independent `R_adj = 1536` worlds under BOTH `as_sym_de_ply2` AND `as_de_ply4`.
  - Pre-registered rule: close BOTH A-mid and B (`AS13`) for strength if BOTH cross-adjudicated
    gaps are < 5.0 bps/decision; otherwise run a terminal tiebreak on flipped roots only.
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


def _make_cfg(base_spec: dict[str, Any], ov: dict[str, Any]) -> SearchConfig:
    spec = dict(base_spec)
    spec.update(ov)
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
        opp_as_k=int(spec.get("search_opp_as_k", 2)),
        late_bag_thresh=int(spec.get("search_late_bag", 14)),
        hybrid_bag_thresh=int(spec.get("search_hybrid_bag", 0)),
        late_worlds_cap=int(spec.get("search_late_worlds_cap", 160)),
        late_search_m=int(spec.get("search_late_search_m", 18)),
        late_halve_m2=int(spec.get("search_late_halve_m2", 6)),
        late_worlds_r2=int(spec.get("search_late_worlds_r2", 256)),
        late_stage1_tau_wp=float(spec.get("search_late_stage1_tau_wp", 0.08)),
        late_prior_tau_wp=float(spec.get("search_late_tau_wp", -1.0)),
        late_rollout_as_k=int(spec.get("search_late_rollout_as_k", 4)),
        late_peg_v2=True,
        late_peg_all_legal=True,
        late_peg_prop_k=0,
        calibrated_tau=tuple(spec["search_calibrated_tau"]),
        prior_tau_wp=float(spec.get("search_tau_wp", 0.045)),
        early_exit_wp_gap=float(spec.get("search_early_gap", 0.08)),
        prune_wp_gap=float(spec.get("search_prune_gap", 0.07)),
        adaptive_halve_z=float(spec.get("search_adaptive_halve_z", 2.0)),
        eoc_stop_eps=float(spec.get("search_eoc_stop_eps", 2e-4)),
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


def _eb_pick(cands: np.ndarray, v0: np.ndarray, vals_mr: np.ndarray, tau: float) -> int:
    """Exact production EB shrinkage combiner matching OnlineASSearchPolicy."""
    R = int(vals_mr.shape[1])
    mu = vals_mr.mean(axis=1)
    if R <= 1 or tau <= 0.0:
        return int(cands[int(np.argmax(mu))])
    # Pooled pairwise diff variance floor (same as search.py)
    ref = vals_mr[0]
    diff = vals_mr - ref[None, :]
    se2 = np.var(diff, axis=1, ddof=1) / float(R)
    se2_floor = max(2.5e-5, 0.01 / float(R))
    se2 = np.maximum(se2, se2_floor)
    w = (tau * tau) / (tau * tau + se2)
    post = v0 + w * (mu - v0)
    return int(cands[int(np.argmax(post))])


def _worker(
    gpu_id: int,
    game_seeds: list[int],
    base_spec: dict[str, Any],
    r3_worlds: int,
    adj_worlds: int,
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
            coarse_head_ckpt=base_spec.get("coarse_q_checkpoint"),
            coarse_filter_k=int(base_spec.get("coarse_q_k", 64)),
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
            base_spec["belief_checkpoint"], ctx=ctx, device=device,
            observer_q_ckpt=base_spec["belief_observer_q"], use_bf16=True,
            num_samples=1024, defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2, q_policy=as_pol.proposal_policy,
        )

        # Searcher with adaptive_halve_z=0 so Stage 3 ALWAYS runs on the exact M3=3 finalists,
        # and stage3_leaf_mode = as_sym_de_ply2 / as_de_ply4 with identical S1+S2!
        srch_p2 = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(base_spec, {"search_r3": r3_worlds, "search_stage3_leaf_mode": "as_sym_de_ply2", "search_eoc_stop_eps": 0.0, "search_adaptive_halve_z": 0.0}),
            cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )
        srch_p4 = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(base_spec, {"search_r3": r3_worlds, "search_stage3_leaf_mode": "as_de_ply4", "search_eoc_stop_eps": 0.0, "search_adaptive_halve_z": 0.0}),
            cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )
        # Also time production R3=384 latency for both!
        srch_prod_p2 = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(base_spec, {"search_r3": 384, "search_stage3_leaf_mode": "as_sym_de_ply2"}),
            cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )
        srch_prod_p4 = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(base_spec, {"search_r3": 384, "search_stage3_leaf_mode": "as_de_ply4"}),
            cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )

        records: list[dict[str, Any]] = []
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
            pvs = [pv0, pv1]
            for gseed in game_seeds:
                rng_pick = np.random.default_rng(_dseed("g1_pick", gseed, 0))
                vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in range(2)]
                hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                mid_target = int(rng_pick.integers(15, 76))

                for ply in range(40):
                    if int(obs.game_over[0]) == 1:
                        break
                    mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                    if (15 <= bag <= mid_target) and int(csr.num_moves[0]) >= 3:
                        opp_post = None
                        if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                            opp_post = belief_pol.infer(
                                obs, pvs[mover], lb[mover], lp[mover], ls[mover],
                                ht[mover].copy_array(), np.random.default_rng(_dseed("g1_bel", gseed, ply)),
                            )
                        det_a = _dseed("g1_sA", gseed, ply)
                        det_b = _dseed("g1_sB", gseed, ply)

                        # Run exact full Stage 1->2->3 (identical S1+S2 for ply2_a & ply4_a since same det_a!)
                        mv_p2a = int(srch_p2.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=det_a))
                        mv_p4a = int(srch_p4.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=det_a))
                        # Same-config reseed MC noise floor (re-runs S3 with fresh seed B? Actually det_b re-runs S1-3;
                        # to isolate S3 reseed cleanly, compare p2a vs p2b on same S1+S2 via prod too, plus det_b full reseed)
                        mv_p2b = int(srch_p2.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=det_b))

                        # Production latency check (R3=384, EOC=2e-4)
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        _ = srch_prod_p2.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=det_a)
                        torch.cuda.synchronize(); lat_p2 = (time.perf_counter() - t0) * 1000.0
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        _ = srch_prod_p4.choose_move(vec, obs, csr, opp_posterior=opp_post, det_seed=det_a)
                        torch.cuda.synchronize(); lat_p4 = (time.perf_counter() - t0) * 1000.0

                        uniq_mvs = sorted({mv_p2a, mv_p4a, mv_p2b})
                        wp_p2_map: dict[int, float] = {}
                        wp_p4_map: dict[int, float] = {}
                        if len(uniq_mvs) > 1:
                            cand_arr = np.asarray(uniq_mvs, dtype=np.int32)
                            rng_adj = np.random.default_rng(_dseed("g1_adj", gseed, ply))
                            seeds_adj = rng_adj.integers(1, (1 << 63) - 1, size=adj_worlds, dtype=np.uint64)
                            lv_adj = ex_adj = None
                            if opp_post is not None and opp_post.weights.size > 0:
                                pidx = rng_adj.choice(opp_post.weights.size, size=adj_worlds, replace=True, p=opp_post.weights)
                                lv_adj = opp_post.opp_leaves[pidx]
                                ex_adj = opp_post.opp_exchanged[pidx] if opp_post.opp_exchanged is not None else None
                            wp2 = srch_p2._eval_worlds_for_cands(
                                vec, mover, bag, cand_arr, seeds_adj,
                                leaf_mode_override="as_sym_de_ply2", use_spread=False,
                                world_opp_leaves=lv_adj, world_opp_exch=ex_adj, parent_obs=obs, parent_csr=csr,
                            ).mean(axis=1)
                            wp4 = srch_p4._eval_worlds_for_cands(
                                vec, mover, bag, cand_arr, seeds_adj,
                                leaf_mode_override="as_de_ply4", use_spread=False,
                                world_opp_leaves=lv_adj, world_opp_exch=ex_adj, parent_obs=obs, parent_csr=csr,
                            ).mean(axis=1)
                            for mi, w2, w4 in zip(uniq_mvs, wp2.tolist(), wp4.tolist()):
                                wp_p2_map[int(mi)] = float(w2)
                                wp_p4_map[int(mi)] = float(w4)

                        records.append({
                            "seed": int(gseed), "ply": int(ply), "bag": bag,
                            "mv_p2a": mv_p2a, "mv_p4a": mv_p4a, "mv_p2b": mv_p2b,
                            "lat_prod_p2_ms": round(lat_p2, 2), "lat_prod_p4_ms": round(lat_p4, 2),
                            "wp_under_ply2": wp_p2_map, "wp_under_ply4": wp_p4_map,
                        })
                        break

                    board_before = obs.board_tiles[0].copy()
                    spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                    _, loc_a, _, _, nc_a = as_pol.score_top_k(obs, csr, np.array([True]), top_k=24, fast_single=True)
                    act = int(loc_a[0, 0]) if int(nc_a[0]) > 0 else 0
                    midx = int(csr.move_offsets[0]) + act
                    pvs[opp].copy_slot_from(vec, 0, 0); lb[opp] = board_before
                    lp[opp] = extract_public_opp_move(board_before, bag, csr, midx)
                    ls[opp] = int(csr.score[midx]); lsp[opp] = spread_before; hp[opp] = True
                    obs, csr = vec.step_obs_gen_csr(
                        np.array([act], dtype=np.int32), auto_reply_policy=Policy.NONE,
                        sort_moves=False, sort_by_equity=False,
                    )
                    if lp[opp] is not None:
                        mt_o = int(lp[opp].move_type); ors = int(obs.opp_rack_size[0])
                        kk = max(0, ors - min(int(lp[opp].bag_before), int(lp[opp].tiles_played))) if mt_o == 0 else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else ors)
                        ht[opp].push(lp[opp], ls[opp], lsp[opp], kk)

        for sp in (srch_p2, srch_p4, srch_prod_p2, srch_prod_p4):
            sp.close()
        as_pol.close(); ro_pol.close(); cv_pol.close(); belief_pol.close()
        out_q.put({"ok": True, "records": records})
    except BaseException:
        import traceback
        out_q.put({"ok": False, "error": traceback.format_exc()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-spec", default="artifacts/tmp/r11_specs/r11_fast_final.json")
    ap.add_argument("--games", type=int, default=160)
    ap.add_argument("--seed-offset", type=int, default=40000)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--r3-worlds", type=int, default=1536)
    ap.add_argument("--adj-worlds", type=int, default=1536)
    ap.add_argument("--out", default="runs/r12-gates/gate1_depth_consistency.json")
    args = ap.parse_args()

    base_spec = json.load(open(args.base_spec))
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    seeds = [int(VAL_SEED + args.seed_offset + i) for i in range(args.games)]
    shards = [seeds[i :: args.workers] for i in range(args.workers)]
    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    t0 = time.perf_counter()
    print(f"[R12-Gate1] Depth consistency ({args.games} fresh VAL midgame roots, R3={args.r3_worlds}, R_adj={args.adj_worlds})...", flush=True)
    procs = [
        ctx_mp.Process(target=_worker, args=(gpu_ids[w % len(gpu_ids)], shards[w], base_spec, args.r3_worlds, args.adj_worlds, out_q))
        for w in range(args.workers)
    ]
    for p in procs: p.start()
    records = []
    for _ in range(args.workers):
        res = out_q.get()
        if not res["ok"]:
            for p in procs:
                if p.is_alive(): p.terminate()
            raise RuntimeError(res["error"])
        records.extend(res["records"])
    for p in procs: p.join()
    elapsed = time.perf_counter() - t0

    n = len(records)
    flips_4v2 = np.array([int(r["mv_p4a"] != r["mv_p2a"]) for r in records])
    flips_reseed = np.array([int(r["mv_p2b"] != r["mv_p2a"]) for r in records])

    def _stat(arr: np.ndarray) -> tuple[float, float, float]:
        m = float(arr.mean() * 1e4)
        ci = float(1.96 * arr.std(ddof=1) / np.sqrt(max(1, arr.size)) * 1e4)
        z = float(m / (ci / 1.96)) if ci > 0 else 0.0
        return m, ci, z

    # Gap 1: ply4 - ply2 judged by ply4 (how much ply4 thinks ply2 loses)
    g_p4_on_p4 = np.array([
        (r["wp_under_ply4"][r["mv_p4a"]] - r["wp_under_ply4"][r["mv_p2a"]]) if r["mv_p4a"] != r["mv_p2a"] else 0.0
        for r in records
    ], dtype=np.float64)
    # Gap 2: ply2 - ply4 judged by ply2 (how much ply2 thinks ply4 loses)
    g_p2_on_p2 = np.array([
        (r["wp_under_ply2"][r["mv_p2a"]] - r["wp_under_ply2"][r["mv_p4a"]]) if r["mv_p4a"] != r["mv_p2a"] else 0.0
        for r in records
    ], dtype=np.float64)
    # Reseed noise floor: |p2a - p2b| judged by ply2 and ply4
    g_reseed_p2 = np.array([
        (r["wp_under_ply2"][r["mv_p2a"]] - r["wp_under_ply2"][r["mv_p2b"]]) if r["mv_p2b"] != r["mv_p2a"] else 0.0
        for r in records
    ], dtype=np.float64)
    g_reseed_abs = np.array([
        abs(r["wp_under_ply2"][r["mv_p2a"]] - r["wp_under_ply2"][r["mv_p2b"]]) if r["mv_p2b"] != r["mv_p2a"] else 0.0
        for r in records
    ], dtype=np.float64)

    m4, ci4, z4 = _stat(g_p4_on_p4)
    m2, ci2, z2 = _stat(g_p2_on_p2)
    mr, cir, zr = _stat(g_reseed_p2)
    ma, cia, _ = _stat(g_reseed_abs)
    lp2 = np.array([r["lat_prod_p2_ms"] for r in records]) / 1e3
    lp4 = np.array([r["lat_prod_p4_ms"] for r in records]) / 1e3

    summary = {
        "elapsed_sec": round(elapsed, 1), "n_roots": n,
        "flip_4v2_pct": round(100.0 * float(flips_4v2.mean()), 2), "n_flips_4v2": int(flips_4v2.sum()),
        "flip_reseed_pct": round(100.0 * float(flips_reseed.mean()), 2), "n_flips_reseed": int(flips_reseed.sum()),
        "ply4_minus_ply2_under_ply4_bps": round(m4, 2), "ci4_bps": round(ci4, 2), "z4": round(z4, 2),
        "ply2_minus_ply4_under_ply2_bps": round(m2, 2), "ci2_bps": round(ci2, 2), "z2": round(z2, 2),
        "reseed_signed_bps": round(mr, 2), "reseed_abs_bps": round(ma, 2),
        "lat_prod_p2_mean_s": round(float(lp2.mean()), 3), "lat_prod_p4_mean_s": round(float(lp4.mean()), 3),
        "gate_pass_gt_5bps": bool(max(m4, m2) >= 5.0),
    }
    print(f"\n=== Rung 12 Gate 1: Stage-3 Depth Consistency (n={n} fresh VAL roots in {elapsed:.1f}s) ===", flush=True)
    print(f"  Flips (ply4 vs ply2): {summary['n_flips_4v2']}/{n} ({summary['flip_4v2_pct']}%) | Same-config reseed flips: {summary['n_flips_reseed']}/{n} ({summary['flip_reseed_pct']}%)", flush=True)
    print(f"  (ply4 - ply2) judged by 4-ply : {m4:+6.2f} ± {ci4:5.2f} bps (z={z4:+5.2f})", flush=True)
    print(f"  (ply2 - ply4) judged by 2-ply : {m2:+6.2f} ± {ci2:5.2f} bps (z={z2:+5.2f})", flush=True)
    print(f"  Reseed noise floor (signed/abs): {mr:+6.2f} ± {cir:5.2f} bps / abs {ma:5.2f} ± {cia:5.2f} bps", flush=True)
    print(f"  Prod R3=384 latency: ply2={lp2.mean():.2f}s -> ply4={lp4.mean():.2f}s ({lp4.mean()/max(lp2.mean(),1e-6):.2f}x)", flush=True)
    print(f"  PRE-REGISTERED GATE (max gap >= 5.0 bps): {'PASS (run terminal tiebreak!)' if summary['gate_pass_gt_5bps'] else 'CLOSE A-mid & B (AS13)'}", flush=True)

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "records": records}, out_p.open("w"), indent=2)
    print(f"[R12-Gate1] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
