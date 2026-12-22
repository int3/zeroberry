#!/usr/bin/env python3
"""Rung 12 Pre-Training Ceiling Diagnostic (Fable + Astra consensus).

Measures where actual Elo/WP headroom lives on 128 independent VAL games (1 midgame bag 15..75
root + 1 late bag 3..14 root per game) starting from our fast `R11-Fast` engine:
  1. `base`:          R11-Fast (A0 + overlap + A2 K=64 + C1 EOC 2.0 bps + B1 ok=2, lk=4)
  2. `ceil_s1_bypass`:Bypass Stage-1 CachedVLeaf pruning (pass all M=18 directly to Stage 2 -> exact S1 pruning regret!)
  3. `ceil_s2_symde`: Upgrade Stage-2 leaf from `as_ply2_k1` -> `as_sym_de_ply2` (Stage-2 leaf quality ceiling!)
  4. `ceil_4x_worlds`:4x search worlds (R2=1536, R3=1536, EOC=0; late R2=512 -> MC variance ceiling!)
  5. `ceil_true_rack`:True opponent rack particle (information upper bound vs Belief v2!)

Adjudicates every move flip against `base` on fresh independent CRN worlds using BOTH:
  - True hidden opponent rack (`true_wp`: exact non-circular Bayes-risk ground truth!)
  - Public Belief v2 posterior (`pub_wp`: public-information optimal value!)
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
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move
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


def _worker(
    gpu_id: int,
    game_seeds: list[int],
    base_spec: dict[str, Any],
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

        variants = [
            ("base", {}),
            ("ceil_s1_bypass", {"search_halve_m2": 18, "search_eoc_stop_eps": 0.0}),
            ("ceil_s2_symde", {"search_leaf_mode": "as_sym_de_ply2", "search_eoc_stop_eps": 0.0}),
            ("ceil_4x_worlds", {"search_r2": 1536, "search_r3": 1536, "search_late_worlds_r2": 512, "search_eoc_stop_eps": 0.0}),
            ("ceil_true_rack", {}),
        ]
        searchers = {
            vn: OnlineASSearchPolicy(ctx, as_pol, _make_cfg(base_spec, ov), cached_vleaf=cv_pol, rollout_as_policy=ro_pol)
            for vn, ov in variants
        }
        base_search = searchers["base"]

        records: list[dict[str, Any]] = []
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
            pvs = [pv0, pv1]
            for gseed in game_seeds:
                rng_pick = np.random.default_rng(_dseed("r12_pick", gseed, 0))
                vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in range(2)]
                hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                mid_target = int(rng_pick.integers(15, 76))
                late_target = int(rng_pick.integers(3, 15))
                did_mid = False; did_late = False

                for ply in range(42):
                    if int(obs.game_over[0]) == 1:
                        break
                    mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                    is_mid = (not did_mid) and (15 <= bag <= mid_target) and int(csr.num_moves[0]) >= 3
                    is_late = (not did_late) and (3 <= bag <= late_target) and int(csr.num_moves[0]) >= 3

                    if is_mid or is_late:
                        stratum = "mid" if is_mid else "late"
                        opp_post = None
                        if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                            opp_post = belief_pol.infer(
                                obs, pvs[mover], lb[mover], lp[mover], ls[mover],
                                ht[mover].copy_array(), np.random.default_rng(_dseed("r12_bel", gseed, ply)),
                            )
                        true_opp = vec.get_opp_racks()[0].copy()
                        true_post = RackPosterior(
                            opp_leaves=true_opp[None, :].astype(np.uint8),
                            opp_exchanged=None,
                            weights=np.array([1.0], dtype=np.float64),
                            prior_weights=np.array([1.0], dtype=np.float64),
                            regrets=np.array([0.0], dtype=np.float64),
                            ess=1.0,
                        )
                        det_s = _dseed("r12_srch", gseed, ply)
                        choices: dict[str, int] = {}
                        lat_ms: dict[str, float] = {}
                        v_order = list(searchers.keys())
                        rng_pick.shuffle(v_order)
                        for vn in v_order:
                            if stratum == "late" and vn in ("ceil_s1_bypass", "ceil_s2_symde"):
                                continue
                            sp = searchers[vn]
                            post_use = true_post if vn == "ceil_true_rack" else opp_post
                            torch.cuda.synchronize(); t0 = time.perf_counter()
                            mv = sp.choose_move(vec, obs, csr, opp_posterior=post_use, det_seed=det_s)
                            torch.cuda.synchronize()
                            lat_ms[vn] = (time.perf_counter() - t0) * 1000.0
                            choices[vn] = int(mv)
                        if stratum == "late":
                            for vn in ("ceil_s1_bypass", "ceil_s2_symde"):
                                choices[vn] = choices["base"]
                                lat_ms[vn] = lat_ms["base"]

                        uniq_mvs = sorted(set(choices.values()))
                        true_wp_map: dict[int, float] = {}
                        pub_wp_map: dict[int, float] = {}
                        if len(uniq_mvs) > 1:
                            R_adj = adj_r_mid if stratum == "mid" else adj_r_late
                            cand_arr = np.asarray(uniq_mvs, dtype=np.int32)
                            lmode = "as_sym_de_ply2" if stratum == "mid" else "late_terminal"
                            # 1) True-rack unbiased adjudication
                            rng_t = np.random.default_rng(_dseed("r12_adj_t", gseed, ply))
                            seeds_t = rng_t.integers(1, (1 << 63) - 1, size=R_adj, dtype=np.uint64)
                            lv_t = np.repeat(true_opp[None, :], R_adj, axis=0)
                            wp_t = base_search._eval_worlds_for_cands(
                                vec, mover, bag, cand_arr, seeds_t,
                                leaf_mode_override=lmode, use_spread=False,
                                world_opp_leaves=lv_t, parent_obs=obs, parent_csr=csr,
                            ).mean(axis=1)
                            for m_i, w_i in zip(uniq_mvs, wp_t.tolist()):
                                true_wp_map[int(m_i)] = float(w_i)
                            # 2) Public-posterior unbiased adjudication
                            rng_p = np.random.default_rng(_dseed("r12_adj_p", gseed, ply))
                            seeds_p = rng_p.integers(1, (1 << 63) - 1, size=R_adj, dtype=np.uint64)
                            lv_p = ex_p = None
                            if opp_post is not None and opp_post.weights.size > 0:
                                pidx = rng_p.choice(opp_post.weights.size, size=R_adj, replace=True, p=opp_post.weights)
                                lv_p = opp_post.opp_leaves[pidx]
                                ex_p = opp_post.opp_exchanged[pidx] if opp_post.opp_exchanged is not None else None
                            wp_p = base_search._eval_worlds_for_cands(
                                vec, mover, bag, cand_arr, seeds_p,
                                leaf_mode_override=lmode, use_spread=False,
                                world_opp_leaves=lv_p, world_opp_exch=ex_p, parent_obs=obs, parent_csr=csr,
                            ).mean(axis=1)
                            for m_i, w_i in zip(uniq_mvs, wp_p.tolist()):
                                pub_wp_map[int(m_i)] = float(w_i)

                        records.append({
                            "seed": int(gseed), "ply": int(ply), "bag": bag, "stratum": stratum,
                            "choices": choices, "lat_ms": lat_ms,
                            "true_wp": true_wp_map, "pub_wp": pub_wp_map,
                        })
                        if is_mid: did_mid = True
                        if is_late: did_late = True
                        if did_mid and did_late: break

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

        for sp in searchers.values(): sp.close()
        as_pol.close(); ro_pol.close(); cv_pol.close(); belief_pol.close()
        out_q.put({"ok": True, "records": records})
    except BaseException:
        import traceback
        out_q.put({"ok": False, "error": traceback.format_exc()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-spec", default="artifacts/tmp/r11_specs/r11_fast_final.json")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--seed-offset", type=int, default=35000)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--adj-r-mid", type=int, default=512)
    ap.add_argument("--adj-r-late", type=int, default=192)
    ap.add_argument("--out", default="runs/r12-ceiling-diagnostic/ceiling.json")
    args = ap.parse_args()

    base_spec = json.load(open(args.base_spec))
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_seeds = [int(VAL_SEED + args.seed_offset + i) for i in range(args.games)]
    shards = [all_seeds[i :: args.workers] for i in range(args.workers)]
    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    t0 = time.perf_counter()
    print(f"[R12-Ceil] Running 5 ceiling probes on {args.games} independent VAL games ({args.workers} workers on GPUs {gpu_ids})...", flush=True)
    procs = [
        ctx_mp.Process(target=_worker, args=(gpu_ids[w % len(gpu_ids)], shards[w], base_spec, args.adj_r_mid, args.adj_r_late, out_q))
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
    vnames = ["ceil_s1_bypass", "ceil_s2_symde", "ceil_4x_worlds", "ceil_true_rack"]
    summary: dict[str, Any] = {"elapsed_sec": round(elapsed, 1), "n_roots": len(records), "strata": {}}
    print(f"\n=== Rung 12 Ceiling Diagnostic ({len(records)} independent VAL roots in {elapsed:.1f}s) ===", flush=True)
    for stratum in ("mid", "late"):
        sub = [r for r in records if r["stratum"] == stratum]
        summary["strata"][stratum] = {"n": len(sub), "variants": {}}
        base_lat = np.array([r["lat_ms"]["base"] for r in sub], dtype=np.float64)
        print(f"\n  [{stratum.upper()}: n={len(sub)} roots | R11-Fast base lat mean={base_lat.mean()/1e3:.2f}s p50={np.median(base_lat)/1e3:.2f}s]", flush=True)
        for vn in vnames:
            flips = np.array([int(r["choices"][vn] != r["choices"]["base"]) for r in sub])
            dt_t = np.array([
                (r["true_wp"][r["choices"][vn]] - r["true_wp"][r["choices"]["base"]]) if r["choices"][vn] != r["choices"]["base"] else 0.0
                for r in sub
            ], dtype=np.float64)
            dt_p = np.array([
                (r["pub_wp"][r["choices"][vn]] - r["pub_wp"][r["choices"]["base"]]) if r["choices"][vn] != r["choices"]["base"] else 0.0
                for r in sub
            ], dtype=np.float64)
            vlat = np.array([r["lat_ms"][vn] for r in sub], dtype=np.float64)
            m_t = float(dt_t.mean() * 1e4); ci_t = float(1.96 * dt_t.std(ddof=1) / np.sqrt(max(1, len(sub))) * 1e4)
            m_p = float(dt_p.mean() * 1e4); ci_p = float(1.96 * dt_p.std(ddof=1) / np.sqrt(max(1, len(sub))) * 1e4)
            summary["strata"][stratum]["variants"][vn] = {
                "flip_pct": round(100.0 * float(flips.mean()), 2), "n_flips": int(flips.sum()),
                "true_dWP_bps": round(m_t, 2), "true_ci95_bps": round(ci_t, 2),
                "pub_dWP_bps": round(m_p, 2), "pub_ci95_bps": round(ci_p, 2),
                "lat_mean_s": round(float(vlat.mean() / 1e3), 3),
            }
            print(
                f"    {vn:15s}: flip={100*flips.mean():5.1f}% ({int(flips.sum()):3d})  "
                f"true_dWP={m_t:+6.2f} ± {ci_t:5.2f} bps  pub_dWP={m_p:+6.2f} ± {ci_p:5.2f} bps  "
                f"lat={vlat.mean()/1e3:5.2f}s",
                flush=True,
            )

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "records": records}, out_p.open("w"), indent=2)
    print(f"\n[R12-Ceil] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
