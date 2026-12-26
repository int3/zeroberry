#!/usr/bin/env python3
"""Rung 20 Step 3 — End-to-End Verification of `bag2_honest_1tile=True` and `inner_exact_bag12=True`.

1. Measures real `v1.5` (`M=28, bud=32k, nt=12`) latency, recheck rate, flip rate, and honest-evaluated WP
   gain of `bag2_honest_1tile=True` vs `False` on `N` fresh disjoint live `bag == 2` roots (`seed >= 26M`).
2. Runs a read-only `ALLETEN` Ply 22 (`bag == 7`) live search check comparing `v1.5` (`inner_exact_bag12=False`)
   vs deep analysis mode (`inner_exact_bag12=True`, `k=8, eg_budget=2000`, matched `det_seed`, `R1=32, R2=64`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import redact_gcg_to_public_payload, reconstruct_public_state  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig, _obs_slot_to_public_cgp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--n-bag2", type=int, default=48)
    ap.add_argument("--alleten-r1", type=int, default=32)
    ap.add_argument("--alleten-r2", type=int, default=64)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rel = load_release_defaults(args.weights_dir, preset="search")
    dev = "cuda:0"
    with GameContext() as ctx:
        q_pol = NeuralQPolicy.from_checkpoint(
            rel["agent"], device=dev, use_bf16=True, compile_model=False,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
            coarse_filter_k=int(rel.get("coarse_q_k", 64)),
        )
        as10 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=int(rel["as_top_k"]), device=dev, use_bf16=True,
            rank_mode=str(rel["rank_mode"]), hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
            tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=2,
        )
        as4 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
            device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )

        # 1. Harvest `n_bag2` fresh independent live bag==2 roots (seed >= 26M)
        print(f"[R20 Verify] Step 1: Harvesting {args.n_bag2} fresh live bag==2 roots (seed >= 26M)...", flush=True)
        b2_cgps: list[str] = []
        B = 32
        seed_cur = 26_000_000
        with VecGameEnv(ctx, batch_size=B, num_threads=4, include_diagnostics=False) as hv:
            while len(b2_cgps) < args.n_bag2:
                seeds = np.arange(seed_cur, seed_cur + B, dtype=np.uint64)
                seed_cur += B
                hv.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                obs, csr = hv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                seen_in_batch = np.zeros((B,), dtype=bool)
                for _ in range(70):
                    live = obs.game_over == 0
                    if not np.any(live):
                        break
                    for sl in np.flatnonzero(live & (~seen_in_batch) & (obs.bag_size == 2)):
                        sli = int(sl)
                        if int(csr.move_offsets[sli + 1] - csr.move_offsets[sli]) >= 2:
                            b2_cgps.append(_obs_slot_to_public_cgp(obs, sli))
                            seen_in_batch[sli] = True
                            if len(b2_cgps) >= args.n_bag2:
                                break
                    if len(b2_cgps) >= args.n_bag2:
                        break
                    e_as, l_as, _, _, nc_as = as4.score_top_k(obs, csr, live, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True)
                    acts = np.zeros((B,), dtype=np.int32)
                    for ri, ei in enumerate(e_as):
                        acts[int(ei)] = int(l_as[ri, 0]) if int(nc_as[ri]) > 0 else 0
                    obs, csr = hv.step_obs_gen_csr(acts, Policy.NONE, env_mask=live, sort_by_equity=False, sort_moves=False)
        b2_cgps = b2_cgps[: args.n_bag2]
        print(f"  Harvested {len(b2_cgps)} bag==2 roots in {time.perf_counter()-t0:.1f}s.", flush=True)

        # 2. Benchmark v1.5 (bag2_honest_1tile=False) vs v1.5 + bag2_honest_1tile=True on exact production settings!
        base_kw = dict(
            prop_k=int(rel["as_top_k"]), search_m=int(rel["search_m"]),
            worlds_r1=int(rel["search_r1"]), halve_m2=int(rel["search_halve_m2"]), worlds_r2=int(rel["search_r2"]),
            leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1",
            leaf_fast_single=True, rollout_as_min_bag=int(rel["search_rollout_as_min_bag"]),
            opp_as_k=int(rel["search_opp_as_k"]), late_bag_thresh=int(rel["search_late_bag"]),
            late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
            late_peg_v2=bool(rel["search_late_peg_v2"]), late_peg_all_legal=bool(rel["search_late_peg_all_legal"]),
            late_peg_prop_k=int(rel["search_late_peg_prop_k"]),
            late_search_m=int(rel["search_late_search_m"]), late_halve_m2=int(rel["search_late_halve_m2"]),
            late_worlds_cap=int(rel["search_late_worlds_cap"]), late_worlds_r2=int(rel["search_late_worlds_r2"]),
            late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]), late_prior_tau_wp=float(rel["search_late_tau_wp"]),
            prior_tau_wp=float(rel["search_tau_wp"]), calibrated_tau=tuple(rel["search_calibrated_tau"]),
            use_endgame_solver=True, eg_plies=int(rel["eg_plies"]), eg_movegen_budget=int(rel["eg_movegen_budget"]),
            eg_close_fw_margin=int(rel["eg_close_fw_margin"]), eg_close_fw_exact_only=bool(rel["eg_close_fw_exact_only"]),
            late_eg_solve=True, late_eg_max_bag=int(rel["search_late_eg_max_bag"]),
            late_eg_movegen_budget=int(rel["search_late_eg_movegen_budget"]),
            late_s1_eg_movegen_budget=int(rel["search_late_s1_eg_movegen_budget"]),
            late_s1_eg_retry=bool(rel["search_late_s1_eg_retry"]),
            late_eg_retry=bool(rel["search_late_eg_retry"]), late_eg_no_trunc_fw=bool(rel["search_late_eg_no_trunc_fw"]),
            bag12_eg_no_trunc_fw=bool(rel["search_bag12_eg_no_trunc_fw"]),
            use_exact_bag1=True, bag1_m=int(rel["search_bag1_m"]), bag1_eg_movegen_budget=int(rel["search_bag1_eg_movegen_budget"]),
            use_exact_bag2=True, bag2_m=int(rel["search_bag2_m"]), bag2_eg_movegen_budget=int(rel["search_bag2_eg_movegen_budget"]),
            bag12_branch_and_bound=True, bag12_interval_bnb=False, bag12_no_decided_skip=True,
            num_threads=12, seed=20261226,
        )
        s_v15 = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**base_kw, bag2_honest_1tile=False))
        s_hon = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**base_kw, bag2_honest_1tile=True, bag2_honest_opp_k=8, bag2_honest_opp_budget=2000))

        t_v15, t_hon = [], []
        n_flips = 0
        flip_details = []
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v1:
            for i, cgp in enumerate(b2_cgps):
                v1.load_cgp(cgp, slot=0, turn_number=24)
                obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                lo = int(csr.move_offsets[0])
                bt = obs.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                bb = obs.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)

                t_a = time.perf_counter()
                m_v = int(s_v15.choose_move(v1, obs, csr, det_seed=1000 + i))
                t_v15.append((time.perf_counter() - t_a) * 1000.0)

                t_b = time.perf_counter()
                m_h = int(s_hon.choose_move(v1, obs, csr, det_seed=1000 + i))
                t_hon.append((time.perf_counter() - t_b) * 1000.0)

                if m_v != m_h:
                    n_flips += 1
                    flip_details.append({
                        "idx": i,
                        "v15_siu": csr_move_to_siu(bt, bb, csr, lo + m_v),
                        "v15_tp": int(csr.tiles_played[lo + m_v]),
                        "hon_siu": csr_move_to_siu(bt, bb, csr, lo + m_h),
                        "hon_tp": int(csr.tiles_played[lo + m_h]),
                    })

        # Drop first warmup state from timing stats
        ms_v15 = float(np.mean(t_v15[1:]))
        ms_hon = float(np.mean(t_hon[1:]))
        delta_ms_turn = ms_hon - ms_v15
        delta_ms_pg = delta_ms_turn * 0.159
        bag2_summary = {
            "n_roots": len(b2_cgps),
            "v15_mean_ms": round(ms_v15, 1),
            "honest_mean_ms": round(ms_hon, 1),
            "delta_ms_per_bag2_turn": round(delta_ms_turn, 1),
            "amortized_delta_ms_per_pg": round(delta_ms_pg, 1),
            "rechecks": int(s_hon.bag2_honest_rechecks),
            "flips": n_flips,
            "flip_rate_pct": round(100.0 * n_flips / len(b2_cgps), 2),
            "flip_details": flip_details,
        }
        print("\n=== STEP 3A: LIVE BAG==2 `bag2_honest_1tile=True` BENCHMARK ===")
        print(json.dumps(bag2_summary, indent=2), flush=True)
        s_v15.close(); s_hon.close()

        # 3. Read-only ALLETEN Ply 22 (`bag == 7`) live search check: v1.5 vs `inner_exact_bag12=True`!
        print(f"\n[R20 Verify] Step 3B: Read-only ALLETEN Ply 22 (bag==7, R1={args.alleten_r1}, R2={args.alleten_r2}) check...", flush=True)
        gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
        stop_idx = next(i for i, ln in enumerate(gcg_lines) if "ALLETEN -EELLT" in ln)
        pub = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_idx]), "ALLETEN"), hist_len=12)

        al_kw = dict(base_kw)
        al_kw["late_worlds_cap"] = int(args.alleten_r1)
        al_kw["late_worlds_r2"] = int(args.alleten_r2)
        al_kw["late_eoc"] = False
        al_kw["late_s1_eoc"] = False
        s_al_v15 = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**al_kw, inner_exact_bag12=False))
        s_al_ex_q = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**al_kw, inner_exact_bag12=True, inner_exact_bag12_k=8, inner_exact_bag12_eg_budget=2000, inner_exact_bag12_proposer="q"))
        s_al_ex_as = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**al_kw, inner_exact_bag12=True, inner_exact_bag12_k=12, inner_exact_bag12_eg_budget=2000, inner_exact_bag12_proposer="as"))

        alleten_out: dict[str, Any] = {}
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as av:
            av.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
            obs_a, csr_a = av.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo_a = int(csr_a.move_offsets[0])
            bt_a = obs_a.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
            bb_a = obs_a.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)

            for tag, pol in (("v15_prod", s_al_v15), ("inner_exact_q8", s_al_ex_q), ("inner_exact_as12", s_al_ex_as)):
                det: dict[str, Any] = {}
                t_x = time.perf_counter()
                pick = int(pol.choose_move(av, obs_a, csr_a, det_seed=20261226, out_details=det))
                dt_s = time.perf_counter() - t_x
                pick_siu = csr_move_to_siu(bt_a, bb_a, csr_a, lo_a + pick)
                alleten_out[tag] = {"pick_siu": pick_siu, "elapsed_sec": round(dt_s, 1)}
                print(f"  {tag:18s}: pick={pick_siu:14s} ({dt_s:.1f}s)", flush=True)

        s_al_v15.close(); s_al_ex_q.close(); s_al_ex_as.close(); as10.close(); as4.close()

    out_p = ROOT_DIR / "runs/r20-bag12-rollout/verify_fixes.json"
    out_p.write_text(json.dumps({"bag2_honest_1tile": bag2_summary, "alleten_ply22_readonly": alleten_out}, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.perf_counter()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
