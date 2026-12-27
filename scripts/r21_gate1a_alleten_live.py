#!/usr/bin/env python3
"""Rung 21 Option 1A — Live Read-Only ALLETEN Ply 22 (bag == 7) End-to-End Check with Production NML2 Belief.

Compares matched real-time search (`R1=64, R2=128`, exact same `NML2` posterior & `det_seed`) across:
  1. `v1.5_prod`               : production AS-4L160 inner rollout policy
  2. `eg4_0ply_q8`             : Batched EG4 0-ply on Q11 top-8
  3. `eg4_1ply_q8`             : Batched EG4 1-ply (top-3 contenders) on Q11 top-8
  4. `eg4_1ply_as4_12`         : Batched EG4 1-ply (top-3 contenders) on AS4 top-12
  5. `eg4_1ply_as10_12`        : Batched EG4 1-ply (top-3 contenders) on AS10 top-12
  6. `c_fast_b500+eg4_as4_12`  : Option 2 fast C solver (bud=500, skip_prune, no_d0, small_tt) + EG4 fallback
  7. `c_fast_b500+eg4_as10_12` : Same with AS10 top-12 proposer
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

from zeroberry._lib import BOARD_DIM  # noqa: E402
from zeroberry.eg0_inner import BatchedEG0InnerEvaluator  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, build_bma_inferrer_from_cfg  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--eg4-ckpt", default="artifacts/tmp/r21_gate0_ckpts/eg0_as4_delta.pt")
    ap.add_argument("--r1", type=int, default=64)
    ap.add_argument("--r2", type=int, default=128)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="runs/r21-pre-endgame/alleten_ply22_live.json")
    args = ap.parse_args()

    dev = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    rel = load_release_defaults(args.weights_dir, preset="search")

    all_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p20 = all_lines[: next(i for i, l in enumerate(all_lines) if "O11 FUN" in l)]
    p22 = all_lines[: next(i for i, l in enumerate(all_lines) if "ALLETEN -EELLT" in l)]
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)

    with GameContext() as ctx:
        q_pol = NeuralQPolicy.from_checkpoint(
            rel["agent"], device=dev, use_bf16=True, compile_model=False,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=int(rel.get("coarse_q_k", 64)),
        )
        as10 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=int(rel["as_top_k"]), device=dev, use_bf16=True,
            rank_mode=str(rel["rank_mode"]), hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
            tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=4,
        )
        as4 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
            device=dev, use_bf16=True, rank_mode="wp",
            tta_transpose=False, compile_models=False, num_threads=4,
        )

        # Build exact production v1.5 NML2 posterior on Ply 20 -> Ply 22!
        neural_b = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=dev,
            observer_q_ckpt=rel["belief_observer_q"], compile_observer=False,
            use_bf16=True, num_samples=1,
            logit_scale=float(rel.get("belief_scale", 1.0)),
            defensive_eps=float(rel.get("belief_eps", 0.0)),
            max_bag=int(rel.get("belief_max_bag", 86)),
            min_bag=int(rel.get("belief_min_bag", 1)),
            num_threads=4, q_policy=q_pol,
        )
        bma_inf = build_bma_inferrer_from_cfg(ctx, q_pol, rel, default_particles=256, num_threads=4)
        bel_pol = ZeroPriorLaggedBMAPolicy(neural_b, bma_inf)
        rng = np.random.default_rng(20261227)

        with VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp:
            va.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number)
            obs_20, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vp.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number)
            vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            bel_pol.infer(obs_20, vp, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng)

            va.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number)
            obs_22, csr_22 = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vp.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number)
            vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            post_nml2 = bel_pol.infer(obs_22, vp, pub_22.prev_opp_board_tiles, pub_22.last_public_opp_move, int(pub_22.last_opp_score), pub_22.opp_hist_array, rng)
            assert post_nml2 is not None
            p_s = float(post_nml2.weights[post_nml2.opp_leaves[:, 19] > 0].sum())
            print(f"[ALLETEN Ply 22] Production v1.5 NML2 posterior: N={len(post_nml2.weights)} ESS={post_nml2.ess:.1f} P(S)={100*p_s:.1f}%", flush=True)

            base_cfg = SearchConfig(
                prop_k=int(rel["as_top_k"]), search_m=10,
                worlds_r1=args.r1, halve_m2=6, worlds_r2=args.r2,
                halve_m3=0, worlds_r3=0,
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", leaf_fast_single=True,
                rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14, hybrid_bag_thresh=0,
                late_worlds_cap=args.r1, late_include_stick=False, late_peg_v2=False,
                late_peg_all_legal=True, late_peg_prop_k=0,
                late_halve_m2=6, late_worlds_r2=args.r2,
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=10, late_prior_tau_wp=-1.0,
                late_rollout_as_k=4, prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=0.0, prune_wp_gap=0.15, adaptive_halve_z=2.0,
                eoc_stop_eps=0.0, late_eoc=False, eoc_prune_cands=False,
                use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256000,
                eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=8000,
                late_s1_eg_movegen_budget=2000, late_s1_eg_retry=False, late_eg_retry=True,
                late_eg_no_trunc_fw=True, bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True, bag1_m=8, bag1_eg_movegen_budget=2000,
                use_exact_bag2=True, bag2_m=8, bag2_eg_movegen_budget=2000,
                bag12_branch_and_bound=True, bag12_interval_bnb=False,
                num_threads=8, seed=20261227,
            )

            bt_a = obs_22.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
            bb_a = obs_22.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
            lo_a = int(csr_22.move_offsets[0])

            arms: list[tuple[str, dict[str, Any] | None]] = [
                ("v1.5_prod", None),
                ("eg4_0ply_q8", dict(mode="0ply", proposer="q", k_short=8, refine_top_r=3)),
                ("eg4_1ply_q8", dict(mode="1ply", proposer="q", k_short=8, refine_top_r=3)),
                ("eg4_1ply_as4_12", dict(mode="1ply", proposer="as4", k_short=12, refine_top_r=3)),
                ("eg4_1ply_as10_12", dict(mode="1ply", proposer="as", k_short=12, refine_top_r=3)),
                ("c_fast_b500+eg4_as4_12", dict(mode="c_fast_hybrid", proposer="as4", k_short=12, refine_top_r=3, c_budget=500)),
                ("c_fast_b500+eg4_as10_12", dict(mode="c_fast_hybrid", proposer="as", k_short=12, refine_top_r=3, c_budget=500)),
            ]

            print(f"\n=== Live Read-Only ALLETEN Ply 22 (NML2 belief, R1={args.r1}, R2={args.r2}) ===")
            print(f"{'Arm':<24} | {'Pick':<12} | {'sec':>5} | {'Top-4 Ranked Moves (WP%)'}")
            print("-" * 105)
            out: dict[str, Any] = {"r1": args.r1, "r2": args.r2, "nml2_ess": round(post_nml2.ess, 1), "arms": {}}
            for nm, eg_kw in arms:
                eg_ev = (
                    BatchedEG0InnerEvaluator(ctx, ROOT_DIR / args.eg4_ckpt, device=dev, num_threads=8, **eg_kw)
                    if eg_kw is not None
                    else None
                )
                pol = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=base_cfg, eg0_inner=eg_ev)
                det: dict[str, Any] = {}
                t0 = time.perf_counter()
                pick = int(pol.choose_move(va, obs_22, csr_22, det_seed=20261227, opp_posterior=post_nml2, skip_early_gap_exit=True, out_details=det))
                dt_s = time.perf_counter() - t0
                pick_siu = csr_move_to_siu(bt_a, bb_a, csr_22, lo_a + pick)
                s_locs = det.get("searched_locs", [])
                s_vals = det.get("final_post_val", [])
                top4 = []
                if len(s_locs) > 0 and len(s_vals) == len(s_locs):
                    ord_s = np.argsort(-np.asarray(s_vals, dtype=np.float64), kind="stable")
                    for idx_s in ord_s[:6]:
                        siu_c = csr_move_to_siu(bt_a, bb_a, csr_22, lo_a + int(s_locs[int(idx_s)]))
                        wp_c = float(s_vals[int(idx_s)])
                        top4.append({"siu": siu_c, "wp_pct": round(100.0 * wp_c, 2)})
                top_str = ", ".join(f"{x['siu']} {x['wp_pct']:.2f}%" for x in top4[:4])
                print(f"{nm:<24} | {pick_siu:<12} | {dt_s:5.1f} | {top_str}", flush=True)
                out["arms"][nm] = {"pick_siu": pick_siu, "elapsed_sec": round(dt_s, 2), "top5": top4}
                pol.close()
                if eg_ev is not None:
                    eg_ev.close()

        bel_pol.close(); as10.close(); as4.close()

    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
