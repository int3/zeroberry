#!/usr/bin/env python3
"""Rung 19 Gate 0 (Fable's #1 Framing Challenge) — Continuation-Policy Robustness of d = V(B6.ALLEE) - V(exch).

Tests whether `B6.ALLEE` beating `ex.EELLNT` / `ex.EELLT` is an artifact of using static belief-free
`AS-10L` top-1 at Ply 23–24 instead of real search + exact `bag <= 2` solving!

Pre-registered direction hypotheses (Fable):
  - Upgrading Mike's Ply 23 reply (exact `bag==2` solver after `B6.ALLEE`, full search after `exch`):
    should hurt `B6.ALLEE` (pushing toward exchanges!).
  - Upgrading Nigel's Ply 24 reply (full `OnlineASSearchPolicy` + exact `bag<=2`, and separately
    draw-informed knowledge after an exchange where Nigel knows 6/7 of old bag tiles!):
    should help exchanges (pushing toward exchanges!).
  - Upgrading BOTH sides: net sign determines whether continuation policy is a first-order driver!

Evaluates `R = 256` paired CRN worlds across 3 regimes (`uniform`, `v15_NML2`, `bma_pure`) for
3 key moves (`B6.ALLEE`, `ex.EELLNT`, `ex.EELLT`) under 4 continuation arms:
  1. `static_both`:   Static 3x `AS-10L` top-1 for both sides on `bag > 0` (baseline harness)
  2. `search_mike`:   Real `OnlineASSearchPolicy` (with exact `bag==1/2`!) for Mike on `bag > 0`, static for Nigel
  3. `search_nigel`:  Static for Mike, real `OnlineASSearchPolicy` (with exact `bag==1/2`!) for Nigel on `bag > 0`
  4. `search_both`:   Real `OnlineASSearchPolicy` (with exact `bag==1/2`!) for BOTH sides on `bag > 0`
All arms solve `bag == 0` identically with 100% exact alpha-beta (`eg_budget = 128,000`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import (  # noqa: E402
    rack_str_to_counts,
    reconstruct_public_state,
    redact_gcg_to_public_payload,
)
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402

CANDS = ("B6.ALLEE", "ex.EELLNT", "ex.EELLT")
CONT_ARMS = ("static_both", "search_mike", "search_nigel", "search_both")


def _det_seed(tag: str, wi: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{wi}:{ply}".encode("ascii"), digest_size=8).digest()
    return max(1, int.from_bytes(h[:4], "little") & 0x7FFFFFFF)


def _worker(
    gpu_id: int,
    weights_dir: str,
    cgp: str,
    turn_num: int,
    cand_mls: list[int],
    eg_budget: int,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    try:
        rel = load_release_defaults(weights_dir, preset="search")
        with GameContext() as ctx:
            as_ens = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=int(rel["as_top_k"]),
                device=device,
                use_bf16=True,
                rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]),
                compile_models=False,
                num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as_static = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                proposal_policy=as_ens.proposal_policy,
                as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=8,
                device=device,
                use_bf16=True,
                rank_mode="wp",
                tta_transpose=False,
                compile_models=False,
                num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=64,
            )
            as_ro = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                proposal_policy=as_ens.proposal_policy,
                as_ckpt=rel["rollout_as_checkpoint"],
                top_k=int(rel["as_top_k"]),
                device=device,
                use_bf16=True,
                rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=False,
                compile_models=False,
                num_threads=2,
            )
            cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
                rel["cached_vleaf_checkpoint"],
                ctx=ctx,
                base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
                device=device,
                use_bf16=True,
                num_threads=2,
            )
            s_cfg = SearchConfig(
                prop_k=int(rel["as_top_k"]),
                search_m=int(rel["search_m"]),
                worlds_r1=int(rel["search_r1"]),
                halve_m2=int(rel["search_halve_m2"]),
                worlds_r2=int(rel["search_r2"]),
                halve_m3=int(rel["search_halve_m3"]),
                worlds_r3=int(rel["search_r3"]),
                leaf_mode=str(rel["search_leaf_mode"]),
                stage1_leaf_mode=str(rel["search_stage1_leaf_mode"]),
                stage3_leaf_mode=str(rel["search_stage3_leaf_mode"]),
                leaf_fast_single=True,
                rollout_as_min_bag=3,
                opp_as_k=int(rel["search_opp_as_k"]),
                late_bag_thresh=14,
                hybrid_bag_thresh=0,
                late_worlds_cap=int(rel["search_late_worlds_cap"]),
                late_include_stick=False,
                late_peg_v2=True,
                late_peg_all_legal=True,
                late_peg_prop_k=0,
                late_halve_m2=int(rel["search_late_halve_m2"]),
                late_worlds_r2=int(rel["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=int(rel["search_late_search_m"]),
                late_prior_tau_wp=-1.0,
                late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
                prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=0.08,
                prune_wp_gap=0.07,
                adaptive_halve_z=2.0,
                eoc_stop_eps=0.0002,
                eoc_chunk_worlds=96,
                eoc_prune_cands=True,
                late_eoc=True,
                late_eoc_chunk_worlds=64,
                use_endgame_solver=True,
                eg_plies=15,
                eg_movegen_budget=256000,
                eg_close_fw_margin=20,
                eg_close_fw_exact_only=True,
                eg_margin=0,
                late_eg_solve=True,
                late_eg_max_bag=14,
                late_eg_movegen_budget=8000,
                late_s1_eg_movegen_budget=2000,
                late_s1_eg_retry=False,
                late_eg_retry=True,
                late_eg_no_trunc_fw=True,
                bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True,
                bag1_m=48,
                bag1_eg_movegen_budget=32000,
                use_exact_bag2=True,
                bag2_m=28,
                bag2_eg_movegen_budget=32000,
                bag12_branch_and_bound=True,
                num_threads=12,
                seed=20261226 + gpu_id * 997,
            )
            search_pol = OnlineASSearchPolicy(
                ctx=ctx, as_policy=as_ens, cfg=s_cfg,
                cached_vleaf=cached_vleaf, rollout_as_policy=as_ro,
            )

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as root_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=12, include_diagnostics=False) as sim_v:
                root_v.load_cgp(cgp, slot=0, turn_number=turn_num)
                obs0, _ = root_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                root_mover = int(obs0.player_on_turn[0])

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    regime = task["regime"]
                    wi = int(task["wi"])
                    seed = int(task["seed"])
                    opp_lv = task["opp_leave"]  # [27] uint8
                    out_row: dict[str, dict[str, float]] = {}

                    for arm in CONT_ARMS:
                        use_search_mike = arm in ("search_mike", "search_both")
                        use_search_nigel = arm in ("search_nigel", "search_both")
                        out_row[arm] = {}
                        for ci, cname in enumerate(CANDS):
                            obs_s, csr_s = sim_v.fork_crn_opp_leave_csr(
                                root_v,
                                np.array([0], dtype=np.int32),
                                np.array([cand_mls[ci]], dtype=np.int32),
                                np.array([seed], dtype=np.uint64),
                                opp_lv[None, :],
                                None,
                                sort_by_equity=False,
                                sort_moves=False,
                            )
                            wp_val = 0.5
                            step_i = 0
                            while int(obs_s.game_over[0]) == 0 and step_i < 24:
                                if int(obs_s.bag_size[0]) == 0:
                                    eb_i, eb_sp, _eb_d, eb_st = sim_v.solve_endgame(
                                        env_mask=np.array([1], dtype=np.uint8),
                                        plies=0, movegen_budget=eg_budget, first_win=True, return_stats=True,
                                    )
                                    if int(eb_i[0]) >= 0 and bool(eb_st["is_exact"][0]):
                                        lead_m = int(obs_s.my_score[0]) - int(obs_s.opp_score[0])
                                        fin_m = lead_m + int(eb_sp[0])
                                        rsp = fin_m if int(obs_s.player_on_turn[0]) == root_mover else -fin_m
                                        wp_val = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                                        break
                                is_nigel = (int(obs_s.player_on_turn[0]) == root_mover)
                                do_search = use_search_nigel if is_nigel else use_search_mike
                                if do_search:
                                    act = int(search_pol.choose_move(
                                        sim_v, obs_s, csr_s, det_seed=_det_seed(f"{regime}:{arm}:{ci}", wi, step_i),
                                    ))
                                else:
                                    _, cl, _, _, _ = as_static.score_top_k(obs_s, csr_s, np.array([True]), top_k=8)
                                    act = int(cl[0, 0])
                                obs_s, csr_s = sim_v.step_obs_gen_csr(
                                    np.array([act], dtype=np.int32), Policy.NONE,
                                    sort_by_equity=False, sort_moves=False,
                                )
                                step_i += 1
                            else:
                                if int(obs_s.game_over[0]) != 0:
                                    sp = int(obs_s.my_score[0]) - int(obs_s.opp_score[0])
                                    rsp = sp if int(obs_s.player_on_turn[0]) == root_mover else -sp
                                    wp_val = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                            out_row[arm][cname] = wp_val

                    res_q.put(("ok", {"regime": regime, "wi": wi, "row": out_row}))

            search_pol.close(); cached_vleaf.close(); as_ro.close(); as_static.close(); as_ens.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    t0 = time.perf_counter()
    weights_dir = "artifacts/weights/v1.5/nwl23"
    R = 256
    eg_budget = 128000

    gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    stop_idx = next(i for i, ln in enumerate(gcg_lines) if "ALLETEN -EELLT" in ln)
    pub = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_idx]), "ALLETEN"), hist_len=12)

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        bt2 = obs.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
        bb2 = obs.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
        lo0, hi0 = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        siu_to_ml = {csr_move_to_siu(bt2, bb2, csr, lo0 + k): k for k in range(hi0 - lo0)}
        cand_mls = [siu_to_ml[s] for s in CANDS]

    # Reuse the EXACT first R=256 CRN worlds from anatomy_alleten_v15_r16384_raw.json.gz!
    with gzip.open(ROOT_DIR / "artifacts/tmp/anatomy_alleten_v15_r16384_raw.json.gz", "rt") as f:
        raw = json.load(f)

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    regimes = ("uniform", "v15", "bma_pure")
    n_tasks = 0
    for reg in regimes:
        seeds = raw["priors"][reg]["seeds"][:R]
        lvs = raw["priors"][reg]["oppLeaves"][:R]
        for wi in range(R):
            task_q.put({"regime": reg, "wi": wi, "seed": int(seeds[wi]), "opp_leave": rack_str_to_counts(lvs[wi])})
            n_tasks += 1
    n_workers = 16  # 2 per GPU x 12 C threads = 192 CPUs
    for _ in range(n_workers):
        task_q.put(None)

    print(f"[R19 Gate 0] Continuation-policy robustness: {R} paired worlds x 3 regimes x 4 arms x 3 moves across {n_workers} workers...", flush=True)
    procs = []
    for wid in range(n_workers):
        pr = ctx_mp.Process(
            target=_worker,
            args=(wid % 8, weights_dir, pub.current_cgp, pub.turn_number, cand_mls, eg_budget, task_q, res_q),
        )
        pr.start()
        procs.append(pr)

    data: dict[str, dict[str, dict[str, np.ndarray]]] = {
        reg: {arm: {c: np.zeros(R, dtype=np.float64) for c in CANDS} for arm in CONT_ARMS}
        for reg in regimes
    }
    for done_i in range(1, n_tasks + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Gate 0 worker failed:\n{payload}")
        reg, wi, row = payload["regime"], payload["wi"], payload["row"]
        for arm in CONT_ARMS:
            for c in CANDS:
                data[reg][arm][c][wi] = row[arm][c]
        if done_i % 128 == 0 or done_i == n_tasks:
            print(f"  done {done_i}/{n_tasks} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs:
        pr.join()

    summary: dict[str, Any] = {"R": R, "elapsed_sec": round(time.perf_counter() - t0, 1), "regimes": {}}
    print(f"\n=== R19 GATE 0: CONTINUATION ROBUSTNESS (R={R} paired CRN worlds, {time.perf_counter()-t0:.1f}s) ===")
    for reg in regimes:
        summary["regimes"][reg] = {}
        print(f"\n--- Regime: {reg} ---")
        base_d_nt = data[reg]["static_both"]["B6.ALLEE"] - data[reg]["static_both"]["ex.EELLNT"]
        base_d_t = data[reg]["static_both"]["B6.ALLEE"] - data[reg]["static_both"]["ex.EELLT"]
        for arm in CONT_ARMS:
            w_al = data[reg][arm]["B6.ALLEE"]
            w_nt = data[reg][arm]["ex.EELLNT"]
            w_t = data[reg][arm]["ex.EELLT"]
            d_nt = w_al - w_nt
            d_t = w_al - w_t
            dd_nt = d_nt - base_d_nt
            dd_t = d_t - base_d_t
            se_nt = float(d_nt.std(ddof=1) / math.sqrt(R))
            se_dd_nt = float(dd_nt.std(ddof=1) / math.sqrt(R))
            se_t = float(d_t.std(ddof=1) / math.sqrt(R))
            se_dd_t = float(dd_t.std(ddof=1) / math.sqrt(R))
            summary["regimes"][reg][arm] = {
                "allee_pct": round(100*float(w_al.mean()), 2),
                "eellnt_pct": round(100*float(w_nt.mean()), 2),
                "eellt_pct": round(100*float(w_t.mean()), 2),
                "d_allee_minus_eellnt_pct": round(100*float(d_nt.mean()), 2),
                "d_allee_minus_eellnt_ci95": round(196*se_nt, 2),
                "shift_vs_static_eellnt_pct": round(100*float(dd_nt.mean()), 2),
                "shift_vs_static_eellnt_ci95": round(196*se_dd_nt, 2),
                "d_allee_minus_eellt_pct": round(100*float(d_t.mean()), 2),
                "d_allee_minus_eellt_ci95": round(196*se_t, 2),
                "shift_vs_static_eellt_pct": round(100*float(dd_t.mean()), 2),
                "shift_vs_static_eellt_ci95": round(196*se_dd_t, 2),
            }
            print(
                f"  {arm:13s} | ALLEE={100*w_al.mean():5.2f}% EELLNT={100*w_nt.mean():5.2f}% EELLT={100*w_t.mean():5.2f}% "
                f"| ALLEE-EELLNT={100*d_nt.mean():+5.2f}%±{196*se_nt:4.2f}% (shift={100*dd_nt.mean():+5.2f}%±{196*se_dd_nt:4.2f}%) "
                f"| ALLEE-EELLT={100*d_t.mean():+5.2f}%±{196*se_t:4.2f}% (shift={100*dd_t.mean():+5.2f}%±{196*se_dd_t:4.2f}%)"
            )

    out_p = ROOT_DIR / "runs/r19-alleten-gto/gate0_continuation_robustness.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
