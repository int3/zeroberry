#!/usr/bin/env python3
"""Rung 19 Gate 0B — Full `search_both` Confirmation Across ALL 6 Contender Moves (R = 512 Paired CRN Worlds).

Reuses Mike's precomputed EXACT Ply 23 `OnlineASSearchPolicy` replies (`artifacts/tmp/r19_ply23_search_replies.npz`)
and runs full `OnlineASSearchPolicy` (with exact `bag == 1/2` solver!) for EVERY remaining `bag > 0` ply for BOTH
Nigel and Mike, plus 100% exact `bag == 0` alpha-beta (`eg_budget = 128,000`).

Evaluates ALL 6 contender moves:
  `B6.ALLEE`, `ex.EELLNT`, `ex.AEELLNT`, `ex.EELLT`, `ex.ELLT`, `8K.(YE)NTE`
across 4 belief regimes (`R = 512` paired CRN worlds each):
  1. `uniform`    — exact Ply 21 rack-given-E prior (zero rack inference)
  2. `v15_NML2`   — Zeroberry v1.5 Shtarkov NML2 posterior
  3. `search_G1`  — Gate 1 search-level observer Pure BMA posterior (WP softmax over all 1,201 racks!)
  4. `DUSTIER`    — Mike's true post-draw 7-tile rack from Word Cup 2025 R11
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

CAND_SIUS = (
    "B6.ALLEE",
    "ex.EELLNT",
    "ex.AEELLNT",
    "ex.EELLT",
    "ex.ELLT",
    "8K.(YE)NTE",
)
CAND_TO_BOARD_IDX = (0, 1, 1, 1, 1, 2)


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
                ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"], top_k=int(rel["as_top_k"]),
                device=device, use_bf16=True, rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as_ro = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=as_ens.proposal_policy,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
                device=device, use_bf16=True, rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=False, compile_models=False, num_threads=2,
            )
            cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
                rel["cached_vleaf_checkpoint"], ctx=ctx,
                base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
                device=device, use_bf16=True, num_threads=2,
            )
            s_cfg = SearchConfig(
                prop_k=int(rel["as_top_k"]), search_m=int(rel["search_m"]),
                worlds_r1=int(rel["search_r1"]), halve_m2=int(rel["search_halve_m2"]),
                worlds_r2=int(rel["search_r2"]), halve_m3=int(rel["search_halve_m3"]),
                worlds_r3=int(rel["search_r3"]), leaf_mode=str(rel["search_leaf_mode"]),
                stage1_leaf_mode=str(rel["search_stage1_leaf_mode"]),
                stage3_leaf_mode=str(rel["search_stage3_leaf_mode"]),
                leaf_fast_single=True, rollout_as_min_bag=3,
                opp_as_k=int(rel["search_opp_as_k"]), late_bag_thresh=14, hybrid_bag_thresh=0,
                late_worlds_cap=int(rel["search_late_worlds_cap"]), late_include_stick=False,
                late_peg_v2=True, late_peg_all_legal=True, late_peg_prop_k=0,
                late_halve_m2=int(rel["search_late_halve_m2"]),
                late_worlds_r2=int(rel["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=int(rel["search_late_search_m"]),
                late_prior_tau_wp=-1.0, late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
                prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=0.08, prune_wp_gap=0.07, adaptive_halve_z=2.0,
                eoc_stop_eps=0.0002, eoc_chunk_worlds=96, eoc_prune_cands=True,
                late_eoc=True, late_eoc_chunk_worlds=64, use_endgame_solver=True,
                eg_plies=15, eg_movegen_budget=256000, eg_close_fw_margin=20,
                eg_close_fw_exact_only=True, eg_margin=0, late_eg_solve=True, late_eg_max_bag=14,
                late_eg_movegen_budget=8000, late_s1_eg_movegen_budget=2000,
                late_s1_eg_retry=False, late_eg_retry=True, late_eg_no_trunc_fw=True,
                bag12_eg_no_trunc_fw=False, use_exact_bag1=True, bag1_m=48,
                bag1_eg_movegen_budget=32000, use_exact_bag2=True, bag2_m=28,
                bag2_eg_movegen_budget=32000, bag12_branch_and_bound=True,
                num_threads=12, seed=20261226 + gpu_id * 1013,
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
                    rack_m = task["rack_7"]    # [27] uint8
                    replies = task["replies"]  # [3] int32
                    row: dict[str, float] = {}

                    for ci, cname in enumerate(CAND_SIUS):
                        obs_s, csr_s = sim_v.fork_crn_opp_leave_csr(
                            root_v,
                            np.array([0], dtype=np.int32),
                            np.array([cand_mls[ci]], dtype=np.int32),
                            np.array([seed], dtype=np.uint64),
                            rack_m[None, :],
                            None,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        # Ply 23: Mike executes his EXACT precomputed OnlineASSearchPolicy reply!
                        act0 = int(replies[CAND_TO_BOARD_IDX[ci]])
                        obs_s, csr_s = sim_v.step_obs_gen_csr(
                            np.array([act0], dtype=np.int32), Policy.NONE,
                            sort_by_equity=False, sort_moves=False,
                        )
                        wp_val = 0.5
                        step_i = 1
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
                            act = int(search_pol.choose_move(
                                sim_v, obs_s, csr_s, det_seed=_det_seed(f"{regime}:{ci}", wi, step_i),
                            ))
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
                        row[cname] = wp_val
                    res_q.put(("ok", {"regime": regime, "wi": wi, "row": row}))

            search_pol.close(); cached_vleaf.close(); as_ro.close(); as_ens.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    t0 = time.perf_counter()
    weights_dir = "artifacts/weights/v1.5/nwl23"
    R = 512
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
        cand_mls = [siu_to_ml[s] for s in CAND_SIUS]

    pre = np.load(ROOT_DIR / "artifacts/tmp/r19_ply23_search_replies.npz", allow_pickle=True)
    racks_7 = pre["racks_7"]
    reply_mls = pre["reply_mls"]
    n_r7 = int(racks_7.shape[0])
    r7_map = {racks_7[i].tobytes(): i for i in range(n_r7)}

    npz19a = np.load(ROOT_DIR / "artifacts/tmp/r19_stage19a_ply22_searchM_table.npz", allow_pickle=True)
    leaves_6 = npz19a["leaves_6"]
    p0_leave = npz19a["p0_leave"]
    n_l6 = int(leaves_6.shape[0])
    T_mat = np.zeros((n_l6, n_r7), dtype=np.float64)
    T_mat[npz19a["T_rows"], npz19a["T_cols"]] = npz19a["T_probs"]

    # Build the 4 7-tile post-draw rack distributions cleanly!
    ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    p0_rackE = p0_leave / (leaves_6[:, ALPHA.index("E")].astype(np.float64) + 1.0)
    p0_rackE /= p0_rackE.sum()

    with gzip.open(ROOT_DIR / "artifacts/tmp/anatomy_alleten_v15_r16384_raw.json.gz", "rt") as f:
        raw_v15 = json.load(f)
    lv_map = {leaves_6[i].tobytes(): i for i in range(n_l6)}
    perm = np.array([lv_map[rack_str_to_counts(s).tobytes()] for s in raw_v15["belief"]["uniqLeaves"]], dtype=np.int64)
    p_v15_l6 = np.zeros(n_l6); p_v15_l6[perm] = np.asarray(raw_v15["belief"]["pV15"], dtype=np.float64); p_v15_l6 /= p_v15_l6.sum()

    # Load Gate 1 Search-Level Observer posterior (Pure BMA over WP softmax across all 1,201 racks!)
    g1 = json.loads((ROOT_DIR / "artifacts/tmp/r19_gate1_ply21_search_records.json").read_text())
    recs = g1["records"]
    betas_wp = [0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 80.0, 120.0, 200.0]
    log_p0 = np.log(np.maximum(p0_rackE, 1e-300))
    log_z = np.zeros(len(betas_wp))
    q_mods = np.zeros((len(betas_wp), n_l6))
    for bi, beta in enumerate(betas_wp):
        ll = np.zeros(n_l6)
        for mi, r in enumerate(recs):
            vf = 0.5 * (np.asarray(r["wp_a"]) + np.asarray(r["wp_b"]))
            z = beta * (vf - float(np.max(vf)))
            ll[mi] = float(z[0] - math.log(float(np.sum(np.exp(np.clip(z, -700.0, 0.0))))))
        lw = log_p0 + ll
        mmax = float(np.max(lw))
        w = np.exp(lw - mmax)
        log_z[bi] = mmax + math.log(float(w.sum()))
        q_mods[bi] = w / w.sum()
    w_bma = np.exp(log_z - float(np.max(log_z))); w_bma /= w_bma.sum()
    p_g1_l6 = w_bma @ q_mods; p_g1_l6 /= p_g1_l6.sum()

    idx_dustier = r7_map[rack_str_to_counts("DUSTIER").tobytes()]
    r7_dists = {
        "uniform": p0_rackE @ T_mat,
        "v15_NML2": p_v15_l6 @ T_mat,
        "search_G1_BMA": p_g1_l6 @ T_mat,
        "DUSTIER_oracle": np.eye(n_r7)[idx_dustier],
    }

    rng = np.random.default_rng(20261226)
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    regimes = tuple(r7_dists.keys())
    n_tasks = 0
    for r_i, reg in enumerate(regimes):
        p_r7 = r7_dists[reg]
        p_r7 = p_r7 / p_r7.sum()
        sampled_ri = rng.choice(n_r7, size=R, replace=True, p=p_r7)
        for wi in range(R):
            ri = int(sampled_ri[wi])
            task_q.put({
                "regime": reg,
                "wi": wi,
                "seed": 1500000 + r_i * 10000 + wi,
                "rack_7": racks_7[ri],
                "replies": reply_mls[ri],
            })
            n_tasks += 1
    n_workers = 16
    for _ in range(n_workers):
        task_q.put(None)

    print(f"[R19 Gate 0B] Full search_both confirmation: R={R} x {len(regimes)} regimes x {len(CAND_SIUS)} moves across {n_workers} workers...", flush=True)
    procs = []
    for wid in range(n_workers):
        pr = ctx_mp.Process(
            target=_worker,
            args=(wid % 8, weights_dir, pub.current_cgp, pub.turn_number, cand_mls, eg_budget, task_q, res_q),
        )
        pr.start()
        procs.append(pr)

    data = {reg: {c: np.zeros(R, dtype=np.float64) for c in CAND_SIUS} for reg in regimes}
    for done_i in range(1, n_tasks + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Gate 0B worker failed:\n{payload}")
        reg, wi, row = payload["regime"], payload["wi"], payload["row"]
        for c in CAND_SIUS:
            data[reg][c][wi] = row[c]
        if done_i % 256 == 0 or done_i == n_tasks:
            print(f"  done {done_i}/{n_tasks} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs:
        pr.join()

    summary: dict[str, Any] = {"R": R, "elapsed_sec": round(time.perf_counter() - t0, 1), "cand_sius": list(CAND_SIUS), "regimes": {}}
    print(f"\n=== R19 GATE 0B: FULL SEARCH_BOTH ALL 6 CONTENDERS (R={R} paired CRN worlds, {time.perf_counter()-t0:.1f}s) ===")
    for reg in regimes:
        means = {c: float(data[reg][c].mean()) for c in CAND_SIUS}
        ranked = sorted(CAND_SIUS, key=lambda c: -means[c])
        top1 = ranked[0]
        reg_out = {}
        print(f"\n--- Regime: {reg} (top1={top1}) ---")
        for c in ranked:
            diff_top1 = data[reg][c] - data[reg][top1]
            diff_allee = data[reg][c] - data[reg]["B6.ALLEE"]
            se_top1 = float(diff_top1.std(ddof=1) / math.sqrt(R))
            se_allee = float(diff_allee.std(ddof=1) / math.sqrt(R))
            reg_out[c] = {
                "wp_pct": round(100.0 * means[c], 2),
                "vs_top1_pct": round(100.0 * float(diff_top1.mean()), 2),
                "vs_top1_ci95": round(196.0 * se_top1, 2),
                "vs_allee_pct": round(100.0 * float(diff_allee.mean()), 2),
                "vs_allee_ci95": round(196.0 * se_allee, 2),
            }
            print(
                f"  {c:11s}: {100*means[c]:5.2f}% | vs_top1={100*diff_top1.mean():+5.2f}%±{196*se_top1:4.2f}% "
                f"| vs_ALLEE={100*diff_allee.mean():+5.2f}%±{196*se_allee:4.2f}%"
            )
        summary["regimes"][reg] = reg_out

    out_p = ROOT_DIR / "runs/r19-alleten-gto/gate0b_search_both_6moves.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
