#!/usr/bin/env python3
"""Rung 20 Gate 0a (Part 2) — Exact Inner bag 1/2 WP-Regret Census & Exhaustive All-Legal Audit.

Consumes `artifacts/tmp/r20_gate0a_harvest.json.gz` (fresh disjoint VAL v1.5 vs v1.5 games) and:
  1. Draws an exact uniform-over-visits sample of `N_STATES` (default 2,400) inner `bag ∈ {1, 2}` public info-sets
     (preserving per-worker proportional visit counts and original VAL `pair_idx` clustering).
  2. On EVERY state, evaluates ALL neural arms (proposal x scorer factorial + GPU latency):
       - `prod`:              CoarseQ(K=64) -> Q11-S top-4  -> AS-4L160  (exact v1.5 rollout policy!)
       - `coarseQ_K{8,16,32}_AS4`
       - `fullQ_K{4,8,16,32}_AS4`
       - `all_legal_AS4`
       - `fullQ_K{4,8,16}_AS10`
       - `all_legal_AS10`
  3. Solves the exact `bag == 1` / `bag == 2` reference (`bag1_m=48 / bag2_m=28` UNION all distinct arm picks!)
     using certified BnB to find exact `V*(s)`, then evaluates the tiny union `U_arms` of all distinct arm picks
     with **UNPRUNED** exact enumeration (`bag12_branch_and_bound=False`, `_exact_bnb_pruning=False`) so EVERY arm
     receives 100.00% EXACT `V_exact(a_arm)` (zero BnB upper-bound bias!) and exact proposal vs rerank regret!
  4. Runs an **independent exhaustive ALL-LEGAL audit** (`M = ALL LEGAL MOVES`, zero AS-10L shortlist!) on
     `300` uniformly sampled states (`200` bag==2 + `100` bag==1) to measure uncensored truncation regret of
     `bag1_m=48` and `bag2_m=28` (Astra Gate 0B / Fable all-legal check).
  5. Reports pair-clustered 95% CIs across all strata (`bag==1`, `bag==2`, `rb3..7`, `rb8..14`, `own`, `opp`).
"""

from __future__ import annotations

import argparse
import gzip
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

from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402

ARM_NAMES = (
    "prod_coarseQ_K4_AS4",
    "coarseQ_K8_AS4",
    "coarseQ_K16_AS4",
    "coarseQ_K32_AS4",
    "fullQ_K4_AS4",
    "fullQ_K8_AS4",
    "fullQ_K16_AS4",
    "fullQ_K32_AS4",
    "all_legal_AS4",
    "fullQ_K4_AS10",
    "fullQ_K8_AS10",
    "fullQ_K16_AS10",
    "all_legal_AS10",
)


def _eval_unpruned_exact(
    srch_unpruned: OnlineASSearchPolicy,
    vec: VecGameEnv,
    obs: Any,
    csr: Any,
    bag_sz: int,
    cand_locals: np.ndarray,
) -> dict[int, float]:
    """Compute 100.00% unpruned exact bag 1/2 WP for every move in `cand_locals`."""
    M = int(cand_locals.size)
    if M == 0:
        return {}
    dummy_wp = np.full((M,), 0.5, dtype=np.float32)
    dummy_sp = np.zeros((M,), dtype=np.float32)
    out: dict[str, Any] = {}
    if bag_sz == 1:
        srch_unpruned._solve_bag1_exact(
            vec, obs, int(obs.player_on_turn[0]), cand_locals, dummy_wp, dummy_sp,
            out_exact_wp=out, all_legal=False, cand0_first=False,
        )
    else:
        srch_unpruned._solve_bag2_exact(
            vec, obs, csr, int(obs.player_on_turn[0]), cand_locals, dummy_wp, dummy_sp,
            out_exact_wp=out, all_legal=False, cand0_first=False,
        )
    cl_out = out["cand_locals"]
    wp_out = out["exact_wp"]
    return {int(cl_out[i]): float(wp_out[i]) for i in range(len(cl_out))}


def _worker(
    gpu_id: int,
    weights_dir: str,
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
            q_pol = NeuralQPolicy.from_checkpoint(
                rel["agent"], device=device, use_bf16=True, compile_model=False,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as10 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=512, device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["rollout_as_checkpoint"],
                top_k=512, device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )

            base_cfg_kwargs = dict(
                prop_k=24, search_m=18, worlds_r1=160, halve_m2=6, worlds_r2=256,
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", leaf_fast_single=True,
                rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14, late_rollout_as_k=4,
                use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256000,
                eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=8000,
                late_eg_retry=True, late_eg_no_trunc_fw=True, bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True, bag1_m=48, bag1_eg_movegen_budget=32000,
                use_exact_bag2=True, bag2_m=28, bag2_eg_movegen_budget=32000,
                bag12_no_decided_skip=True, num_threads=12, seed=20261226 + gpu_id * 1021,
            )
            srch_bnb = OnlineASSearchPolicy(
                ctx=ctx, as_policy=as10, rollout_as_policy=as4,
                cfg=SearchConfig(**base_cfg_kwargs, bag12_branch_and_bound=True),
            )
            srch_unpruned = OnlineASSearchPolicy(
                ctx=ctx, as_policy=as10, rollout_as_policy=as4,
                cfg=SearchConfig(**base_cfg_kwargs, bag12_branch_and_bound=False),
            )
            srch_unpruned._exact_bnb_pruning = False

            live1 = np.array([True], dtype=np.bool_)
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec:
                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    sid = int(task["sid"])
                    cgp = str(task["cgp"])
                    do_all_legal_audit = bool(task["do_all_legal_audit"])

                    vec.load_cgp(cgp, slot=0, turn_number=20)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    bag_sz = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_leg = hi - lo
                    if bag_sz not in (1, 2) or n_leg <= 1:
                        res_q.put(("ok", {"sid": sid, "skip": True}))
                        continue

                    # 1. Score ALL legal moves with Q11-S (full & coarse-filtered), AS-4L160, and AS-10L + time!
                    with torch.inference_mode():
                        t0 = time.perf_counter()
                        _, q_wp_c, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                            obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=True
                        )
                        q_wp_coarse = q_wp_c[:n_leg].cpu().numpy().astype(np.float64)
                        t_q_coarse = (time.perf_counter() - t0) * 1000.0

                        t0 = time.perf_counter()
                        _, q_wp_f, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                            obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False
                        )
                        q_wp_full = q_wp_f[:n_leg].cpu().numpy().astype(np.float64)
                        t_q_full = (time.perf_counter() - t0) * 1000.0

                    ord_qc = np.argsort(-q_wp_coarse)
                    ord_qf = np.argsort(-q_wp_full)

                    # Full all-legal AS-4L160 and AS-10L scores (fast on batch=1)
                    t0 = time.perf_counter()
                    _, cl_a4, wp_a4, sp_a4, nc_a4 = as4.score_top_k(
                        obs, csr, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False
                    )
                    t_all_as4 = (time.perf_counter() - t0) * 1000.0
                    n4 = int(nc_a4[0])
                    as4_wp_by_ml = np.full((n_leg,), -1e9, dtype=np.float64)
                    for k_i in range(n4):
                        as4_wp_by_ml[int(cl_a4[0, k_i])] = float(wp_a4[0, k_i])

                    t0 = time.perf_counter()
                    _, cl_a10, wp_a10, sp_a10, nc_a10 = as10.score_top_k(
                        obs, csr, live1, top_k=n_leg, fast_single=False, use_coarse_filter=False
                    )
                    t_all_as10 = (time.perf_counter() - t0) * 1000.0
                    n10 = int(nc_a10[0])
                    as10_wp_by_ml = np.full((n_leg,), -1e9, dtype=np.float64)
                    as10_sp_by_ml = np.zeros((n_leg,), dtype=np.float64)
                    for k_i in range(n10):
                        ml = int(cl_a10[0, k_i])
                        as10_wp_by_ml[ml] = float(wp_a10[0, k_i])
                        as10_sp_by_ml[ml] = float(sp_a10[0, k_i])

                    # Also time exact production top-4 AS-4L160 call
                    t0 = time.perf_counter()
                    as4.score_top_k(obs, csr, live1, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True)
                    t_prod_ms = (time.perf_counter() - t0) * 1000.0

                    # Extract exact pick for every neural arm
                    def _pick_from(cands: np.ndarray, scores: np.ndarray) -> int:
                        return int(cands[int(np.argmax(scores[cands]))])

                    picks: dict[str, int] = {
                        "prod_coarseQ_K4_AS4": _pick_from(ord_qc[:min(4, n_leg)], as4_wp_by_ml),
                        "coarseQ_K8_AS4": _pick_from(ord_qc[:min(8, n_leg)], as4_wp_by_ml),
                        "coarseQ_K16_AS4": _pick_from(ord_qc[:min(16, n_leg)], as4_wp_by_ml),
                        "coarseQ_K32_AS4": _pick_from(ord_qc[:min(32, n_leg)], as4_wp_by_ml),
                        "fullQ_K4_AS4": _pick_from(ord_qf[:min(4, n_leg)], as4_wp_by_ml),
                        "fullQ_K8_AS4": _pick_from(ord_qf[:min(8, n_leg)], as4_wp_by_ml),
                        "fullQ_K16_AS4": _pick_from(ord_qf[:min(16, n_leg)], as4_wp_by_ml),
                        "fullQ_K32_AS4": _pick_from(ord_qf[:min(32, n_leg)], as4_wp_by_ml),
                        "all_legal_AS4": int(cl_a4[0, 0]),
                        "fullQ_K4_AS10": _pick_from(ord_qf[:min(4, n_leg)], as10_wp_by_ml),
                        "fullQ_K8_AS10": _pick_from(ord_qf[:min(8, n_leg)], as10_wp_by_ml),
                        "fullQ_K16_AS10": _pick_from(ord_qf[:min(16, n_leg)], as10_wp_by_ml),
                        "all_legal_AS10": int(cl_a10[0, 0]),
                    }

                    # 2. Exact bag 1/2 reference solver over production shortlist (bag1_m=48 / bag2_m=28) UNION all arm picks
                    m_short = 48 if bag_sz == 1 else 28
                    short_mls = [int(cl_a10[0, k]) for k in range(min(m_short, n10))]
                    seen_s = set(short_mls)
                    for ml in picks.values():
                        if ml not in seen_s:
                            short_mls.append(ml); seen_s.add(ml)
                    cand_arr = np.asarray(short_mls, dtype=np.int32)
                    p_wp_arr = as10_wp_by_ml[cand_arr].astype(np.float32)
                    p_sp_arr = as10_sp_by_ml[cand_arr].astype(np.float32)

                    bnb_out: dict[str, Any] = {}
                    if bag_sz == 1:
                        best_ml = srch_bnb._solve_bag1_exact(
                            vec, obs, int(obs.player_on_turn[0]), cand_arr, p_wp_arr, p_sp_arr,
                            out_exact_wp=bnb_out, all_legal=(len(cand_arr) >= n_leg), cand0_first=False,
                        )
                    else:
                        best_ml = srch_bnb._solve_bag2_exact(
                            vec, obs, csr, int(obs.player_on_turn[0]), cand_arr, p_wp_arr, p_sp_arr,
                            out_exact_wp=bnb_out, all_legal=(len(cand_arr) >= n_leg), cand0_first=False,
                        )
                    best_idx = int(np.where(bnb_out["cand_locals"] == best_ml)[0][0])
                    v_star = float(bnb_out["exact_wp"][best_idx])
                    certified = bool(bnb_out.get("certified", False))

                    # 3. Evaluate exact UNPRUNED WP for all distinct arm picks + top-4 Q proposals (for exact R_prop vs R_rerank!)
                    eval_set = set(picks.values()) | {int(best_ml)} | {int(x) for x in ord_qc[:min(4, n_leg)]} | {int(x) for x in ord_qf[:min(4, n_leg)]}
                    eval_arr = np.asarray(sorted(eval_set), dtype=np.int32)
                    exact_map = _eval_unpruned_exact(srch_unpruned, vec, obs, csr, bag_sz, eval_arr)
                    # Use unpruned exact v_star if higher (handles tiny tie/rounding cleanly)
                    v_star = max(v_star, max(exact_map.values()))

                    arm_regrets = {an: max(0.0, v_star - exact_map[picks[an]]) for an in ARM_NAMES}
                    # Exact proposal regret for prod (CoarseQ top-4) and FullQ top-4!
                    best_in_qc4 = max(exact_map[int(x)] for x in ord_qc[:min(4, n_leg)])
                    best_in_qf4 = max(exact_map[int(x)] for x in ord_qf[:min(4, n_leg)])
                    r_prop_qc4 = max(0.0, v_star - best_in_qc4)
                    r_rerank_qc4 = max(0.0, best_in_qc4 - exact_map[picks["prod_coarseQ_K4_AS4"]])
                    r_prop_qf4 = max(0.0, v_star - best_in_qf4)
                    r_rerank_qf4 = max(0.0, best_in_qf4 - exact_map[picks["fullQ_K4_AS4"]])

                    # 4. Optional independent exhaustive ALL-LEGAL audit (zero shortlist censoring!)
                    audit_res = None
                    if do_all_legal_audit and n10 > m_short:
                        all_arr = cl_a10[0, :n10].astype(np.int32)
                        all_out: dict[str, Any] = {}
                        if bag_sz == 1:
                            best_all_ml = srch_bnb._solve_bag1_exact(
                                vec, obs, int(obs.player_on_turn[0]), all_arr,
                                as10_wp_by_ml[all_arr].astype(np.float32),
                                as10_sp_by_ml[all_arr].astype(np.float32),
                                out_exact_wp=all_out, all_legal=True, cand0_first=False,
                            )
                        else:
                            best_all_ml = srch_bnb._solve_bag2_exact(
                                vec, obs, csr, int(obs.player_on_turn[0]), all_arr,
                                as10_wp_by_ml[all_arr].astype(np.float32),
                                as10_sp_by_ml[all_arr].astype(np.float32),
                                out_exact_wp=all_out, all_legal=True, cand0_first=False,
                            )
                        bi_all = int(np.where(all_out["cand_locals"] == best_all_ml)[0][0])
                        v_star_all = float(all_out["exact_wp"][bi_all])
                        # Check exact WP of production top-M winner vs exhaustive all-legal winner
                        prod_short_set = set(int(cl_a10[0, k]) for k in range(min(m_short, n10)))
                        prod_best_in_short = int(best_ml) if int(best_ml) in prod_short_set else int(cl_a10[0, 0])
                        ex_pair = _eval_unpruned_exact(
                            srch_unpruned, vec, obs, csr, bag_sz,
                            np.asarray(sorted({int(best_all_ml), prod_best_in_short}), dtype=np.int32),
                        )
                        trunc_reg = max(0.0, ex_pair[int(best_all_ml)] - ex_pair[prod_best_in_short])
                        rk_in_a10 = int(np.where(all_arr == best_all_ml)[0][0]) + 1
                        audit_res = {
                            "n_legal": n_leg,
                            "shortlist_m": m_short,
                            "v_star_all": float(ex_pair[int(best_all_ml)]),
                            "v_star_short": float(ex_pair[prod_best_in_short]),
                            "trunc_regret": float(trunc_reg),
                            "winner_rank_in_as10": rk_in_a10,
                            "in_shortlist": bool(int(best_all_ml) in prod_short_set or trunc_reg <= 1e-6),
                        }
                    elif do_all_legal_audit:
                        audit_res = {
                            "n_legal": n_leg, "shortlist_m": m_short, "v_star_all": v_star,
                            "v_star_short": v_star, "trunc_regret": 0.0, "winner_rank_in_as10": 1,
                            "in_shortlist": True,
                        }

                    res_q.put(("ok", {
                        "sid": sid,
                        "skip": False,
                        "bag_sz": bag_sz,
                        "n_legal": n_leg,
                        "v_star": v_star,
                        "certified": certified,
                        "arm_regrets": arm_regrets,
                        "r_prop_qc4": r_prop_qc4,
                        "r_rerank_qc4": r_rerank_qc4,
                        "r_prop_qf4": r_prop_qf4,
                        "r_rerank_qf4": r_rerank_qf4,
                        "lat_ms": {
                            "prod_k4_as4": t_prod_ms,
                            "q_coarse": t_q_coarse,
                            "q_full": t_q_full,
                            "all_legal_as4": t_all_as4,
                            "all_legal_as10": t_all_as10,
                        },
                        "audit": audit_res,
                    }))

            srch_bnb.close(); srch_unpruned.close(); as4.close(); as10.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def _pair_clustered_stats(vals: np.ndarray, pairs: np.ndarray) -> tuple[float, float, int]:
    """Pair-clustered mean and 95% CI (treating each original VAL seed pair as one cluster!)."""
    if vals.size == 0:
        return 0.0, 0.0, 0
    uniq_p = np.unique(pairs)
    n_c = int(uniq_p.size)
    # Cluster totals Y_c and cluster sizes M_c -> ratio estimator mu = sum(Y_c) / sum(M_c)
    mu = float(vals.mean())
    if n_c <= 1:
        return mu, 0.0, n_c
    m_bar = float(vals.size) / float(n_c)
    res_sq = 0.0
    for p in uniq_p:
        m = pairs == p
        e_c = float(np.sum(vals[m] - mu))
        res_sq += e_c * e_c
    var_mu = (res_sq / (n_c * (n_c - 1))) / (m_bar * m_bar)
    return mu, 1.96 * math.sqrt(max(0.0, var_mu)), n_c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="artifacts/tmp/r20_gate0a_harvest.json.gz")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--n-states", type=int, default=2400)
    ap.add_argument("--n-audit-b2", type=int, default=200)
    ap.add_argument("--n-audit-b1", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with gzip.open(ROOT_DIR / args.harvest, "rt") as f:
        harv = json.load(f)

    # Draw exact uniform-over-visits sample across the 16 worker reservoirs (proportional to worker total_visits!)
    rng = np.random.default_rng(20261226)
    w_res = harv["worker_reservoirs"]
    tot_v = sum(int(w["total_visits"]) for w in w_res)
    sampled: list[dict[str, Any]] = []
    # Exact proportional allocation without replacement from each worker's uniform reservoir
    for w in w_res:
        items = w["items"]
        if not items or int(w["total_visits"]) <= 0:
            continue
        k_w = int(round(args.n_states * float(w["total_visits"]) / float(tot_v)))
        k_w = min(k_w, len(items))
        if k_w > 0:
            idx = rng.choice(len(items), size=k_w, replace=False)
            for i in idx:
                sampled.append(items[int(i)])
    rng.shuffle(sampled)
    sampled = sampled[: args.n_states]

    # Mark 200 bag==2 and 100 bag==1 states for independent exhaustive ALL-LEGAL audit
    b2_idx = [i for i, s in enumerate(sampled) if int(s["inner_bag"]) == 2]
    b1_idx = [i for i, s in enumerate(sampled) if int(s["inner_bag"]) == 1]
    audit_set = set(b2_idx[: args.n_audit_b2]) | set(b1_idx[: args.n_audit_b1])

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for sid, item in enumerate(sampled):
        task_q.put({"sid": sid, "cgp": item["cgp"], "do_all_legal_audit": sid in audit_set})
    for _ in range(args.workers):
        task_q.put(None)

    print(
        f"[R20 Gate 0a Census] Evaluating {len(sampled)} exact uniform-over-visits inner bag 1/2 states "
        f"(bag1={len(b1_idx)}, bag2={len(b2_idx)}, exhaustive_audit={len(audit_set)}) across {args.workers} workers...",
        flush=True,
    )
    procs = []
    for wid in range(args.workers):
        pr = ctx_mp.Process(target=_worker, args=(wid % 8, args.weights_dir, task_q, res_q))
        pr.start()
        procs.append(pr)

    results: list[dict[str, Any] | None] = [None] * len(sampled)
    for done_i in range(1, len(sampled) + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Census worker failed:\n{payload}")
        results[int(payload["sid"])] = payload
        if done_i % 300 == 0 or done_i == len(sampled):
            print(f"  completed {done_i}/{len(sampled)} states ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs:
        pr.join()

    valid_rows = [(sampled[i], results[i]) for i in range(len(sampled)) if results[i] and not results[i].get("skip")]
    n_val = len(valid_rows)
    pairs_arr = np.array([s["pair_idx"] for s, _ in valid_rows], dtype=np.int32)
    ib_arr = np.array([s["inner_bag"] for s, _ in valid_rows], dtype=np.int32)
    rb_arr = np.array([s["root_bag"] for s, _ in valid_rows], dtype=np.int32)
    own_arr = np.array([s["is_own"] for s, _ in valid_rows], dtype=bool)
    lead_arr = np.array([abs(int(s["lead"])) for s, _ in valid_rows], dtype=np.int32)

    strata = {
        "ALL": np.ones(n_val, dtype=bool),
        "inner_bag1": ib_arr == 1,
        "inner_bag2": ib_arr == 2,
        "root_bag3_7": rb_arr <= 7,
        "root_bag8_14": rb_arr >= 8,
        "opp_reply": ~own_arr,
        "own_reply": own_arr,
        "close_le60": lead_arr <= 60,
    }

    report: dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_valid_states": n_val,
        "certified_pct": round(100.0 * float(np.mean([r["certified"] for _, r in valid_rows])), 2),
        "strata_arms": {},
        "proposal_vs_rerank": {},
        "latency_ms": {},
        "exhaustive_all_legal_audit": {},
    }

    print(f"\n=== R20 GATE 0a EXACT WP-REGRET CENSUS (n={n_val}, cert={report['certified_pct']}%, {time.perf_counter()-t0:.1f}s) ===")
    for sname, mask in strata.items():
        if not np.any(mask):
            continue
        report["strata_arms"][sname] = {"n": int(mask.sum()), "arms": {}}
        if sname in ("ALL", "inner_bag1", "inner_bag2", "root_bag3_7", "opp_reply"):
            print(f"\n--- Stratum: {sname} (n={int(mask.sum())}) ---")
        for an in ARM_NAMES:
            vals = np.array([r["arm_regrets"][an] for _, r in valid_rows], dtype=np.float64)[mask]
            opt_rec = np.mean(vals <= 1e-6)
            mu, ci, nc = _pair_clustered_stats(vals, pairs_arr[mask])
            report["strata_arms"][sname]["arms"][an] = {
                "mean_wp_regret_pct": round(100.0 * mu, 3),
                "ci95_pct": round(100.0 * ci, 3),
                "opt_set_recall_pct": round(100.0 * float(opt_rec), 2),
                "n_clusters": nc,
            }
            if sname in ("ALL", "inner_bag1", "inner_bag2", "root_bag3_7", "opp_reply"):
                print(f"  {an:22s}: WP_regret={100*mu:5.3f}% ± {100*ci:5.3f}% | opt_recall={100*opt_rec:5.1f}%")

        # Proposal vs Rerank decomposition for prod & fullQ_K4
        for tag, pk, rk in [("prod_coarseQ_K4", "r_prop_qc4", "r_rerank_qc4"), ("fullQ_K4", "r_prop_qf4", "r_rerank_qf4")]:
            vp = np.array([r[pk] for _, r in valid_rows], dtype=np.float64)[mask]
            vr = np.array([r[rk] for _, r in valid_rows], dtype=np.float64)[mask]
            mp_v, cp_v, _ = _pair_clustered_stats(vp, pairs_arr[mask])
            mr_v, cr_v, _ = _pair_clustered_stats(vr, pairs_arr[mask])
            report["proposal_vs_rerank"].setdefault(sname, {})[tag] = {
                "R_proposal_pct": round(100.0 * mp_v, 3), "R_proposal_ci95": round(100.0 * cp_v, 3),
                "R_rerank_pct": round(100.0 * mr_v, 3), "R_rerank_ci95": round(100.0 * cr_v, 3),
            }
            if sname in ("ALL", "inner_bag1", "inner_bag2"):
                print(f"  [Decomp {tag:15s}] R_proposal={100*mp_v:5.3f}%±{100*cp_v:5.3f}% + R_rerank={100*mr_v:5.3f}%±{100*cr_v:5.3f}% = {100*(mp_v+mr_v):5.3f}%")

    # Latency summary
    for lk in ("prod_k4_as4", "q_coarse", "q_full", "all_legal_as4", "all_legal_as10"):
        arr = np.array([r["lat_ms"][lk] for _, r in valid_rows], dtype=np.float64)
        report["latency_ms"][lk] = {"mean": round(float(arr.mean()), 3), "p50": round(float(np.median(arr)), 3), "p95": round(float(np.percentile(arr, 95)), 3)}
    print("\n=== GPU Latency per Inner bag 1/2 Node (ms) ===")
    print(json.dumps(report["latency_ms"], indent=2))

    # Exhaustive all-legal audit summary
    print("\n=== Independent Exhaustive All-Legal Audit (Zero AS-10L Shortlist Censoring!) ===")
    for ib_v in (1, 2):
        arows = [(s, r["audit"]) for s, r in valid_rows if r["audit"] is not None and int(s["inner_bag"]) == ib_v]
        if not arows:
            continue
        tregs = np.array([a["trunc_regret"] for _, a in arows], dtype=np.float64)
        ps = np.array([s["pair_idx"] for s, _ in arows], dtype=np.int32)
        mu, ci, nc = _pair_clustered_stats(tregs, ps)
        rec = float(np.mean([a["in_shortlist"] for _, a in arows]))
        pos = float(np.mean(tregs > 1e-6))
        report["exhaustive_all_legal_audit"][f"bag{ib_v}"] = {
            "n": len(arows),
            "shortlist_m": 48 if ib_v == 1 else 28,
            "trunc_regret_pct": round(100.0 * mu, 4),
            "trunc_regret_ci95_pct": round(100.0 * ci, 4),
            "opt_recall_pct": round(100.0 * rec, 2),
            "frac_strictly_pos_regret_pct": round(100.0 * pos, 2),
        }
        print(
            f"  bag=={ib_v} (n={len(arows):3d}, M={48 if ib_v==1 else 28}): trunc_regret={100*mu:.4f}% ± {100*ci:.4f}% | "
            f"opt_recall={100*rec:.2f}% | pos_regret_frac={100*pos:.2f}%"
        )

    out_p = ROOT_DIR / "runs/r20-bag12-rollout/gate0a_census.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
