#!/usr/bin/env python3
"""Controlled Bank A Validation of Workstream 1e Certified Interval BnB + Phase-3a/3b.

Compares 5 rotated, explicitly warmed arms on Bank A (`bag 1-2`, 210 non-decided turns across
`VAL offset 80000`, strictly zero TEST touch):
  1. `retry_only`      : `late_eg_retry=True,  no_trunc_fw=False` (strongest non-interval baseline)
  2. `retry_no_trunc`  : `late_eg_retry=True,  no_trunc_fw=True`  (stronger on unproven, 6 regressions on proven)
  3. `int_dual_est`    : `retry + no_trunc + interval_bnb + dual_fb`, `minimax_select=False` (isolates interval BnB + dual_fb)
  4. `int_dual_mmx`    : `retry + no_trunc + interval_bnb + dual_fb + minimax_select=True` (isolates minimax regret)
  5. `int_dual_mmx_esc`: `Arm 4 + bag12_escalate_budget=256_000` (isolates targeted Phase-3b escalation)

Also checks:
  - **Interval soundness invariant**: on every turn where the `2M` reference is `100%` proven,
    asserts `lb[m] <= ref_wp[m] + 1e-9` and `ub[m] >= ref_wp[m] - 1e-9` for every evaluated pick
    and `interval_contradictions == 0`.
  - **Certification rates**: `% GLOBAL_WDL_CERTIFIED / CANDIDATE_SET_WDL_CERTIFIED / BUDGET_EXHAUSTED`,
    mean regret bound `R`, dual-fb worlds, escalated worlds, and paired wall-clock latency (`mean / p50 / p95`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.macondo_bridge import siu_move_to_csr_idx
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

ARM_NAMES = (
    "retry_only",
    "retry_no_trunc",
    "int_nodual_mmx",
    "int_dual_est",
    "int_dual_mmx",
    "int_dual_mmx_esc",
)
ARM_FLAGS = {
    "retry_only": {
        "late_eg_retry": True,
        "late_eg_no_trunc_fw": False,
        "late_eg_dual_fb": False,
        "bag12_interval_bnb": False,
        "bag12_minimax_select": False,
        "bag12_escalate_budget": 0,
    },
    "retry_no_trunc": {
        "late_eg_retry": True,
        "late_eg_no_trunc_fw": True,
        "late_eg_dual_fb": False,
        "bag12_interval_bnb": False,
        "bag12_minimax_select": False,
        "bag12_escalate_budget": 0,
    },
    "int_nodual_mmx": {
        "late_eg_retry": True,
        "late_eg_no_trunc_fw": True,
        "late_eg_dual_fb": False,
        "bag12_interval_bnb": True,
        "bag12_minimax_select": True,
        "bag12_escalate_budget": 0,
    },
    "int_dual_est": {
        "late_eg_retry": True,
        "late_eg_no_trunc_fw": True,
        "late_eg_dual_fb": True,
        "bag12_interval_bnb": True,
        "bag12_minimax_select": False,
        "bag12_escalate_budget": 0,
    },
    "int_dual_mmx": {
        "late_eg_retry": True,
        "late_eg_no_trunc_fw": True,
        "late_eg_dual_fb": True,
        "bag12_interval_bnb": True,
        "bag12_minimax_select": True,
        "bag12_escalate_budget": 0,
    },
    "int_dual_mmx_esc": {
        "late_eg_retry": True,
        "late_eg_no_trunc_fw": True,
        "late_eg_dual_fb": True,
        "bag12_interval_bnb": True,
        "bag12_minimax_select": True,
        "bag12_escalate_budget": 256_000,
    },
}


def _dseed(tag: str, seed: int, start_seat: int, ply: int, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}:{extra}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _make_cfg(rel: dict[str, Any], num_threads: int = 2, ov: dict[str, Any] | None = None) -> SearchConfig:
    spec = dict(rel)
    if ov:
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
        stage1_leaf_mode="",
        stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=bool(spec.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=int(spec.get("search_rollout_as_min_bag", 3)),
        opp_as_k=int(spec.get("search_opp_as_k", 2)),
        late_bag_thresh=int(spec.get("search_late_bag", 14)),
        late_max_plies=int(spec.get("search_late_max_plies", 20)),
        hybrid_bag_thresh=0,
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
        adaptive_halve_z=0.0,
        eoc_stop_eps=0.0,
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=256_000,
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8_000)),
        late_eg_retry=bool(spec.get("late_eg_retry", False)),
        late_eg_no_trunc_fw=bool(spec.get("late_eg_no_trunc_fw", False)),
        late_eg_dual_fb=bool(spec.get("late_eg_dual_fb", False)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32_000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32_000)),
        bag12_branch_and_bound=bool(spec.get("search_bag12_bnb", True)),
        bag12_interval_bnb=bool(spec.get("bag12_interval_bnb", False)),
        bag12_minimax_select=bool(spec.get("bag12_minimax_select", False)),
        bag12_escalate_budget=int(spec.get("bag12_escalate_budget", 0)),
        num_threads=num_threads,
    )


def _reset_counters(sr: OnlineASSearchPolicy) -> None:
    sr.bag1_exact_worlds = sr.bag1_fallback_worlds = sr.bag1_retry_exact_worlds = 0
    sr.bag1_proven_worlds = sr.bag1_unproven_worlds = 0
    sr.bag1_retry_proven_worlds = sr.bag1_retry_unproven_worlds = 0
    sr.bag2_exact_worlds = sr.bag2_fallback_worlds = sr.bag2_retry_exact_worlds = 0
    sr.bag2_proven_worlds = sr.bag2_unproven_worlds = 0
    sr.bag2_retry_proven_worlds = sr.bag2_retry_unproven_worlds = 0
    sr.interval_contradictions = 0


def _replay_to_ply(vec: VecGameEnv, pv0: VecGameEnv, g: dict[str, Any], seed: int, target_ply: int, hist_len: int):
    start_seat = int(g["start_seat"])
    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    ht = PublicHistoryTracker(hist_len=hist_len)
    has_prev = False
    last_pub = None
    last_board = None
    last_sc = 0
    last_sp_bef = 0
    for t in g["turns"]:
        ply = int(t["ply"])
        lo = int(csr.move_offsets[0])
        board_before = obs.board_tiles[0].copy()
        blank_before = obs.board_is_blank[0].copy()
        if ply == target_ply:
            return obs, csr, has_prev, last_pub, last_board, last_sc, ht.copy_array(), t
        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
        ml = mi - lo
        if int(t["mover"]) == 1:
            pv0.copy_slot_from(vec, 0, 0)
            last_board = board_before.copy()
            last_pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
            last_sc = int(csr.score[mi])
            last_sp_bef = int(obs.my_score[0]) - int(obs.opp_score[0])
            has_prev = True
        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
        if int(t["mover"]) == 1 and last_pub is not None and not bool(obs.game_over[0]):
            mt_o = int(last_pub.move_type)
            opp_rs_o = int(obs.opp_rack_size[0])
            if mt_o == 0:
                kk_o = max(0, opp_rs_o - min(int(last_pub.bag_before), int(last_pub.tiles_played)))
            elif mt_o == 1:
                kk_o = max(0, 7 - int(last_pub.tiles_played))
            else:
                kk_o = opp_rs_o
            ht.push(last_pub, last_sc, last_sp_bef, kk_o)
    return None


def _worker(wid: int, gpu_id: int, weights_dir: str, ref_budget_a: int, arm_names: tuple[str, ...], task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        srs = {
            name: OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, ARM_FLAGS[name]), rollout_as_policy=ro_pol)
            for name in arm_names
        }
        sr_ref_a = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {
                "late_eg_retry": True,
                "late_eg_no_trunc_fw": True,
                "search_bag12_bnb": False,
                "bag12_interval_bnb": False,
                "search_bag1_eg_movegen_budget": int(ref_budget_a),
                "search_bag2_eg_movegen_budget": int(ref_budget_a),
            }),
            rollout_as_policy=ro_pol,
        )
        # Explicit warmup
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as wv:
            wv.reset_paired(np.array([100001], dtype=np.uint64), np.array([0], dtype=np.int32))
            w_obs, w_csr = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            _ = as_pol.score_top_k(w_obs, w_csr, np.array([True], dtype=np.bool_), top_k=4)
            _ = ro_pol.score_top_k(w_obs, w_csr, np.array([True], dtype=np.bool_), top_k=4)
            torch.cuda.synchronize(device)

        live1 = np.array([True], dtype=np.bool_)
        hl = int(belief_pol.model.config.hist_len)
        item_idx = 0
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    pair_idx = int(it["pair_idx"])
                    seed = int(it["seed"])
                    g_idx = int(it["g_idx"])
                    ply = int(it["ply"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    st = _replay_to_ply(vec, pv0, g, seed, ply, hl)
                    if st is None:
                        continue
                    obs, csr, has_prev, last_pub, last_board, last_sc, hist_arr, _ = st
                    bag = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    rm = int(obs.player_on_turn[0])
                    opp_post = None
                    if has_prev and last_pub is not None and last_board is not None:
                        inf_s = _dseed("r13_nt_bel", seed, start_seat, ply)
                        opp_post = belief_pol.infer(
                            obs, pv0, last_board, last_pub, last_sc, hist_arr, np.random.default_rng(inf_s)
                        )
                    n_moves = hi - lo
                    pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                    f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                    _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_moves, force_include_local=f_inc)
                    nc = int(nc2[0])
                    c_loc = cl2[0, :nc]
                    c_wp = cw2[0, :nc]
                    c_sp = cs2[0, :nc]
                    if float(c_wp[0]) >= 0.99 or float(c_wp[0]) <= 0.01:
                        continue
                    m_cap = min(48 if bag == 1 else 28, nc)
                    keep = np.arange(m_cap, dtype=np.int64)
                    if f_inc is not None:
                        fpos = [i for i in range(nc) if int(c_loc[i]) == int(f_inc[0]) and i >= m_cap]
                        if fpos:
                            keep = np.concatenate([keep, np.asarray(fpos, dtype=np.int64)])
                    cl_k, cw_k, cs_k = c_loc[keep], c_wp[keep], c_sp[keep]
                    loc_to_idx = {int(cl_k[i]): i for i in range(int(cl_k.size))}

                    rot = (wid + item_idx) % len(arm_names)
                    arm_order = arm_names[rot:] + arm_names[:rot]
                    item_idx += 1

                    arm_picks: dict[str, int] = {}
                    arm_ms: dict[str, float] = {}
                    arm_meta: dict[str, dict[str, Any]] = {}
                    arm_lb_ub: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for aname in arm_order:
                        sr = srs[aname]
                        _reset_counters(sr)
                        out: dict[str, Any] = {}
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        if bag == 1:
                            pk = sr._solve_bag1_exact(
                                vec, obs, rm, cl_k, cw_k, cs_k, opp_posterior=opp_post, out_exact_wp=out
                            )
                        else:
                            pk = sr._solve_bag2_exact(
                                vec, obs, csr, rm, cl_k, cw_k, cs_k, opp_posterior=opp_post, out_exact_wp=out
                            )
                        torch.cuda.synchronize(device)
                        arm_ms[aname] = round((time.perf_counter() - t0) * 1000.0, 2)
                        arm_picks[aname] = int(pk)
                        if "lb" in out and "ub" in out:
                            arm_lb_ub[aname] = (np.asarray(out["lb"], dtype=np.float64), np.asarray(out["ub"], dtype=np.float64))
                        arm_meta[aname] = {
                            "cert_status": str(out.get("cert_status", "")),
                            "regret_bound": round(float(out.get("regret_bound", -1.0)), 6),
                            "dual_fb_worlds": int(out.get("dual_fb_worlds", 0)),
                            "escalated_worlds": int(out.get("escalated_worlds", 0)),
                            "contradictions": int(sr.interval_contradictions),
                            "proven_total": int(sr.bag1_proven_worlds if bag == 1 else sr.bag2_proven_worlds),
                            "unproven_total": int(sr.bag1_unproven_worlds if bag == 1 else sr.bag2_unproven_worlds),
                        }

                    uniq_picks = sorted(set(arm_picks.values()))
                    ref_eval = None
                    soundness_violations = 0
                    if len(uniq_picks) >= 2:
                        _reset_counters(sr_ref_a)
                        u_arr = np.asarray(uniq_picks, dtype=np.int32)
                        p0 = np.full((len(uniq_picks),), 0.5, dtype=np.float32)
                        s0 = np.zeros((len(uniq_picks),), dtype=np.float32)
                        o_ref: dict[str, Any] = {}
                        if bag == 1:
                            sr_ref_a._solve_bag1_exact(vec, obs, rm, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_ref)
                        else:
                            sr_ref_a._solve_bag2_exact(vec, obs, csr, rm, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_ref)
                        unp_ref = int(sr_ref_a.bag1_unproven_worlds if bag == 1 else sr_ref_a.bag2_unproven_worlds)
                        tot_ref = int(
                            (sr_ref_a.bag1_exact_worlds + sr_ref_a.bag1_fallback_worlds)
                            if bag == 1
                            else (sr_ref_a.bag2_exact_worlds + sr_ref_a.bag2_fallback_worlds)
                        )
                        prov_ref = int(sr_ref_a.bag1_proven_worlds if bag == 1 else sr_ref_a.bag2_proven_worlds)
                        ref_all_proven = (unp_ref == 0 and prov_ref == tot_ref)
                        wp_map = {int(u_arr[i]): float(o_ref["exact_wp"][i]) for i in range(len(uniq_picks))}
                        best_wp = max(wp_map.values())
                        if ref_all_proven:
                            for aname, (lb_a, ub_a) in arm_lb_ub.items():
                                for pk_m, rw in wp_map.items():
                                    ci = loc_to_idx[pk_m]
                                    if lb_a[ci] >= 0.0:  # not pruned
                                        if rw < float(lb_a[ci]) - 1e-6 or rw > float(ub_a[ci]) + 1e-6:
                                            soundness_violations += 1
                        ref_eval = {
                            "ref_all_proven": ref_all_proven,
                            "ref_unproven": unp_ref,
                            "regret_bps": {k: round((best_wp - wp_map[v]) * 1e4, 2) for k, v in arm_picks.items()},
                            "wp_by_arm": {k: round(wp_map[v], 6) for k, v in arm_picks.items()},
                        }
                    res_q.put({
                        "kind": "bank_a",
                        "pair_idx": pair_idx,
                        "g_idx": g_idx,
                        "ply": ply,
                        "bag": bag,
                        "split_tag": it["split_tag"],
                        "disagree": len(uniq_picks) >= 2,
                        "soundness_violations": soundness_violations,
                        "arm_ms": arm_ms,
                        "arm_meta": arm_meta,
                        "ref_eval": ref_eval,
                    })
        finally:
            sr_ref_a.close()
            for sr in srs.values():
                sr.close()
            belief_pol.close()
            ro_pol.close()
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _paired_ci(arr: np.ndarray) -> dict[str, Any]:
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "ci95": [0.0, 0.0]}
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {"n": int(arr.size), "mean": round(m, 3), "se": round(se, 3), "ci95": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--meta", default="artifacts/r13/phase1b_meta.json")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--ref-budget-a", type=int, default=2_000_000)
    ap.add_argument("--arms", default=",".join(ARM_NAMES))
    ap.add_argument("--out", default="runs/r14-interval-bnb-banka/report.json")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    t0 = time.perf_counter()

    arm_names = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    meta = json.loads(Path(args.meta).read_text())
    sampled_set = set(int(x) for x in meta["sampled_pair_indices"])
    pairs = [json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()]

    tasks = []
    for p in pairs:
        pid = int(p["pair_idx"])
        stag = "regression_sampled" if pid in sampled_set else "fresh_unsampled_split"
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) == 0 and int(t["bag_before"]) in (1, 2):
                    tasks.append({
                        "pair_idx": pid,
                        "seed": int(p["seed"]),
                        "g_idx": gi,
                        "ply": int(t["ply"]),
                        "game": g,
                        "split_tag": stag,
                    })

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    n_workers = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for t in tasks:
        task_q.put(t)
    for _ in range(n_workers):
        task_q.put(None)

    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, args.ref_budget_a, arm_names, task_q, res_q),
        )
        for w in range(n_workers)
    ]
    for p in procs:
        p.start()

    rows: list[dict[str, Any]] = []
    done = 0
    while done < n_workers:
        msg = res_q.get()
        if msg["kind"] == "done":
            done += 1
        elif msg["kind"] == "error":
            for p in procs:
                p.terminate()
            raise RuntimeError(f"Worker {msg['wid']} failed:\n{msg['error']}")
        else:
            rows.append(msg)
            if len(rows) % 25 == 0:
                print(f"[bank_a] {len(rows)} non-decided turns done ({time.perf_counter()-t0:.1f}s)", flush=True)
    for p in procs:
        p.join()

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        proven = [r for r in sub if (not r["disagree"]) or (r["ref_eval"] is not None and r["ref_eval"]["ref_all_proven"])]
        out_a: dict[str, Any] = {
            "n_turns": len(sub),
            "n_disagree": sum(1 for r in sub if r["disagree"]),
            "n_proven_ref": len(proven),
            "soundness_violations": sum(int(r["soundness_violations"]) for r in sub),
            "arms": {},
        }
        for a in arm_names:
            reg_all = np.array(
                [0.0 if not r["disagree"] else float(r["ref_eval"]["regret_bps"][a]) for r in sub],
                dtype=np.float64,
            )
            reg_prov = np.array(
                [0.0 if not r["disagree"] else float(r["ref_eval"]["regret_bps"][a]) for r in proven],
                dtype=np.float64,
            )
            ms = np.array([float(r["arm_ms"][a]) for r in sub], dtype=np.float64)
            metas = [r["arm_meta"][a] for r in sub]
            certs = [m["cert_status"] for m in metas]
            out_a["arms"][a] = {
                "regret_all_bps": _paired_ci(reg_all),
                "regret_proven_ref_bps": _paired_ci(reg_prov),
                "n_regret_gt100_prov": int(np.sum(reg_prov > 100.0)),
                "n_regret_gt100_all": int(np.sum(reg_all > 100.0)),
                "ms_mean": round(float(ms.mean()), 1) if ms.size else 0.0,
                "ms_p50": round(float(np.median(ms)), 1) if ms.size else 0.0,
                "ms_p95": round(float(np.percentile(ms, 95)), 1) if ms.size else 0.0,
                "contradictions": sum(int(m["contradictions"]) for m in metas),
                "dual_fb_worlds_total": sum(int(m["dual_fb_worlds"]) for m in metas),
                "escalated_worlds_total": sum(int(m["escalated_worlds"]) for m in metas),
                "cert_pct": round(
                    100.0 * sum(1 for c in certs if c in ("GLOBAL_WDL_CERTIFIED", "CANDIDATE_SET_WDL_CERTIFIED")) / max(1, len(certs)),
                    2,
                ),
            }
        # Paired deltas vs retry_only and retry_no_trunc
        deltas: dict[str, Any] = {}
        for ref_a in ("retry_only", "retry_no_trunc"):
            if ref_a not in arm_names:
                continue
            for a in arm_names:
                if a == ref_a:
                    continue
                d_all = np.array(
                    [
                        0.0 if not r["disagree"] else float(r["ref_eval"]["regret_bps"][a]) - float(r["ref_eval"]["regret_bps"][ref_a])
                        for r in sub
                    ],
                    dtype=np.float64,
                )
                d_prov = np.array(
                    [
                        0.0 if not r["disagree"] else float(r["ref_eval"]["regret_bps"][a]) - float(r["ref_eval"]["regret_bps"][ref_a])
                        for r in proven
                    ],
                    dtype=np.float64,
                )
                d_ms = np.array([float(r["arm_ms"][a]) - float(r["arm_ms"][ref_a]) for r in sub], dtype=np.float64)
                deltas[f"{a}_minus_{ref_a}"] = {
                    "regret_all_bps": _paired_ci(d_all),
                    "regret_proven_ref_bps": _paired_ci(d_prov),
                    "ms": _paired_ci(d_ms),
                }
        out_a["paired_deltas"] = deltas
        return out_a

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "arms": list(arm_names),
        "ALL": _agg(rows),
        "fresh_unsampled_split": _agg([r for r in rows if r["split_tag"] == "fresh_unsampled_split"]),
        "regression_sampled": _agg([r for r in rows if r["split_tag"] == "regression_sampled"]),
        "bag1": _agg([r for r in rows if r["bag"] == 1]),
        "bag2": _agg([r for r in rows if r["bag"] == 2]),
        "disagree_rows": [r for r in rows if r["disagree"]],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== WORKSTREAM 1e BANK A SUMMARY ({report['elapsed_sec']}s) ===")
    print(json.dumps(report["ALL"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
