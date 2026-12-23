#!/usr/bin/env python3
"""Workstream 1c + 1d: Exhaustive `bag 1-2` Candidate-Cap Cost-Regret Curve & `early_exit` Audit.

All evaluations use `late_eg_retry=True, late_eg_no_trunc_fw=True` strictly on `VAL` (`offset 80000`,
zero `TEST` touch), adjudicating every disagreement against a clean `256k, bnb=False` reference.

Part A — Candidate-Cap Cost-Regret Curve (fresh unsampled split turns):
  - `bag == 1` (48 fresh non-decided turns): compares `m=24`, `m=48`, `m=72`, `m=96`, `m=144`,
    `m=48 + per_tp_top4` (zero-prior top-4 AS per `tiles_played` bucket 0..7), and `ALL` legal!
  - `bag == 2` (32 fresh non-decided turns): compares `m=16`, `m=28`, `m=48`, `m=72`, `m=96`,
    and `m=28 + per_tp_top4` (zero-prior top-4 AS per `tiles_played` bucket 0..7)!

Part B — Exhaustive `bag 1-2` `early_exit` Audit (ALL 512 pairs in `phase1a_traces.jsonl`):
  - Finds EVERY `bag == 1` and `bag == 2` turn where `c_wp[0] >= 0.99` (decided-win exit) or
    `c_wp[0] <= 0.01` (decided-loss exit) skipped `exact_bag1/2`.
  - Runs `exact_bag1/2` (`m=48`/`m=28` + `per_tp_top4`, `retry=True, no_trunc_fw=True`) and
    adjudicates every flip against `256k, bnb=False`, reporting exact regret & exact latency cost!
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
from zeroberry.macondo_bridge import csr_move_to_siu, siu_move_to_csr_idx
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, start_seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _make_cfg(rel: dict[str, Any], num_threads: int = 2, ov: dict[str, Any] | None = None) -> SearchConfig:
    spec = dict(rel)
    if ov:
        spec.update(ov)
    return SearchConfig(
        prop_k=24, search_m=18, worlds_r1=256, halve_m2=6, worlds_r2=384, halve_m3=3, worlds_r3=384,
        leaf_mode="as_ply2_k1", stage1_leaf_mode="", stage3_leaf_mode="as_sym_de_ply2",
        leaf_fast_single=True, rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14,
        late_max_plies=20, hybrid_bag_thresh=0, late_worlds_cap=160, late_search_m=18,
        late_halve_m2=6, late_worlds_r2=256, late_stage1_tau_wp=0.08, late_prior_tau_wp=-1.0,
        late_rollout_as_k=4, late_peg_v2=True, late_peg_all_legal=True, late_peg_prop_k=0,
        calibrated_tau=tuple(spec["search_calibrated_tau"]), prior_tau_wp=0.045,
        early_exit_wp_gap=0.08, prune_wp_gap=0.07, adaptive_halve_z=0.0, eoc_stop_eps=0.0,
        use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256_000,
        eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
        late_eg_solve=True, late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8_000)),
        late_eg_retry=True, late_eg_no_trunc_fw=True,
        use_exact_bag1=True, bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32_000)),
        use_exact_bag2=True, bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32_000)),
        bag12_branch_and_bound=bool(spec.get("search_bag12_bnb", True)),
        num_threads=num_threads,
    )


def _select_indices(c_loc: np.ndarray, csr, lo: int, m_cap: int, per_tp_k: int = 0) -> np.ndarray:
    nc = int(c_loc.size)
    m = min(m_cap, nc)
    keep = list(range(m))
    used = set(keep)
    # Always include PASS
    for i in range(nc):
        if int(csr.move_type[lo + int(c_loc[i])]) == 2 and i not in used:
            keep.append(i); used.add(i); break
    if per_tp_k > 0:
        # Zero-prior top-`per_tp_k` AS moves for each tiles_played bucket (1..7)
        tp_cnt: dict[int, int] = {}
        for i in range(nc):
            if int(csr.move_type[lo + int(c_loc[i])]) != 0:
                continue
            tp = int(csr.tiles_played[lo + int(c_loc[i])])
            c = tp_cnt.get(tp, 0)
            if c < per_tp_k:
                tp_cnt[tp] = c + 1
                if i not in used:
                    keep.append(i); used.add(i)
    return np.asarray(keep, dtype=np.int64)


def _replay_to_ply(vec: VecGameEnv, pv0: VecGameEnv, g: dict[str, Any], seed: int, target_ply: int, hist_len: int):
    start_seat = int(g["start_seat"])
    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    ht = PublicHistoryTracker(hist_len=hist_len)
    has_prev = False; last_pub = None; last_board = None; last_sc = 0; last_sp_bef = 0
    for t in g["turns"]:
        ply = int(t["ply"]); lo = int(csr.move_offsets[0])
        board_before = obs.board_tiles[0].copy()
        blank_before = obs.board_is_blank[0].copy()
        if ply == target_ply:
            return obs, csr, has_prev, last_pub, last_board, last_sc, ht.copy_array()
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
            mt_o = int(last_pub.move_type); opp_rs_o = int(obs.opp_rack_size[0])
            if mt_o == 0:
                kk_o = max(0, opp_rs_o - min(int(last_pub.bag_before), int(last_pub.tiles_played)))
            elif mt_o == 1:
                kk_o = max(0, 7 - int(last_pub.tiles_played))
            else:
                kk_o = opp_rs_o
            ht.push(last_pub, last_sc, last_sp_bef, kk_o)
    return None


def _worker(wid: int, gpu_id: int, weights_dir: str, task_q: mp.Queue, res_q: mp.Queue) -> None:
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
        bel_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        sr = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"search_bag12_bnb": True}), rollout_as_policy=ro_pol)
        sr_ref = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {"search_bag12_bnb": False, "search_bag1_eg_movegen_budget": 256_000, "search_bag2_eg_movegen_budget": 256_000}),
            rollout_as_policy=ro_pol,
        )
        # Warmup
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as wv:
            wv.reset_paired(np.array([100001], dtype=np.uint64), np.array([0], dtype=np.int32))
            wo, wc = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            _ = as_pol.score_top_k(wo, wc, np.array([True], dtype=np.bool_), top_k=4)
            torch.cuda.synchronize(device)

        live1 = np.array([True], dtype=np.bool_)
        hl = int(bel_pol.model.config.hist_len)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    kind = it["kind"]
                    pid = int(it["pair_idx"]); seed = int(it["seed"])
                    gi = int(it["g_idx"]); ply = int(it["ply"]); g = it["game"]
                    st = _replay_to_ply(vec, pv0, g, seed, ply, hl)
                    if st is None:
                        continue
                    obs, csr, has_prev, last_pub, last_board, last_sc, hist_arr = st
                    bag = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_m = hi - lo
                    rm = int(obs.player_on_turn[0])
                    opp_post = None
                    if has_prev and last_pub is not None and last_board is not None:
                        inf_s = _dseed("r14_b12_bel", seed, int(g["start_seat"]), ply)
                        opp_post = bel_pol.infer(obs, pv0, last_board, last_pub, last_sc, hist_arr, np.random.default_rng(inf_s))

                    pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                    f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                    _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_m, force_include_local=f_inc)
                    nc = int(nc2[0])
                    c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
                    as1_wp = float(c_wp[0])

                    if kind == "early_exit_audit":
                        if not (as1_wp >= 0.99 or as1_wp <= 0.01):
                            continue
                        exit_kind = "decided_win_ge99" if as1_wp >= 0.99 else "decided_loss_le01"
                        k_sel = _select_indices(c_loc, csr, lo, 48 if bag == 1 else 28, per_tp_k=4)
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        if bag == 1:
                            pk = int(sr._solve_bag1_exact(vec, obs, rm, c_loc[k_sel], c_wp[k_sel], c_sp[k_sel], opp_posterior=opp_post))
                        else:
                            pk = int(sr._solve_bag2_exact(vec, obs, csr, rm, c_loc[k_sel], c_wp[k_sel], c_sp[k_sel], opp_posterior=opp_post))
                        torch.cuda.synchronize(device)
                        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        as1_loc = int(c_loc[0])
                        reg_bps = 0.0
                        wp_as1 = wp_ex = None
                        if pk != as1_loc:
                            u_pair = np.asarray([as1_loc, pk], dtype=np.int32)
                            o_r: dict[str, Any] = {}
                            p0 = np.full((2,), 0.5, dtype=np.float32); s0 = np.zeros((2,), dtype=np.float32)
                            if bag == 1:
                                sr_ref._solve_bag1_exact(vec, obs, rm, u_pair, p0, s0, opp_posterior=opp_post, out_exact_wp=o_r)
                            else:
                                sr_ref._solve_bag2_exact(vec, obs, csr, rm, u_pair, p0, s0, opp_posterior=opp_post, out_exact_wp=o_r)
                            wp_as1 = round(float(o_r["exact_wp"][0]), 4)
                            wp_ex = round(float(o_r["exact_wp"][1]), 4)
                            reg_bps = round(float(o_r["exact_wp"][1] - o_r["exact_wp"][0]) * 1e4, 2)
                        res_q.put({
                            "kind": "early_exit_audit", "pair_idx": pid, "g_idx": gi, "ply": ply,
                            "bag": bag, "exit_kind": exit_kind, "as1_wp": round(as1_wp, 5),
                            "n_legal": n_m, "ms": dt_ms, "flipped": bool(pk != as1_loc),
                            "regret_bps": reg_bps, "wp_as1": wp_as1, "wp_ex": wp_ex,
                            "as1_siu": csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + as1_loc),
                            "ex_siu": csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + pk),
                        })

                    elif kind == "cap_curve":
                        if as1_wp >= 0.99 or as1_wp <= 0.01:
                            continue
                        if bag == 1:
                            specs = [
                                ("m24", 24, 0), ("m48", 48, 0), ("m48_tp4", 48, 4),
                                ("m72", 72, 0), ("m96", 96, 0), ("m144", 144, 0), ("m256", 256, 0),
                            ]
                        else:
                            specs = [
                                ("m16", 16, 0), ("m28", 28, 0), ("m28_tp4", 28, 4),
                                ("m48", 48, 0), ("m72", 72, 0), ("m96", 96, 0),
                            ]
                        picks: dict[str, int] = {}
                        ms_map: dict[str, float] = {}
                        nc_map: dict[str, int] = {}
                        for name, mc, ptp in specs:
                            ks = _select_indices(c_loc, csr, lo, mc, per_tp_k=ptp)
                            nc_map[name] = int(ks.size)
                            torch.cuda.synchronize(device)
                            t0 = time.perf_counter()
                            if bag == 1:
                                pk = int(sr._solve_bag1_exact(vec, obs, rm, c_loc[ks], c_wp[ks], c_sp[ks], opp_posterior=opp_post))
                            else:
                                pk = int(sr._solve_bag2_exact(vec, obs, csr, rm, c_loc[ks], c_wp[ks], c_sp[ks], opp_posterior=opp_post))
                            torch.cuda.synchronize(device)
                            ms_map[name] = round((time.perf_counter() - t0) * 1000.0, 1)
                            picks[name] = pk
                        # Adjudicate all distinct picks cleanly at 256k, bnb=False
                        uniq = sorted(set(picks.values()))
                        reg_map = {name: 0.0 for name, _, _ in specs}
                        wp_map: dict[int, float] = {}
                        if len(uniq) >= 2:
                            u_arr = np.asarray(uniq, dtype=np.int32)
                            o_r = {}
                            p0 = np.full((len(uniq),), 0.5, dtype=np.float32); s0 = np.zeros((len(uniq),), dtype=np.float32)
                            if bag == 1:
                                sr_ref._solve_bag1_exact(vec, obs, rm, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_r)
                            else:
                                sr_ref._solve_bag2_exact(vec, obs, csr, rm, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_r)
                            wp_map = {int(u_arr[i]): float(o_r["exact_wp"][i]) for i in range(len(uniq))}
                            best_w = max(wp_map.values())
                            reg_map = {name: round((best_w - wp_map[picks[name]]) * 1e4, 2) for name, _, _ in specs}
                        res_q.put({
                            "kind": "cap_curve", "pair_idx": pid, "g_idx": gi, "ply": ply,
                            "bag": bag, "n_legal": n_m, "ms": ms_map, "n_cands": nc_map,
                            "disagree": len(uniq) >= 2, "regret_bps": reg_map,
                            "best_rank_among_picks": int(np.where(c_loc == max(wp_map, key=wp_map.get))[0][0]) if wp_map else 0,
                        })
        finally:
            sr_ref.close(); sr.close(); bel_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _ci(arr: list[float]) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "ci95": [0.0, 0.0]}
    m = float(a.mean())
    se = float(a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0
    return {"n": int(a.size), "mean": round(m, 2), "se": round(se, 2), "ci95": [round(m - 1.96 * se, 2), round(m + 1.96 * se, 2)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--meta", default="artifacts/r13/phase1b_meta.json")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--out", default="runs/r14-bag12-completeness-early-exit/report.json")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    t0 = time.perf_counter()

    meta = json.loads(Path(args.meta).read_text())
    sampled_set = set(int(x) for x in meta["sampled_pair_indices"])
    pairs = [json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()]

    tasks = []
    # Part B: ALL bag 1-2 turns across all 512 pairs that had zb_mode == 'early_exit'
    ee_cnt = 0
    for p in pairs:
        pid = int(p["pair_idx"])
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) == 0 and int(t["bag_before"]) in (1, 2) and t.get("zb_mode") == "early_exit":
                    tasks.append({"kind": "early_exit_audit", "pair_idx": pid, "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    ee_cnt += 1

    # Part A: fresh unsampled split non-decided bag 1 (64 raw -> ~48-55 non-decided) & bag 2 (48 raw -> ~32-40)
    c1, c2 = 0, 0
    for p in pairs:
        pid = int(p["pair_idx"])
        if pid in sampled_set:
            continue
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) != 0 or t.get("zb_mode") == "early_exit":
                    continue
                b = int(t["bag_before"])
                if b == 1 and c1 < 64:
                    tasks.append({"kind": "cap_curve", "pair_idx": pid, "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    c1 += 1
                elif b == 2 and c2 < 48:
                    tasks.append({"kind": "cap_curve", "pair_idx": pid, "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    c2 += 1

    print(f"[R14 Bag1-2 Audit] Launching {len(tasks)} tasks (early_exit={ee_cnt}, cap_b1={c1}, cap_b2={c2})", flush=True)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for it in tasks:
        tq.put(it)
    for _ in range(nw):
        tq.put(None)
    procs = [ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, tq, rq)) for w in range(nw)]
    for pr in procs:
        pr.start()

    rows_ee, rows_cap = [], []
    dw = 0
    while dw < nw:
        m = rq.get()
        if m["kind"] == "error":
            tq.cancel_join_thread(); rq.cancel_join_thread()
            for pr in procs:
                if pr.is_alive(): pr.kill()
            print(f"FATAL worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
        if m["kind"] == "done":
            dw += 1
        elif m["kind"] == "early_exit_audit":
            rows_ee.append(m)
        else:
            rows_cap.append(m)
    for pr in procs:
        pr.join()

    # Summarize Part B (early_exit)
    ee_sum = {}
    for label, fn in [
        ("ALL_bag12", lambda x: True),
        ("bag1_ge99", lambda x: x["bag"] == 1 and x["exit_kind"] == "decided_win_ge99"),
        ("bag1_le01", lambda x: x["bag"] == 1 and x["exit_kind"] == "decided_loss_le01"),
        ("bag2_ge99", lambda x: x["bag"] == 2 and x["exit_kind"] == "decided_win_ge99"),
        ("bag2_le01", lambda x: x["bag"] == 2 and x["exit_kind"] == "decided_loss_le01"),
    ]:
        sub = [x for x in rows_ee if fn(x)]
        ms = np.array([x["ms"] for x in sub], dtype=np.float64) if sub else np.zeros((1,))
        ee_sum[label] = {
            "n_turns": len(sub),
            "n_flipped": sum(1 for x in sub if x["flipped"]),
            "n_pos_regret_gt100bps": sum(1 for x in sub if x["regret_bps"] > 100.0),
            "regret_bps": _ci([x["regret_bps"] for x in sub]),
            "max_regret_bps": round(max((x["regret_bps"] for x in sub), default=0.0), 1),
            "mean_ms": round(float(ms.mean()), 1) if sub else 0.0,
            "p50_ms": round(float(np.percentile(ms, 50)), 1) if sub else 0.0,
            "p95_ms": round(float(np.percentile(ms, 95)), 1) if sub else 0.0,
        }

    # Summarize Part A (cap curves)
    cap_sum = {}
    for bag, names in [
        (1, ["m24", "m48", "m48_tp4", "m72", "m96", "m144", "m256"]),
        (2, ["m16", "m28", "m28_tp4", "m48", "m72", "m96"]),
    ]:
        sub = [x for x in rows_cap if x["bag"] == bag]
        out_b = {"n_turns": len(sub), "n_any_disagree": sum(1 for x in sub if x["disagree"]), "arms": {}}
        for nm in names:
            ms = np.array([x["ms"][nm] for x in sub], dtype=np.float64) if sub else np.zeros((1,))
            out_b["arms"][nm] = {
                "mean_cands": round(float(np.mean([x["n_cands"][nm] for x in sub])), 1) if sub else 0.0,
                "mean_ms": round(float(ms.mean()), 1) if sub else 0.0,
                "p50_ms": round(float(np.percentile(ms, 50)), 1) if sub else 0.0,
                "p95_ms": round(float(np.percentile(ms, 95)), 1) if sub else 0.0,
                "regret_bps": _ci([x["regret_bps"][nm] for x in sub]),
                "n_regret_gt100bps": sum(1 for x in sub if x["regret_bps"][nm] > 100.0),
            }
        cap_sum[f"bag{bag}"] = out_b

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "part_a_cap_curves": cap_sum,
        "part_b_early_exit_audit": ee_sum,
        "top_early_exit_flips": sorted([x for x in rows_ee if x["regret_bps"] > 50.0], key=lambda x: x["regret_bps"], reverse=True)[:25],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE | {report['elapsed_sec']}s] Wrote {out_p}", flush=True)
    print("Cap Curves:", json.dumps(cap_sum, indent=2), flush=True)
    print("Early Exit Audit:", json.dumps(ee_sum, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
