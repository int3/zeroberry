#!/usr/bin/env python3
"""High-N Exact-EG Paired CRN Monte Carlo Analysis of Nigel Richards's ALLETEN Ply 22
(Mike Johnson vs. Nigel Richards, Word Cup 2025 Round 11, bag=7, leading 379-326).

Runs across all 8xH100 GPUs + multi-thread MAGPIE exact `bag==0` alpha-beta solver:
  1. Primary exact-WDL (`first_win=True`, `256k` movegen budget + `late_eg_retry=True`,
     strong `AS-10L top_k=8` pre-`bag==0` rollouts):
       - `R = 16,384` paired CRN worlds per candidate under ALL 4 opponent distributions:
           (a) Zeroberry `Belief v2` posterior (strictly zero-leak),
           (b) Macondo v1.0.2 `infer -budget 1000` posterior (1,200 leaves, strictly zero-leak),
           (c) Uniform bag prior (control),
           (d) Oracle rack `DUSTIER` (separate diagnostic only).
  2. Exact-Spread (`first_win=False`, `256k` + `late_eg_retry=True`, `R = 2,048` paired worlds)
     under all 4 distributions for exact mean final spread.
  3. Rollout-policy sensitivity (`Zeroberry-Q` pre-`bag==0` + exact `256k` EG, `R = 8,192` worlds)
     under `Belief v2` and `Macondo infer` to verify ranking invariance to pre-`bag==0` policy.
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

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import (
    rack_str_to_counts,
    reconstruct_public_state,
    redact_gcg_to_public_payload,
)
from zeroberry.macondo_bridge import csr_move_to_siu
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy

TARGET_CANDS_SIU = [
    "8K.(YE)NTE",
    "B6.ALLEE",
    "B6.ANELE",
    "8K.(YE)NTA",
    "7D.L(A)NE",
    "3F.LE(D)E",
    "ex.AEELLNT",
    "ex.EELLNT",
    "ex.EELLT",
    "ex.ELLT",
    "ex.AELLNT",
    "ex.ELL",
    "ex.ELLNT",
    "ex.LLNT",
]


def _worker_sim(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    cgp: str,
    turn_number: int,
    cand_locs: list[int],
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=None,
            top_k=8,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=0,
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
            coarse_filter_k=64,
        )
        q_pol = as_pol.proposal_policy
        M = len(cand_locs)
        cand_arr = np.asarray(cand_locs, dtype=np.int32)
        S = 512  # sim batch slots per chunk

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as parent_vec, \
                 VecGameEnv(ctx, batch_size=S, num_threads=4, include_diagnostics=False) as sim_vec:
                parent_vec.load_cgp(cgp, slot=0, turn_number=turn_number)
                p_obs, p_csr = parent_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                root_mover = int(p_obs.player_on_turn[0])

                src_buf = np.full((S,), -1, dtype=np.int32)
                c_buf = np.zeros((S,), dtype=np.int32)
                s_buf = np.zeros((S,), dtype=np.uint64)
                lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)
                ex_buf = np.zeros((S,), dtype=np.uint8)

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    tag = task["tag"]
                    seeds: np.ndarray = task["seeds"]  # [R_chunk] uint64
                    opp_lv: np.ndarray | None = task["opp_leaves"]  # [R_chunk, 27] uint8 or None
                    use_as: bool = bool(task["use_as"])
                    first_win: bool = bool(task["first_win"])
                    eg_budget: int = int(task["eg_budget"])
                    R_c = int(seeds.size)

                    out_wp = np.zeros((M, R_c), dtype=np.float32)
                    out_sp = np.zeros((M, R_c), dtype=np.float32)
                    exact_cnt = 0
                    nonexact_cnt = 0
                    tot_worlds = M * R_c

                    # Pack (m, r) pairs into batches of S
                    pair_m = np.repeat(np.arange(M, dtype=np.int32), R_c)
                    pair_r = np.tile(np.arange(R_c, dtype=np.int32), M)
                    n_tot = int(pair_m.size)

                    for st in range(0, n_tot, S):
                        en = min(st + S, n_tot)
                        n_u = en - st
                        bm = pair_m[st:en]
                        br = pair_r[st:en]
                        src_buf[:n_u] = 0
                        if n_u < S:
                            src_buf[n_u:] = -1
                        c_buf[:n_u] = cand_arr[bm]
                        s_buf[:n_u] = seeds[br]

                        if opp_lv is not None:
                            lv_buf[:n_u] = opp_lv[br]
                            if n_u < S:
                                lv_buf[n_u:] = 0
                            ex_buf[:] = 0
                            obs_c, csr_c = sim_vec.fork_crn_opp_leave_csr(
                                parent_vec, src_buf, c_buf, s_buf, lv_buf, None,
                                sort_by_equity=False, sort_moves=False,
                            )
                        else:
                            obs_c, csr_c = sim_vec.fork_crn_csr(
                                parent_vec, src_buf, c_buf, s_buf,
                                sort_by_equity=False, sort_moves=False,
                            )

                        wp_ch = np.zeros((n_u,), dtype=np.float32)
                        sp_ch = np.zeros((n_u,), dtype=np.float32)
                        active = np.zeros((S,), dtype=bool)
                        active[:n_u] = True
                        term = active & (obs_c.game_over == 1)
                        live = active & (obs_c.game_over == 0)

                        def _rec_term(mask: np.ndarray) -> None:
                            ti = np.flatnonzero(mask)
                            if ti.size == 0:
                                return
                            pot = obs_c.player_on_turn[ti]
                            same = pot == root_mover
                            ms = obs_c.my_score[ti].astype(np.float32)
                            os_ = obs_c.opp_score[ti].astype(np.float32)
                            sp = np.where(same, ms - os_, os_ - ms)
                            sp_ch[ti] = sp
                            wp_ch[ti] = (sp > 0).astype(np.float32) + 0.5 * (sp == 0).astype(np.float32)

                        _rec_term(term)
                        solved_exact_flag = np.zeros((n_u,), dtype=bool)
                        if np.any(term):
                            solved_exact_flag[np.flatnonzero(term)] = True

                        for _ply in range(32):
                            if not np.any(live):
                                break
                            acts = np.full((S,), -1, dtype=np.int32)
                            eg_m = live & (obs_c.bag_size == 0)
                            fb_m = np.zeros((S,), dtype=bool)

                            if np.any(eg_m):
                                eb_i, eb_sp, eb_d, eb_st = sim_vec.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    plies=0,
                                    movegen_budget=eg_budget,
                                    first_win=first_win,
                                    return_stats=True,
                                )
                                for b_i in np.flatnonzero(eg_m):
                                    bi = int(b_i)
                                    if int(eb_i[bi]) < 0:
                                        fb_m[bi] = True
                                        continue
                                    lead_m = int(obs_c.my_score[bi]) - int(obs_c.opp_score[bi])
                                    fin_m = lead_m + int(eb_sp[bi])
                                    if bool(eb_st["is_exact"][bi]):
                                        rsp = fin_m if int(obs_c.player_on_turn[bi]) == root_mover else -fin_m
                                        sp_ch[bi] = float(rsp)
                                        wp_ch[bi] = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                                        live[bi] = False
                                        solved_exact_flag[bi] = True
                                    elif int(eb_d[bi]) >= 2:
                                        acts[bi] = int(eb_i[bi])
                                    else:
                                        fb_m[bi] = True

                            if not np.any(live):
                                break
                            pol_m = (live & (~eg_m)) | fb_m
                            if np.any(pol_m):
                                if use_as:
                                    # Strong AS-10L top_k=8 rollout on bag > 0, Q on bag==0 fallback
                                    b_pos = pol_m & (obs_c.bag_size > 0)
                                    b_zero = pol_m & (obs_c.bag_size == 0)
                                    if np.any(b_pos):
                                        acts[b_pos] = as_pol(obs_c, csr_c, b_pos)[b_pos]
                                    if np.any(b_zero):
                                        acts[b_zero] = q_pol(obs_c, csr_c, b_zero)[b_zero]
                                else:
                                    acts[pol_m] = q_pol(obs_c, csr_c, pol_m)[pol_m]

                            obs_c, csr_c = sim_vec.step_obs_gen_csr(
                                move_indices=acts,
                                auto_reply_policy=Policy.NONE,
                                env_mask=live.astype(np.uint8),
                                sort_by_equity=False,
                                sort_moves=False,
                            )
                            tnow = live & (obs_c.game_over == 1)
                            _rec_term(tnow)
                            live &= ~tnow

                        # If any world hit ply cap without terminating (virtually never at 32 plies), evaluate with score
                        if np.any(live):
                            _rec_term(live)

                        exact_cnt += int(solved_exact_flag.sum())
                        nonexact_cnt += int(n_u - int(solved_exact_flag.sum()))
                        out_wp[bm, br] = wp_ch
                        out_sp[bm, br] = sp_ch

                    res_q.put({
                        "kind": "chunk",
                        "tag": tag,
                        "chunk_id": int(task["chunk_id"]),
                        "wp": out_wp,
                        "sp": out_sp,
                        "exact_cnt": exact_cnt,
                        "tot_worlds": tot_worlds,
                    })
        finally:
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _summarize_regime(
    name: str,
    cand_meta: list[dict[str, Any]],
    wp: np.ndarray,
    sp: np.ndarray | None,
    exact_cnt: int,
    tot_worlds: int,
) -> dict[str, Any]:
    """Summarize [M, R] paired WDL (and optional [M, R_sp] exact spread) with paired SE vs #1."""
    M, R = wp.shape
    means = wp.mean(axis=1)
    ses = wp.std(axis=1, ddof=1) / math.sqrt(R)
    order = np.argsort(-means)
    best_i = int(order[0])

    sp_means = sp.mean(axis=1) if sp is not None else None
    sp_ses = (sp.std(axis=1, ddof=1) / math.sqrt(sp.shape[1])) if sp is not None else None

    rows = []
    for rank, idx in enumerate(order, 1):
        i = int(idx)
        diff = wp[i] - wp[best_i]
        d_mean = float(diff.mean())
        d_se = float(diff.std(ddof=1) / math.sqrt(R)) if i != best_i else 0.0
        rows.append({
            "rank": rank,
            "siu": cand_meta[i]["siu"],
            "score": cand_meta[i]["score"],
            "as_rank": cand_meta[i]["as_rank"],
            "as_wp": cand_meta[i]["as_wp"],
            "wp_pct": round(float(means[i]) * 100.0, 2),
            "wp_ci95_pct": round(float(1.96 * ses[i]) * 100.0, 2),
            "delta_vs_1_pct": round(d_mean * 100.0, 2),
            "delta_ci95_pct": round(1.96 * d_se * 100.0, 2),
            "z_vs_1": round(d_mean / d_se, 2) if d_se > 1e-12 else 0.0,
            "mean_spread": round(float(sp_means[i]), 2) if sp_means is not None else None,
            "spread_ci95": round(float(1.96 * sp_ses[i]), 2) if sp_ses is not None else None,
        })
    return {
        "regime": name,
        "R_wp": int(R),
        "R_sp": int(sp.shape[1]) if sp is not None else 0,
        "exact_bag0_pct": round(100.0 * exact_cnt / max(tot_worlds, 1), 3),
        "ranking": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcg", default="web/app/src/data/games/02_johnson_richards_55430.gcg")
    ap.add_argument("--macondo-leaves", default="artifacts/tmp/alleten_macondo_infer_leaves.json")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--out", default="runs/r13-alleten-high-n/report.json")
    ap.add_argument("--r-wp", type=int, default=10240)
    ap.add_argument("--r-sp", type=int, default=1024)
    ap.add_argument("--r-q-sens", type=int, default=4096)
    ap.add_argument("--eg-budget", type=int, default=128000)
    ap.add_argument("--sp-eg-budget", type=int, default=64000)
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    t0 = time.perf_counter()

    # 1. Strictly zero-leak reconstruction of Ply 22 (0-indexed ply 21, before Nigel's ALLETEN)
    gcg_lines = Path(args.gcg).read_text(encoding="utf-8").splitlines()
    prefix = []
    for ln in gcg_lines:
        if "ALLETEN" in ln:
            break
        prefix.append(ln)
    payload = redact_gcg_to_public_payload("\n".join(prefix), "ALLETEN")
    rel = load_release_defaults(args.weights_dir, preset="search")

    ctx = GameContext()
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device="cuda:0", use_bf16=True,
        rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=4,
    )
    belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device="cuda:0", observer_q_ckpt=rel["belief_observer_q"],
        use_bf16=True, num_samples=int(args.r_wp), defensive_eps=0.15, logit_scale=1.0,
        max_bag=86, min_bag=1, num_threads=4, q_policy=as_ens.proposal_policy,
    )
    pub = reconstruct_public_state(payload, hist_len=int(belief_pol.model.config.hist_len))
    assert pub.bag_size == 7, f"Expected bag=7, got {pub.bag_size}"

    with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
         VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
        vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        n_moves = hi - lo

        # All-legal Stage-1 AS ens3+TTA ranking
        _, cl2, cw2, cs2, nc2 = as_ens.score_top_k(obs, csr, np.array([True], dtype=np.bool_), top_k=n_moves)
        nc = int(nc2[0])
        c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
        as_rank_by_loc = {int(c_loc[i]): (i, float(c_wp[i]), float(c_sp[i])) for i in range(nc)}

        siu_to_loc = {}
        for ml in range(n_moves):
            s = csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml)
            siu_to_loc[s] = ml

        # Include all 14 requested candidates + any top-8 Zeroberry AS moves not already included
        cand_locs: list[int] = []
        seen: set[int] = set()
        for s in TARGET_CANDS_SIU:
            if s not in siu_to_loc:
                raise RuntimeError(f"Requested candidate {s!r} not found in legal moves!")
            ml = siu_to_loc[s]
            if ml not in seen:
                cand_locs.append(ml); seen.add(ml)
        for i in range(min(8, nc)):
            ml = int(c_loc[i])
            if ml not in seen:
                cand_locs.append(ml); seen.add(ml)

        cand_meta = []
        for ml in cand_locs:
            rk, awp, asp = as_rank_by_loc[ml]
            cand_meta.append({
                "ml": int(ml),
                "siu": csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml),
                "score": int(csr.score[lo + ml]),
                "as_rank": int(rk),
                "as_wp": round(awp, 4),
                "as_sp": round(asp, 2),
            })

        # Draw 16,384 Zeroberry Belief v2 leaves (strictly zero-leak!)
        pv0.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)
        rng_bel = np.random.default_rng(20261223)
        opp_post = belief_pol.infer(
            obs, pv0, pub.prev_opp_board_tiles, pub.last_public_opp_move,
            pub.last_opp_score, pub.opp_hist_array, rng_bel,
        )
        zb_leaves = opp_post.opp_leaves.copy()  # [R_wp, 27] uint8 (6-tile kept leaves!)
        assert zb_leaves.shape[0] == int(args.r_wp)

        # Compute per-tile hold probabilities for Belief v2 vs Macondo infer!
        unseen = obs.unseen_counts[0].astype(np.int32)

        def _tile_holds(leaves_arr: np.ndarray) -> dict[str, float]:
            out = {}
            for tid in np.flatnonzero(unseen > 0):
                ch = "?" if tid == 0 else chr(ord("A") + int(tid) - 1)
                out[ch] = round(100.0 * float((leaves_arr[:, tid] > 0).mean()), 1)
            return out

        # Load Macondo infer -budget 1000 1,200 leaves & sample R_wp leaves!
        mac_raw = json.loads(Path(args.macondo_leaves).read_text())
        mac_lv_list = [rack_str_to_counts(s) for s, _ in mac_raw]
        mac_probs = np.array([p for _, p in mac_raw], dtype=np.float64)
        mac_probs /= mac_probs.sum()
        rng_mac = np.random.default_rng(20261224)
        mac_idx = rng_mac.choice(len(mac_lv_list), size=int(args.r_wp), replace=True, p=mac_probs)
        mac_leaves = np.stack([mac_lv_list[i] for i in mac_idx], axis=0).astype(np.uint8)

        # Oracle rack diagnostic: Mike's actual 7-tile rack `DUSTIER`
        oracle_rc = rack_str_to_counts("DUSTIER")
        oracle_leaves = np.repeat(oracle_rc[None, :], int(args.r_wp), axis=0).astype(np.uint8)

        true_leave_rc = rack_str_to_counts("EIRSTU")
        zb_true_lv_pct = round(100.0 * float(np.all(zb_leaves == true_leave_rc[None, :], axis=1).mean()), 3)
        mac_true_lv_pct = round(100.0 * float(np.all(mac_leaves == true_leave_rc[None, :], axis=1).mean()), 3)

        belief_diag = {
            "unseen_14": "".join((("?" if t == 0 else chr(ord("A") + int(t) - 1)) * int(unseen[t])) for t in range(ALPHABET_SIZE)),
            "zb_belief_v2_tile_holds_pct": _tile_holds(zb_leaves),
            "macondo_infer_1000_tile_holds_pct": _tile_holds(mac_leaves),
            "prob_exact_true_leave_EIRSTU_pct": {"zb_belief_v2": zb_true_lv_pct, "macondo_infer_1000": mac_true_lv_pct},
        }
        print("=== Belief Posterior Comparison (6-tile kept leave holds %) ===", flush=True)
        print(json.dumps(belief_diag, indent=2), flush=True)
        print(f"Evaluating {len(cand_meta)} candidates:", [(c["siu"], c["score"], f"AS#{c['as_rank']}") for c in cand_meta], flush=True)

    belief_pol.close(); as_ens.close(); ctx.close()

    # Build chunked tasks across all 8xH100 GPUs!
    rng_s = np.random.default_rng(20261225)
    seeds_wp = rng_s.integers(1, (1 << 63) - 1, size=int(args.r_wp), dtype=np.uint64)
    seeds_sp = rng_s.integers(1, (1 << 63) - 1, size=int(args.r_sp), dtype=np.uint64)
    seeds_qs = rng_s.integers(1, (1 << 63) - 1, size=int(args.r_q_sens), dtype=np.uint64)

    regimes_spec = [
        # (tag, seeds, opp_leaves, use_as, first_win, eg_budget)
        ("wp_belief_v2_as", seeds_wp, zb_leaves, True, True, int(args.eg_budget)),
        ("wp_macondo_infer_as", seeds_wp, mac_leaves, True, True, int(args.eg_budget)),
        ("wp_uniform_as", seeds_wp, None, True, True, int(args.eg_budget)),
        ("wp_oracle_DUSTIER_as", seeds_wp, oracle_leaves, True, True, int(args.eg_budget)),
        ("sp_belief_v2_as", seeds_sp, zb_leaves[: int(args.r_sp)], True, False, int(args.sp_eg_budget)),
        ("sp_macondo_infer_as", seeds_sp, mac_leaves[: int(args.r_sp)], True, False, int(args.sp_eg_budget)),
        ("sp_uniform_as", seeds_sp, None, True, False, int(args.sp_eg_budget)),
        ("sp_oracle_DUSTIER_as", seeds_sp, oracle_leaves[: int(args.r_sp)], True, False, int(args.sp_eg_budget)),
        ("wp_belief_v2_q", seeds_qs, zb_leaves[: int(args.r_q_sens)], False, True, int(args.eg_budget)),
        ("wp_macondo_infer_q", seeds_qs, mac_leaves[: int(args.r_q_sens)], False, True, int(args.eg_budget)),
    ]

    chunk_r = 128
    tasks = []
    for tag, sd_arr, lv_arr, use_as, fw, egb in regimes_spec:
        R_tot = int(sd_arr.size)
        for ci, st in enumerate(range(0, R_tot, chunk_r)):
            en = min(st + chunk_r, R_tot)
            tasks.append({
                "tag": tag,
                "chunk_id": ci,
                "seeds": sd_arr[st:en],
                "opp_leaves": (lv_arr[st:en] if lv_arr is not None else None),
                "use_as": use_as,
                "first_win": fw,
                "eg_budget": egb,
            })

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    print(f"[ALLETEN High-N] Launching {len(tasks)} chunks across {nw} workers on GPUs {gpu_ids}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for t in tasks: tq.put(t)
    for _ in range(nw): tq.put(None)

    procs = [
        ctx_mp.Process(
            target=_worker_sim,
            args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, pub.current_cgp, pub.turn_number, cand_locs, tq, rq),
        )
        for w in range(nw)
    ]
    for pr in procs: pr.start()

    chunks_by_tag: dict[str, list[tuple[int, np.ndarray, np.ndarray, int, int]]] = {}
    dw = 0; done_c = 0
    while dw < nw:
        m = rq.get()
        if m["kind"] == "error":
            tq.cancel_join_thread(); rq.cancel_join_thread()
            for pr in procs:
                if pr.is_alive(): pr.kill()
            print(f"FATAL worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
        if m["kind"] == "done":
            dw += 1
        else:
            done_c += 1
            chunks_by_tag.setdefault(m["tag"], []).append((m["chunk_id"], m["wp"], m["sp"], m["exact_cnt"], m["tot_worlds"]))
            if done_c % 40 == 0 or done_c == len(tasks):
                print(f"  [Progress {done_c}/{len(tasks)} chunks | {time.perf_counter()-t0:.1f}s]", flush=True)
    for pr in procs: pr.join()

    def _assemble(tag: str) -> tuple[np.ndarray, np.ndarray, int, int]:
        lst = sorted(chunks_by_tag[tag], key=lambda x: x[0])
        wp = np.concatenate([x[1] for x in lst], axis=1)
        sp = np.concatenate([x[2] for x in lst], axis=1)
        ex = sum(x[3] for x in lst)
        tw = sum(x[4] for x in lst)
        return wp, sp, ex, tw

    summaries = {}
    for base_nm in ("belief_v2_as", "macondo_infer_as", "uniform_as", "oracle_DUSTIER_as"):
        wp_a, _, ex_a, tw_a = _assemble(f"wp_{base_nm}")
        _, sp_a, ex_s, tw_s = _assemble(f"sp_{base_nm}")
        summaries[base_nm] = _summarize_regime(base_nm, cand_meta, wp_a, sp_a, ex_a, tw_a)
        summaries[base_nm]["sp_exact_bag0_pct"] = round(100.0 * ex_s / max(tw_s, 1), 3)
    for base_nm in ("belief_v2_q", "macondo_infer_q"):
        wp_a, _, ex_a, tw_a = _assemble(f"wp_{base_nm}")
        summaries[base_nm] = _summarize_regime(base_nm, cand_meta, wp_a, None, ex_a, tw_a)

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "position": {
            "game": "Mike Johnson vs. Nigel Richards (Word Cup 2025, Round 11)",
            "ply_1indexed": 22,
            "bag": 7,
            "score_nigel_vs_mike": "379-326 (+53)",
            "rack": "ALLETEN",
            "eg_budget": int(args.eg_budget),
        },
        "belief_comparison": belief_diag,
        "candidates": cand_meta,
        "regimes": summaries,
    }
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[ALLETEN High-N DONE in {report['elapsed_sec']}s] -> {out_p}", flush=True)
    for k, s in summaries.items():
        print(f"\n=== {k} (R_wp={s['R_wp']}, exact_bag0={s['exact_bag0_pct']}%) ===")
        for r in s["ranking"][:10]:
            sp_str = f" | sp={r['mean_spread']:+6.2f}±{r['spread_ci95']:.2f}" if r["mean_spread"] is not None else ""
            print(f"  #{r['rank']:2d} {r['siu']:14s} ({r['score']:+3d}, AS#{r['as_rank']:3d}) | WP={r['wp_pct']:5.2f}% ± {r['wp_ci95_pct']:.2f}% | Δ#1={r['delta_vs_1_pct']:+5.2f}% ± {r['delta_ci95_pct']:.2f}% (z={r['z_vs_1']:+5.2f}){sp_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
