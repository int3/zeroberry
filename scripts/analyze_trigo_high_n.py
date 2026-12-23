#!/usr/bin/env python3
"""High-N Exact-EG Paired CRN Analysis of Nigel Richards's iconic 2013 NSC `15B TRIGO (+9)` setup.

Position: Ben Schoenbrun vs. Nigel Richards, 2013 NSC Round 16 (`web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg`),
Ply 22, `bag = 6`, Nigel holding `?EGIORT`, trailing `311-367 (-56)`.
Nigel played the legendary 9-point setup `15B.TRIGO` keeping `?E` to threaten `c8 THrEAPER +82`.

Evaluates Top-12 Stage-1 AS candidates (+ `15B.TRIGO` + top bingos) under 3 priors (`Uniform`, `Belief v2`,
and `Oracle CGINNST`) using `R = 4,096` paired CRN worlds rolled out with `AS-10L` to exact `bag == 0`
alpha-beta (`128k` MovegenBudget + `late_eg_retry=True`, `late_eg_no_trunc_fw=True`).
"""

from __future__ import annotations

import argparse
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
from zeroberry.gcg_redactor import reconstruct_public_state, redact_gcg_to_public_payload
from zeroberry.macondo_bridge import csr_move_to_siu
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy


def _worker(wid: int, gpu_id: int, weights_dir: str, cgp: str, turn_num: int, cands_ml: list[int], eg_budget: int, task_q: mp.Queue, res_q: mp.Queue) -> None:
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
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=8, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
        )
        q_pol = as_pol.proposal_policy
        M = len(cands_ml)
        c_arr = np.asarray(cands_ml, dtype=np.int32)
        S = 128
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as pvec, VecGameEnv(ctx, batch_size=S, num_threads=2) as sim_vec:
                pvec.load_cgp(cgp, slot=0, turn_number=turn_num)
                obs0, _ = pvec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                root_mover = int(obs0.player_on_turn[0])
                src_buf = np.full((S,), -1, dtype=np.int32)
                c_buf = np.zeros((S,), dtype=np.int32)
                s_buf = np.zeros((S,), dtype=np.uint64)
                lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    tag = str(task["tag"])
                    seeds = np.asarray(task["seeds"], dtype=np.uint64)
                    opp_lv = task["opp_leaves"]  # [R, 27] or None
                    R = int(seeds.size)
                    out_wp = np.zeros((M, R), dtype=np.float64)
                    exact_cnt = 0
                    tot_worlds = M * R

                    all_m = np.repeat(np.arange(M, dtype=np.int32), R)
                    all_r = np.tile(np.arange(R, dtype=np.int32), M)
                    for st in range(0, all_m.size, S):
                        en = min(st + S, all_m.size)
                        nu = en - st
                        bm, br = all_m[st:en], all_r[st:en]
                        src_buf[:nu] = 0
                        if nu < S:
                            src_buf[nu:] = -1
                        c_buf[:nu] = c_arr[bm]
                        s_buf[:nu] = seeds[br]
                        if opp_lv is not None:
                            lv_buf[:nu] = opp_lv[br]
                            if nu < S:
                                lv_buf[nu:] = 0
                            obs_c, csr_c = sim_vec.fork_crn_opp_leave_csr(
                                pvec, src_buf, c_buf, s_buf, lv_buf, None, sort_by_equity=False, sort_moves=False
                            )
                        else:
                            obs_c, csr_c = sim_vec.fork_crn_csr(
                                pvec, src_buf, c_buf, s_buf, sort_by_equity=False, sort_moves=False
                            )
                        wp_ch = np.zeros((nu,), dtype=np.float64)
                        active = np.zeros((S,), dtype=bool); active[:nu] = True
                        term = active & (obs_c.game_over == 1)
                        live = active & (obs_c.game_over == 0)
                        solved_ex = np.zeros((nu,), dtype=bool)

                        def _rec(mask):
                            if not np.any(mask):
                                return
                            s0, s1 = sim_vec.get_scores()
                            ti = np.flatnonzero(mask)
                            sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                            wp_ch[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

                        _rec(term)
                        if np.any(term):
                            solved_ex[np.flatnonzero(term)] = True

                        for _ply in range(32):
                            if not np.any(live):
                                break
                            acts = np.full((S,), -1, dtype=np.int32)
                            eg_m = live & (obs_c.bag_size == 0)
                            fb_m = np.zeros((S,), dtype=bool)
                            if np.any(eg_m):
                                eb_i, eb_sp, eb_d, eb_st = sim_vec.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8), plies=0, movegen_budget=eg_budget,
                                    first_win=True, return_stats=True,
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
                                        wp_ch[bi] = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                                        live[bi] = False
                                        solved_ex[bi] = True
                                    else:
                                        fb_m[bi] = True
                            if not np.any(live):
                                break
                            pol_m = (live & (~eg_m)) | fb_m
                            if np.any(pol_m):
                                b_pos = pol_m & (obs_c.bag_size > 0)
                                b_zero = pol_m & (obs_c.bag_size == 0)
                                if np.any(b_pos):
                                    acts[b_pos] = as_pol(obs_c, csr_c, b_pos)[b_pos]
                                if np.any(b_zero):
                                    acts[b_zero] = q_pol(obs_c, csr_c, b_zero)[b_zero]
                            obs_c, csr_c = sim_vec.step_obs_gen_csr(
                                move_indices=acts, auto_reply_policy=Policy.NONE,
                                env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False,
                            )
                            tnow = live & (obs_c.game_over == 1)
                            _rec(tnow)
                            live &= ~tnow
                        if np.any(live):
                            _rec(live)
                        exact_cnt += int(solved_ex.sum())
                        out_wp[bm, br] = wp_ch

                    res_q.put({"kind": "chunk", "tag": tag, "chunk_id": int(task["chunk_id"]), "wp": out_wp, "exact": exact_cnt, "tot": tot_worlds})
        finally:
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcg", default="web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--r-worlds", type=int, default=4096)
    ap.add_argument("--eg-budget", type=int, default=128_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--gpus", default="0,1,2,3,5,6")
    ap.add_argument("--out", default="runs/r14-trigo-high-n/report.json")
    args = ap.parse_args()
    t0 = time.perf_counter()

    gcg_lines = Path(args.gcg).read_text(encoding="utf-8").splitlines()
    prefix = []
    for ln in gcg_lines:
        if "TRIGO" in ln:
            break
        prefix.append(ln)
    payload = redact_gcg_to_public_payload("\n".join(prefix), "?EGIORT")
    rel = load_release_defaults(args.weights_dir, preset="search")
    ctx = GameContext()
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device="cuda:0", use_bf16=True,
        rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=4,
    )
    bel_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device="cuda:0", observer_q_ckpt=rel["belief_observer_q"],
        use_bf16=True, num_samples=int(args.r_worlds), defensive_eps=0.15, logit_scale=1.0,
        max_bag=86, min_bag=1, num_threads=4, q_policy=as_ens.proposal_policy,
    )
    pub = reconstruct_public_state(payload, hist_len=int(bel_pol.model.config.hist_len))
    with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
        vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        _, cl, cw, cs, nc = as_ens.score_top_k(obs, csr, np.array([True], dtype=np.bool_), top_k=hi - lo)
        nc0 = int(nc[0])
        cands = []
        seen_ml = set()
        for i in range(min(14, nc0)):
            ml = int(cl[0, i])
            seen_ml.add(ml)
            cands.append({
                "ml": ml, "siu": csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml),
                "score": int(csr.score[lo + ml]), "as_rank": i + 1, "as_wp": round(float(cw[0, i]), 4),
            })
        # Generate Belief v2 posterior leaves
        opp_post = None
        if pub.prev_opp_board_tiles is not None and pub.last_public_opp_move is not None and pub.prev_opp_cgp is not None:
            pv0.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)
            opp_post = bel_pol.infer(
                obs, pv0, pub.prev_opp_board_tiles, pub.last_public_opp_move, pub.last_opp_score, pub.opp_hist_array, np.random.default_rng(20261223)
            )
    bel_pol.close(); as_ens.close(); ctx.close()

    R = int(args.r_worlds)
    rng = np.random.default_rng(20261223)
    seeds_all = rng.integers(1, (1 << 63) - 1, size=R, dtype=np.uint64)
    oracle_lv = np.zeros((R, ALPHABET_SIZE), dtype=np.uint8)
    for ch in "CGINNST":
        oracle_lv[:, ord(ch) - ord("A") + 1] += 1
    regimes = [
        ("uniform", None),
        ("belief_v2", opp_post.opp_leaves[:R] if opp_post is not None else None),
        ("oracle_CGINNST", oracle_lv),
    ]
    tasks = []
    chunk_sz = 256
    for tag, lv in regimes:
        if tag == "belief_v2" and lv is None:
            continue
        for cid, st in enumerate(range(0, R, chunk_sz)):
            en = min(st + chunk_sz, R)
            tasks.append({"tag": tag, "chunk_id": cid, "seeds": seeds_all[st:en], "opp_leaves": None if lv is None else lv[st:en]})

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for t in tasks: tq.put(t)
    for _ in range(nw): tq.put(None)
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, pub.current_cgp, pub.turn_number, [c["ml"] for c in cands], args.eg_budget, tq, rq),
        )
        for w in range(nw)
    ]
    for p in procs: p.start()

    chunks: dict[str, dict[int, np.ndarray]] = {}
    ex_tot: dict[str, list[int]] = {}
    done = 0
    while done < nw:
        m = rq.get()
        if m["kind"] == "done": done += 1
        elif m["kind"] == "error":
            for p in procs: p.terminate()
            raise RuntimeError(m["error"])
        else:
            chunks.setdefault(m["tag"], {})[m["chunk_id"]] = m["wp"]
            a = ex_tot.setdefault(m["tag"], [0, 0])
            a[0] += m["exact"]; a[1] += m["tot"]
    for p in procs: p.join()

    report: dict[str, Any] = {"elapsed_sec": round(time.perf_counter() - t0, 2), "bag": int(pub.bag_size), "R": R, "regimes": {}}
    for tag, cmap in chunks.items():
        wp_mat = np.concatenate([cmap[k] for k in sorted(cmap)], axis=1)  # [M, R]
        means = wp_mat.mean(axis=1)
        ord_i = np.argsort(-means)
        best_i = int(ord_i[0])
        rows = []
        for rk, ci in enumerate(ord_i):
            w = wp_mat[ci]
            d = w - wp_mat[best_i]
            se = float(w.std(ddof=1) / math.sqrt(R))
            dse = float(d.std(ddof=1) / math.sqrt(R)) if ci != best_i else 0.0
            rows.append({
                "rank": rk + 1, "siu": cands[ci]["siu"], "score": cands[ci]["score"], "as_rank": cands[ci]["as_rank"],
                "wp_pct": round(float(means[ci]) * 100, 2), "ci95_pct": round(1.96 * se * 100, 2),
                "delta_vs_1_pct": round(float(d.mean()) * 100, 2), "delta_ci95_pct": round(1.96 * dse * 100, 2),
                "z_vs_1": round(float(d.mean() / dse), 2) if dse > 1e-12 else 0.0,
            })
        ex, tot = ex_tot[tag]
        report["regimes"][tag] = {"exact_pct": round(100.0 * ex / max(1, tot), 2), "ranking": rows}
        print(f"\n=== TRIGO 2013 NSC [{tag}] (exact={report['regimes'][tag]['exact_pct']}%) ===")
        for rw in rows[:10]:
            print(f"  #{rw['rank']:2d} {rw['siu']:14s} (+{rw['score']:2d}, AS#{rw['as_rank']:2d}) | {rw['wp_pct']:5.2f}% +- {rw['ci95_pct']:4.2f}% | d={rw['delta_vs_1_pct']:+5.2f}% (z={rw['z_vs_1']:+5.2f})")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[TRIGO High-N DONE in {report['elapsed_sec']}s] -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
