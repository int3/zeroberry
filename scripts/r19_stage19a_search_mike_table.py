#!/usr/bin/env python3
"""Rung 19 Stage 19A-SearchM — Exact Reusable Ply 22 Payoff Table W_searchM(r, b) (`1,346` Racks x `6` Moves).

Uses Mike's precomputed EXACT `OnlineASSearchPolicy` Ply 23 reply (`artifacts/tmp/r19_ply23_search_replies.npz`,
which solves the exact `bag == 2` pre-endgame after `B6.ALLEE` and full search after `ex.*` and `8K.(YE)NTE`)
at Ply 23, followed by 100% exact `bag == 0` alpha-beta (`eg_budget = 128,000`) and 3-model `AS-10L` for any
remaining `bag > 0` plies.

Evaluates `R = 32` uncorrelated paired CRN worlds per rack (`seed = seed_base + r * R + w`, shared ONLY across
the 6 candidate moves `b` for exact CRN, strictly independent across racks!) split into Half A (16) and Half B (16).
"""

from __future__ import annotations

import json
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
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import enumerate_multiset_leaves, log_hypergeom_leaves  # noqa: E402

ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CAND_SIUS = [
    "B6.ALLEE",
    "ex.EELLNT",
    "ex.AEELLNT",
    "ex.EELLT",
    "ex.ELLT",
    "8K.(YE)NTE",
]
# Maps each candidate move to its index in `r19_ply23_search_replies.npz` (`B6.ALLEE`, `ex.EELLNT`, `8K.(YE)NTE`)
CAND_TO_BOARD_IDX = [0, 1, 1, 1, 1, 2]


def _worker(
    gpu_id: int,
    weights_dir: str,
    cgp: str,
    turn_num: int,
    cand_mls: list[int],
    R: int,
    eg_budget: int,
    seed_base: int,
    num_threads: int,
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
        M = len(cand_mls)
        S = 128
        half = R // 2

        with GameContext() as ctx:
            q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
            as_ro = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=8, device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
            )
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as root_v, \
                 VecGameEnv(ctx, batch_size=S, num_threads=num_threads, include_diagnostics=False) as sim_v:
                root_v.load_cgp(cgp, slot=0, turn_number=turn_num)
                obs0, _ = root_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                root_mover = int(obs0.player_on_turn[0])
                verified_siu = False

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    r0, r1 = int(task["r0"]), int(task["r1"])
                    racks_chunk = task["racks"]        # [n_r, 27] uint8
                    replies_chunk = task["replies"]    # [n_r, 3] int32
                    replies_sius = task["reply_sius"]  # [n_r, 3] str
                    n_r = r1 - r0

                    wp_a = np.zeros((n_r, M), dtype=np.float64)
                    wp_b = np.zeros((n_r, M), dtype=np.float64)
                    exact_cnt = 0
                    tot_cnt = n_r * M * R

                    triples = [(lr, m_i, w_i) for lr in range(n_r) for m_i in range(M) for w_i in range(R)]
                    for start in range(0, len(triples), S):
                        batch = triples[start : start + S]
                        nu = len(batch)
                        blr = np.array([t[0] for t in batch], dtype=np.int32)
                        bm = np.array([t[1] for t in batch], dtype=np.int32)
                        bw = np.array([t[2] for t in batch], dtype=np.int32)

                        src = np.full((S,), -1, dtype=np.int32); src[:nu] = 0
                        cm = np.zeros((S,), dtype=np.int32); cm[:nu] = [cand_mls[m_i] for m_i in bm]
                        sd = np.zeros((S,), dtype=np.uint64)
                        sd[:nu] = np.uint64(seed_base) + (blr.astype(np.uint64) + np.uint64(r0)) * np.uint64(R) + bw.astype(np.uint64)
                        lvb = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8); lvb[:nu] = racks_chunk[blr]

                        obs_s, csr_s = sim_v.fork_crn_opp_leave_csr(
                            root_v, src, cm, sd, lvb, None, sort_by_equity=False, sort_moves=False
                        )
                        active = np.zeros((S,), dtype=bool); active[:nu] = True
                        done = ~active
                        w_res = np.zeros((S,), dtype=np.float64)
                        ex_b = np.zeros((S,), dtype=bool)

                        # Sanity-verify once per worker that precomputed move_local matches exact SIU!
                        if not verified_siu and nu > 0:
                            bidx0 = CAND_TO_BOARD_IDX[int(bm[0])]
                            ml0 = int(replies_chunk[int(blr[0]), bidx0])
                            bt0 = obs_s.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                            bb0 = obs_s.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
                            lo_v = int(csr_s.move_offsets[0])
                            got_siu = csr_move_to_siu(bt0, bb0, csr_s, lo_v + ml0)
                            exp_siu = str(replies_sius[int(blr[0]), bidx0])
                            assert got_siu == exp_siu, f"Ply 23 reply mismatch: got {got_siu} != expected {exp_siu}"
                            verified_siu = True

                        # Step 0 (Ply 23): Mike executes his EXACT precomputed OnlineASSearchPolicy reply!
                        acts0 = np.zeros((S,), dtype=np.int32)
                        for k_i in range(nu):
                            bidx = CAND_TO_BOARD_IDX[int(bm[k_i])]
                            acts0[k_i] = int(replies_chunk[int(blr[k_i]), bidx])
                        obs_s, csr_s = sim_v.step_obs_gen_csr(
                            acts0, auto_reply_policy=Policy.NONE, env_mask=active.astype(np.uint8),
                            sort_by_equity=False, sort_moves=False,
                        )
                        fin0 = active & (obs_s.game_over != 0)
                        if np.any(fin0):
                            sp = np.where(
                                obs_s.player_on_turn[fin0] == root_mover,
                                obs_s.my_score[fin0].astype(np.int32) - obs_s.opp_score[fin0].astype(np.int32),
                                obs_s.opp_score[fin0].astype(np.int32) - obs_s.my_score[fin0].astype(np.int32),
                            )
                            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                            ex_b[fin0] = True
                            done[fin0] = True

                        step_i = 1
                        while np.any(~done) and step_i < 24:
                            eg_m = (~done) & (obs_s.bag_size == 0)
                            if np.any(eg_m):
                                eb_i, eb_sp, _eb_d, eb_st = sim_v.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    plies=0, movegen_budget=eg_budget, first_win=True, return_stats=True,
                                )
                                ok = eg_m & (eb_i >= 0) & np.asarray(eb_st["is_exact"], dtype=bool)
                                if np.any(ok):
                                    lead_m = obs_s.my_score[ok].astype(np.int32) - obs_s.opp_score[ok].astype(np.int32)
                                    fin_m = lead_m + eb_sp[ok].astype(np.int32)
                                    rsp = np.where(obs_s.player_on_turn[ok] == root_mover, fin_m, -fin_m)
                                    w_res[ok] = np.where(rsp > 0, 1.0, np.where(rsp < 0, 0.0, 0.5))
                                    ex_b[ok] = True
                                    done[ok] = True
                            rem = ~done
                            if not np.any(rem):
                                break
                            _, cl, _, _, _ = as_ro.score_top_k(obs_s, csr_s, rem, top_k=8)
                            acts = np.zeros((S,), dtype=np.int32)
                            for ri, si in enumerate(np.flatnonzero(rem)):
                                acts[int(si)] = int(cl[ri, 0])
                            obs_s, csr_s = sim_v.step_obs_gen_csr(
                                acts, auto_reply_policy=Policy.NONE, env_mask=rem.astype(np.uint8),
                                sort_by_equity=False, sort_moves=False,
                            )
                            newly = rem & (obs_s.game_over != 0)
                            if np.any(newly):
                                sp = np.where(
                                    obs_s.player_on_turn[newly] == root_mover,
                                    obs_s.my_score[newly].astype(np.int32) - obs_s.opp_score[newly].astype(np.int32),
                                    obs_s.opp_score[newly].astype(np.int32) - obs_s.my_score[newly].astype(np.int32),
                                )
                                w_res[newly] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                                ex_b[newly] = True
                                done[newly] = True
                            step_i += 1

                        for k_i in range(nu):
                            lr, mi, wi = int(blr[k_i]), int(bm[k_i]), int(bw[k_i])
                            if wi < half:
                                wp_a[lr, mi] += float(w_res[k_i])
                            else:
                                wp_b[lr, mi] += float(w_res[k_i])
                            if ex_b[k_i]:
                                exact_cnt += 1

                    wp_a /= float(half)
                    wp_b /= float(R - half)
                    res_q.put(("ok", {"r0": r0, "r1": r1, "wp_a": wp_a, "wp_b": wp_b, "exact": exact_cnt, "tot": tot_cnt}))
            as_ro.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    t0 = time.perf_counter()
    weights_dir = "artifacts/weights/v1.5/nwl23"
    R = 32
    eg_budget = 128000
    seed_base = 1200000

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
        unseen = obs.unseen_counts[0].copy()

    pre = np.load(ROOT_DIR / "artifacts/tmp/r19_ply23_search_replies.npz", allow_pickle=True)
    racks_7 = pre["racks_7"]
    reply_mls = pre["reply_mls"]
    reply_sius = pre["reply_sius"]
    leaves_6 = enumerate_multiset_leaves(unseen, 6)
    n_r7, n_l6 = int(racks_7.shape[0]), int(leaves_6.shape[0])

    r7_map = {racks_7[i].tobytes(): i for i in range(n_r7)}
    rows_t, cols_t, probs_t = [], [], []
    for li in range(n_l6):
        rem = unseen.astype(np.int64) - leaves_6[li].astype(np.int64)
        rem_tot = int(rem.sum())
        for tid in np.flatnonzero(rem > 0):
            r7 = leaves_6[li].copy()
            r7[int(tid)] += 1
            rows_t.append(li)
            cols_t.append(r7_map[r7.tobytes()])
            probs_t.append(float(rem[int(tid)]) / float(rem_tot))

    chunk_sz = 48
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    n_tasks = 0
    for r0 in range(0, n_r7, chunk_sz):
        r1 = min(r0 + chunk_sz, n_r7)
        task_q.put({
            "r0": r0, "r1": r1,
            "racks": racks_7[r0:r1],
            "replies": reply_mls[r0:r1],
            "reply_sius": reply_sius[r0:r1],
        })
        n_tasks += 1
    for _ in range(8):
        task_q.put(None)

    print(f"[R19 Stage 19A-SearchM] Evaluating {n_r7} racks x {len(CAND_SIUS)} moves x R={R} with EXACT Ply 23 search replies across 8xH100...", flush=True)
    procs = []
    for g in range(8):
        pr = ctx_mp.Process(
            target=_worker,
            args=(g, weights_dir, pub.current_cgp, pub.turn_number, cand_mls, R, eg_budget, seed_base, 24, task_q, res_q),
        )
        pr.start()
        procs.append(pr)

    W_a = np.zeros((n_r7, len(CAND_SIUS)), dtype=np.float64)
    W_b = np.zeros((n_r7, len(CAND_SIUS)), dtype=np.float64)
    tot_ex = tot_w = 0
    for done_i in range(1, n_tasks + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"SearchM worker failed:\n{payload}")
        r0, r1 = payload["r0"], payload["r1"]
        W_a[r0:r1] = payload["wp_a"]
        W_b[r0:r1] = payload["wp_b"]
        tot_ex += int(payload["exact"])
        tot_w += int(payload["tot"])
        if done_i % 7 == 0 or done_i == n_tasks:
            print(f"  completed {done_i}/{n_tasks} chunks ({time.perf_counter()-t0:.1f}s, exact={100.0*tot_ex/max(1,tot_w):.2f}%)", flush=True)
    for pr in procs:
        pr.join()

    W_full = 0.5 * (W_a + W_b)
    K_a = np.zeros((n_l6, len(CAND_SIUS)), dtype=np.float64)
    K_b = np.zeros((n_l6, len(CAND_SIUS)), dtype=np.float64)
    for li, ri, pr_v in zip(rows_t, cols_t, probs_t):
        K_a[li] += pr_v * W_a[ri]
        K_b[li] += pr_v * W_b[ri]
    K_full = 0.5 * (K_a + K_b)

    log_p0 = log_hypergeom_leaves(leaves_6, unseen, 6)
    p0 = np.exp(log_p0 - float(np.max(log_p0))); p0 /= p0.sum()
    unif_wp = p0 @ K_full
    print(f"\n=== Stage 19A-SearchM Sanity Check (exact={100.0*tot_ex/tot_w:.2f}%, {time.perf_counter()-t0:.1f}s) ===")
    for ci in np.argsort(-unif_wp):
        print(f"  {CAND_SIUS[ci]:11s}: unif={100*unif_wp[ci]:5.2f}% (halfA={100*(p0@K_a)[ci]:5.2f}%, halfB={100*(p0@K_b)[ci]:5.2f}%)")
    idx_dust = r7_map[rack_str_to_counts("DUSTIER").tobytes()]
    print("  DUSTIER oracle (R=32, SearchM): " + ", ".join(f"{CAND_SIUS[i]}={100*W_full[idx_dust,i]:.1f}%" for i in range(len(CAND_SIUS))))

    out_dir = ROOT_DIR / "runs/r19-alleten-gto"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ROOT_DIR / "artifacts/tmp/r19_stage19a_ply22_searchM_table.npz",
        racks_7=racks_7, leaves_6=leaves_6, unseen=unseen, p0_leave=p0,
        cand_sius=np.array(CAND_SIUS),
        T_rows=np.array(rows_t, dtype=np.int32), T_cols=np.array(cols_t, dtype=np.int32),
        T_probs=np.array(probs_t, dtype=np.float64),
        W_a=W_a, W_b=W_b, W_full=W_full, K_a=K_a, K_b=K_b, K_full=K_full,
    )
    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_racks_7": n_r7, "n_leaves_6": n_l6, "R_per_rack": R,
        "eg_budget": eg_budget, "exact_pct": round(100.0 * tot_ex / max(1, tot_w), 4),
        "cand_sius": CAND_SIUS,
        "uniform_wp_pct": {CAND_SIUS[i]: round(100.0 * float(unif_wp[i]), 3) for i in range(len(CAND_SIUS))},
    }
    (out_dir / "stage19a_searchM_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved artifacts/tmp/r19_stage19a_ply22_searchM_table.npz cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
