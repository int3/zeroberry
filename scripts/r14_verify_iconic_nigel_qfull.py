#!/usr/bin/env python3
"""High-N Exact-EG Paired CRN Verification of Iconic Nigel Richards Positions with:
  1. FIXED `gcg_redactor.py` `Belief v2` (after fixing play-through `tiles_arr[k]=0` bug!),
  2. Locked stateless zero-truncation `ZeroPriorLogitBMAInferrer` (`q_pure_def`, `eps=0.2585`),
  3. `Uniform` control, and
  4. `Oracle` true hidden rack (diagnostic only).

Positions:
  - **ALLETEN Ply 22** (`02_johnson_richards_55430.gcg`, `bag=7`, Nigel `ALLETEN`, +53, including `D11.ALLEE`!)
  - **TRIGO Ply 22** (`00_schoenbrun_richards_2013_trigo.gcg`, `bag=6`, Nigel `?EGIORT`, -56)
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
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload
from zeroberry.macondo_bridge import csr_move_to_siu
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy
from zeroberry.rack_infer import (
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
)

ALLETEN_CANDS = [
    "8K.(YE)NTE",
    "B6.ALLEE",
    "D11.ALLEE",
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


def _worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    cgp: str,
    turn_num: int,
    cands_ml: list[int],
    eg_budget: int,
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
                            obs_s, csr_s = sim_vec.fork_crn_opp_leave_csr(
                                pvec, src_buf, c_buf, s_buf, lv_buf, None,
                                sort_by_equity=False, sort_moves=False,
                            )
                        else:
                            obs_s, csr_s = sim_vec.fork_crn_csr(
                                pvec, src_buf, c_buf, s_buf, preserve_opp_leave=False,
                                sort_by_equity=False, sort_moves=False,
                            )
                        active = np.zeros((S,), dtype=bool)
                        active[:nu] = True
                        done = (~active) | (obs_s.game_over != 0)
                        w_res = np.full((S,), 0.5, dtype=np.float64)
                        eg_exact_b = np.zeros((S,), dtype=bool)

                        # Handle immediately finished games
                        fin0 = active & (obs_s.game_over != 0)
                        if np.any(fin0):
                            my_sc = obs_s.my_score[fin0].astype(np.int32)
                            op_sc = obs_s.opp_score[fin0].astype(np.int32)
                            mov = obs_s.player_on_turn[fin0].astype(np.int32)
                            sp = np.where(mov == root_mover, my_sc - op_sc, op_sc - my_sc)
                            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                            eg_exact_b[fin0] = True

                        step_i = 0
                        while np.any(~done) and step_i < 24:
                            # Solve any bag==0 active games with exact alpha-beta (with retry!)
                            eg_m = (~done) & (obs_s.bag_size == 0)
                            if np.any(eg_m):
                                eb_i, eb_sp, _eb_d, eb_st = sim_vec.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    plies=0,
                                    movegen_budget=eg_budget,
                                    first_win=True,
                                    return_stats=True,
                                )
                                for idx_e in np.flatnonzero(eg_m):
                                    bi = int(idx_e)
                                    if int(eb_i[bi]) >= 0 and bool(eb_st["is_exact"][bi]):
                                        lead_m = int(obs_s.my_score[bi]) - int(obs_s.opp_score[bi])
                                        fin_m = lead_m + int(eb_sp[bi])
                                        rsp = fin_m if int(obs_s.player_on_turn[bi]) == root_mover else -fin_m
                                        w_res[bi] = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                                        eg_exact_b[bi] = True
                                        done[bi] = True
                            rem_m = ~done
                            if not np.any(rem_m):
                                break
                            _, cl, _, _, _ = as_pol.score_top_k(obs_s, csr_s, rem_m, top_k=8)
                            acts = np.zeros((S,), dtype=np.int32)
                            for ri, si in enumerate(np.flatnonzero(rem_m)):
                                acts[int(si)] = int(cl[ri, 0])
                            obs_s, csr_s = sim_vec.step_obs_gen_csr(
                                acts, auto_reply_policy=Policy.NONE, env_mask=rem_m.astype(np.uint8),
                                sort_by_equity=False, sort_moves=False,
                            )
                            newly_fin = rem_m & (obs_s.game_over != 0)
                            if np.any(newly_fin):
                                my_sc = obs_s.my_score[newly_fin].astype(np.int32)
                                op_sc = obs_s.opp_score[newly_fin].astype(np.int32)
                                mov = obs_s.player_on_turn[newly_fin].astype(np.int32)
                                sp = np.where(mov == root_mover, my_sc - op_sc, op_sc - my_sc)
                                w_res[newly_fin] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                                eg_exact_b[newly_fin] = True
                                done[newly_fin] = True
                            step_i += 1

                        for k_i in range(nu):
                            out_wp[int(bm[k_i]), int(br[k_i])] = float(w_res[k_i])
                            if eg_exact_b[k_i]:
                                exact_cnt += 1
                    res_q.put({"kind": "done", "tag": tag, "chunk_id": int(task["chunk_id"]), "wp": out_wp, "exact_cnt": exact_cnt, "tot_worlds": tot_worlds})
        finally:
            as_pol.close()
            ctx.close()
    except Exception:
        import traceback
        res_q.put({"kind": "error", "error": traceback.format_exc()})


def _run_position(
    *,
    name: str,
    gcg_path: str,
    stop_tok: str,
    my_rack: str,
    oracle_opp_rack: str,
    target_sius: list[str] | None,
    weights_dir: str,
    gpus: list[int],
    n_worlds: int,
    eg_budget: int,
    v5_ckpt: str | None = None,
    v5_scale: float = 1.0,
    v5_eps: float = 0.15,
    prev_my_rack: str | None = None,
    prev_stop_tok: str | None = None,
    include_lagged: bool = False,
    skip_v2: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    all_lines = Path(gcg_path).read_text().splitlines()
    prefix = []
    for ln in all_lines:
        if stop_tok in ln:
            break
        prefix.append(ln)
    payload = redact_gcg_to_public_payload("\n".join(prefix), my_rack)
    pub = reconstruct_public_state(payload, hist_len=12)
    pub_prev = None
    if include_lagged and prev_my_rack and prev_stop_tok:
        prefix_prev = []
        for ln in all_lines:
            if prev_stop_tok in ln:
                break
            prefix_prev.append(ln)
        payload_prev = redact_gcg_to_public_payload("\n".join(prefix_prev), prev_my_rack)
        pub_prev = reconstruct_public_state(payload_prev, hist_len=12)
    rel = load_release_defaults(weights_dir, preset="search")

    ctx = GameContext()
    try:
        as_ens = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=f"cuda:{gpus[0]}",
            use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
        )
        bel_v2 = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=f"cuda:{gpus[0]}",
            observer_q_ckpt=rel["belief_observer_q"], use_bf16=False, amp_dtype=torch.float32,
            num_samples=2048, defensive_eps=0.15, num_threads=4, q_policy=as_ens.proposal_policy,
        )
        bel_v5 = (
            NeuralRackBeliefPolicy.from_checkpoint(
                v5_ckpt, ctx=ctx, device=f"cuda:{gpus[0]}",
                observer_q_ckpt=rel["belief_observer_q"], use_bf16=False, amp_dtype=torch.float32,
                num_samples=2048, defensive_eps=v5_eps, logit_scale=v5_scale, num_threads=4, q_policy=as_ens.proposal_policy,
            )
            if v5_ckpt
            else None
        )
        bma_inf = ZeroPriorLogitBMAInferrer(
            ctx=ctx, q_policy=as_ens.proposal_policy, num_particles=1024, num_threads=4,
        )
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, VecGameEnv(ctx, batch_size=1, num_threads=2) as pvec:
            vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            pvec.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)

            # Build candidate list
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            siu_map = {csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml): ml for ml in range(hi - lo)}
            _, cl_as, cw_as, _, nc_as = as_ens.score_top_k(obs, csr, np.array([True]), top_k=24)
            as_top = [int(cl_as[0, i]) for i in range(int(nc_as[0]))]
            if target_sius is not None:
                cands_ml = [siu_map[s] for s in target_sius if s in siu_map]
            else:
                cands_ml = as_top[:12]
                for s_must in ("15B.TRIGO",):
                    if s_must in siu_map and siu_map[s_must] not in cands_ml:
                        cands_ml.append(siu_map[s_must])
            cands_siu = [csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + ml) for ml in cands_ml]

            # Build 4 opponent leave ensembles [n_worlds, 27]
            rng = np.random.default_rng(20261223)
            post_v2 = bel_v2.infer(obs, pvec, pub.prev_opp_board_tiles, pub.last_public_opp_move, pub.last_opp_score, pub.opp_hist_array, np.random.default_rng(101))
            bma_diag: dict[str, Any] = {}
            post_q = bma_inf.infer(pvec, pub.last_public_opp_move, obs.unseen_counts[0], int(obs.bag_size[0]), np.random.default_rng(102), out_diagnostics=bma_diag)
            assert post_v2 is not None and post_q is not None

            idx_v2 = rng.choice(post_v2.weights.size, size=n_worlds, replace=True, p=post_v2.weights)
            lv_v2 = post_v2.opp_leaves[idx_v2].copy()
            idx_q = rng.choice(post_q.weights.size, size=n_worlds, replace=True, p=post_q.weights)
            lv_q = post_q.opp_leaves[idx_q].copy()
            lv_ora = np.repeat(rack_str_to_counts(oracle_opp_rack)[None, :], n_worlds, axis=0)

            priors: list[tuple[str, np.ndarray | None]] = [
                ("uniform", None),
                ("q_logit_bma_def", lv_q),
                ("oracle", lv_ora),
            ]
            if not skip_v2:
                priors.insert(1, ("belief_v2_fixed", lv_v2))
            if bel_v5 is not None:
                post_v5 = bel_v5.infer(obs, pvec, pub.prev_opp_board_tiles, pub.last_public_opp_move, pub.last_opp_score, pub.opp_hist_array, np.random.default_rng(103))
                assert post_v5 is not None
                idx_v5 = rng.choice(post_v5.weights.size, size=n_worlds, replace=True, p=post_v5.weights)
                priors.insert(1 if skip_v2 else 2, ("belief_v5_cal", post_v5.opp_leaves[idx_v5].copy()))
                if include_lagged and pub_prev is not None:
                    bma_lag = ZeroPriorLogitBMAInferrer(
                        ctx=ctx, q_policy=as_ens.proposal_policy,
                        num_particles=1024, defensive_eps=DEFAULT_LOGIT_Q_DEFENSIVE_EPS, num_threads=4,
                    )
                    lag_pol = ZeroPriorLaggedBMAPolicy(bel_v5, bma_lag)
                    lag_pol.reset()
                    with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec_p, VecGameEnv(ctx, batch_size=1, num_threads=2) as pvec_p:
                        vec_p.load_cgp(pub_prev.current_cgp, slot=0, turn_number=pub_prev.turn_number)
                        obs_p, _ = vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        pvec_p.load_cgp(pub_prev.prev_opp_cgp, slot=0, turn_number=pub_prev.prev_opp_turn_number)
                        # Step 1: Prime lagged DP state strictly from Nigel's own turn t-1 public state
                        _ = lag_pol.infer(
                            obs_p, pvec_p, pub_prev.prev_opp_board_tiles,
                            pub_prev.last_public_opp_move, pub_prev.last_opp_score,
                            pub_prev.opp_hist_array, np.random.default_rng(104),
                        )
                    # Step 2: Infer turn t lagged_v5_x_qfull posterior
                    lag_diag: dict[str, Any] = {}
                    post_lag = lag_pol.infer(
                        obs, pvec, pub.prev_opp_board_tiles, pub.last_public_opp_move,
                        pub.last_opp_score, pub.opp_hist_array, np.random.default_rng(105),
                        out_diagnostics=lag_diag,
                    )
                    assert post_lag is not None and lag_diag.get("used_lagged_prior", False), f"Lagged prior failed: {lag_diag}"
                    bma_diag["lagged_diag"] = lag_diag
                    idx_lag = rng.choice(post_lag.weights.size, size=n_worlds, replace=True, p=post_lag.weights)
                    priors.insert(-1, ("lagged_v5_x_qfull", post_lag.opp_leaves[idx_lag].copy()))
                    bma_lag.close()
        as_ens.close()
        bel_v2.close()
        if bel_v5 is not None:
            bel_v5.close()
        bma_inf.close()
    finally:
        ctx.close()

    # Fan out across GPUs
    ctx_mp = mp.get_context("spawn")
    task_q = ctx_mp.Queue()
    res_q = ctx_mp.Queue()
    n_workers = len(gpus) * 2
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wi, gpus[wi % len(gpus)], weights_dir, pub.current_cgp, pub.turn_number, cands_ml, eg_budget, task_q, res_q),
        )
        for wi in range(n_workers)
    ]
    for pr in procs:
        pr.start()

    seeds_all = np.arange(10_000_000, 10_000_000 + n_worlds, dtype=np.uint64)
    chunk_sz = 256
    n_chunks = (n_worlds + chunk_sz - 1) // chunk_sz
    total_tasks = 0
    for tag, lvs in priors:
        for ci in range(n_chunks):
            s0, s1 = ci * chunk_sz, min((ci + 1) * chunk_sz, n_worlds)
            task_q.put({"tag": tag, "chunk_id": ci, "seeds": seeds_all[s0:s1], "opp_leaves": (lvs[s0:s1] if lvs is not None else None)})
            total_tasks += 1
    for _ in procs:
        task_q.put(None)

    wp_by_tag = {tag: np.zeros((len(cands_ml), n_worlds), dtype=np.float64) for tag, _ in priors}
    exact_by_tag = {tag: [0, 0] for tag, _ in priors}
    try:
        for _ in range(total_tasks):
            r = res_q.get()
            if r["kind"] == "error":
                raise RuntimeError(r["error"])
            tag = r["tag"]
            ci = r["chunk_id"]
            s0, s1 = ci * chunk_sz, min((ci + 1) * chunk_sz, n_worlds)
            wp_by_tag[tag][:, s0:s1] = r["wp"]
            exact_by_tag[tag][0] += r["exact_cnt"]
            exact_by_tag[tag][1] += r["tot_worlds"]
    except BaseException:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
        raise
    finally:
        for pr in procs:
            pr.join(timeout=5.0)

    summary: dict[str, Any] = {
        "name": name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_worlds": n_worlds,
        "bma_diag": bma_diag,
        "priors": {},
    }
    print(f"\n================ {name} ({summary['elapsed_sec']}s, R={n_worlds}) ================")
    for tag, _ in priors:
        mat = wp_by_tag[tag]
        means = mat.mean(axis=1)
        ord_i = np.argsort(-means)
        best_i = int(ord_i[0])
        ex_pct = 100.0 * exact_by_tag[tag][0] / max(1, exact_by_tag[tag][1])
        rows = []
        print(f"\n--- {name} | {tag} (exact={ex_pct:.2f}%) ---")
        for rk, i in enumerate(ord_i):
            se = float(mat[i].std(ddof=1) / math.sqrt(n_worlds))
            diff = mat[i] - mat[best_i]
            d_mu = float(diff.mean())
            d_se = float(diff.std(ddof=1) / math.sqrt(n_worlds)) if i != best_i else 0.0
            z = d_mu / d_se if d_se > 1e-12 else 0.0
            rows.append({
                "rank": rk + 1, "move": cands_siu[i],
                "wp_pct": round(100.0 * float(means[i]), 3),
                "ci95_pct": round(196.0 * se, 3),
                "delta_vs_best_pct": round(100.0 * d_mu, 3),
                "z_vs_best": round(z, 2),
            })
            if rk < 10 or cands_siu[i] in ("8K.(YE)NTE", "B6.ALLEE", "D11.ALLEE", "ex.EELLT", "15B.TRIGO"):
                print(f"  #{rk+1:2d} {cands_siu[i]:14s} | WP={100*means[i]:6.2f}% +- {196*se:4.2f}% | d={100*d_mu:+6.2f}% (z={z:+6.2f})")
        summary["priors"][tag] = {"exact_pct": round(ex_pct, 2), "ranking": rows}
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--eg-budget", type=int, default=128_000)
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--v5-ckpt", default=None)
    ap.add_argument("--v5-scale", type=float, default=1.0)
    ap.add_argument("--v5-eps", type=float, default=0.15)
    ap.add_argument("--include-lagged", action="store_true")
    ap.add_argument("--skip-v2", action="store_true")
    ap.add_argument("--out", default="runs/r14-iconic-nigel-qfull/report.json")
    args = ap.parse_args()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    res_all = {
        "alleten": _run_position(
            name="ALLETEN Ply 22", gcg_path="web/app/src/data/games/02_johnson_richards_55430.gcg",
            stop_tok="-EELLT", my_rack="ALLETEN", oracle_opp_rack="DUSTIER",
            prev_stop_tok="O11 FUN", prev_my_rack="FUNATEN",
            target_sius=ALLETEN_CANDS, weights_dir=args.weights_dir, gpus=gpus,
            n_worlds=args.worlds, eg_budget=args.eg_budget,
            v5_ckpt=args.v5_ckpt, v5_scale=args.v5_scale, v5_eps=args.v5_eps,
            include_lagged=bool(args.include_lagged), skip_v2=bool(args.skip_v2),
        ),
        "trigo": _run_position(
            name="TRIGO Ply 22", gcg_path="web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg",
            stop_tok="TRIGO", my_rack="?EGIORT", oracle_opp_rack="CGINNST",
            prev_stop_tok="OAKIER", prev_my_rack="?EIIKOR",
            target_sius=None, weights_dir=args.weights_dir, gpus=gpus,
            n_worlds=args.worlds, eg_budget=args.eg_budget,
            v5_ckpt=args.v5_ckpt, v5_scale=args.v5_scale, v5_eps=args.v5_eps,
            include_lagged=bool(args.include_lagged), skip_v2=bool(args.skip_v2),
        ),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res_all, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
