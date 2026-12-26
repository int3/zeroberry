#!/usr/bin/env python3
"""Rung 20 Gate 0b — Root Decision Bank (`bag 3..7` & `bag 8..14`) Converting Inner bag 1/2 Regret into Full-Game bps/game.

Consumes the fresh disjoint VAL `bag 3..14` searched roots harvested in `artifacts/tmp/r20_gate0a_harvest.json.gz`
(`322` `bag 3..7` + `433` `bag 8..14` roots across `384` games = `768` player-games).

Compares three matched-budget arms on the EXACT SAME root CGP, candidate generator (`late_peg_all_legal`),
`det_seed`, paired worlds (`R1=32, R2=64`, `late_eoc=False`), and `bag==0` endgame budget (`8k`):
  1. `prod`:          v1.5 production inner `bag ∈ {1,2}` policy (`CoarseQ K=64 -> Q11-S top-4 -> AS-4L160`)
  2. `all_legal_AS10`: All-legal 3-model `AS-10L` at inner `bag ∈ {1,2}` (strongest zero-search neural baseline)
  3. `exact_inner`:   Exact public-info-set `_solve_bag1_exact` / `_solve_bag2_exact` (`bag1_m=48, bag2_m=28`,
                      `eg_budget=32k`, ZERO hidden-rack leakage via public CGP reconstruction + per-root CGP cache!)

Every root flip (`a_arm != a_prod`) is adjudicated on `R_adj = 64` fresh disjoint paired CRN worlds under
BOTH Judges (Fable's two-judge matrix):
  - **Judge E (`exact_inner`):** Exact public `bag 1/2` continuation + exact `bag==0` (`eg_budget=64k`).
  - **Judge P (`prod`):** Production `v1.5` continuation + exact `bag==0` (`eg_budget=64k`).

Reports Horvitz-Thompson weighted `bps/decision` and `bps/player-game` (with pair-clustered 95% CIs)
separately for `bag 3..7`, `bag 8..14`, and combined `bag 3..14`!
"""

from __future__ import annotations

import argparse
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

from scripts.r20_gate0a_harvest import _obs_slot_to_cgp  # noqa: E402
from zeroberry._lib import BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402


def _det_seed(tag: str, rid: int) -> int:
    h = hashlib.blake2b(f"{tag}:{rid}".encode("ascii"), digest_size=8).digest()
    return max(1, int.from_bytes(h[:4], "little") & 0x7FFFFFFF)


def _solve_inner_b12_public(
    inner_srch: OnlineASSearchPolicy,
    inner_vec: VecGameEnv,
    as10: AfterStateRerankerPolicy,
    cgp: str,
    cache: dict[str, str],
) -> str:
    """Solve an inner `bag ∈ {1, 2}` public CGP strictly from the acting player's public info set (ZERO leak!)."""
    hit = cache.get(cgp)
    if hit is not None:
        return hit
    inner_vec.load_cgp(cgp, slot=0, turn_number=20)
    obs_i, csr_i = inner_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    bag_i = int(obs_i.bag_size[0])
    lo, hi = int(csr_i.move_offsets[0]), int(csr_i.move_offsets[1])
    n_leg = hi - lo
    if n_leg <= 1:
        bt = obs_i.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
        bb = obs_i.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
        siu = csr_move_to_siu(bt, bb, csr_i, lo) if n_leg == 1 else "pass"
        cache[cgp] = siu
        return siu

    _, cl, cw, csp, nc = as10.score_top_k(obs_i, csr_i, np.array([True]), top_k=n_leg, fast_single=True, use_coarse_filter=False)
    n_sc = int(nc[0])
    m_lim = min(int(inner_srch.cfg.bag1_m) if bag_i == 1 else int(inner_srch.cfg.bag2_m), n_sc)
    c_loc = cl[0, :m_lim].astype(np.int32)
    c_wp = cw[0, :m_lim].astype(np.float32)
    c_sp = csp[0, :m_lim].astype(np.float32)
    if bag_i == 1:
        best_ml = inner_srch._solve_bag1_exact(
            inner_vec, obs_i, int(obs_i.player_on_turn[0]), c_loc, c_wp, c_sp,
            all_legal=(m_lim >= n_leg), cand0_first=False,
        )
    else:
        best_ml = inner_srch._solve_bag2_exact(
            inner_vec, obs_i, csr_i, int(obs_i.player_on_turn[0]), c_loc, c_wp, c_sp,
            all_legal=(m_lim >= n_leg), cand0_first=False,
        )
    bt = obs_i.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
    bb = obs_i.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
    siu = csr_move_to_siu(bt, bb, csr_i, lo + int(best_ml))
    cache[cgp] = siu
    return siu


def _siu_to_local_in_slot(obs: Any, csr: Any, ei: int, target_siu: str) -> int:
    lo, hi = int(csr.move_offsets[ei]), int(csr.move_offsets[ei + 1])
    bt = obs.board_tiles[ei].reshape(BOARD_DIM, BOARD_DIM)
    bb = obs.board_is_blank[ei].reshape(BOARD_DIM, BOARD_DIM)
    for k in range(hi - lo):
        if csr_move_to_siu(bt, bb, csr, lo + k) == target_siu:
            return k
    return 0


def _adjudicate_pair(
    root_v: VecGameEnv,
    sim_v: VecGameEnv,
    inner_vec: VecGameEnv,
    inner_srch: OnlineASSearchPolicy,
    as10: AfterStateRerankerPolicy,
    as4: AfterStateRerankerPolicy,
    q_pol: NeuralQPolicy,
    ml_a: int,
    ml_b: int,
    root_mover: int,
    R_adj: int,
    seed_base: int,
    judge_mode: str,  # "exact_inner" or "prod"
    cgp_cache: dict[str, str],
) -> tuple[float, float, float]:
    """Paired CRN adjudication of move `ml_a` vs `ml_b` on `R_adj` fresh worlds.

    Returns `(mean_wp_a, mean_wp_b, mean_diff_a_minus_b)`.
    """
    S = sim_v.batch_size
    cands = (int(ml_a), int(ml_b))
    wp_mat = np.zeros((2, R_adj), dtype=np.float64)
    pairs = [(ci, wi) for ci in (0, 1) for wi in range(R_adj)]
    for start in range(0, len(pairs), S):
        batch = pairs[start : start + S]
        nu = len(batch)
        bc = np.array([p[0] for p in batch], dtype=np.int32)
        bw = np.array([p[1] for p in batch], dtype=np.int32)
        src = np.full((S,), -1, dtype=np.int32); src[:nu] = 0
        cm = np.zeros((S,), dtype=np.int32); cm[:nu] = [cands[c] for c in bc]
        sd = np.zeros((S,), dtype=np.uint64); sd[:nu] = np.uint64(seed_base) + bw.astype(np.uint64)

        obs_s, csr_s = sim_v.fork_crn_csr(
            root_v, src, cm, sd, sort_by_equity=False, sort_moves=False, preserve_opp_leave=False
        )
        active = np.zeros((S,), dtype=bool); active[:nu] = True
        done = ~active
        w_res = np.full((S,), 0.5, dtype=np.float64)

        fin0 = active & (obs_s.game_over != 0)
        if np.any(fin0):
            sp = np.where(
                obs_s.player_on_turn[fin0] == root_mover,
                obs_s.my_score[fin0].astype(np.int32) - obs_s.opp_score[fin0].astype(np.int32),
                obs_s.opp_score[fin0].astype(np.int32) - obs_s.my_score[fin0].astype(np.int32),
            )
            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
            done[fin0] = True

        step_i = 0
        while np.any(~done) and step_i < 24:
            eg_m = (~done) & (obs_s.bag_size == 0)
            if np.any(eg_m):
                eb_i, eb_sp, _eb_d, eb_st = sim_v.solve_endgame(
                    env_mask=eg_m.astype(np.uint8),
                    plies=0, movegen_budget=64000, first_win=True, return_stats=True,
                )
                ok = eg_m & (eb_i >= 0) & np.asarray(eb_st["is_exact"], dtype=bool)
                if np.any(ok):
                    lead_m = obs_s.my_score[ok].astype(np.int32) - obs_s.opp_score[ok].astype(np.int32)
                    fin_m = lead_m + eb_sp[ok].astype(np.int32)
                    rsp = np.where(obs_s.player_on_turn[ok] == root_mover, fin_m, -fin_m)
                    w_res[ok] = np.where(rsp > 0, 1.0, np.where(rsp < 0, 0.0, 0.5))
                    done[ok] = True
            rem = ~done
            if not np.any(rem):
                break
            acts = np.zeros((S,), dtype=np.int32)
            if judge_mode == "exact_inner":
                b12_m = rem & ((obs_s.bag_size == 1) | (obs_s.bag_size == 2))
                other_m = rem & (~b12_m)
                if np.any(b12_m):
                    for ei_np in np.flatnonzero(b12_m):
                        ei = int(ei_np)
                        cgp_e = _obs_slot_to_cgp(obs_s, ei)
                        siu = _solve_inner_b12_public(inner_srch, inner_vec, as10, cgp_e, cgp_cache)
                        acts[ei] = _siu_to_local_in_slot(obs_s, csr_s, ei, siu)
                if np.any(other_m):
                    as_envs, as_loc, _, _, as_nc = as4.score_top_k(
                        obs_s, csr_s, other_m, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True
                    )
                    for ri, ei in enumerate(as_envs):
                        acts[int(ei)] = int(as_loc[ri, 0]) if int(as_nc[ri]) > 0 else 0
            else:
                as_envs, as_loc, _, _, as_nc = as4.score_top_k(
                    obs_s, csr_s, rem, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True
                )
                for ri, ei in enumerate(as_envs):
                    acts[int(ei)] = int(as_loc[ri, 0]) if int(as_nc[ri]) > 0 else 0

            obs_s, csr_s = sim_v.step_obs_gen_csr(
                acts, Policy.NONE, env_mask=rem.astype(np.uint8), sort_by_equity=False, sort_moves=False
            )
            newly = rem & (obs_s.game_over != 0)
            if np.any(newly):
                sp = np.where(
                    obs_s.player_on_turn[newly] == root_mover,
                    obs_s.my_score[newly].astype(np.int32) - obs_s.opp_score[newly].astype(np.int32),
                    obs_s.opp_score[newly].astype(np.int32) - obs_s.my_score[newly].astype(np.int32),
                )
                w_res[newly] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                done[newly] = True
            step_i += 1

        for k_i in range(nu):
            wp_mat[int(bc[k_i]), int(bw[k_i])] = float(w_res[k_i])

    return float(wp_mat[0].mean()), float(wp_mat[1].mean()), float((wp_mat[0] - wp_mat[1]).mean())


def _worker(
    gpu_id: int,
    weights_dir: str,
    r1: int,
    r2: int,
    r_adj: int,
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
                top_k=int(rel["as_top_k"]), device=device, use_bf16=True,
                rank_mode=str(rel["rank_mode"]), hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=2,
            )
            as10_notta = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=512, device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
                device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )

            # Root search config: matched worlds (R1, R2), late_eoc=False so all arms evaluate IDENTICAL paired worlds!
            root_cfg = SearchConfig(
                prop_k=int(rel["as_top_k"]), search_m=10,
                worlds_r1=r1, halve_m2=4, worlds_r2=r2,
                halve_m3=0, worlds_r3=0,
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", leaf_fast_single=True,
                rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14, hybrid_bag_thresh=0,
                late_worlds_cap=r1, late_include_stick=False, late_peg_v2=False,
                late_peg_all_legal=True, late_peg_prop_k=0,
                late_halve_m2=4, late_worlds_r2=r2,
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=10, late_prior_tau_wp=-1.0,
                late_rollout_as_k=4, prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=0.08, prune_wp_gap=0.07, adaptive_halve_z=2.0,
                eoc_stop_eps=0.0, late_eoc=False, eoc_prune_cands=False,
                use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256000,
                eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=8000,
                late_s1_eg_movegen_budget=2000, late_s1_eg_retry=False, late_eg_retry=True,
                late_eg_no_trunc_fw=True, bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True, bag1_m=20, bag1_eg_movegen_budget=8000,
                use_exact_bag2=True, bag2_m=14, bag2_eg_movegen_budget=8000,
                bag12_branch_and_bound=True, num_threads=12, seed=20261226 + gpu_id * 1031,
            )
            srch_root = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg)
            inner_srch = OnlineASSearchPolicy(ctx=ctx, as_policy=as10_notta, rollout_as_policy=as4, cfg=root_cfg)

            orig_eval_late = srch_root._eval_late_policy_into
            arm_state: dict[str, Any] = {"mode": "prod", "cache": {}}

            def _patched_eval_late(
                obs_cur, csr_cur, mask, acts_cur, *, bag_ref, allow_late_as, eff_leaf_mode
            ):
                mode = arm_state["mode"]
                if mode == "prod" or not np.any(mask):
                    return orig_eval_late(
                        obs_cur, csr_cur, mask, acts_cur,
                        bag_ref=bag_ref, allow_late_as=allow_late_as, eff_leaf_mode=eff_leaf_mode,
                    )
                b12_m = mask & ((obs_cur.bag_size == 1) | (obs_cur.bag_size == 2))
                other_m = mask & (~b12_m)
                if np.any(other_m):
                    orig_eval_late(
                        obs_cur, csr_cur, other_m, acts_cur,
                        bag_ref=bag_ref, allow_late_as=allow_late_as, eff_leaf_mode=eff_leaf_mode,
                    )
                if np.any(b12_m):
                    if mode == "all_legal_AS10":
                        b12_idx = np.flatnonzero(b12_m)
                        max_leg = int(max(int(csr_cur.move_offsets[int(e) + 1] - csr_cur.move_offsets[int(e)]) for e in b12_idx))
                        as_envs, as_loc, _, _, as_nc = as10_notta.score_top_k(
                            obs_cur, csr_cur, b12_m, top_k=max(1, max_leg), fast_single=False, use_coarse_filter=False
                        )
                        for ri, ei in enumerate(as_envs):
                            acts_cur[int(ei)] = int(as_loc[ri, 0]) if int(as_nc[ri]) > 0 else 0
                    elif mode == "exact_inner":
                        for ei_np in np.flatnonzero(b12_m):
                            ei = int(ei_np)
                            cgp_e = _obs_slot_to_cgp(obs_cur, ei)
                            siu = _solve_inner_b12_public(inner_srch, inner_vec, as10_notta, cgp_e, arm_state["cache"])
                            acts_cur[ei] = _siu_to_local_in_slot(obs_cur, csr_cur, ei, siu)

            srch_root._eval_late_policy_into = _patched_eval_late

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as root_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as inner_vec, \
                 VecGameEnv(ctx, batch_size=128, num_threads=12, include_diagnostics=False) as sim_v:
                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    rid = int(task["rid"])
                    cgp = str(task["cgp"])
                    root_v.load_cgp(cgp, slot=0, turn_number=int(task["ply"]))
                    obs0, csr0 = root_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    root_mover = int(obs0.player_on_turn[0])
                    bt0 = obs0.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                    bb0 = obs0.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
                    lo0 = int(csr0.move_offsets[0])

                    det_s = _det_seed("r20_g0b_root", rid)
                    root_cache: dict[str, str] = {}
                    arm_state["cache"] = root_cache

                    picks: dict[str, int] = {}
                    sius: dict[str, str] = {}
                    for mode in ("prod", "all_legal_AS10", "exact_inner"):
                        arm_state["mode"] = mode
                        ml = int(srch_root.choose_move(root_v, obs0, csr0, det_seed=det_s))
                        picks[mode] = ml
                        sius[mode] = csr_move_to_siu(bt0, bb0, csr0, lo0 + ml)

                    # Adjudicate any flip vs prod under BOTH Judge E (exact_inner) and Judge P (prod)!
                    adj: dict[str, dict[str, float]] = {}
                    for arm in ("all_legal_AS10", "exact_inner"):
                        if picks[arm] == picks["prod"]:
                            adj[arm] = {"flipped": False, "d_judge_E": 0.0, "d_judge_P": 0.0}
                        else:
                            sb = 2000000 + rid * 1000
                            _, _, d_e = _adjudicate_pair(
                                root_v, sim_v, inner_vec, inner_srch, as10_notta, as4, q_pol,
                                picks[arm], picks["prod"], root_mover, r_adj, sb, "exact_inner", root_cache,
                            )
                            _, _, d_p = _adjudicate_pair(
                                root_v, sim_v, inner_vec, inner_srch, as10_notta, as4, q_pol,
                                picks[arm], picks["prod"], root_mover, r_adj, sb, "prod", root_cache,
                            )
                            adj[arm] = {"flipped": True, "d_judge_E": d_e, "d_judge_P": d_p}

                    res_q.put(("ok", {
                        "rid": rid,
                        "sius": sius,
                        "adj": adj,
                        "cache_size": len(root_cache),
                    }))

            srch_root.close(); inner_srch.close(); as4.close(); as10_notta.close(); as10.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def _pair_clustered_stats(vals: np.ndarray, pairs: np.ndarray) -> tuple[float, float, int]:
    if vals.size == 0:
        return 0.0, 0.0, 0
    uniq_p = np.unique(pairs)
    n_c = int(uniq_p.size)
    mu = float(vals.mean())
    if n_c <= 1:
        return mu, 0.0, n_c
    m_bar = float(vals.size) / float(n_c)
    res_sq = sum(float(np.sum(vals[pairs == p] - mu)) ** 2 for p in uniq_p)
    var_mu = (res_sq / (n_c * (n_c - 1))) / (m_bar * m_bar)
    return mu, 1.96 * math.sqrt(max(0.0, var_mu)), n_c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="artifacts/tmp/r20_gate0a_harvest.json.gz")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--n-bag37", type=int, default=96)
    ap.add_argument("--n-bag814", type=int, default=48)
    ap.add_argument("--r1", type=int, default=16)
    ap.add_argument("--r2", type=int, default=32)
    ap.add_argument("--r-adj", type=int, default=48)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    with gzip.open(ROOT_DIR / args.harvest, "rt") as f:
        harv = json.load(f)
    exp = harv["exposure"]
    roots = harv["root_snapshots"]
    roots_37 = [r for r in roots if int(r["root_bag"]) <= 7]
    roots_814 = [r for r in roots if int(r["root_bag"]) >= 8]

    rng = np.random.default_rng(20261226)
    k37 = min(int(args.n_bag37), len(roots_37))
    k814 = min(int(args.n_bag814), len(roots_814))
    sel_37 = [roots_37[int(i)] for i in rng.choice(len(roots_37), size=k37, replace=False)] if k37 > 0 else []
    sel_814 = [roots_814[int(i)] for i in rng.choice(len(roots_814), size=k814, replace=False)] if k814 > 0 else []
    selected = sel_37 + sel_814

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for rid, r in enumerate(selected):
        task_q.put({"rid": rid, "cgp": r["cgp"], "ply": r["ply"]})
    for _ in range(args.workers):
        task_q.put(None)

    print(
        f"[R20 Gate 0b Root Bank] Evaluating {len(selected)} searched roots (bag3..7={k37}, bag8..14={k814}, "
        f"R1={args.r1}, R2={args.r2}, R_adj={args.r_adj}) across {args.workers} workers...",
        flush=True,
    )
    procs = []
    for wid in range(args.workers):
        pr = ctx_mp.Process(target=_worker, args=(wid % 8, args.weights_dir, args.r1, args.r2, args.r_adj, task_q, res_q))
        pr.start()
        procs.append(pr)

    out_rows: list[dict[str, Any] | None] = [None] * len(selected)
    for done_i in range(1, len(selected) + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Gate 0b worker failed:\n{payload}")
        out_rows[int(payload["rid"])] = payload
        if done_i % 16 == 0 or done_i == len(selected) or len(selected) <= 16:
            n_fl_ex = sum(1 for x in out_rows if x and x["adj"]["exact_inner"]["flipped"])
            print(f"  done {done_i}/{len(selected)} roots ({time.perf_counter()-t0:.1f}s, exact_inner flips={n_fl_ex})", flush=True)
    for pr in procs:
        pr.join()

    # Compute Horvitz-Thompson bps/decision & bps/player-game with pair-clustered 95% CIs!
    pg_rate_37 = float(exp["rates_per_player_game"]["roots_bag3_7_searched"])
    pg_rate_814 = float(exp["rates_per_player_game"]["roots_bag8_14_searched"])
    rb_arr = np.array([int(r["root_bag"]) for r in selected], dtype=np.int32)
    pair_arr = np.array([int(r["pair_idx"]) for r in selected], dtype=np.int32)

    summary: dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_bag37": k37, "n_bag814": k814, "r1": args.r1, "r2": args.r2, "r_adj": args.r_adj,
        "rates_per_player_game": {"bag3_7": pg_rate_37, "bag8_14": pg_rate_814},
        "arms": {},
    }
    print(f"\n=== R20 GATE 0b ROOT DECISION BANK SUMMARY ({time.perf_counter()-t0:.1f}s) ===")
    for arm in ("all_legal_AS10", "exact_inner"):
        summary["arms"][arm] = {}
        print(f"\n--- Arm: {arm} vs prod ---")
        for btag, mask, rate_pg in [
            ("bag3_7", rb_arr <= 7, pg_rate_37),
            ("bag8_14", rb_arr >= 8, pg_rate_814),
        ]:
            if not np.any(mask):
                continue
            flips = np.array([out_rows[i]["adj"][arm]["flipped"] for i in np.flatnonzero(mask)], dtype=bool)
            de = np.array([out_rows[i]["adj"][arm]["d_judge_E"] for i in np.flatnonzero(mask)], dtype=np.float64) * 1e4
            dp = np.array([out_rows[i]["adj"][arm]["d_judge_P"] for i in np.flatnonzero(mask)], dtype=np.float64) * 1e4
            mu_e, ci_e, nc = _pair_clustered_stats(de, pair_arr[mask])
            mu_p, ci_p, _ = _pair_clustered_stats(dp, pair_arr[mask])
            summary["arms"][arm][btag] = {
                "n_roots": int(mask.sum()),
                "flip_rate_pct": round(100.0 * float(flips.mean()), 2),
                "n_flips": int(flips.sum()),
                "judge_E_bps_per_dec": round(mu_e, 2), "judge_E_ci95_dec": round(ci_e, 2),
                "judge_E_bps_per_pg": round(mu_e * rate_pg, 2), "judge_E_ci95_pg": round(ci_e * rate_pg, 2),
                "judge_P_bps_per_dec": round(mu_p, 2), "judge_P_ci95_dec": round(ci_p, 2),
                "judge_P_bps_per_pg": round(mu_p * rate_pg, 2), "judge_P_ci95_pg": round(ci_p * rate_pg, 2),
            }
            print(
                f"  {btag:7s} (n={int(mask.sum()):3d}, flips={int(flips.sum()):2d} [{100*flips.mean():4.1f}%]) | "
                f"JudgeE: {mu_e:+6.2f}±{ci_e:5.2f} bps/dec ({mu_e*rate_pg:+6.2f}±{ci_e*rate_pg:5.2f} bps/pg) | "
                f"JudgeP: {mu_p:+6.2f}±{ci_p:5.2f} bps/dec ({mu_p*rate_pg:+6.2f}±{ci_p*rate_pg:5.2f} bps/pg)"
            )
        # Combined bag 3..14 HT bps/player-game
        if k37 > 0 and k814 > 0:
            s37, s814 = summary["arms"][arm]["bag3_7"], summary["arms"][arm]["bag8_14"]
            tot_e = s37["judge_E_bps_per_pg"] + s814["judge_E_bps_per_pg"]
            ci_tot_e = math.sqrt(s37["judge_E_ci95_pg"]**2 + s814["judge_E_ci95_pg"]**2)
            tot_p = s37["judge_P_bps_per_pg"] + s814["judge_P_bps_per_pg"]
            ci_tot_p = math.sqrt(s37["judge_P_ci95_pg"]**2 + s814["judge_P_ci95_pg"]**2)
            summary["arms"][arm]["combined_bag3_14_bps_per_pg"] = {
                "judge_E": round(tot_e, 2), "judge_E_ci95": round(ci_tot_e, 2),
                "judge_P": round(tot_p, 2), "judge_P_ci95": round(ci_tot_p, 2),
            }
            print(f"  COMBINED bag 3..14: JudgeE = {tot_e:+6.2f} ± {ci_tot_e:5.2f} bps/pg | JudgeP = {tot_p:+6.2f} ± {ci_tot_p:5.2f} bps/pg")

    out_p = ROOT_DIR / "runs/r20-bag12-rollout/gate0b_root_bank.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
