#!/usr/bin/env python3
"""Rung 20 Gate 2B — Full-Power 755-Root Decision Bank (`bag 3..14`), Null Control & Paired Control-Variate Audit.

Runs ALL 755 harvested searched `bag 3..14` roots (`322` `bag 3..7` + `433` `bag 8..14`, 192 independent VAL pairs)
across 4 matched arms (same root CGP, same candidate generator, matched `M1=10, R1=16, M2=4, R2=32`, `late_eoc=False`):
  1. `prod`:         v1.5 production inner `bag ∈ {1,2}` neural policy (`det_seed = det_s`).
  2. `prod_reseed`:  Fable's #3 null control — identical `prod` policy with fresh independent `det_seed = det_s + 999983`
                     (measures true MC null flip rate & zero-mean Two-Judge sanity check!).
  3. `exact_b1_K8`:  Fable's #4 candidate — exact public-info-set `bag == 1` (`Q11 K=8, bud=2000, BnB`) ONLY at inner
                     `bag == 1` (62% of visits, 100% exact since every tile play empties the bag!), keeping `prod` at `bag == 2`.
  4. `exact_b12_K8`: Exact public-info-set `bag == 1` AND `bag == 2` (`Q11 K=8, bud=2000, BnB`) at inner `bag ∈ {1, 2}`.

Adjudicates every root flip (`a_arm != a_prod`) on `R_adj = 48` fresh disjoint paired CRN worlds under BOTH:
  - **Judge E** (`exact_b12_K8` inner + exact `bag==0` `eg_budget=32k`)
  - **Judge P** (`prod` inner + exact `bag==0` `eg_budget=32k`)

Simultaneously runs Astra 6.3's **Paired Control-Variate Covariance Audit** on a stratified subset (`n_cv` roots):
evaluates the top-4 Stage-2 candidates on the EXACT SAME `R2 = 32` CRN worlds under `prod` (`P_i(a)`), `exact_b1_K8`
(`E1_i(a)`), and `exact_b12_K8` (`E12_i(a)`) to measure:
  - Pairwise difference correlation `rho(P_i(a)-P_i(b), E_i(a)-E_i(b))`
  - Control-variate variance ratio `Var([E_i(a)-E_i(b)] - [P_i(a)-P_i(b)]) / Var(E_i(a)-E_i(b))`
  - Control-variate `m ∈ {2, 4, 8, 16, 32}` top-1 agreement with full `R2=32` exact!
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
import queue as _queue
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


def _solve_inner_q_public(
    inner_srch: OnlineASSearchPolicy,
    inner_vec: VecGameEnv,
    q_pol: NeuralQPolicy,
    cgp: str,
    cache: dict[str, str],
    k_short: int = 8,
) -> str:
    """Solve an inner `bag ∈ {1, 2}` public CGP strictly from the acting player's public info set
    using fast `Q11` top-`k_short` + exact BnB (`bud=2000`). ZERO hidden-rack leakage!"""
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

    with torch.inference_mode():
        _, wq, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
            obs_i, csr_i, np.array([0], dtype=np.int32), use_coarse_filter=False
        )
    wq_np = wq[:n_leg].cpu().numpy()
    m_lim = min(k_short, n_leg)
    c_loc = np.argsort(-wq_np, kind="stable")[:m_lim].astype(np.int32)
    c_wp = wq_np[c_loc].astype(np.float32)
    c_sp = np.zeros((m_lim,), dtype=np.float32)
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


def _rollout_candidates_paired(
    root_v: VecGameEnv,
    sim_v: VecGameEnv,
    inner_vec: VecGameEnv,
    inner_srch: OnlineASSearchPolicy,
    as4: AfterStateRerankerPolicy,
    q_pol: NeuralQPolicy,
    cands: list[int],
    root_mover: int,
    R: int,
    seed_base: int,
    mode: str,  # "prod", "exact_b1_K8", or "exact_b12_K8"
    cgp_cache: dict[str, str],
    eg_budget: int = 32000,
) -> np.ndarray:
    """Evaluate `len(cands)` root moves on `R` paired CRN worlds under `mode`. Returns `wp_mat [len(cands), R]`."""
    S = sim_v.batch_size
    M = len(cands)
    wp_mat = np.zeros((M, R), dtype=np.float64)
    pairs = [(ci, wi) for ci in range(M) for wi in range(R)]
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
                    plies=0, movegen_budget=eg_budget, first_win=True, return_stats=True,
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
            if mode == "exact_b12_K8":
                ex_m = rem & ((obs_s.bag_size == 1) | (obs_s.bag_size == 2))
            elif mode == "exact_b1_K8":
                ex_m = rem & (obs_s.bag_size == 1)
            else:
                ex_m = np.zeros((S,), dtype=bool)
            other_m = rem & (~ex_m)
            if np.any(ex_m):
                for ei_np in np.flatnonzero(ex_m):
                    ei = int(ei_np)
                    cgp_e = _obs_slot_to_cgp(obs_s, ei)
                    siu = _solve_inner_q_public(inner_srch, inner_vec, q_pol, cgp_e, cgp_cache, k_short=8)
                    acts[ei] = _siu_to_local_in_slot(obs_s, csr_s, ei, siu)
            if np.any(other_m):
                as_envs, as_loc, _, _, as_nc = as4.score_top_k(
                    obs_s, csr_s, other_m, top_k=4, fast_single=True, proposal_policy=q_pol, use_coarse_filter=True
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

    return wp_mat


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
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
                device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
            )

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
                use_exact_bag1=True, bag1_m=8, bag1_eg_movegen_budget=2000,
                use_exact_bag2=True, bag2_m=8, bag2_eg_movegen_budget=2000,
                bag12_branch_and_bound=True, bag12_interval_bnb=False,
                num_threads=6, seed=20261226 + gpu_id * 1031,
            )
            srch_root = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg)
            inner_srch = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=root_cfg)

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
                if mode == "exact_b1_K8":
                    ex_m = mask & (obs_cur.bag_size == 1)
                else:
                    ex_m = mask & ((obs_cur.bag_size == 1) | (obs_cur.bag_size == 2))
                other_m = mask & (~ex_m)
                if np.any(other_m):
                    orig_eval_late(
                        obs_cur, csr_cur, other_m, acts_cur,
                        bag_ref=bag_ref, allow_late_as=allow_late_as, eff_leaf_mode=eff_leaf_mode,
                    )
                if np.any(ex_m):
                    for ei_np in np.flatnonzero(ex_m):
                        ei = int(ei_np)
                        cgp_e = _obs_slot_to_cgp(obs_cur, ei)
                        siu = _solve_inner_q_public(inner_srch, inner_vec, q_pol, cgp_e, arm_state["cache"], k_short=8)
                        acts_cur[ei] = _siu_to_local_in_slot(obs_cur, csr_cur, ei, siu)

            srch_root._eval_late_policy_into = _patched_eval_late

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as root_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as inner_vec, \
                 VecGameEnv(ctx, batch_size=128, num_threads=6, include_diagnostics=False) as sim_v:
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
                    n_leg0 = int(csr0.move_offsets[1]) - lo0
                    if n_leg0 < 2:
                        res_q.put(("ok", {"rid": rid, "skip": True}))
                        continue

                    det_s = _det_seed("r20_g2b_root", rid)
                    det_reseed = _det_seed("r20_g2b_reseed", rid)
                    root_cache: dict[str, str] = {}
                    arm_state["cache"] = root_cache

                    picks: dict[str, int] = {}
                    lat_ms: dict[str, float] = {}
                    for arm_name, mode, ds in (
                        ("prod", "prod", det_s),
                        ("prod_reseed", "prod", det_reseed),
                        ("exact_b1_K8", "exact_b1_K8", det_s),
                        ("exact_b12_K8", "exact_b12_K8", det_s),
                    ):
                        arm_state["mode"] = mode
                        t_a = time.perf_counter()
                        ml = int(srch_root.choose_move(root_v, obs0, csr0, det_seed=ds))
                        lat_ms[arm_name] = (time.perf_counter() - t_a) * 1000.0
                        picks[arm_name] = ml

                    # Adjudicate every unique flipping move against prod on R_adj fresh disjoint paired worlds!
                    adj_seed = _det_seed("r20_g2b_adj", rid)
                    ml_prod = picks["prod"]
                    uniq_flips = sorted({picks[a] for a in ("prod_reseed", "exact_b1_K8", "exact_b12_K8") if picks[a] != ml_prod})
                    adj_e: dict[int, float] = {ml_prod: 0.0}
                    adj_p: dict[int, float] = {ml_prod: 0.0}
                    if uniq_flips:
                        cands_adj = [ml_prod] + uniq_flips
                        wp_e = _rollout_candidates_paired(
                            root_v, sim_v, inner_vec, inner_srch, as4, q_pol,
                            cands_adj, root_mover, r_adj, adj_seed, "exact_b12_K8", root_cache, eg_budget=32000,
                        )
                        wp_p = _rollout_candidates_paired(
                            root_v, sim_v, inner_vec, inner_srch, as4, q_pol,
                            cands_adj, root_mover, r_adj, adj_seed, "prod", root_cache, eg_budget=32000,
                        )
                        for ci, ml_f in enumerate(uniq_flips, start=1):
                            adj_e[ml_f] = float((wp_e[ci] - wp_e[0]).mean())
                            adj_p[ml_f] = float((wp_p[ci] - wp_p[0]).mean())

                    # Astra 6.3 Paired Control-Variate Covariance Audit on top-4 AS-10L candidates (when requested)
                    cv_stats = None
                    if bool(task.get("do_cv", False)):
                        _, cl_top, _, _, nc_top = as10.score_top_k(obs0, csr0, np.array([True], dtype=np.bool_), top_k=min(4, n_leg0), fast_single=True, use_coarse_filter=False)
                        k_cv = int(nc_top[0])
                        if k_cv >= 2:
                            cv_cands = [int(cl_top[0, j]) for j in range(k_cv)]
                            cv_seed = _det_seed("r20_g2b_cv", rid)
                            P_mat = _rollout_candidates_paired(root_v, sim_v, inner_vec, inner_srch, as4, q_pol, cv_cands, root_mover, r2, cv_seed, "prod", root_cache, eg_budget=8000)
                            E1_mat = _rollout_candidates_paired(root_v, sim_v, inner_vec, inner_srch, as4, q_pol, cv_cands, root_mover, r2, cv_seed, "exact_b1_K8", root_cache, eg_budget=8000)
                            E12_mat = _rollout_candidates_paired(root_v, sim_v, inner_vec, inner_srch, as4, q_pol, cv_cands, root_mover, r2, cv_seed, "exact_b12_K8", root_cache, eg_budget=8000)
                            # Compute pairwise difference variance ratios and correlation for top-2 candidates (0 vs 1)
                            dP = P_mat[0] - P_mat[1]
                            dE1 = E1_mat[0] - E1_mat[1]
                            dE12 = E12_mat[0] - E12_mat[1]
                            cv_stats = {
                                "var_dE1": float(np.var(dE1, ddof=1)),
                                "var_D1": float(np.var(dE1 - dP, ddof=1)),
                                "var_dE12": float(np.var(dE12, ddof=1)),
                                "var_D12": float(np.var(dE12 - dP, ddof=1)),
                                "cov_P_E1": float(np.cov(dP, dE1)[0, 1]),
                                "cov_P_E12": float(np.cov(dP, dE12)[0, 1]),
                                "var_dP": float(np.var(dP, ddof=1)),
                                "P_mat": np.round(P_mat, 3).tolist(),
                                "E1_mat": np.round(E1_mat, 3).tolist(),
                                "E12_mat": np.round(E12_mat, 3).tolist(),
                            }

                    arm_out = {}
                    for a in ("prod_reseed", "exact_b1_K8", "exact_b12_K8"):
                        ml_a = picks[a]
                        arm_out[a] = {
                            "flipped": bool(ml_a != ml_prod),
                            "diff_E": float(adj_e[ml_a]),
                            "diff_P": float(adj_p[ml_a]),
                        }

                    res_q.put(("ok", {
                        "rid": rid, "skip": False,
                        "pair_idx": int(task["pair_idx"]),
                        "stratum": str(task["stratum"]),
                        "lat_ms": lat_ms,
                        "arms": arm_out,
                        "cv": cv_stats,
                    }))

            inner_srch.close(); srch_root.close(); as10.close(); as4.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def _pair_clustered_mean_ci95(vals: np.ndarray, pair_ids: np.ndarray) -> tuple[float, float]:
    n = int(vals.size)
    if n == 0:
        return 0.0, 0.0
    mu = float(vals.mean())
    uniq_p = np.unique(pair_ids)
    G = int(uniq_p.size)
    if G <= 1:
        return mu, 0.0
    # Cluster-robust sandwich SE for ratio mean sum(y)/sum(1) across clusters
    u_g = np.array([float(np.sum(vals[pair_ids == p] - mu)) for p in uniq_p], dtype=np.float64)
    var_mu = (G / max(1, G - 1)) * float(np.sum(u_g * u_g)) / float(n * n)
    return mu, 1.96 * math.sqrt(max(0.0, var_mu))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="artifacts/tmp/r20_gate0a_harvest.json.gz")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--max-bag37", type=int, default=9999)
    ap.add_argument("--max-bag814", type=int, default=9999)
    ap.add_argument("--n-cv-per-stratum", type=int, default=64)
    ap.add_argument("--r1", type=int, default=16)
    ap.add_argument("--r2", type=int, default=32)
    ap.add_argument("--r-adj", type=int, default=48)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default="runs/r20-bag12-rollout/gate2b_full_root_bank.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    with gzip.open(ROOT_DIR / args.harvest, "rt") as f:
        harv = json.load(f)
    roots = harv["root_snapshots"]
    b37 = [r for r in roots if 3 <= int(r["root_bag"]) <= 7][: args.max_bag37]
    b814 = [r for r in roots if 8 <= int(r["root_bag"]) <= 14][: args.max_bag814]

    tasks = []
    for i, r in enumerate(b37):
        tasks.append({"rid": len(tasks), "stratum": "bag3_7", "pair_idx": int(r["pair_idx"]), "ply": int(r["ply"]), "cgp": r["cgp"], "do_cv": i < args.n_cv_per_stratum})
    for i, r in enumerate(b814):
        tasks.append({"rid": len(tasks), "stratum": "bag8_14", "pair_idx": int(r["pair_idx"]), "ply": int(r["ply"]), "cgp": r["cgp"], "do_cv": i < args.n_cv_per_stratum})

    print(f"[R20 Gate 2B] Running {len(b37)} bag 3..7 + {len(b814)} bag 8..14 = {len(tasks)} roots (CV on {min(len(b37),args.n_cv_per_stratum)}+{min(len(b814),args.n_cv_per_stratum)}) across {args.workers} workers...", flush=True)
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue(); res_q: mp.Queue = ctx_mp.Queue()
    for t in tasks:
        task_q.put(t)
    for _ in range(args.workers):
        task_q.put(None)

    procs = [
        ctx_mp.Process(target=_worker, args=(wi % 8, args.weights_dir, args.r1, args.r2, args.r_adj, task_q, res_q))
        for wi in range(args.workers)
    ]
    for pr in procs: pr.start()

    res_list: list[Any] = [None] * len(tasks)
    done_i = 0
    log_every = 2 if len(tasks) <= 24 else 25
    while done_i < len(tasks):
        try:
            kind, pl = res_q.get(timeout=15.0)
        except _queue.Empty:
            dead_bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            all_dead = all(not pr.is_alive() for pr in procs)
            if dead_bad or all_dead:
                for pr in procs:
                    if pr.is_alive(): pr.terminate()
                raise RuntimeError(f"Gate 2B workers died! done={done_i}/{len(tasks)} dead_bad={dead_bad}")
            continue
        if kind != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(f"Gate 2B worker failed:\n{pl}")
        res_list[int(pl["rid"])] = pl
        done_i += 1
        if done_i % log_every == 0 or done_i == len(tasks):
            print(f"  done {done_i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    valid = [r for r in res_list if r and not r.get("skip")]
    # Exact population rates from Gate 0a exposure
    rates = {"bag3_7": 0.419, "bag8_14": 0.564}

    report: dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_bag37": sum(1 for r in valid if r["stratum"] == "bag3_7"),
        "n_bag814": sum(1 for r in valid if r["stratum"] == "bag8_14"),
        "r1": args.r1, "r2": args.r2, "r_adj": args.r_adj,
        "rates_per_player_game": rates,
        "mean_root_lat_ms": {
            a: round(float(np.mean([r["lat_ms"][a] for r in valid])), 1)
            for a in ("prod", "prod_reseed", "exact_b1_K8", "exact_b12_K8")
        },
        "arms": {},
        "control_variate": {},
    }

    print(f"\n=== R20 GATE 2B FULL ROOT BANK (n={len(valid)}, {time.perf_counter()-t0:.1f}s) ===")
    print("  Mean root latency (ms):", report["mean_root_lat_ms"])

    for arm in ("prod_reseed", "exact_b1_K8", "exact_b12_K8"):
        report["arms"][arm] = {}
        comb_e_pg = comb_p_pg = 0.0
        comb_e_var = comb_p_var = 0.0
        print(f"\n--- Arm: {arm} ---")
        for st in ("bag3_7", "bag8_14"):
            rows_st = [r for r in valid if r["stratum"] == st]
            if not rows_st:
                continue
            pids = np.array([r["pair_idx"] for r in rows_st], dtype=np.int32)
            flips = np.array([1.0 if r["arms"][arm]["flipped"] else 0.0 for r in rows_st], dtype=np.float64)
            de = np.array([r["arms"][arm]["diff_E"] for r in rows_st], dtype=np.float64) * 10000.0  # bps
            dp = np.array([r["arms"][arm]["diff_P"] for r in rows_st], dtype=np.float64) * 10000.0  # bps
            me, ce = _pair_clustered_mean_ci95(de, pids)
            mp_, cp = _pair_clustered_mean_ci95(dp, pids)
            rt = rates[st]
            report["arms"][arm][st] = {
                "n_roots": len(rows_st),
                "flip_rate_pct": round(100 * float(flips.mean()), 2),
                "n_flips": int(flips.sum()),
                "judge_E_bps_per_dec": round(me, 2), "judge_E_ci95_dec": round(ce, 2),
                "judge_E_bps_per_pg": round(me * rt, 2), "judge_E_ci95_pg": round(ce * rt, 2),
                "judge_P_bps_per_dec": round(mp_, 2), "judge_P_ci95_dec": round(cp, 2),
                "judge_P_bps_per_pg": round(mp_ * rt, 2), "judge_P_ci95_pg": round(cp * rt, 2),
            }
            comb_e_pg += me * rt; comb_p_pg += mp_ * rt
            comb_e_var += (ce * rt / 1.96) ** 2; comb_p_var += (cp * rt / 1.96) ** 2
            print(f"  {st:7s} (n={len(rows_st):3d}): flips={100*flips.mean():5.2f}% ({int(flips.sum()):3d}) | JudgeE={me*rt:+6.2f}±{ce*rt:5.2f} bps/pg | JudgeP={mp_*rt:+6.2f}±{cp*rt:5.2f} bps/pg")

        # Exact pair-clustered combined CI across bag 3..14 (accounts for pairs appearing in BOTH strata!)
        all_pids = sorted({int(r["pair_idx"]) for r in valid})
        n_37 = max(1, sum(1 for r in valid if r["stratum"] == "bag3_7"))
        n_814 = max(1, sum(1 for r in valid if r["stratum"] == "bag8_14"))
        G_all = len(all_pids)
        u_e_pair = np.zeros((G_all,), dtype=np.float64)
        u_p_pair = np.zeros((G_all,), dtype=np.float64)
        pid_to_i = {p: i for i, p in enumerate(all_pids)}
        mean_e_st = {st: report["arms"][arm][st]["judge_E_bps_per_dec"] for st in ("bag3_7", "bag8_14") if st in report["arms"][arm]}
        mean_p_st = {st: report["arms"][arm][st]["judge_P_bps_per_dec"] for st in ("bag3_7", "bag8_14") if st in report["arms"][arm]}
        for r in valid:
            st = r["stratum"]
            n_st = n_37 if st == "bag3_7" else n_814
            w_st = rates[st] / float(n_st)
            gi = pid_to_i[int(r["pair_idx"])]
            u_e_pair[gi] += w_st * (r["arms"][arm]["diff_E"] * 10000.0 - mean_e_st[st])
            u_p_pair[gi] += w_st * (r["arms"][arm]["diff_P"] * 10000.0 - mean_p_st[st])
        se_comb_e = math.sqrt((G_all / max(1, G_all - 1)) * float(np.sum(u_e_pair ** 2))) if G_all > 1 else 0.0
        se_comb_p = math.sqrt((G_all / max(1, G_all - 1)) * float(np.sum(u_p_pair ** 2))) if G_all > 1 else 0.0
        report["arms"][arm]["combined_bag3_14_bps_per_pg"] = {
            "judge_E": round(comb_e_pg, 2), "judge_E_ci95": round(1.96 * se_comb_e, 2),
            "judge_P": round(comb_p_pg, 2), "judge_P_ci95": round(1.96 * se_comb_p, 2),
        }
        print(f"  COMBINED bag 3..14: JudgeE={comb_e_pg:+6.2f}±{1.96*se_comb_e:5.2f} bps/pg | JudgeP={comb_p_pg:+6.2f}±{1.96*se_comb_p:5.2f} bps/pg")

    # Summarize Astra 6.3 Paired Control-Variate Covariance Audit
    cv_rows = [r["cv"] for r in valid if r.get("cv") is not None]
    if cv_rows:
        for tag, vk, dk, ck, mk in (
            ("exact_b1_K8", "var_dE1", "var_D1", "cov_P_E1", "E1_mat"),
            ("exact_b12_K8", "var_dE12", "var_D12", "cov_P_E12", "E12_mat"),
        ):
            vE = float(np.mean([c[vk] for c in cv_rows]))
            vD = float(np.mean([c[dk] for c in cv_rows]))
            vP = float(np.mean([c["var_dP"] for c in cv_rows]))
            cPE = float(np.mean([c[ck] for c in cv_rows]))
            rho = cPE / max(1e-12, math.sqrt(max(0.0, vP * vE)))
            # Measure control-variate m-world agreement with full R2=32 exact pick
            agree_m = {}
            rng_cv = np.random.default_rng(20261226)
            for m_w in (2, 4, 8, 16, 32):
                ag = []
                for c in cv_rows:
                    Pm = np.array(c["P_mat"], dtype=np.float64)
                    Em = np.array(c[mk], dtype=np.float64)
                    true_pick = int(np.argmax(Em.mean(axis=1)))
                    R_tot = Pm.shape[1]
                    if m_w >= R_tot:
                        ag.append(1.0)
                    else:
                        hits = 0
                        for _ in range(16):
                            idx_m = rng_cv.choice(R_tot, size=m_w, replace=False)
                            v_cv = Pm.mean(axis=1) + (Em[:, idx_m] - Pm[:, idx_m]).mean(axis=1)
                            if int(np.argmax(v_cv)) == true_pick:
                                hits += 1
                        ag.append(hits / 16.0)
                agree_m[str(m_w)] = round(100 * float(np.mean(ag)), 2)
            # Baseline prod agreement with full R2=32 exact
            ag_prod = float(np.mean([int(np.argmax(np.array(c["P_mat"]).mean(axis=1))) == int(np.argmax(np.array(c[mk]).mean(axis=1))) for c in cv_rows]))
            report["control_variate"][tag] = {
                "n_roots": len(cv_rows),
                "mean_var_dE": round(vE, 4),
                "mean_var_D_diff": round(vD, 4),
                "var_ratio_D_over_E": round(vD / max(1e-12, vE), 3),
                "corr_P_E": round(rho, 3),
                "prod_agree_exact_pct": round(100 * ag_prod, 2),
                "cv_agree_exact_by_m_pct": agree_m,
            }
        print("\n=== ASTRA 6.3 PAIRED CONTROL-VARIATE COVARIANCE AUDIT ===")
        print(json.dumps(report["control_variate"], indent=2))

    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
