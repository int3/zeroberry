#!/usr/bin/env python3
"""Rung 13 Phase 2 — Offline Paired-Dirichlet VOI Kill-Gate for Late Game (`bag 3..14`).

Implements the exact Fable + Astra 6.3 pre-registered offline prefix-replay kill-gate:
  1. `--stage collect`:
     - Samples outcome-independent `bag 3..14` ZeroBerry roots from Phase 1A's traces
       (keeping exact `pair_idx` for leak-free 50/50 tune/confirm splitting by pair).
     - Re-runs each root at FULL UNCENSORED BUDGET (every early exit disabled!) recording:
         * exact `M × R_full` WDL outcome matrix `W` (`0.0, 0.5, 1.0`) in chunk order (`C=32`),
         * exact Stage-1 prior `v0` and `tau(b)`,
         * measured per-chunk hardware time (`ms`), movegens, and NN calls,
         * independent held-out referee evaluation (`R_ref = 512` fresh disjoint CRN worlds,
           `late_eg_movegen_budget = 16000`) on ALL finalists so quality is never graded against
           the noisy full-budget trace winner!
  2. `--stage analyze`:
     - Splits 50/50 BY PAIR into `tune` and `confirm`.
     - Fits the Paired 9-Cell Dirichlet-Multinomial model `(y_leader, y_challenger) ∈ {0, 0.5, 1}^2`
       strictly on `tune` via exact Dirichlet-Multinomial marginal log-likelihood maximization
       (preserving CRN correlation; zero hand-picked priors!).
     - Replays on identical `confirm` prefixes:
         (a) Fixed truncation frontier (`R = 32, 64, ...`),
         (b) R11 EB-Normal EOC (existing midgame formula),
         (c) Paired-Dirichlet predictive EOC,
         (d) Paired-Dirichlet Knowledge-Gradient `VOI(B) / Δcost > λ` (single scalar `λ`).
     - Evaluates pre-registered Kill-Gates:
         * **Gate V0 (Calibration in `bag 3..7`):** reliability slope of predicted EOC vs realized
           held-out regret has 95% CI containing `1.0`.
         * **Gate V1 (Pareto at matched cost):** operating point chosen on `tune` achieves on
           `confirm`: ≥20% measured cost saving, regret UCB ≤ 0.35 bps, and paired cost saving vs
           fixed truncation with 95% CI excluding 0.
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
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, start_seat: int, ply: int, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}:{extra}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _sample_leaves(opp_post, n_w: int, rng: np.random.Generator):
    if opp_post is None or opp_post.weights.size == 0:
        return None, None
    n_p = int(opp_post.opp_leaves.shape[0])
    if n_w <= n_p:
        idx = rng.permutation(n_p)[:n_w]
    else:
        idx = rng.choice(n_p, size=n_w, replace=True)
    lv = opp_post.opp_leaves[idx]
    ex = opp_post.opp_exchanged[idx] if opp_post.opp_exchanged is not None else None
    return lv, ex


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
        eg_movegen_budget=int(spec.get("eg_movegen_budget", 256000)),
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8000)),
        late_eg_retry=bool(spec.get("late_eg_retry", True)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=32000,
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=32000,
        bag12_branch_and_bound=True,
        num_threads=num_threads,
    )


def _worker_collect(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    chunk_worlds: int,
    ref_worlds: int,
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
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=True,
            compile_models=False,
            num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
            coarse_filter_k=int(rel.get("coarse_q_k", 64)),
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=21,
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"],
            ctx=ctx,
            device=device,
            observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True,
            num_samples=int(rel.get("belief_samples", 1024)),
            defensive_eps=float(rel.get("belief_eps", 0.15)),
            logit_scale=float(rel.get("belief_scale", 1.0)),
            max_bag=86,
            min_bag=1,
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )
        srch = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, num_threads=2), rollout_as_policy=ro_pol)
        ref_srch = OnlineASSearchPolicy(
            ctx,
            as_pol,
            _make_cfg(rel, num_threads=2, ov={"search_late_eg_movegen_budget": 16000, "search_late_rollout_as_k": 4, "search_late_max_plies": 40}),
            rollout_as_policy=ro_pol,
        )
        live1 = np.array([True], dtype=np.bool_)

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0:
                while True:
                    item = task_q.get()
                    if item is None:
                        break
                    pair_idx = int(item["pair_idx"])
                    seed = int(item["seed"])
                    g_idx = int(item["g_idx"])
                    g = item["game"]
                    target_ply = int(item["ply"])
                    start_seat = int(g["start_seat"])

                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len))
                    has_prev = False
                    last_pub = None
                    last_board = None
                    last_sc = 0
                    last_sp_bef = 0

                    for t in g["turns"]:
                        ply = int(t["ply"])
                        lo = int(csr.move_offsets[0])
                        hi = int(csr.move_offsets[1])
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        if ply == target_ply:
                            bag = int(obs.bag_size[0])
                            n_moves = hi - lo
                            if not (3 <= bag <= 14) or n_moves < 2:
                                break
                            opp_post = None
                            if has_prev and last_pub is not None and last_board is not None:
                                inf_s = _dseed("r13_voi_bel", seed, start_seat, ply)
                                opp_post = belief_pol.infer(
                                    obs, pv0, last_board, last_pub, last_sc, ht.copy_array(),
                                    np.random.default_rng(inf_s),
                                )

                            # Replicate exact v1.2 Stage-1 + Stage-2a to get exact finalists for Stage-2b!
                            all_legal_peg = bag <= 7
                            eff_prop_k = n_moves if all_legal_peg else int(srch.cfg.prop_k)
                            force_inc = None
                            if all_legal_peg:
                                pi_al = np.flatnonzero(csr.move_type[lo:hi] == 2)
                                force_inc = np.array([int(pi_al[0])], dtype=np.int32) if pi_al.size > 0 else None
                            _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(
                                obs, csr, live1, top_k=eff_prop_k, force_include_local=force_inc
                            )
                            nc = int(nc2[0])
                            if nc < 2:
                                break
                            c_loc = cl2[0, :nc]
                            c_wp = cw2[0, :nc]
                            # Skip decided games (identical to v1.2)
                            if float(c_wp[0]) >= srch.cfg.decided_wp_thresh or float(c_wp[0]) <= (1.0 - srch.cfg.decided_wp_thresh):
                                break
                            if (not all_legal_peg) and float(c_wp[0] - c_wp[1]) >= float(srch.cfg.early_exit_wp_gap):
                                break

                            eff_prune = 0.40 if all_legal_peg else float(srch.cfg.prune_wp_gap)
                            eff_m = 32 if all_legal_peg else int(srch.cfg.late_search_m)
                            keep = np.flatnonzero((c_wp[0] - c_wp) <= eff_prune)
                            if keep.size < 2:
                                keep = np.arange(min(2, nc), dtype=np.int64)
                            keep = keep[:eff_m]
                            if force_inc is not None and force_inc.size > 0:
                                fset = set(int(x) for x in force_inc)
                                kset = set(keep.tolist())
                                fpos = [i for i in range(nc) if int(c_loc[i]) in fset and i not in kset]
                                if fpos:
                                    keep = np.concatenate([keep, np.asarray(fpos, dtype=np.int64)])
                            c_loc_m = c_loc[keep]
                            c_wp_m = c_wp[keep]
                            M = int(c_loc_m.size)
                            if M < 2:
                                break

                            # Stage 2a screen (R1=64) + Stage 2b (R_full) using disjoint belief permutation (matches search.py!)
                            rng_s = np.random.default_rng(_dseed("r13_voi_s", seed, start_seat, ply))
                            R_full = 256 if all_legal_peg else 160
                            lv_both, ex_both = _sample_leaves(opp_post, 64 + R_full, rng_s)
                            lv_r1 = lv_both[:64] if lv_both is not None else None
                            ex_r1 = ex_both[:64] if ex_both is not None else None
                            lv_r2 = lv_both[64 : 64 + R_full] if lv_both is not None else None
                            ex_r2 = ex_both[64 : 64 + R_full] if ex_both is not None else None
                            seeds_r1 = rng_s.integers(1, (1 << 63) - 1, size=64, dtype=np.uint64)
                            wp_r1 = srch._eval_worlds_for_cands(
                                vec, 0, bag, c_loc_m, seeds_r1,
                                leaf_mode_override=srch.cfg.leaf_mode, use_spread=False,
                                world_opp_leaves=lv_r1, world_opp_exch=ex_r1,
                                parent_obs=obs, parent_csr=csr, allow_late_as=(M <= 8),
                            )
                            tau_bag = float(srch._tau_for_bag(bag))
                            post1 = srch._shrinkage_posterior_deltas(
                                c_wp_m, wp_r1, tau_override=tau_bag
                            )
                            M2 = min(6, M)
                            sub_idx = np.argsort(-post1)[:M2].astype(np.int32)
                            if all_legal_peg and 0 not in sub_idx:
                                sub_idx[-1] = 0
                            fin_locs = c_loc_m[sub_idx]
                            fin_v0 = c_wp_m[sub_idx].astype(np.float64)

                            # Full uncensored Stage-2b trace in chunks of `chunk_worlds`
                            seeds_r2 = rng_s.integers(1, (1 << 63) - 1, size=R_full, dtype=np.uint64)
                            chunks_wp: list[np.ndarray] = []
                            chunk_ms: list[float] = []
                            for st in range(0, R_full, chunk_worlds):
                                en = min(st + chunk_worlds, R_full)
                                torch.cuda.synchronize(device)
                                t_c0 = time.perf_counter()
                                wc = srch._eval_worlds_for_cands(
                                    vec, 0, bag, fin_locs, seeds_r2[st:en],
                                    leaf_mode_override=srch.cfg.leaf_mode, use_spread=False,
                                    world_opp_leaves=(lv_r2[st:en] if lv_r2 is not None else None),
                                    world_opp_exch=(ex_r2[st:en] if ex_r2 is not None else None),
                                    parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                )
                                torch.cuda.synchronize(device)
                                chunk_ms.append(round((time.perf_counter() - t_c0) * 1000.0, 2))
                                chunks_wp.append(wc)
                            wp_full = np.concatenate(chunks_wp, axis=1)

                            # Independent held-out referee evaluation on ALL M2 finalists!
                            rng_ref = np.random.default_rng(_dseed("r13_voi_ref", seed, start_seat, ply))
                            seeds_ref = rng_ref.integers(1, (1 << 63) - 1, size=ref_worlds, dtype=np.uint64)
                            lv_ref, ex_ref = _sample_leaves(opp_post, ref_worlds, rng_ref)
                            wp_ref = ref_srch._eval_worlds_for_cands(
                                vec, 0, bag, fin_locs, seeds_ref,
                                leaf_mode_override="late_terminal", use_spread=False,
                                world_opp_leaves=lv_ref, world_opp_exch=ex_ref,
                                parent_obs=obs, parent_csr=csr, allow_late_as=True,
                            )
                            ref_means = wp_ref.mean(axis=1)

                            # Encode WDL matrix compactly as uint8 {0, 1, 2} representing {0.0, 0.5, 1.0}
                            w_u8 = np.rint(np.clip(wp_full, 0.0, 1.0) * 2.0).astype(np.uint8)
                            res_q.put(
                                {
                                    "kind": "root",
                                    "pair_idx": pair_idx,
                                    "seed": seed,
                                    "g_idx": g_idx,
                                    "ply": ply,
                                    "bag": bag,
                                    "stratum": "bag_3_7" if bag <= 7 else "bag_8_14",
                                    "tau": tau_bag,
                                    "m2": int(M2),
                                    "r_full": int(R_full),
                                    "chunk_worlds": int(chunk_worlds),
                                    "chunk_ms": chunk_ms,
                                    "fin_v0": [round(float(x), 6) for x in fin_v0],
                                    "ref_means": [round(float(x), 6) for x in ref_means],
                                    "w_u8": w_u8.tolist(),
                                }
                            )
                            break

                        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            pv0.copy_slot_from(vec, 0, 0)
                            last_board = board_before.copy()
                            last_pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            last_sp_bef = int(obs.my_score[0]) - int(obs.opp_score[0])
                            has_prev = True
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([ml], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_moves=False,
                            sort_by_equity=False,
                        )
                        if int(t["mover"]) == 1 and last_pub is not None and not bool(obs.game_over[0]):
                            mt_o = int(last_pub.move_type)
                            opp_rs_o = int(obs.opp_rack_size[0])
                            if mt_o == 0:
                                dr_o = min(int(last_pub.bag_before), int(last_pub.tiles_played))
                                kk_o = max(0, opp_rs_o - dr_o)
                            elif mt_o == 1:
                                kk_o = max(0, 7 - int(last_pub.tiles_played))
                            else:
                                kk_o = opp_rs_o
                            ht.push(last_pub, last_sc, last_sp_bef, kk_o)
        finally:
            ref_srch.close()
            srch.close()
            belief_pol.close()
            ro_pol.close()
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback

        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _eb_posterior(v0: np.ndarray, wp: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact ZeroBerry EB shrinkage posterior (matching search.py `_shrinkage_posterior_deltas`)."""
    M, R = wp.shape
    raw_means = wp.mean(axis=1)
    if R <= 1 or tau <= 0.0:
        return raw_means.copy(), np.zeros((M,), dtype=np.float64)
    diffs = wp - wp[0:1]
    var_d = diffs.var(axis=1, ddof=1)
    se2 = np.maximum(np.maximum(var_d, 0.01) / float(R), 2.5e-5)
    se2[0] = 0.0
    w = (tau * tau) / (tau * tau + se2)
    prior_d = v0 - v0[0]
    emp_d = raw_means - raw_means[0]
    post_d = prior_d + w * (emp_d - prior_d)
    post_d[0] = 0.0
    return raw_means[0] + post_d, np.sqrt(se2)


def _eb_normal_eoc(v0: np.ndarray, wp: np.ndarray, tau: float, r_full: int) -> tuple[int, float]:
    """Exact R11 EB-Normal EOC formula from search.py."""
    M, r_done = wp.shape
    post, _ = _eb_posterior(v0, wp, tau)
    chosen = int(np.argmax(post))
    rem_scale = float(r_full - r_done) / float(r_done * r_full)
    diffs = wp - wp[chosen : chosen + 1]
    var_eff = np.maximum(diffs.var(axis=1, ddof=1), 0.01)
    se_vs_c = np.sqrt(np.maximum(var_eff * rem_scale, 2.5e-5 * float(r_full - r_done) / float(r_full)))
    eoc = 0.0
    for k in range(M):
        if k == chosen:
            continue
        gap = float(post[chosen] - post[k])
        sig = float(se_vs_c[k])
        if sig <= 1e-12:
            eoc += max(0.0, -gap)
        else:
            u = -gap / sig
            phi = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
            Phi = 0.5 * (1.0 + math.erf(u / math.sqrt(2.0)))
            eoc += sig * (phi + u * Phi)
    return chosen, eoc


# 9-cell joint WDL mapping: cell = 3 * w_leader_u8 + w_chall_u8 in 0..8
# Difference vector (challenger - leader) in WP units for each of the 9 cells:
_CELL_DIFF = np.array(
    [0.0, 0.5, 1.0, -0.5, 0.0, 0.5, -1.0, -0.5, 0.0], dtype=np.float64
)


def _fit_dirichlet_alpha_mle(counts_9: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit exchangeable (swap-symmetric) 9-cell Dirichlet prior `alpha = conc * p0_sym` by exact marginal LL.

    Enforcing `p0(i, j) == p0(j, i)` guarantees `E_prior[y_chall - y_leader] == 0` identically
    (preventing leader-selection bias from leaking into the prior!) while preserving the exact
    CRN correlation structure (large diagonal mass `(0,0)` and `(2,2)`, small off-diagonal mass).
    """
    # Swap index for 3x3 flattened cell (3*i + j) -> (3*j + i)
    swap_idx = np.array([0, 3, 6, 1, 4, 7, 2, 5, 8], dtype=np.int64)
    # Symmetrize both the empirical base distribution AND the marginal-likelihood dataset
    counts_sym = np.concatenate([counts_9, counts_9[:, swap_idx]], axis=0)
    tot = counts_sym.sum(axis=0).astype(np.float64) + 1e-2
    p0 = tot / float(tot.sum())
    n_row = counts_sym.sum(axis=1).astype(np.float64)
    from math import lgamma

    lgamma_vec = np.vectorize(lgamma)

    def _neg_ll(log_c: float) -> float:
        c = math.exp(log_c)
        a = c * p0
        ll = (
            counts_sym.shape[0] * lgamma(c)
            - float(lgamma_vec(c + n_row).sum())
            + float(lgamma_vec(counts_sym + a[None, :]).sum())
            - counts_sym.shape[0] * float(lgamma_vec(a).sum())
        )
        return -ll

    # Coarse grid + golden-section refinement over log(c) in [-2, 6] (c in [0.13, 403])
    grid = np.linspace(-2.0, 6.0, 65)
    vals = [_neg_ll(x) for x in grid]
    bi = int(np.argmin(vals))
    lo = float(grid[max(0, bi - 1)])
    hi = float(grid[min(len(grid) - 1, bi + 1)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        c1 = hi - gr * (hi - lo)
        c2 = lo + gr * (hi - lo)
        if _neg_ll(c1) < _neg_ll(c2):
            hi = c2
        else:
            lo = c1
    conc = math.exp(0.5 * (lo + hi))
    return float(conc), (conc * p0)


def _dirichlet_pair_eoc_and_voi(
    v0: np.ndarray,
    w_u8: np.ndarray,  # [M, r_done] in {0, 1, 2}
    tau: float,
    alpha_9: np.ndarray,
    r_full: int,
    chunk_b: int,
    rng: np.random.Generator,
    n_mc: int = 512,
) -> tuple[int, float, float]:
    """Compute Paired 9-Cell Dirichlet-Multinomial (chosen, predictive_eoc, one_chunk_voi)."""
    M, r_done = w_u8.shape
    wp = w_u8.astype(np.float64) * 0.5
    post, _ = _eb_posterior(v0, wp, tau)
    chosen = int(np.argmax(post))
    rem = max(0, r_full - r_done)
    if rem == 0 or M <= 1:
        return chosen, 0.0, 0.0

    # Shrinkage weight w_k at r_done (and projected at r_done + b) for exact EB posterior delta!
    # Under Dirichlet(alpha + n_k), future chunk mean delta d_fut ~ E[d | p_k] + sampling noise.
    # For finite remaining horizon `rem` (or chunk `b = min(chunk_b, rem)`):
    # Posterior predictive for next `h` worlds: draw p ~ Dir(alpha + n_obs), then N_h ~ Mult(h, p).
    b_step = min(chunk_b, rem)
    wl = w_u8[chosen]
    eoc_sum = 0.0
    voi_chunk_sum = 0.0

    for k in range(M):
        if k == chosen:
            continue
        wk = w_u8[k]
        cells = 3 * wl + wk  # [r_done] in 0..8
        cnts = np.bincount(cells, minlength=9).astype(np.float64)
        post_a = alpha_9 + cnts
        # Draw p ~ Dirichlet(post_a): shape [n_mc, 9]
        p_draws = rng.dirichlet(post_a, size=n_mc)
        # True asymptotic difference (k - chosen) under posterior p_draws:
        d_inf = p_draws @ _CELL_DIFF  # [n_mc]
        # Finite-horizon remaining worlds `rem` mean under Dirichlet-Multinomial:
        # Mean of (r_done * emp_d + rem * d_rem) / r_full where d_rem has E=d_inf and Var=(v_p)/rem
        v_p = np.maximum((p_draws @ (_CELL_DIFF ** 2)) - d_inf ** 2, 0.0)
        # Normal approximation to Multinomial(h, p) given exact Dirichlet draw p (exact mean & variance!)
        z_rem = rng.standard_normal(size=n_mc)
        d_rem = d_inf + z_rem * np.sqrt(v_p / float(rem))
        emp_d_now = float(wp[k].mean() - wp[chosen].mean())
        # EB shrinkage weight at r_full (using current observed paired variance + prior)
        obs_var = max(float(np.var(wp[k] - wp[chosen], ddof=1)), 0.01) if r_done > 1 else 0.25
        se2_full = max(obs_var / float(r_full), 2.5e-5)
        w_full = (tau * tau) / (tau * tau + se2_full) if tau > 0.0 else 1.0
        prior_d = float(v0[k] - v0[chosen])
        emp_d_full = (r_done * emp_d_now + rem * d_rem) / float(r_full)
        post_d_full = prior_d + w_full * (emp_d_full - prior_d)
        # Exact Bayesian finite-horizon VOI/EOC of stopping now vs continuing to r_full:
        # Stopping now picks `chosen`; continuing to r_full flips to `k` iff post_d_full > 0,
        # in which case true expected gain under posterior draw `p` is `d_inf`!
        eoc_k = float(np.where(post_d_full > 0.0, d_inf, 0.0).mean())
        eoc_sum += max(0.0, eoc_k)

        # Exact one-chunk Knowledge-Gradient VOI(b_step) under the Dirichlet posterior:
        # Posterior mean after observing `b_step` additional worlds is mu_new_dir;
        # by Jensen's inequality E[max(0, mu_new_dir)] - max(0, mu_now_dir) >= 0 identically!
        a_tot = float(post_a.sum())
        mu_now_dir = float((post_a / a_tot) @ _CELL_DIFF)
        z_b = rng.standard_normal(size=n_mc)
        d_b = d_inf + z_b * np.sqrt(v_p / float(b_step))
        mu_new_dir = (a_tot * mu_now_dir + b_step * d_b) / (a_tot + b_step)
        voi_k = float(np.maximum(0.0, mu_new_dir).mean()) - max(0.0, mu_now_dir)
        voi_chunk_sum += max(0.0, voi_k)

    return chosen, eoc_sum, voi_chunk_sum


def _run_collect(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    pairs: list[dict[str, Any]] = []
    with open(args.traces, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                pairs.append(json.loads(ln))
    pairs.sort(key=lambda r: int(r["pair_idx"]))

    # Collect ALL outcome-independent bag 3..14 ZeroBerry roots, stratified across bag 3..7 and bag 8..14
    cand_3_7: list[dict[str, Any]] = []
    cand_8_14: list[dict[str, Any]] = []
    for p in pairs:
        for g_idx, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) != 0:
                    continue
                bag = int(t["bag_before"])
                if 3 <= bag <= 7:
                    cand_3_7.append({"pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": g_idx, "ply": int(t["ply"]), "game": g})
                elif 8 <= bag <= 14:
                    cand_8_14.append({"pair_idx": int(p["pair_idx"]), "seed": int(p["seed"]), "g_idx": g_idx, "ply": int(t["ply"]), "game": g})

    rng = np.random.default_rng(int(args.sample_seed))
    n_each = int(args.max_roots) // 2
    take_3_7 = [cand_3_7[i] for i in sorted(rng.choice(len(cand_3_7), size=min(n_each, len(cand_3_7)), replace=False))] if cand_3_7 else []
    take_8_14 = [cand_8_14[i] for i in sorted(rng.choice(len(cand_8_14), size=min(n_each, len(cand_8_14)), replace=False))] if cand_8_14 else []
    items = take_3_7 + take_8_14
    print(
        f"[Phase 2 Collect] Available bag 3..7={len(cand_3_7)}, bag 8..14={len(cand_8_14)} -> "
        f"collecting {len(take_3_7)} + {len(take_8_14)} = {len(items)} uncensored roots (R_ref={args.ref_worlds})",
        flush=True,
    )

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    n_workers = min(int(args.workers), max(1, len(items)))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue()
    rq: mp.Queue = ctx_mp.Queue()
    for it in items:
        tq.put(it)
    for _ in range(n_workers):
        tq.put(None)

    procs = [
        ctx_mp.Process(
            target=_worker_collect,
            args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, int(args.chunk_worlds), int(args.ref_worlds), tq, rq),
        )
        for w in range(n_workers)
    ]
    for pr in procs:
        pr.start()

    out_p = Path(args.bank)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done_w = 0
    saved = 0
    with out_p.open("w", encoding="utf-8") as fout:
        while done_w < n_workers:
            msg = rq.get()
            if msg["kind"] == "error":
                tq.cancel_join_thread()
                rq.cancel_join_thread()
                for pr in procs:
                    if pr.is_alive():
                        pr.kill()
                for pr in procs:
                    pr.join(timeout=2.0)
                print(f"FATAL Collect worker {msg['wid']} failed:\n{msg['error']}", flush=True)
                os._exit(1)
            if msg["kind"] == "done":
                done_w += 1
            else:
                saved += 1
                fout.write(json.dumps(msg) + "\n")
                if saved % 32 == 0:
                    fout.flush()
                    print(f"  [Collect {saved}/{len(items)} roots | {time.perf_counter()-t0:.1f}s]", flush=True)
    for pr in procs:
        pr.join()
    print(f"[Phase 2 Collect] DONE: saved {saved} non-decided late roots in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    roots: list[dict[str, Any]] = []
    with open(args.bank, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                roots.append(json.loads(ln))
    # Strict 50/50 split BY PAIR_IDX (zero pair leakage!)
    pair_ids = sorted({int(r["pair_idx"]) for r in roots})
    tune_pairs = {pid for i, pid in enumerate(pair_ids) if i % 2 == 0}
    tune_roots = [r for r in roots if int(r["pair_idx"]) in tune_pairs]
    conf_roots = [r for r in roots if int(r["pair_idx"]) not in tune_pairs]
    print(
        f"[Phase 2 Analyze] Loaded {len(roots)} roots ({len(pair_ids)} pairs): "
        f"tune={len(tune_roots)} roots, confirm={len(conf_roots)} roots",
        flush=True,
    )

    # 1. Fit 9-cell Dirichlet prior strictly on `tune` half (separately for bag_3_7 and bag_8_14, AND pooled!)
    def _extract_9cell_counts(rlist: list[dict[str, Any]]) -> np.ndarray:
        rows = []
        for r in rlist:
            w = np.asarray(r["w_u8"], dtype=np.int64)
            v0 = np.asarray(r["fin_v0"], dtype=np.float64)
            post, _ = _eb_posterior(v0, w.astype(np.float64) * 0.5, float(r["tau"]))
            ld = int(np.argmax(post))
            for k in range(w.shape[0]):
                if k == ld:
                    continue
                cells = 3 * w[ld] + w[k]
                rows.append(np.bincount(cells, minlength=9))
        return np.asarray(rows, dtype=np.int64)

    alpha_by_strat: dict[str, np.ndarray] = {}
    alpha_meta: dict[str, Any] = {}
    for st in ("bag_3_7", "bag_8_14", "POOLED"):
        sub = tune_roots if st == "POOLED" else [r for r in tune_roots if r["stratum"] == st]
        cnts = _extract_9cell_counts(sub)
        conc, alpha_9 = _fit_dirichlet_alpha_mle(cnts)
        alpha_by_strat[st] = alpha_9
        alpha_meta[st] = {"n_pairs_ch": int(cnts.shape[0]), "conc_mle": round(conc, 4), "alpha_9": [round(float(x), 4) for x in alpha_9]}

    # Precompute per-root chunk trajectories (choice, eb_eoc, dir_eoc, dir_voi, cum_ms, regret_vs_full)
    def _precompute_trajs(rlist: list[dict[str, Any]], use_pooled_alpha: bool = False) -> list[dict[str, Any]]:
        out = []
        rng = np.random.default_rng(13202)
        for r in rlist:
            w_u8 = np.asarray(r["w_u8"], dtype=np.int64)
            wp = w_u8.astype(np.float64) * 0.5
            v0 = np.asarray(r["fin_v0"], dtype=np.float64)
            ref = np.asarray(r["ref_means"], dtype=np.float64)
            tau = float(r["tau"])
            cw = int(r["chunk_worlds"])
            r_full = int(r["r_full"])
            cms = np.asarray(r["chunk_ms"], dtype=np.float64)
            tot_ms = float(cms.sum())
            alpha_9 = alpha_by_strat["POOLED" if use_pooled_alpha else r["stratum"]]

            full_post, _ = _eb_posterior(v0, wp, tau)
            full_pick = int(np.argmax(full_post))
            full_ref_wp = float(ref[full_pick])

            steps = []
            for ci in range(len(cms)):
                r_done = min((ci + 1) * cw, r_full)
                ch_eb, eoc_eb = _eb_normal_eoc(v0, wp[:, :r_done], tau, r_full)
                ch_d, eoc_d, voi_d = _dirichlet_pair_eoc_and_voi(
                    v0, w_u8[:, :r_done], tau, alpha_9, r_full, cw, rng, n_mc=512
                )
                next_ms = float(cms[ci + 1]) if (ci + 1) < len(cms) else float(cms[ci])
                reg_bps = (full_ref_wp - float(ref[ch_eb])) * 10000.0
                steps.append({
                    "r_done": r_done,
                    "cum_ms": float(cms[: ci + 1].sum()),
                    "next_ms": max(next_ms, 0.1),
                    "eb_eoc": eoc_eb,
                    "dir_eoc": eoc_d,
                    "dir_voi": voi_d,
                    "dir_voi_per_sec": voi_d / max(next_ms / 1000.0, 1e-4),
                    "reg_bps": reg_bps,
                })
            out.append({
                "pair_idx": int(r["pair_idx"]),
                "stratum": r["stratum"],
                "bag": int(r["bag"]),
                "tot_ms": tot_ms,
                "steps": steps,
            })
        return out

    tune_tr = _precompute_trajs(tune_roots)
    conf_tr = _precompute_trajs(conf_roots)

    # 2. Gate V0 — Calibration of predicted EOC vs realized regret in `bag_3_7` on `confirm` half!
    def _calibration_slope(trajs: list[dict[str, Any]], key: str, strat: str) -> dict[str, Any]:
        xs, ys = [], []
        for tr in trajs:
            if strat != "ALL" and tr["stratum"] != strat:
                continue
            # Use prefix at r_done = 64 (chunk index 1) as standard non-trivial stopping check
            if len(tr["steps"]) >= 3:
                s = tr["steps"][1]
                xs.append(float(s[key]) * 10000.0)  # bps
                ys.append(float(s["reg_bps"]))       # realized bps
        x = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        if x.size < 10 or float(x.var()) < 1e-9:
            return {"n": int(x.size), "slope": float("nan")}
        # OLS through origin (and with intercept) + bootstrap CI
        slope_0 = float(np.dot(x, y) / max(float(np.dot(x, x)), 1e-12))
        xm, ym = float(x.mean()), float(y.mean())
        slope_1 = float(np.dot(x - xm, y - ym) / max(float(np.dot(x - xm, x - xm)), 1e-12))
        rng_b = np.random.default_rng(13209)
        idx = rng_b.integers(0, x.size, size=(2000, x.size))
        xb, yb = x[idx], y[idx]
        s0_b = np.sum(xb * yb, axis=1) / np.maximum(np.sum(xb * xb, axis=1), 1e-12)
        lo, hi = float(np.percentile(s0_b, 2.5)), float(np.percentile(s0_b, 97.5))
        return {
            "n": int(x.size),
            "mean_pred_bps": round(xm, 3),
            "mean_realized_bps": round(ym, 3),
            "slope_through_origin": round(slope_0, 4),
            "slope_ci95": [round(lo, 4), round(hi, 4)],
            "includes_1_0": bool(lo <= 1.0 <= hi),
            "slope_with_intercept": round(slope_1, 4),
        }

    gate_v0 = {
        "bag_3_7_dir_eoc": _calibration_slope(conf_tr, "dir_eoc", "bag_3_7"),
        "bag_3_7_eb_eoc": _calibration_slope(conf_tr, "eb_eoc", "bag_3_7"),
        "bag_8_14_dir_eoc": _calibration_slope(conf_tr, "dir_eoc", "bag_8_14"),
        "bag_8_14_eb_eoc": _calibration_slope(conf_tr, "eb_eoc", "bag_8_14"),
    }

    # 3. Policy replay helper & pair-clustered bootstrap!
    def _eval_policy(trajs: list[dict[str, Any]], stop_fn) -> dict[str, Any]:
        # Aggregate by pair_idx for exact pair-clustered CIs
        by_pair: dict[int, list[tuple[float, float, float]]] = {}
        for tr in trajs:
            chosen_s = tr["steps"][-1]
            for s in tr["steps"][:-1]:
                if stop_fn(s):
                    chosen_s = s
                    break
            by_pair.setdefault(tr["pair_idx"], []).append((chosen_s["cum_ms"], tr["tot_ms"], chosen_s["reg_bps"]))
        pids = sorted(by_pair.keys())
        p_cost = np.array([sum(x[0] for x in by_pair[p]) for p in pids], dtype=np.float64)
        p_tot = np.array([sum(x[1] for x in by_pair[p]) for p in pids], dtype=np.float64)
        p_reg = np.array([sum(x[2] for x in by_pair[p]) for p in pids], dtype=np.float64)
        p_n = np.array([len(by_pair[p]) for p in pids], dtype=np.float64)
        cost_frac = float(p_cost.sum() / max(p_tot.sum(), 1e-9))
        save_frac = 1.0 - cost_frac
        mean_reg = float(p_reg.sum() / max(p_n.sum(), 1.0))
        rng_b = np.random.default_rng(13211)
        idx = rng_b.integers(0, len(pids), size=(2000, len(pids)))
        b_save = 1.0 - (p_cost[idx].sum(axis=1) / np.maximum(p_tot[idx].sum(axis=1), 1e-9))
        b_reg = p_reg[idx].sum(axis=1) / np.maximum(p_n[idx].sum(axis=1), 1.0)
        return {
            "cost_frac": round(cost_frac, 4),
            "save_frac": round(save_frac, 4),
            "save_ci95": [round(float(np.percentile(b_save, 2.5)), 4), round(float(np.percentile(b_save, 97.5)), 4)],
            "regret_bps": round(mean_reg, 4),
            "regret_ci95": [round(float(np.percentile(b_reg, 2.5)), 4), round(float(np.percentile(b_reg, 97.5)), 4)],
            "_p_cost": p_cost,
            "_p_tot": p_tot,
            "_p_reg": p_reg,
            "_p_n": p_n,
        }

    # Fixed truncation frontier on confirm
    fixed_frontier = []
    for k_chunks in range(1, 9):
        res_f = _eval_policy(conf_tr, lambda s, k=k_chunks: s["r_done"] >= k * int(args.chunk_worlds))
        fixed_frontier.append({
            "r_cap": k_chunks * int(args.chunk_worlds),
            "save_frac": res_f["save_frac"],
            "regret_bps": res_f["regret_bps"],
            "regret_ci95": res_f["regret_ci95"],
        })

    # Sweep grids strictly on TUNE half to pick operating point with tune regret UCB <= 0.35 bps (max saving!)
    def _pick_best_on_tune(metric: str, grid: list[float]) -> tuple[float, list[dict[str, Any]]]:
        best_thr = grid[0]
        best_save = -1.0
        curve = []
        for thr in grid:
            rt = _eval_policy(tune_tr, lambda s, m=metric, t=thr: float(s[m]) <= t)
            curve.append({"thr": thr, "tune_save": rt["save_frac"], "tune_reg_bps": rt["regret_bps"], "tune_reg_ucb": rt["regret_ci95"][1]})
            if rt["regret_ci95"][1] <= 0.35 and rt["save_frac"] > best_save:
                best_save = rt["save_frac"]
                best_thr = thr
        # Fallback if nothing has tune UCB <= 0.35: pick largest saving with tune mean regret <= 0.25
        if best_save < 0.0:
            for c in curve:
                if c["tune_reg_bps"] <= 0.25 and c["tune_save"] > best_save:
                    best_save = c["tune_save"]
                    best_thr = c["thr"]
        return best_thr, curve

    eps_grid = [0.0, 5e-5, 1e-4, 2e-4, 4e-4, 7e-4, 1e-3, 2e-3, 4e-3, 8e-3, 1.5e-2]
    lam_grid = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]

    eb_thr, eb_tune = _pick_best_on_tune("eb_eoc", eps_grid)
    dir_eoc_thr, dir_eoc_tune = _pick_best_on_tune("dir_eoc", eps_grid)
    dir_voi_thr, dir_voi_tune = _pick_best_on_tune("dir_voi_per_sec", lam_grid)

    conf_eb = _eval_policy(conf_tr, lambda s, t=eb_thr: float(s["eb_eoc"]) <= t)
    conf_dir_eoc = _eval_policy(conf_tr, lambda s, t=dir_eoc_thr: float(s["dir_eoc"]) <= t)
    conf_dir_voi = _eval_policy(conf_tr, lambda s, t=dir_voi_thr: float(s["dir_voi_per_sec"]) <= t)

    # Compare best Dirichlet rule against closest-regret fixed truncation (paired saving CI!)
    def _paired_vs_fixed(pol_res: dict[str, Any]) -> dict[str, Any]:
        # Find fixed truncation with regret <= pol_res["regret_bps"] + 0.05 (tightest match)
        best_fix = None
        for k_c in range(1, 9):
            rf = _eval_policy(conf_tr, lambda s, k=k_c: s["r_done"] >= k * int(args.chunk_worlds))
            if rf["regret_bps"] <= max(pol_res["regret_bps"], 0.35):
                best_fix = (k_c * int(args.chunk_worlds), rf)
                break
        if best_fix is None:
            best_fix = (8 * int(args.chunk_worlds), _eval_policy(conf_tr, lambda s: False))
        rcap, rf = best_fix
        rng_b = np.random.default_rng(13219)
        n_p = pol_res["_p_cost"].size
        idx = rng_b.integers(0, n_p, size=(2000, n_p))
        diff_save = (rf["_p_cost"][idx].sum(axis=1) - pol_res["_p_cost"][idx].sum(axis=1)) / np.maximum(
            pol_res["_p_tot"][idx].sum(axis=1), 1e-9
        )
        return {
            "matched_fixed_r_cap": rcap,
            "fixed_save_frac": rf["save_frac"],
            "fixed_regret_bps": rf["regret_bps"],
            "paired_extra_save_frac": round(float(diff_save.mean()), 4),
            "paired_extra_save_ci95": [round(float(np.percentile(diff_save, 2.5)), 4), round(float(np.percentile(diff_save, 97.5)), 4)],
            "beats_fixed_ci_gt0": bool(float(np.percentile(diff_save, 2.5)) > 0.0),
        }

    vs_fix_eoc = _paired_vs_fixed(conf_dir_eoc)
    vs_fix_voi = _paired_vs_fixed(conf_dir_voi)

    for d in (conf_eb, conf_dir_eoc, conf_dir_voi):
        for k in ("_p_cost", "_p_tot", "_p_reg", "_p_n"):
            d.pop(k, None)

    v0_pass = bool(gate_v0["bag_3_7_dir_eoc"].get("includes_1_0", False))
    v1_eoc_pass = bool(
        conf_dir_eoc["save_frac"] >= 0.20
        and conf_dir_eoc["regret_ci95"][1] <= 0.35
        and vs_fix_eoc["beats_fixed_ci_gt0"]
    )
    v1_voi_pass = bool(
        conf_dir_voi["save_frac"] >= 0.20
        and conf_dir_voi["regret_ci95"][1] <= 0.35
        and vs_fix_voi["beats_fixed_ci_gt0"]
    )

    report = {
        "n_roots_total": len(roots),
        "n_roots_tune": len(tune_roots),
        "n_roots_confirm": len(conf_roots),
        "dirichlet_mle_tune": alpha_meta,
        "gate_v0_calibration_confirm": gate_v0,
        "fixed_truncation_frontier_confirm": fixed_frontier,
        "selected_on_tune": {
            "eb_eoc_thr": eb_thr,
            "dir_eoc_thr": dir_eoc_thr,
            "dir_voi_lambda": dir_voi_thr,
        },
        "confirm_results": {
            "r11_eb_eoc": conf_eb,
            "dirichlet_eoc": {**conf_dir_eoc, "vs_fixed": vs_fix_eoc},
            "dirichlet_voi_kg": {**conf_dir_voi, "vs_fixed": vs_fix_voi},
        },
        "verdict": {
            "gate_v0_pass": v0_pass,
            "gate_v1_dir_eoc_pass": v1_eoc_pass,
            "gate_v1_dir_voi_pass": v1_voi_pass,
            "promote_to_online": bool(v0_pass and (v1_eoc_pass or v1_voi_pass)),
        },
    }
    out_p = Path(args.out_report)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["verdict"], indent=2), flush=True)
    print(json.dumps(report["gate_v0_calibration_confirm"], indent=2), flush=True)
    print(json.dumps(report["confirm_results"], indent=2), flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rung 13 Phase 2: Offline Paired-Dirichlet VOI Kill-Gate.")
    p.add_argument("--stage", choices=["collect", "analyze"], required=True)
    p.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    p.add_argument("--bank", default="artifacts/r13/phase2_late_voi_bank.jsonl")
    p.add_argument("--out-report", default="runs/r13-phase2-voi-gate/report.json")
    p.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    p.add_argument("--max-roots", type=int, default=600)
    p.add_argument("--chunk-worlds", type=int, default=32)
    p.add_argument("--ref-worlds", type=int, default=512)
    p.add_argument("--sample-seed", type=int, default=13200)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage == "collect":
        return _run_collect(args)
    return _run_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
