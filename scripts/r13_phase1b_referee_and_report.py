#!/usr/bin/env python3
"""Rung 13 Phase 1B (Stage 3 — 8xH100):
  1. Disjoint Split-Half Public-Info Terminal+EG Referee (`R_A` + `R_B` fresh CRN worlds)
     comparing `[a_ZB, a_MAC]` on EVERY disagreeing turn (`bag >= 3`) across:
       - Sampled ZeroBerry turns (`0-2`, `2-0`, `64` random `split` pairs) — BOTH with `Belief v2`
         (primary) AND with uniform unseen prior (no-belief sensitivity check).
       - Sampled Macondo turns (`mover == 1`, using ZB shadow moves) — for symmetric logistic
         referee-validity regression.
       - All 512-pair `first_divergence` plies (free natural experiment!).
  2. Astra Search-Seed Luck Decomposition + Forced-Inclusion Verification on the top-K highest-regret
     ZeroBerry turns (`Δ_B > 0.03`):
       - Replays `v1.2` with 8 fresh independent `det_seed`s to separate repeatable policy deficit
         from search-seed luck.
       - If `a_MAC` was eliminated upstream (`not_in_q24` / `not_in_searched`), re-runs `v1.2` with
         `force_include_move_idx = a_MAC` to measure whether restoring recall actually flips `v1.2`.
  3. Complete Pre-Registered Statistical Report:
       - Inverse-probability weighted population estimates (`0-2`, `2-0`, `split`) with 4,000
         pair-clustered stratified bootstraps and Holm-Bonferroni adjusted LCBs/UCBs.
       - Phase breakdown (`opening_ply0`, `bag>=35`, `15..34`, `8..14`, `3..7`, `1..2`, `0`).
       - Candidate-generation recall breakdown (`not_in_q24`, `not_in_searched`, `early_exit`,
         `cut_at_s1`, `cut_at_s2`, `lost_final`) weighted by unbiased split-half fixable mass
         `0.5 * (Δ_B * 1(Δ_A > 0) + Δ_A * 1(Δ_B > 0))`.
       - Exact `bag 0` & `bag 1-2` audit verdicts (Clopper-Pearson CI).
       - Unconditional `Belief v2` exact log-likelihood calibration vs hypergeometric prior.
       - `0-2` vs `2-0` regret enrichment stratified by bag × pre-move WP.
       - Logistic regression of game outcome on `(per_game_regret_diff, AIVAT_net_wp)`.
       - Exploratory mechanical move-type slices (`exchange/pass`, `bingo`, `blank_played_vs_kept`,
         `lower_score_than_alt`).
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
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, start_seat: int, ply: int, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}:{extra}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _phase_bucket(ply: int, bag: int) -> str:
    if ply == 0:
        return "opening_ply0"
    if bag >= 35:
        return "bag_ge35"
    if bag >= 15:
        return "bag_15_34"
    if bag >= 8:
        return "bag_8_14"
    if bag >= 3:
        return "bag_3_7"
    if bag >= 1:
        return "bag_1_2"
    return "bag_0"


def _classify_recall_exit(zb_turn: dict[str, Any], mac_canon_siu: str, agrees: bool = False) -> str:
    """Classify earliest pipeline boundary where canonical `mac_canon_siu` exited in ZeroBerry's logged turn."""
    if agrees or mac_canon_siu == str(zb_turn["siu_move"]):
        return "agreed"
    mode = str(zb_turn.get("zb_mode", ""))
    bag = int(zb_turn["bag_before"])
    all_legal = bool(zb_turn.get("zb_all_legal_peg", False))
    if bag == 0:
        return "exact_bag0_path"
    if bag in (1, 2):
        eb_top = zb_turn.get("zb_exact_bag_top") or []
        eb_set = {str(x[0]) for x in eb_top}
        s1_cands = zb_turn.get("zb_stage1_cands") or []
        s1_set = {str(x[0]) for x in s1_cands}
        if mac_canon_siu in eb_set:
            return "exact_bag12_lost"
        if mac_canon_siu in s1_set or all_legal:
            return "exact_bag12_pruned"
        return "not_in_q24"

    s1_cands = zb_turn.get("zb_stage1_cands") or []
    s1_set = {str(x[0]) for x in s1_cands}
    if mode == "early_exit":
        top_wp = float(s1_cands[0][1]) if s1_cands else 0.5
        is_decided = (top_wp >= 0.97) or (top_wp <= 0.03)
        if not (mac_canon_siu in s1_set or all_legal):
            return "early_exit_decided" if is_decided else "not_in_q24"
        return "early_exit_decided" if is_decided else "early_exit_gap"
    if mac_canon_siu not in s1_set:
        return "not_in_searched" if all_legal else "not_in_q24"
    searched = zb_turn.get("zb_searched_cands") or []
    tier_map = {str(x[0]): int(x[1]) for x in searched}
    if mac_canon_siu not in tier_map:
        return "not_in_searched"
    tier = tier_map[mac_canon_siu]
    stages_run = int(zb_turn.get("zb_stages_run", 1))
    if tier >= stages_run:
        return "lost_final"
    if tier == 1:
        return "cut_at_s1"
    if tier == 2:
        return "cut_at_s2"
    return "lost_final"


def _make_ref_cfg(rel: dict[str, Any], ref_eg_budget: int, ref_as_k: int, num_threads: int = 2) -> SearchConfig:
    return SearchConfig(
        prop_k=int(rel["as_top_k"]),
        search_m=2,
        worlds_r1=256,
        leaf_mode="late_terminal",
        leaf_fast_single=True,
        rollout_as_min_bag=3,
        opp_as_k=2,
        late_bag_thresh=86,
        hybrid_bag_thresh=0,
        late_max_plies=80,
        late_rollout_as_k=int(ref_as_k),
        late_eg_solve=True,
        late_eg_max_bag=86,
        late_eg_movegen_budget=int(ref_eg_budget),
        num_threads=num_threads,
    )


def _make_prod_cfg(rel: dict[str, Any], num_threads: int = 2) -> SearchConfig:
    return SearchConfig(
        prop_k=int(rel.get("as_top_k", 24)),
        search_m=int(rel.get("search_m", 18)),
        worlds_r1=int(rel.get("search_r1", 256)),
        halve_m2=int(rel.get("search_halve_m2", 6)),
        worlds_r2=int(rel.get("search_r2", 384)),
        halve_m3=int(rel.get("search_halve_m3", 3)),
        worlds_r3=int(rel.get("search_r3", 384)),
        leaf_mode=str(rel.get("search_leaf_mode", "as_ply2_k1")),
        stage1_leaf_mode=str(rel.get("search_stage1_leaf_mode", "cached_vleaf")),
        stage3_leaf_mode=str(rel.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=bool(rel.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=int(rel.get("search_rollout_as_min_bag", 3)),
        opp_as_k=int(rel.get("search_opp_as_k", 2)),
        late_bag_thresh=int(rel.get("search_late_bag", 14)),
        hybrid_bag_thresh=int(rel.get("search_hybrid_bag", 0)),
        late_worlds_cap=int(rel.get("search_late_worlds_cap", 160)),
        late_search_m=int(rel.get("search_late_search_m", 18)),
        late_halve_m2=int(rel.get("search_late_halve_m2", 6)),
        late_worlds_r2=int(rel.get("search_late_worlds_r2", 256)),
        late_stage1_tau_wp=float(rel.get("search_late_stage1_tau_wp", 0.08)),
        late_prior_tau_wp=float(rel.get("search_late_tau_wp", -1.0)),
        late_rollout_as_k=int(rel.get("search_late_rollout_as_k", 4)),
        late_peg_v2=True,
        late_peg_all_legal=True,
        late_peg_prop_k=0,
        calibrated_tau=tuple(rel["search_calibrated_tau"]),
        prior_tau_wp=float(rel.get("search_tau_wp", 0.045)),
        early_exit_wp_gap=float(rel.get("search_early_gap", 0.08)),
        prune_wp_gap=float(rel.get("search_prune_gap", 0.07)),
        adaptive_halve_z=float(rel.get("search_adaptive_halve_z", 2.0)),
        eoc_stop_eps=float(rel.get("search_eoc_stop_eps", 2e-4)),
        eoc_chunk_worlds=int(rel.get("search_eoc_chunk_worlds", 96)),
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=int(rel.get("eg_movegen_budget", 256000)),
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(rel.get("search_late_eg_movegen_budget", 8000)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(rel.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(rel.get("search_bag2_eg_movegen_budget", 32000)),
        bag12_branch_and_bound=True,
        num_threads=num_threads,
    )


def _sample_leaves_from_post(opp_post, n_worlds: int, rng: np.random.Generator):
    if opp_post is None or opp_post.weights.size == 0:
        return None, None
    n_p = int(opp_post.opp_leaves.shape[0])
    if n_worlds <= n_p:
        idx = rng.permutation(n_p)[:n_worlds]
    else:
        idx = rng.choice(n_p, size=n_worlds, replace=True)
    lv = opp_post.opp_leaves[idx]
    ex = opp_post.opp_exchanged[idx] if opp_post.opp_exchanged is not None else None
    return lv, ex


def _worker_referee(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    shadow_mac_map: dict[int, dict[str, Any]],
    zb_shadow_map: dict[int, dict[str, Any]],
    first_div_map: dict[int, dict[str, Any]],
    r_half_late: int,
    r_half_mid: int,
    ref_eg_budget: int,
    ref_as_k: int,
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
        ref_srch = OnlineASSearchPolicy(
            ctx,
            as_pol,
            _make_ref_cfg(rel, ref_eg_budget=ref_eg_budget, ref_as_k=ref_as_k, num_threads=2),
            rollout_as_policy=ro_pol,
        )

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
                pvs = [pv0, pv1]
                while True:
                    pair = task_q.get()
                    if pair is None:
                        break
                    pair_idx = int(pair["pair_idx"])
                    seed = int(pair["seed"])
                    arm = str(pair["arm"])
                    is_sampled = pair_idx in shadow_mac_map
                    mac_sh = shadow_mac_map.get(pair_idx, {})
                    zb_sh = zb_shadow_map.get(pair_idx, {})
                    fdiv = first_div_map.get(pair_idx)

                    turn_rows: list[dict[str, Any]] = []
                    fdiv_row: dict[str, Any] | None = None

                    for g_idx, g in enumerate(pair["games"]):
                        # If not sampled, only replay the game containing first_divergence up to fdiv["ply"]
                        if (not is_sampled) and (fdiv is None or int(fdiv["zb_game_idx"]) != g_idx):
                            continue
                        start_seat = int(g["start_seat"])
                        vec.reset_paired(
                            np.array([seed], dtype=np.uint64),
                            np.array([start_seat], dtype=np.int32),
                        )
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ht = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in range(2)]
                        has_prev = [False, False]
                        last_pub = [None, None]
                        last_board = [None, None]
                        last_sc = [0, 0]
                        last_sp_bef = [0, 0]

                        for t in g["turns"]:
                            ply = int(t["ply"])
                            mover = int(t["mover"])
                            opp = 1 - mover
                            bag = int(obs.bag_size[0])
                            lo = int(csr.move_offsets[0])
                            board_before = obs.board_tiles[0].copy()
                            blank_before = obs.board_is_blank[0].copy()
                            played_siu = str(t["siu_move"])
                            move_idx = siu_move_to_csr_idx(played_siu, board_before, blank_before, csr, env_idx=0)
                            move_local = move_idx - lo

                            need_fdiv = (
                                fdiv is not None
                                and int(fdiv["zb_game_idx"]) == g_idx
                                and int(fdiv["ply"]) == ply
                            )
                            need_sampled_zb = is_sampled and mover == 0
                            need_sampled_mac = is_sampled and mover == 1

                            if (not is_sampled) and (fdiv is not None) and ply > int(fdiv["ply"]):
                                break

                            # Determine if we need to run referee on this turn
                            alt_siu: str | None = None
                            role = ""
                            if need_sampled_zb:
                                key = f"{g_idx}:{ply}"
                                alt_siu = (mac_sh.get(key) or {}).get("mac_shadow_siu")
                                role = "zb_turn"
                            elif need_sampled_mac:
                                key = f"{g_idx}:{ply}"
                                alt_siu = (zb_sh.get(key) or {}).get("zb_shadow_siu")
                                role = "mac_turn"
                            elif need_fdiv:
                                alt_siu = str(fdiv["mac_siu"])
                                role = "first_div_only"

                            disagrees = False
                            alt_loc = move_local
                            alt_canon_siu: str | None = None
                            if alt_siu is not None:
                                alt_mi = siu_move_to_csr_idx(alt_siu, board_before, blank_before, csr, env_idx=0)
                                alt_loc = alt_mi - lo
                                alt_canon_siu = csr_move_to_siu(
                                    board_before, blank_before, csr, alt_mi, is_opponent_last_move=False
                                )
                                agrees = (alt_loc == move_local)
                                disagrees = not agrees
                            else:
                                agrees = True

                            # Compute Belief v2 posterior if needed for referee
                            opp_post = None
                            if (
                                disagrees
                                and bag >= 3
                                and has_prev[mover]
                                and last_pub[mover] is not None
                                and last_board[mover] is not None
                            ):
                                inf_s = _dseed("r13_ref_bel", seed, start_seat, ply)
                                opp_post = belief_pol.infer(
                                    obs,
                                    pvs[mover],
                                    last_board[mover],
                                    last_pub[mover],
                                    last_sc[mover],
                                    ht[mover].copy_array(),
                                    np.random.default_rng(inf_s),
                                )

                            # Run split-half referee if disagreeing and bag >= 3
                            ref_res: dict[str, Any] | None = None
                            if disagrees and bag >= 3:
                                r_h = int(r_half_late if bag <= 14 else r_half_mid)
                                cands_2 = (
                                    np.array([move_local, alt_loc], dtype=np.int32)
                                    if role in ("zb_turn", "first_div_only")
                                    else np.array([alt_loc, move_local], dtype=np.int32)
                                )
                                # cands_2[0] is ALWAYS a_ZB, cands_2[1] is ALWAYS a_MAC!
                                rng_a = np.random.default_rng(_dseed("r13_refA", seed, start_seat, ply))
                                rng_b = np.random.default_rng(_dseed("r13_refB", seed, start_seat, ply))
                                seeds_a = rng_a.integers(1, (1 << 63) - 1, size=r_h, dtype=np.uint64)
                                seeds_b = rng_b.integers(1, (1 << 63) - 1, size=r_h, dtype=np.uint64)

                                lv_a, ex_a = _sample_leaves_from_post(opp_post, r_h, rng_a)
                                lv_b, ex_b = _sample_leaves_from_post(opp_post, r_h, rng_b)

                                # Primary referee (with Belief v2):
                                # bag 3..14 -> full 4L160 AS-4 terminal + exact EG (`late_terminal`)
                                # bag >= 15 -> full Q-greedy terminal + exact EG (`late_terminal_q`, 5x faster & non-circular with AS!)
                                ref_mode = "late_terminal" if bag <= 14 else "late_terminal_q"
                                wp_a = ref_srch._eval_worlds_for_cands(
                                    vec, mover, bag, cands_2, seeds_a,
                                    leaf_mode_override=ref_mode, use_spread=False,
                                    world_opp_leaves=lv_a, world_opp_exch=ex_a,
                                    parent_obs=obs, parent_csr=csr, allow_late_as=(bag <= 14),
                                )
                                wp_b = ref_srch._eval_worlds_for_cands(
                                    vec, mover, bag, cands_2, seeds_b,
                                    leaf_mode_override=ref_mode, use_spread=False,
                                    world_opp_leaves=lv_b, world_opp_exch=ex_b,
                                    parent_obs=obs, parent_csr=csr, allow_late_as=(bag <= 14),
                                )
                                d_a = wp_a[1] - wp_a[0]  # MAC - ZB
                                d_b = wp_b[1] - wp_b[0]
                                mean_a = float(d_a.mean())
                                mean_b = float(d_b.mean())
                                se_ab = float(
                                    math.sqrt(
                                        (float(d_a.var(ddof=1)) + float(d_b.var(ddof=1))) / (4.0 * r_h)
                                    )
                                )
                                ref_res = {
                                    "r_half": r_h,
                                    "zb_wp": round(0.5 * float(wp_a[0].mean() + wp_b[0].mean()), 5),
                                    "mac_wp": round(0.5 * float(wp_a[1].mean() + wp_b[1].mean()), 5),
                                    "delta_a": round(mean_a, 6),
                                    "delta_b": round(mean_b, 6),
                                    "delta": round(0.5 * (mean_a + mean_b), 6),
                                    "se": round(se_ab, 6),
                                    "used_belief": bool(opp_post is not None),
                                }

                                # No-belief sensitivity check on ZeroBerry turns (identical seeds, uniform prior)
                                if role == "zb_turn":
                                    if opp_post is None:
                                        ref_res["nb_delta_a"] = ref_res["delta_a"]
                                        ref_res["nb_delta_b"] = ref_res["delta_b"]
                                        ref_res["nb_delta"] = ref_res["delta"]
                                    else:
                                        nb_a = ref_srch._eval_worlds_for_cands(
                                            vec, mover, bag, cands_2, seeds_a,
                                            leaf_mode_override=ref_mode, use_spread=False,
                                            world_opp_leaves=None, world_opp_exch=None,
                                            parent_obs=obs, parent_csr=csr, allow_late_as=(bag <= 14),
                                        )
                                        nb_b = ref_srch._eval_worlds_for_cands(
                                            vec, mover, bag, cands_2, seeds_b,
                                            leaf_mode_override=ref_mode, use_spread=False,
                                            world_opp_leaves=None, world_opp_exch=None,
                                            parent_obs=obs, parent_csr=csr, allow_late_as=(bag <= 14),
                                        )
                                        nd_a = float((nb_a[1] - nb_a[0]).mean())
                                        nd_b = float((nb_b[1] - nb_b[0]).mean())
                                        ref_res["nb_delta_a"] = round(nd_a, 6)
                                        ref_res["nb_delta_b"] = round(nd_b, 6)
                                        ref_res["nb_delta"] = round(0.5 * (nd_a + nd_b), 6)

                            # Mechanical move-type features (exploratory slices)
                            if need_sampled_zb or need_sampled_mac:
                                zb_mi = move_idx if mover == 0 else (lo + alt_loc)
                                mac_mi = (lo + alt_loc) if mover == 0 else move_idx
                                zb_sc_m = int(csr.score[zb_mi])
                                mac_sc_m = int(csr.score[mac_mi])
                                zb_mt = int(csr.move_type[zb_mi])
                                mac_mt = int(csr.move_type[mac_mi])
                                zb_tp = int(csr.tiles_played[zb_mi])
                                mac_tp = int(csr.tiles_played[mac_mi])
                                has_blank_in_rack = int(obs.my_rack[0, 0]) > 0
                                zb_kept_blank = int(csr.leave_counts[zb_mi, 0]) > 0
                                mac_kept_blank = int(csr.leave_counts[mac_mi, 0]) > 0
                                s1_cands = t.get("zb_stage1_cands") or []
                                pre_wp = float(s1_cands[0][1]) if s1_cands else (ref_res["zb_wp"] if ref_res else 0.5)
                                row = {
                                    "pair_idx": pair_idx,
                                    "seed": seed,
                                    "arm": arm,
                                    "g_idx": g_idx,
                                    "start_seat": start_seat,
                                    "ply": ply,
                                    "mover": mover,
                                    "role": role,
                                    "bag": bag,
                                    "phase": _phase_bucket(ply, bag),
                                    "agrees": agrees,
                                    "zb_siu": played_siu if mover == 0 else str(alt_canon_siu),
                                    "mac_siu": str(alt_canon_siu) if mover == 0 else played_siu,
                                    "zb_mode": str(t.get("zb_mode", "")) if mover == 0 else str((zb_sh.get(f"{g_idx}:{ply}") or {}).get("zb_shadow_mode", "")),
                                    "recall_exit": _classify_recall_exit(t, str(alt_canon_siu), agrees=agrees) if (mover == 0 and alt_canon_siu is not None) else "",
                                    "pre_wp": round(pre_wp, 4),
                                    "is_exch_or_pass": (zb_mt != 0) or (mac_mt != 0),
                                    "is_bingo_turn": (zb_tp == 7) or (mac_tp == 7),
                                    "blank_diff": has_blank_in_rack and (zb_kept_blank != mac_kept_blank),
                                    "zb_lower_score": zb_sc_m < mac_sc_m,
                                    "score_diff_mac_minus_zb": mac_sc_m - zb_sc_m,
                                    "ref": ref_res,
                                }
                                turn_rows.append(row)
                                if need_fdiv:
                                    fdiv_row = dict(row)
                            elif need_fdiv:
                                fdiv_row = {
                                    "pair_idx": pair_idx,
                                    "seed": seed,
                                    "arm": arm,
                                    "g_idx": g_idx,
                                    "start_seat": start_seat,
                                    "ply": ply,
                                    "bag": bag,
                                    "phase": _phase_bucket(ply, bag),
                                    "zb_siu": played_siu,
                                    "mac_siu": str(alt_canon_siu),
                                    "recall_exit": _classify_recall_exit(t, str(alt_canon_siu), agrees=agrees),
                                    "ref": ref_res,
                                }

                            # Advance env & belief history
                            pvs[opp].copy_slot_from(vec, 0, 0)
                            last_board[opp] = board_before.copy()
                            last_pub[opp] = extract_public_opp_move(board_before, bag, csr, move_idx)
                            last_sc[opp] = int(csr.score[move_idx])
                            last_sp_bef[opp] = int(obs.my_score[0]) - int(obs.opp_score[0])
                            has_prev[opp] = True

                            obs, csr = vec.step_obs_gen_csr(
                                np.array([move_local], dtype=np.int32),
                                auto_reply_policy=Policy.NONE,
                                sort_moves=False,
                                sort_by_equity=False,
                            )
                            if last_pub[opp] is not None and not bool(obs.game_over[0]):
                                mt_o = int(last_pub[opp].move_type)
                                opp_rs_o = int(obs.opp_rack_size[0])
                                if mt_o == 0:
                                    dr_o = min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played))
                                    kk_o = max(0, opp_rs_o - dr_o)
                                elif mt_o == 1:
                                    kk_o = max(0, 7 - int(last_pub[opp].tiles_played))
                                else:
                                    kk_o = opp_rs_o
                                ht[opp].push(last_pub[opp], last_sc[opp], last_sp_bef[opp], kk_o)

                    res_q.put(
                        {
                            "kind": "pair",
                            "pair_idx": pair_idx,
                            "turn_rows": turn_rows,
                            "fdiv_row": fdiv_row,
                        }
                    )
        finally:
            ref_srch.close()
            belief_pol.close()
            ro_pol.close()
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback

        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _worker_seedluck_and_force(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    n_replays: int,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    """Astra search-seed luck decomposition + forced-inclusion check on top high-regret ZB turns."""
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
        cv_pol = CachedVLeafEvaluator.from_checkpoint(
            rel["cached_vleaf_checkpoint"],
            ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
            device=device,
            use_bf16=True,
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
        srch = OnlineASSearchPolicy(
            ctx, as_pol, _make_prod_cfg(rel, num_threads=2), cached_vleaf=cv_pol, rollout_as_policy=ro_pol
        )
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0:
                while True:
                    item = task_q.get()
                    if item is None:
                        break
                    pair = item["pair"]
                    row = item["row"]
                    g = pair["games"][int(row["g_idx"])]
                    target_ply = int(row["ply"])
                    seed = int(pair["seed"])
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
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        if ply == target_ply:
                            bag = int(obs.bag_size[0])
                            opp_post = None
                            if 1 <= bag <= 86 and has_prev and last_pub is not None and last_board is not None:
                                inf_s = _dseed("r13_sl_bel", seed, start_seat, ply)
                                opp_post = belief_pol.infer(
                                    obs, pv0, last_board, last_pub, last_sc, ht.copy_array(),
                                    np.random.default_rng(inf_s),
                                )
                            zb_logged_siu = str(row["zb_siu"])
                            mac_siu = str(row["mac_siu"])
                            mac_loc = siu_move_to_csr_idx(mac_siu, board_before, blank_before, csr, env_idx=0) - lo
                            picks: list[str] = []
                            for rep_i in range(n_replays):
                                ds = _dseed("r13_seedluck", seed, start_seat, ply, rep_i + 1)
                                mv_l = srch.choose_move(vec, obs, csr, det_seed=ds, opp_posterior=opp_post)
                                picks.append(
                                    csr_move_to_siu(board_before, blank_before, csr, lo + int(mv_l), is_opponent_last_move=False)
                                )
                            # Forced-inclusion test when Macondo move was eliminated upstream
                            forced_pick = None
                            if row["recall_exit"] in ("not_in_q24", "not_in_searched", "early_exit_gap"):
                                ds_f = _dseed("r13_force_inc", seed, start_seat, ply, 1)
                                mv_f = srch.choose_move(
                                    vec, obs, csr, det_seed=ds_f, opp_posterior=opp_post,
                                    skip_early_gap_exit=True,
                                    force_include_move_idx=int(mac_loc),
                                )
                                forced_pick = csr_move_to_siu(
                                    board_before, blank_before, csr, lo + int(mv_f), is_opponent_last_move=False
                                )
                            res_q.put(
                                {
                                    "kind": "item",
                                    "pair_idx": int(row["pair_idx"]),
                                    "g_idx": int(row["g_idx"]),
                                    "ply": target_ply,
                                    "arm": row["arm"],
                                    "bag": int(row["bag"]),
                                    "recall_exit": row["recall_exit"],
                                    "zb_siu": zb_logged_siu,
                                    "mac_siu": mac_siu,
                                    "delta": float(row["ref"]["delta"]),
                                    "replay_picks": picks,
                                    "frac_picked_logged": float(sum(p == zb_logged_siu for p in picks)) / float(n_replays),
                                    "frac_picked_mac": float(sum(p == mac_siu for p in picks)) / float(n_replays),
                                    "forced_pick": forced_pick,
                                    "forced_flipped_to_mac": (forced_pick == mac_siu) if forced_pick is not None else None,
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
            srch.close()
            belief_pol.close()
            cv_pol.close()
            ro_pol.close()
            as_pol.close()
            ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback

        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson binomial CI using Beta quantiles via scipy or normal fallback."""
    if n <= 0:
        return (0.0, 1.0)
    try:
        from scipy.stats import beta as _beta

        lo = 0.0 if k == 0 else float(_beta.ppf(alpha / 2.0, k, n - k + 1))
        hi = 1.0 if k == n else float(_beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        return (lo, hi)
    except Exception:
        p = k / n
        se = math.sqrt(p * (1.0 - p) / n)
        return (max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se))


def _stratified_pair_bootstrap_stats(
    pair_vals_by_arm: dict[str, np.ndarray],
    arm_weights: dict[str, float],
    n_total_pairs: int,
    n_boot: int = 4000,
    seed: int = 13131,
) -> dict[str, float]:
    """Compute exact population-weighted per-game mean (total over 2 games / 2) and stratified pair-bootstrap CI.

    Each element of `pair_vals_by_arm[arm]` is the pair's per-game value:
      `0.5 * (sum over game 0 + sum over game 1)`.
    """
    point_num = 0.0
    for arm, arr in pair_vals_by_arm.items():
        if arr.size > 0:
            point_num += arm_weights[arm] * float(arr.sum())
    point = point_num / max(float(n_total_pairs), 1.0)

    rng = np.random.default_rng(seed)
    boots = np.zeros((n_boot,), dtype=np.float64)
    for arm, arr in pair_vals_by_arm.items():
        m = int(arr.size)
        if m == 0:
            continue
        idx = rng.integers(0, m, size=(n_boot, m))
        boots += arm_weights[arm] * arr[idx].sum(axis=1)
    boots /= max(float(n_total_pairs), 1.0)
    se = float(boots.std(ddof=1))
    lo95 = float(np.percentile(boots, 2.5))
    hi95 = float(np.percentile(boots, 97.5))
    # Two-sided bootstrap p-value against H0: mean <= 0 (one-sided for LCB > 0)
    p_one = float((boots <= 0.0).mean())
    return {
        "point": point,
        "se": se,
        "lo95": lo95,
        "hi95": hi95,
        "p_one_gt0": max(p_one, 1.0 / (n_boot + 1)),
        "boots": boots,
    }


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def _fit_logistic_validity(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Simple Newton-IRLS logistic regression for referee validity: P(win) = sigmoid(b0 + b1*regret_diff + b2*aivat)."""
    n, d = X.shape
    if n < 20:
        return {"n": int(n), "status": "too_few_samples"}
    beta = np.zeros((d,), dtype=np.float64)
    for _ in range(30):
        z = np.clip(X @ beta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-9)
        H = (X.T * w) @ X + 1e-6 * np.eye(d)
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    z = np.clip(X @ beta, -25.0, 25.0)
    p = 1.0 / (1.0 + np.exp(-z))
    w = np.maximum(p * (1.0 - p), 1e-9)
    cov = np.linalg.inv((X.T * w) @ X + 1e-6 * np.eye(d))
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return {
        "n_games": int(n),
        "coef": [round(float(x), 4) for x in beta],
        "se": [round(float(x), 4) for x in se],
        "z": [round(float(beta[i] / max(se[i], 1e-9)), 3) for i in range(d)],
    }


def _build_report(
    pairs: list[dict[str, Any]],
    meta: dict[str, Any],
    s2: dict[str, Any],
    turn_rows: list[dict[str, Any]],
    fdiv_rows: list[dict[str, Any]],
    seedluck_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    arm_weights = {k: float(v) for k, v in meta["arm_weights"].items()}
    n_total_pairs = int(meta["n_total_pairs"])
    sampled_pids_by_arm: dict[str, list[int]] = {"0-2": [], "2-0": [], "split": []}
    pair_by_id = {int(p["pair_idx"]): p for p in pairs}
    for pid in meta["sampled_pair_indices"]:
        if int(pid) not in pair_by_id:
            continue
        arm = str(pair_by_id[int(pid)]["arm"])
        sampled_pids_by_arm[arm].append(int(pid))

    # Index exact bag0 and bag12 audits onto ZB turns so ALL phases live in one unified table
    bag0_by_key = {(int(x["pair_idx"]), int(x["g_idx"]), int(x["ply"])): x for x in s2["bag0_audits"]}
    bag12_by_key = {(int(x["pair_idx"]), int(x["g_idx"]), int(x["ply"])): x for x in s2["bag12_audits"]}

    def _turn_metrics(row: dict[str, Any], no_belief: bool = False) -> tuple[float, float]:
        """Return (signed_delta, unbiased_fixable_mass) in WP units (MAC - ZB)."""
        if row["agrees"]:
            return 0.0, 0.0
        bag = int(row["bag"])
        key = (int(row["pair_idx"]), int(row["g_idx"]), int(row["ply"]))
        if bag == 0:
            b0 = bag0_by_key.get(key)
            if b0 is not None and b0["zb_eval"] and b0["mac_eval"] and b0["zb_eval"]["is_exact"] and b0["mac_eval"]["is_exact"]:
                d = float(b0["mac_eval"]["wdl"]) - float(b0["zb_eval"]["wdl"])
                return d, max(0.0, d)
            return 0.0, 0.0
        if bag in (1, 2):
            b12 = bag12_by_key.get(key)
            if b12 is not None:
                d = float(b12["unif_delta"] if no_belief else b12["bel_delta"])
                return d, max(0.0, d)
            return 0.0, 0.0
        ref = row.get("ref")
        if ref is None:
            return 0.0, 0.0
        da = float(ref["nb_delta_a"] if no_belief else ref["delta_a"])
        db = float(ref["nb_delta_b"] if no_belief else ref["delta_b"])
        signed = 0.5 * (da + db)
        # Exact symmetric cross-fitted unbiased split-half fixable mass (zero winner's curse!)
        fixable = 0.5 * ((db if da > 0.0 else 0.0) + (da if db > 0.0 else 0.0))
        return signed, fixable

    zb_rows = [r for r in turn_rows if r["role"] == "zb_turn"]
    mac_rows = [r for r in turn_rows if r["role"] == "mac_turn"]

    def _summarize_subset(rows_sub: list[dict[str, Any]], no_belief: bool = False) -> dict[str, Any]:
        per_pair_signed: dict[int, float] = {}
        per_pair_fix: dict[int, float] = {}
        n_turns_w = 0.0
        n_dis_w = 0.0
        for r in rows_sub:
            pid = int(r["pair_idx"])
            w_a = arm_weights[str(r["arm"])]
            n_turns_w += w_a
            if not r["agrees"]:
                n_dis_w += w_a
            s_d, f_d = _turn_metrics(r, no_belief=no_belief)
            # Pair value = per-game average = 0.5 * (sum over both games in pair)
            per_pair_signed[pid] = per_pair_signed.get(pid, 0.0) + 0.5 * s_d
            per_pair_fix[pid] = per_pair_fix.get(pid, 0.0) + 0.5 * f_d

        s_by_arm = {
            arm: np.array([per_pair_signed.get(pid, 0.0) for pid in pids], dtype=np.float64)
            for arm, pids in sampled_pids_by_arm.items()
        }
        f_by_arm = {
            arm: np.array([per_pair_fix.get(pid, 0.0) for pid in pids], dtype=np.float64)
            for arm, pids in sampled_pids_by_arm.items()
        }
        st_s = _stratified_pair_bootstrap_stats(s_by_arm, arm_weights, n_total_pairs)
        st_f = _stratified_pair_bootstrap_stats(f_by_arm, arm_weights, n_total_pairs)
        return {
            "turns_raw": len(rows_sub),
            "disagree_raw": sum(1 for r in rows_sub if not r["agrees"]),
            "turns_per_game_pop": round(n_turns_w / (2.0 * n_total_pairs), 3),
            "disagree_rate_pop": round(n_dis_w / max(n_turns_w, 1e-9), 4),
            "signed_pp_per_game": round(st_s["point"] * 100.0, 4),
            "signed_se_pp": round(st_s["se"] * 100.0, 4),
            "signed_ci95_pp": [round(st_s["lo95"] * 100.0, 4), round(st_s["hi95"] * 100.0, 4)],
            "fixable_pp_per_game": round(st_f["point"] * 100.0, 4),
            "fixable_se_pp": round(st_f["se"] * 100.0, 4),
            "fixable_ci95_pp": [round(st_f["lo95"] * 100.0, 4), round(st_f["hi95"] * 100.0, 4)],
            "fixable_p_one": st_f["p_one_gt0"],
            "_boots_fix": st_f["boots"],
        }

    # 1. Overall & Phase breakdown (pre-registered Holm-Bonferroni)
    overall_bel = _summarize_subset(zb_rows, no_belief=False)
    overall_nb = _summarize_subset(zb_rows, no_belief=True)
    phases = ["opening_ply0", "bag_ge35", "bag_15_34", "bag_8_14", "bag_3_7", "bag_1_2", "bag_0"]
    phase_tbl: dict[str, dict[str, Any]] = {}
    phase_pvals: list[float] = []
    for ph in phases:
        res_ph = _summarize_subset([r for r in zb_rows if r["phase"] == ph], no_belief=False)
        res_ph_nb = _summarize_subset([r for r in zb_rows if r["phase"] == ph], no_belief=True)
        res_ph["nb_fixable_pp_per_game"] = res_ph_nb["fixable_pp_per_game"]
        res_ph["nb_signed_pp_per_game"] = res_ph_nb["signed_pp_per_game"]
        phase_pvals.append(res_ph["fixable_p_one"])
        phase_tbl[ph] = res_ph
    ph_holm = _holm_adjust(phase_pvals)
    # Simultaneous Holm-adjusted lower bound via alpha / rank (conservative Bonferroni-Holm quantile on bootstrap)
    for ph, p_adj in zip(phases, ph_holm):
        boots = phase_tbl[ph].pop("_boots_fix")
        phase_tbl[ph]["fixable_p_holm"] = round(float(p_adj), 5)
        phase_tbl[ph]["fixable_bonf_lcb_pp"] = round(float(np.percentile(boots, 100.0 * (0.025 / len(phases)))) * 100.0, 4)
        phase_tbl[ph]["triggers_080_gate"] = bool(
            phase_tbl[ph]["fixable_pp_per_game"] >= 0.80 and p_adj < 0.05
        )
    overall_bel.pop("_boots_fix", None)
    overall_nb.pop("_boots_fix", None)

    # 2. Candidate-generation recall exit points (pre-registered Holm-Bonferroni)
    exit_keys = [
        "not_in_q24", "not_in_searched", "early_exit_gap", "early_exit_decided",
        "cut_at_s1", "cut_at_s2", "lost_final", "exact_bag12_pruned", "exact_bag12_lost", "exact_bag0_path",
    ]
    recall_tbl: dict[str, dict[str, Any]] = {}
    rec_pvals: list[float] = []
    for ek in exit_keys:
        res_ek = _summarize_subset([r for r in zb_rows if r["recall_exit"] == ek], no_belief=False)
        rec_pvals.append(res_ek["fixable_p_one"])
        recall_tbl[ek] = res_ek
    rec_holm = _holm_adjust(rec_pvals)
    for ek, p_adj in zip(exit_keys, rec_holm):
        boots = recall_tbl[ek].pop("_boots_fix")
        recall_tbl[ek]["fixable_p_holm"] = round(float(p_adj), 5)
        recall_tbl[ek]["fixable_bonf_lcb_pp"] = round(float(np.percentile(boots, 100.0 * (0.025 / len(exit_keys)))) * 100.0, 4)
        recall_tbl[ek]["triggers_080_gate"] = bool(
            recall_tbl[ek]["fixable_pp_per_game"] >= 0.80 and p_adj < 0.05
        )

    # 3. Exact bag 0 & bag 1-2 audit summary (Clopper-Pearson CI)
    b0_all = s2["bag0_audits"]
    b0_exact_ver = [x for x in b0_all if x["opt_is_exact"] and x["zb_eval"]["is_exact"]]
    b0_flips = [x for x in b0_exact_ver if x["proven_wdl_flip"]]
    b0_bugs = [x for x in b0_exact_ver if x["proven_bug_claimed_exact"]]
    b0_cp = _clopper_pearson_ci(len(b0_flips), len(b0_exact_ver))

    b12_all_turns = [r for r in zb_rows if r["bag"] in (1, 2)]
    b12_dis = s2["bag12_audits"]
    b12_flips_bel = [x for x in b12_dis if x["bel_delta"] > 1e-4]
    b12_cp = _clopper_pearson_ci(len(b12_flips_bel), max(len(b12_all_turns), 1))
    exact_summary = {
        "bag0_total_zb_turns": len(b0_all),
        "bag0_verified_exact_2m": len(b0_exact_ver),
        "bag0_proven_wdl_flips": len(b0_flips),
        "bag0_proven_bugs_claimed_exact": len(b0_bugs),
        "bag0_flip_rate_ci95": [round(b0_cp[0], 5), round(b0_cp[1], 5)],
        "bag0_bug_examples": b0_bugs[:10],
        "bag12_total_zb_turns": len(b12_all_turns),
        "bag12_disagree_audited": len(b12_dis),
        "bag12_mac_better_bel": len(b12_flips_bel),
        "bag12_flip_rate_ci95": [round(b12_cp[0], 5), round(b12_cp[1], 5)],
        "bag12_exceeds_gate3_059": bool(b12_cp[0] > 0.0059),
    }

    # 4. Unconditional Belief v2 calibration across ALL 512 pairs (directly from logged zb_belief_audit!)
    belief_by_ph: dict[str, list[tuple[float, float, float, float]]] = {}
    for p in pairs:
        for g in p["games"]:
            for t in g["turns"]:
                if int(t["mover"]) == 0 and "zb_belief_audit" in t:
                    ba = t["zb_belief_audit"]
                    ph = _phase_bucket(int(t["ply"]), int(t["bag_before"]))
                    belief_by_ph.setdefault(ph, []).append(
                        (float(ba["ll_gain_pure"]), float(ba["ll_gain_def"]), float(ba["lp_model_def"]), float(ba["lp_unif"]))
                    )
    belief_summary: dict[str, Any] = {}
    all_b = [x for v in belief_by_ph.values() for x in v]
    for k, arr_l in [("ALL_512_PAIRS", all_b), *sorted(belief_by_ph.items())]:
        if not arr_l:
            continue
        a = np.asarray(arr_l, dtype=np.float64)
        n_b = a.shape[0]
        belief_summary[k] = {
            "n_turns": int(n_b),
            "mean_ll_gain_pure_nats": round(float(a[:, 0].mean()), 4),
            "mean_ll_gain_def_nats": round(float(a[:, 1].mean()), 4),
            "se_ll_gain_def_nats": round(float(a[:, 1].std(ddof=1) / math.sqrt(n_b)) if n_b > 1 else 0.0, 4),
            "mean_bits_gain_def": round(float(a[:, 1].mean() / math.log(2.0)), 4),
        }

    # 5. Arm comparison (0-2 vs 2-0 vs split) + stratified enrichment (bag × pre_wp)
    arm_summary: dict[str, Any] = {}
    for arm_name in ("0-2", "2-0", "split"):
        sub = [r for r in zb_rows if r["arm"] == arm_name]
        pids = sampled_pids_by_arm[arm_name]
        n_g = max(2 * len(pids), 1)
        s_sum = sum(_turn_metrics(r, False)[0] for r in sub)
        f_sum = sum(_turn_metrics(r, False)[1] for r in sub)
        arm_summary[arm_name] = {
            "n_pairs": len(pids),
            "signed_pp_per_game": round(100.0 * s_sum / n_g, 4),
            "fixable_pp_per_game": round(100.0 * f_sum / n_g, 4),
            "disagree_rate": round(sum(1 for r in sub if not r["agrees"]) / max(len(sub), 1), 4),
        }
    # Stratified 0-2 vs 2-0 enrichment (bag_coarse × pre_wp_bin)
    def _enr_cell(r: dict[str, Any]) -> str:
        b = int(r["bag"])
        bc = "late" if b <= 14 else "mid"
        wp = float(r["pre_wp"])
        wc = "close" if 0.20 <= wp <= 0.80 else "decided"
        return f"{bc}_{wc}"

    enr_02, enr_20 = {}, {}
    for r in zb_rows:
        if r["arm"] not in ("0-2", "2-0"):
            continue
        c = _enr_cell(r)
        _, f_d = _turn_metrics(r, False)
        tgt = enr_02 if r["arm"] == "0-2" else enr_20
        tgt.setdefault(c, []).append(f_d)
    enrichment = {}
    for c in sorted(set(enr_02) | set(enr_20)):
        m02 = float(np.mean(enr_02.get(c, [0.0]))) * 100.0
        m20 = float(np.mean(enr_20.get(c, [0.0]))) * 100.0
        enrichment[c] = {
            "n_02": len(enr_02.get(c, [])),
            "n_20": len(enr_20.get(c, [])),
            "fixable_bps_per_turn_02": round(m02 * 100.0, 2),
            "fixable_bps_per_turn_20": round(m20 * 100.0, 2),
            "ratio_02_over_20": round(m02 / m20, 3) if m20 > 1e-6 else None,
        }

    # 6. Logistic regression referee validity (win ~ 1 + per_game_regret_diff + aivat_net_wp)
    # per_game_regret_diff = (MAC_regret_on_MAC_turns) - (ZB_regret_on_ZB_turns), positive favors ZB winning!
    zb_reg_by_game: dict[tuple[int, int], float] = {}
    mac_reg_by_game: dict[tuple[int, int], float] = {}
    for r in zb_rows:
        gk = (int(r["pair_idx"]), int(r["g_idx"]))
        s_d, _ = _turn_metrics(r, False)  # MAC - ZB (>0 means ZB lost WP)
        zb_reg_by_game[gk] = zb_reg_by_game.get(gk, 0.0) + s_d
    for r in mac_rows:
        gk = (int(r["pair_idx"]), int(r["g_idx"]))
        s_d, _ = _turn_metrics(r, False)  # MAC - ZB (<0 means MAC lost WP = ZB gained!)
        mac_reg_by_game[gk] = mac_reg_by_game.get(gk, 0.0) + (-s_d)

    X_log, y_log = [], []
    aivat_by_pair = s2["aivat_by_pair"]
    for pid in meta["sampled_pair_indices"]:
        av = aivat_by_pair.get(str(pid))
        if not av:
            continue
        for g_idx, g_av in enumerate(av["games"]):
            w_g = float(g_av["win"])
            if w_g == 0.5:
                continue
            gk = (int(pid), int(g_idx))
            # net_skill_diff > 0 favors ZB winning: (Macondo mistakes - ZB mistakes)
            reg_diff = mac_reg_by_game.get(gk, 0.0) - zb_reg_by_game.get(gk, 0.0)
            X_log.append([1.0, reg_diff, float(g_av["aivat_net_wp"])])
            y_log.append(w_g)
    logistic_val = _fit_logistic_validity(np.asarray(X_log, dtype=np.float64), np.asarray(y_log, dtype=np.float64))
    logistic_val["features"] = ["intercept", "net_regret_diff_mac_minus_zb_wp", "aivat_net_wp"]

    # 7. AIVAT draw-luck summary across ALL 512 pairs by arm!
    aivat_arms: dict[str, list[float]] = {"0-2": [], "2-0": [], "split": [], "ALL": []}
    for pid_s, av in aivat_by_pair.items():
        arm = str(av["arm"])
        p_net = 0.5 * sum(float(g["aivat_net_wp"]) for g in av["games"])
        aivat_arms[arm].append(p_net)
        aivat_arms["ALL"].append(p_net)
    aivat_summary = {
        k: {
            "n_pairs": len(v),
            "mean_pair_net_luck_pp": round(float(np.mean(v)) * 100.0, 3) if v else 0.0,
            "se_pp": round(float(np.std(v, ddof=1) / math.sqrt(len(v))) * 100.0, 3) if len(v) > 1 else 0.0,
        }
        for k, v in aivat_arms.items()
    }

    # 8. Free 512-pair first-divergence natural experiment
    fdiv_valid = [r for r in fdiv_rows if r.get("ref") is not None]
    fdiv_deltas = np.array([float(r["ref"]["delta"]) for r in fdiv_valid], dtype=np.float64)
    fdiv_fix = np.array(
        [
            0.5 * (
                (float(r["ref"]["delta_b"]) if float(r["ref"]["delta_a"]) > 0 else 0.0)
                + (float(r["ref"]["delta_a"]) if float(r["ref"]["delta_b"]) > 0 else 0.0)
            )
            for r in fdiv_valid
        ],
        dtype=np.float64,
    )
    fdiv_summary = {
        "n_pairs_with_div_bag_ge3": int(fdiv_deltas.size),
        "signed_mac_minus_zb_bps": round(float(fdiv_deltas.mean()) * 10000.0, 2) if fdiv_deltas.size else 0.0,
        "signed_se_bps": round(float(fdiv_deltas.std(ddof=1) / math.sqrt(fdiv_deltas.size)) * 10000.0, 2) if fdiv_deltas.size > 1 else 0.0,
        "fixable_bps": round(float(fdiv_fix.mean()) * 10000.0, 2) if fdiv_fix.size else 0.0,
        "fixable_se_bps": round(float(fdiv_fix.std(ddof=1) / math.sqrt(fdiv_fix.size)) * 10000.0, 2) if fdiv_fix.size > 1 else 0.0,
    }

    # 9. Exploratory mechanical move-type slices
    mech_slices = {}
    for name, pred in [
        ("exchange_or_pass", lambda r: bool(r["is_exch_or_pass"])),
        ("bingo_7tiles", lambda r: bool(r["is_bingo_turn"])),
        ("blank_play_vs_keep", lambda r: bool(r["blank_diff"])),
        ("zb_lower_score_than_mac", lambda r: bool(r["zb_lower_score"])),
        ("zb_higher_score_than_mac", lambda r: (not r["agrees"]) and (not bool(r["zb_lower_score"]))),
    ]:
        res_m = _summarize_subset([r for r in zb_rows if pred(r)], no_belief=False)
        res_m.pop("_boots_fix", None)
        mech_slices[name] = res_m

    # 10. Search-seed luck & forced-inclusion summary
    sl_summary: dict[str, Any] = {"n_audited": len(seedluck_rows)}
    if seedluck_rows:
        sl_summary["mean_frac_picked_logged"] = round(
            float(np.mean([x["frac_picked_logged"] for x in seedluck_rows])), 4
        )
        sl_summary["mean_frac_picked_mac"] = round(
            float(np.mean([x["frac_picked_mac"] for x in seedluck_rows])), 4
        )
        sl_summary["n_unstable_lt50pct"] = sum(1 for x in seedluck_rows if x["frac_picked_logged"] < 0.5)
        fi_rows = [x for x in seedluck_rows if x["forced_flipped_to_mac"] is not None]
        sl_summary["forced_inclusion_tested"] = len(fi_rows)
        sl_summary["forced_inclusion_flipped_to_mac"] = sum(1 for x in fi_rows if x["forced_flipped_to_mac"])
        sl_summary["examples"] = seedluck_rows[:15]

    return {
        "population_meta": {
            "n_total_pairs": n_total_pairs,
            "arm_counts_pop": meta["arm_counts_pop"],
            "arm_counts_sampled": meta["arm_counts_sampled"],
            "arm_weights": arm_weights,
        },
        "overall_zb_turns_belief_ref": overall_bel,
        "overall_zb_turns_nobelief_ref": overall_nb,
        "phase_breakdown_holm": phase_tbl,
        "recall_exit_breakdown_holm": recall_tbl,
        "exact_bag0_1_2_audit": exact_summary,
        "belief_v2_unconditional_calibration": belief_summary,
        "arm_comparison": arm_summary,
        "enrichment_02_vs_20": enrichment,
        "referee_validity_logistic": logistic_val,
        "aivat_draw_luck_512_pairs": aivat_summary,
        "first_divergence_512_pairs": fdiv_summary,
        "exploratory_move_types": mech_slices,
        "search_seed_luck_and_forced_inclusion": sl_summary,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rung 13 Phase 1B Stage 3: Referee, seed-luck & statistical report.")
    p.add_argument("--traces", required=True)
    p.add_argument("--shadow-mac", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--stage2", required=True)
    p.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    p.add_argument("--out-report", required=True)
    p.add_argument("--out-turns", required=True)
    p.add_argument("--r-half-late", type=int, default=256)
    p.add_argument("--r-half-mid", type=int, default=128)
    p.add_argument("--ref-eg-budget", type=int, default=8000)
    p.add_argument("--ref-as-k", type=int, default=4)
    p.add_argument("--seedluck-topk", type=int, default=40)
    p.add_argument("--seedluck-replays", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-pairs", type=int, default=0, help="Optional cap on pairs for fast smoke testing (0 = all).")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    meta = json.loads(Path(args.meta).read_text())
    s2 = json.loads(Path(args.stage2).read_text())

    shadow_mac_map: dict[int, dict[str, Any]] = {}
    with open(args.shadow_mac, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                shadow_mac_map[int(r["pair_idx"])] = r["shadow_zb_turns"]
    zb_shadow_map = {int(k): v for k, v in s2["zb_shadow_by_pair"].items()}
    first_div_map = {int(x["pair_idx"]): x for x in meta["first_divergences"]}

    pairs: list[dict[str, Any]] = []
    with open(args.traces, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                pairs.append(json.loads(ln))
    pairs.sort(key=lambda r: int(r["pair_idx"]))
    if int(args.max_pairs) > 0:
        samp_p = [p for p in pairs if int(p["pair_idx"]) in shadow_mac_map]
        pairs = samp_p[: int(args.max_pairs)] if samp_p else pairs[: int(args.max_pairs)]
    pair_by_id = {int(p["pair_idx"]): p for p in pairs}

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    n_workers = min(int(args.workers), len(pairs))
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for p in pairs:
        task_q.put(p)
    for _ in range(n_workers):
        task_q.put(None)

    procs = [
        ctx_mp.Process(
            target=_worker_referee,
            args=(
                w,
                gpu_ids[w % len(gpu_ids)],
                args.weights_dir,
                shadow_mac_map,
                zb_shadow_map,
                first_div_map,
                int(args.r_half_late),
                int(args.r_half_mid),
                int(args.ref_eg_budget),
                int(args.ref_as_k),
                task_q,
                res_q,
            ),
        )
        for w in range(n_workers)
    ]
    for pr in procs:
        pr.start()

    done_w = 0
    done_p = 0
    turn_rows: list[dict[str, Any]] = []
    fdiv_rows: list[dict[str, Any]] = []
    while done_w < n_workers:
        msg = res_q.get()
        if msg["kind"] == "error":
            task_q.cancel_join_thread()
            res_q.cancel_join_thread()
            for pr in procs:
                if pr.is_alive():
                    pr.kill()
            for pr in procs:
                pr.join(timeout=2.0)
            print(f"FATAL Referee worker {msg['wid']} failed:\n{msg['error']}", flush=True)
            os._exit(1)
        if msg["kind"] == "done":
            done_w += 1
        else:
            done_p += 1
            turn_rows.extend(msg["turn_rows"])
            if msg["fdiv_row"] is not None:
                fdiv_rows.append(msg["fdiv_row"])
            if done_p % 32 == 0 or done_p == len(pairs):
                print(
                    f"  [Referee {done_p}/{len(pairs)} pairs | {time.perf_counter()-t0:.1f}s] "
                    f"turns={len(turn_rows)}, fdiv={len(fdiv_rows)}",
                    flush=True,
                )
    for pr in procs:
        pr.join()

    # Pass 2: Astra Search-Seed Luck + Forced Inclusion on top-K highest-regret ZB turns (bag >= 3)
    cand_sl = [
        r for r in turn_rows
        if r["role"] == "zb_turn" and (not r["agrees"]) and int(r["bag"]) >= 3 and r.get("ref") is not None
        and float(r["ref"]["delta_b"]) > 0.02 and float(r["ref"]["delta_a"]) > 0.02
    ]
    cand_sl.sort(key=lambda r: -float(r["ref"]["delta"]))
    top_sl = cand_sl[: int(args.seedluck_topk)]
    seedluck_rows: list[dict[str, Any]] = []
    if top_sl:
        print(
            f"[Phase 1B-S3] Running search-seed luck + forced-inclusion on top {len(top_sl)} high-regret ZB turns...",
            flush=True,
        )
        sl_w = min(len(gpu_ids), len(top_sl))
        tq2: mp.Queue = ctx_mp.Queue()
        rq2: mp.Queue = ctx_mp.Queue()
        for r in top_sl:
            tq2.put({"pair": pair_by_id[int(r["pair_idx"])], "row": r})
        for _ in range(sl_w):
            tq2.put(None)
        procs2 = [
            ctx_mp.Process(
                target=_worker_seedluck_and_force,
                args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, int(args.seedluck_replays), tq2, rq2),
            )
            for w in range(sl_w)
        ]
        for pr in procs2:
            pr.start()
        dw2 = 0
        while dw2 < sl_w:
            m2 = rq2.get()
            if m2["kind"] == "error":
                tq2.cancel_join_thread()
                rq2.cancel_join_thread()
                for pr in procs2:
                    if pr.is_alive():
                        pr.kill()
                for pr in procs2:
                    pr.join(timeout=2.0)
                print(f"FATAL Seedluck worker {m2['wid']} failed:\n{m2['error']}", flush=True)
                os._exit(1)
            if m2["kind"] == "done":
                dw2 += 1
            else:
                seedluck_rows.append(m2)
        for pr in procs2:
            pr.join()
        seedluck_rows.sort(key=lambda x: -float(x["delta"]))

    out_turns_p = Path(args.out_turns)
    out_turns_p.parent.mkdir(parents=True, exist_ok=True)
    with out_turns_p.open("w", encoding="utf-8") as ft:
        for r in turn_rows:
            ft.write(json.dumps(r) + "\n")

    report = _build_report(pairs, meta, s2, turn_rows, fdiv_rows, seedluck_rows)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_rep_p = Path(args.out_report)
    out_rep_p.parent.mkdir(parents=True, exist_ok=True)
    out_rep_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[Phase 1B-S3] DONE in {report['elapsed_sec']:.1f}s -> {out_rep_p}", flush=True)
    print(json.dumps({
        "overall_bel": report["overall_zb_turns_belief_ref"],
        "overall_nb": report["overall_zb_turns_nobelief_ref"],
        "exact_audit": {k: v for k, v in report["exact_bag0_1_2_audit"].items() if k != "bag0_bug_examples"},
        "first_div_512": report["first_divergence_512_pairs"],
        "aivat_512": report["aivat_draw_luck_512_pairs"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
