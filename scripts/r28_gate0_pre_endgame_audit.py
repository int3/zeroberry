#!/usr/bin/env python3
"""Rung 28 Gate 0 (`R28.0`): Pre-Endgame (`bag 3..14`) Search Attribution & Teacher Variance Audit.

Joint Fable + Astra 6.3 causal search-intervention experiment on fresh, disjoint, unselected
`VAL` trajectories (`VAL_SEED=100_000`, `pair_offset=600_000`, 100% production `v1.6` self-play
with exact per-seat NML2 lagged belief tracking).

Three stages (sharded across 8xH100 GPUs, all arms paired on identical roots & public posteriors):
  1. Generate fresh unselected `bag 3..14` roots from `v1.6` self-play (both seats, agreements + close + lopsided).
  2. Run 9 single-mechanism causal search interventions on every `bag 3..14` root:
       - `B`         : frozen v1.6 production baseline (stream S)
       - `B_rep`     : frozen v1.6 with independent search seed (stream S', selection-noise floor)
       - `Q_all`     : (`bag 8..14`) all-legal Stage-0 AS scoring (isolates Q24 root miss)
       - `Wide_cut`  : disable early-gap exit + prune_wp_gap=0.40 + wider S0 cut (32 on 8..14, 40 on 3..7)
       - `Tau_0`     : `late_prior_tau_wp=0.0` (unshrunk Stage-2/3 terminal WP; isolates `tau=0.0341/0.0861`)
       - `Budget_2x` : 2x rollout budget (`R1=128, cap=320, R2=512, late_eoc=False, adaptive_halve_z=0`)
       - `R_AS10`    : swap inner `AS-4L160` -> `AS12-10L-a`, fixed Q4 (`late_rollout_as_k=4`)
       - `R_Q12_AS4` : widen inner `late_rollout_as_k=4 -> 12` with frozen `AS-4L160`
       - `R_Q12_AS10`: widen inner `late_rollout_as_k=4 -> 12` with `AS12-10L-a`
       - `R_EG8_14`  : (`bag 8..14`) extend `inner_eg0_max_bag=7 -> 14` with frozen `AS-4L160` & Q4
  3. Non-circular independent adjudication ONLY on roots where `>=1` arm disagrees with `B`:
       - `J_strong`  : disjoint `AS12-10L-b` (`extra_as_models[0]`, Q12) + `blood_eg0` (`bag<=14`) + Blood 4000 (`R_J=256`, stream J)
       - `J_alt`     : frozen `AS-4L160` (Q4) + `blood_eg0` (`bag<=14`) + Blood 4000 (`R_J=256`, stream J')
     Plus stratified variance, split-half clean-R^2 (`K=12` = top-8 AS + 4 random legal, `R=128 = 64+64`),
     Astra learnability probe (`AS12-a`/`ens3` predicting `AS4` independent-half terminal residual),
     and Fable inner-ply `Q4`/`Q12` recall of all-legal `AS12-a` argmax.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)

from zeroberry._lib import Policy
from zeroberry.env import VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import PublicHistoryTracker
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move
from zeroberry.search import (
    OnlineASSearchPolicy,
    _obs_slot_to_public_cgp,
    _stratified_resample_indices,
)
from zeroberry.web_server import LocalZeroberryEngine

ARMS_ORDER = [
    "B_rep",
    "Q_all",
    "Wide_cut",
    "Tau_0",
    "Budget_2x",
    "R_AS10",
    "R_Q12_AS4",
    "R_Q12_AS10",
    "R_EG8_14",
]


def _dseed(tag: str, *parts: int) -> int:
    h = hashlib.blake2b(
        f"{tag}:{'_'.join(str(int(p)) for p in parts)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


def _sample_judge_worlds(
    opp_post: RackPosterior | None,
    n_worlds: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if opp_post is None or opp_post.weights.size == 0 or not np.all(np.isfinite(opp_post.weights)):
        return None, None
    p_idx = _stratified_resample_indices(opp_post.weights, n_worlds, rng)
    lv = opp_post.opp_leaves[p_idx].copy()
    ex = opp_post.opp_exchanged[p_idx].copy() if opp_post.opp_exchanged is not None else None
    return lv, ex


def _make_judge_search(
    eng: LocalZeroberryEngine,
    *,
    rollout_as: AfterStateRerankerPolicy,
    late_rollout_as_k: int,
    blood_budget: int,
) -> OnlineASSearchPolicy:
    base_cfg = eng.search_full.cfg
    j_cfg = replace(
        base_cfg,
        stage1_leaf_mode="",
        late_rollout_as_k=int(late_rollout_as_k),
        rollout_as_min_bag=3,
        inner_eg0_max_bag=14,
        inner_eg0_s23_only=False,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_retry=True,
        late_eg_no_trunc_fw=True,
        blood_late_budget=int(blood_budget),
        blood_late_s1_budget=int(blood_budget),
        eg_backend="blood_late",
    )
    return OnlineASSearchPolicy(
        eng.ctx,
        eng.as_ens3,
        j_cfg,
        rollout_as_policy=rollout_as,
        eg0_inner=eng.search_full.eg0_inner,
        blood_solver=eng.search_full._blood_solver,
    )


def _q_all_wp_slot0(q_pol: Any, obs: Any, csr: Any) -> np.ndarray:
    """Return `[n_legal]` Q11-S WP for slot 0 using `NeuralQPolicy.score_all_moves`."""
    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
    if hi <= lo:
        return np.zeros((0,), dtype=np.float64)
    _, wp_full, _ = q_pol.score_all_moves(obs, csr, np.array([True], dtype=np.bool_), use_coarse_filter=False)
    return wp_full[lo:hi].astype(np.float64)


def _score_selected_as_wp(
    as_pol: AfterStateRerankerPolicy,
    obs: Any,
    csr: Any,
    cand_locs: np.ndarray,
    *,
    fast_single: bool,
    model_idx: int = 0,
) -> np.ndarray:
    """Score arbitrary `cand_locs` (`[K]`) at slot 0 with `as_pol` in one batched GPU forward."""
    k = int(cand_locs.size)
    out = np.zeros((k,), dtype=np.float64)
    if k == 0:
        return out
    live1 = np.array([True], dtype=np.bool_)
    _, loc_2d, wp_2d, _, nc = as_pol.score_top_k(
        obs,
        csr,
        live1,
        top_k=1,
        fast_single=fast_single,
        model_idx=model_idx,
        force_include_local=cand_locs.astype(np.int32),
        use_coarse_filter=False,
    )
    n_ret = int(nc[0])
    wp_map = {int(loc_2d[0, i]): float(wp_2d[0, i]) for i in range(n_ret)}
    for i in range(k):
        out[i] = wp_map[int(cand_locs[i])]
    return out


def _worker_run(cfg: dict[str, Any]) -> dict[str, Any]:
    gpu_id = int(cfg["gpu_id"])
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    game_ids: list[int] = list(cfg["game_ids"])
    base_seed = int(cfg["base_seed"])
    pair_offset = int(cfg["pair_offset"])
    threads = int(cfg["threads_per_worker"])
    judge_worlds = int(cfg["judge_worlds"])
    var_cap_per_band = int(cfg["var_cap_per_band_worker"])
    var_worlds = int(cfg["var_worlds"])
    weights_dir = str(cfg["weights_dir"])

    t_init0 = time.perf_counter()
    eng = LocalZeroberryEngine(
        weights_dir=weights_dir,
        device=f"cuda:{gpu_id}",
        num_threads=threads,
    )
    # Build strictly disjoint AS12-10L-b rollout policy for J_strong (never used in any intervention arm!)
    as10_b = AfterStateRerankerPolicy(
        ctx=eng.ctx,
        proposal_policy=eng.as_ens3.proposal_policy,
        as_model=eng.as_ens3.extra_as_models[0],  # AS12-10L-b (pure-Gen12)
        extra_as_models=None,
        top_k=24,
        device=eng.device,
        use_bf16=eng.as_ens3.use_amp,
        amp_dtype=eng.as_ens3.amp_dtype,
        rank_mode="wp",
        hybrid_bag_threshold=0,
        tta_transpose=False,
        num_threads=threads,
        use_ane=False,
    )
    j_strong = _make_judge_search(eng, rollout_as=as10_b, late_rollout_as_k=12, blood_budget=4000)
    j_alt = _make_judge_search(eng, rollout_as=eng.rollout_as, late_rollout_as_k=4, blood_budget=4000)

    vec = VecGameEnv(eng.ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    prev_vecs = [
        VecGameEnv(eng.ctx, batch_size=1, num_threads=1, include_diagnostics=False),
        VecGameEnv(eng.ctx, batch_size=1, num_threads=1, include_diagnostics=False),
    ]
    eval_vec = VecGameEnv(eng.ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    init_sec = time.perf_counter() - t_init0

    # --- Phase 1: Generate fresh unselected bag 3..14 roots from 100% v1.6 self-play ---
    t_p1 = time.perf_counter()
    roots: list[dict[str, Any]] = []
    hist_len = int(eng.belief_pol.model.config.hist_len)
    for g_idx in game_ids:
        g_seed = base_seed + pair_offset + g_idx
        vec.reset_paired(
            np.array([g_seed], dtype=np.uint64),
            np.array([g_idx % 2], dtype=np.int32),
        )
        obs, csr = vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
        # Per-seat belief history tracking (seat `s` tracks opponent `1 - s`)
        hist_trackers = [PublicHistoryTracker(hist_len=hist_len), PublicHistoryTracker(hist_len=hist_len)]
        prev_belief_states: list[Any] = [None, None]
        has_prev_opp = [False, False]
        last_opp_board = [None, None]
        last_opp_pub = [None, None]
        last_opp_score = [0, 0]
        last_opp_spread = [0, 0]
        ply = 0

        while not bool(obs.game_over[0]):
            mover = int(obs.player_on_turn[0])
            opp = 1 - mover
            bag_sz = int(obs.bag_size[0])
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            n_legal = hi - lo
            lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])

            opp_post = None
            if (
                has_prev_opp[mover]
                and last_opp_pub[mover] is not None
                and last_opp_board[mover] is not None
                and int(eng.belief_pol.min_bag) <= bag_sz <= int(eng.belief_pol.max_bag)
            ):
                eng.belief_pol._prev_state = prev_belief_states[mover]
                inf_s = _dseed("r28_belief", base_seed, g_idx, ply)
                opp_post = eng.belief_pol.infer(
                    obs,
                    prev_vecs[mover],
                    last_opp_board[mover],
                    last_opp_pub[mover],
                    last_opp_score[mover],
                    hist_trackers[mover].copy_array(),
                    np.random.default_rng(inf_s),
                )
                prev_belief_states[mover] = eng.belief_pol._prev_state

            det_s = _dseed("r28_play", base_seed, g_idx, ply)
            if 3 <= bag_sz <= 14 and n_legal > 1:
                pub_cgp = _obs_slot_to_public_cgp(obs, 0)
                roots.append(
                    {
                        "game_idx": int(g_idx),
                        "ply": int(ply),
                        "mover": int(mover),
                        "bag": int(bag_sz),
                        "band": "3..7" if bag_sz <= 7 else "8..14",
                        "lead": int(lead_now),
                        "n_legal": int(n_legal),
                        "turn_number": int(obs.turn_number[0]),
                        "pub_cgp": pub_cgp,
                        "opp_post": opp_post,
                    }
                )

            move_local = eng.search_full.choose_move(
                vec, obs, csr, det_seed=det_s, opp_posterior=opp_post
            )
            move_idx = lo + int(move_local)

            # Save this mover's public move for `opp`'s upcoming turn
            prev_vecs[opp].copy_slot_from(vec, 0, 0)
            last_opp_board[opp] = obs.board_tiles[0].copy()
            last_opp_pub[opp] = extract_public_opp_move(last_opp_board[opp], bag_sz, csr, move_idx)
            last_opp_score[opp] = int(csr.score[move_idx])
            last_opp_spread[opp] = int(lead_now)
            has_prev_opp[opp] = True

            obs, csr = vec.step_obs_gen_csr(
                np.array([move_local], dtype=np.int32),
                sort_moves=False,
                sort_by_equity=False,
            )
            # Push to `opp`'s opponent-history tracker
            mt_o = int(last_opp_pub[opp].move_type)
            opp_rs_o = int(obs.opp_rack_size[0])
            if mt_o == 0:
                dr_o = min(int(last_opp_pub[opp].bag_before), int(last_opp_pub[opp].tiles_played))
                kk_o = max(0, opp_rs_o - dr_o)
            elif mt_o == 1:
                kk_o = max(0, 7 - int(last_opp_pub[opp].tiles_played))
            else:
                kk_o = opp_rs_o
            hist_trackers[opp].push(last_opp_pub[opp], last_opp_score[opp], last_opp_spread[opp], kk_o)
            ply += 1

    p1_sec = time.perf_counter() - t_p1
    if int(cfg.get("worker_id", gpu_id)) == 0:
        print(f"[w0] Phase 1 done: {len(game_ids)} games -> {len(roots)} bag 3..14 roots in {p1_sec:.1f}s", flush=True)

    # --- Phase 2: Causal Search-Intervention Matrix on ALL collected roots ---
    t_p2 = time.perf_counter()
    base_cfg = eng.search_full.cfg
    orig_rollout_as = eng.search_full.rollout_as_policy
    root_records: list[dict[str, Any]] = []
    disagree_roots: list[tuple[int, list[int]]] = []

    for r_i, rt in enumerate(roots):
        eval_vec.load_cgp(rt["pub_cgp"], slot=0, turn_number=rt["turn_number"])
        obs_r, csr_r = eval_vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
        bag_sz = int(obs_r.bag_size[0])
        assert bag_sz == rt["bag"], f"CGP bag mismatch {bag_sz} != {rt['bag']}"
        lo_r, hi_r = int(csr_r.move_offsets[0]), int(csr_r.move_offsets[1])
        n_legal = hi_r - lo_r
        opp_post = rt["opp_post"]

        s_stream = _dseed("r28_S", base_seed, rt["game_idx"], rt["ply"])
        s_rep = _dseed("r28_Srep", base_seed, rt["game_idx"], rt["ply"])

        def _run_arm(
            cfg_override: dict[str, Any],
            *,
            rollout_pol: Any = None,
            det_s: int = s_stream,
        ) -> tuple[int, float, dict[str, Any]]:
            eng.search_full.cfg = replace(base_cfg, **cfg_override) if cfg_override else base_cfg
            eng.search_full.rollout_as_policy = orig_rollout_as if rollout_pol is None else rollout_pol
            det: dict[str, Any] = {}
            torch.cuda.synchronize(eng.device)
            t0 = time.perf_counter()
            mv = eng.search_full.choose_move(
                eval_vec, obs_r, csr_r, det_seed=det_s, opp_posterior=opp_post, out_details=det
            )
            torch.cuda.synchronize(eng.device)
            ms = (time.perf_counter() - t0) * 1000.0
            eng.search_full.cfg = base_cfg
            eng.search_full.rollout_as_policy = orig_rollout_as
            return int(mv), float(ms), det

        mv_B, ms_B, det_B = _run_arm({})
        arm_moves: dict[str, int] = {"B": mv_B}
        arm_ms: dict[str, float] = {"B": ms_B}

        mv_rep, ms_rep, _ = _run_arm({}, det_s=s_rep)
        arm_moves["B_rep"] = mv_rep
        arm_ms["B_rep"] = ms_rep

        if bag_sz >= 8:
            mv_qa, ms_qa, _ = _run_arm({"prop_k": n_legal})
            arm_moves["Q_all"] = mv_qa
            arm_ms["Q_all"] = ms_qa
        else:
            arm_moves["Q_all"] = mv_B
            arm_ms["Q_all"] = ms_B

        if bag_sz >= 8:
            mv_wc, ms_wc, _ = _run_arm(
                {"early_exit_wp_gap": 0.0, "prune_wp_gap": 0.40, "late_search_m": 32}
            )
        else:
            mv_wc, ms_wc, _ = _run_arm(
                {"early_exit_wp_gap": 0.0, "prune_wp_gap": 0.40, "late_peg_prop_k": 40}
            )
        arm_moves["Wide_cut"] = mv_wc
        arm_ms["Wide_cut"] = ms_wc

        mv_t0, ms_t0, _ = _run_arm({"late_prior_tau_wp": 0.0})
        arm_moves["Tau_0"] = mv_t0
        arm_ms["Tau_0"] = ms_t0

        mv_2x, ms_2x, _ = _run_arm(
            {
                "worlds_r1": 128,
                "late_worlds_cap": 320,
                "late_worlds_r2": 512,
                "late_eoc": False,
                "adaptive_halve_z": 0.0,
            }
        )
        arm_moves["Budget_2x"] = mv_2x
        arm_ms["Budget_2x"] = ms_2x

        mv_ras, ms_ras, _ = _run_arm({}, rollout_pol=eng.as_single)
        arm_moves["R_AS10"] = mv_ras
        arm_ms["R_AS10"] = ms_ras

        mv_rq, ms_rq, _ = _run_arm({"late_rollout_as_k": 12})
        arm_moves["R_Q12_AS4"] = mv_rq
        arm_ms["R_Q12_AS4"] = ms_rq

        mv_rqas, ms_rqas, _ = _run_arm({"late_rollout_as_k": 12}, rollout_pol=eng.as_single)
        arm_moves["R_Q12_AS10"] = mv_rqas
        arm_ms["R_Q12_AS10"] = ms_rqas

        if bag_sz >= 8:
            mv_reg, ms_reg, _ = _run_arm({"inner_eg0_max_bag": 14})
            arm_moves["R_EG8_14"] = mv_reg
            arm_ms["R_EG8_14"] = ms_reg
        else:
            arm_moves["R_EG8_14"] = mv_B
            arm_ms["R_EG8_14"] = ms_B

        uniq_mvs = sorted(set(arm_moves.values()))
        if len(uniq_mvs) > 1:
            disagree_roots.append((r_i, uniq_mvs))

        root_records.append(
            {
                "game_idx": rt["game_idx"],
                "ply": rt["ply"],
                "bag": rt["bag"],
                "band": rt["band"],
                "lead": rt["lead"],
                "n_legal": n_legal,
                "b_mode": str(det_B.get("mode", "")),
                "b_stages": int(det_B.get("stages_run", 0)),
                "arm_moves": arm_moves,
                "arm_ms": arm_ms,
                "j_strong_means": None,
                "j_strong_j1": None,
                "j_strong_j2": None,
                "j_alt_means": None,
            }
        )

    p2_sec = time.perf_counter() - t_p2
    if int(cfg.get("worker_id", gpu_id)) == 0:
        print(f"[w0] Phase 2 done: {len(roots)} roots x 10 arms ({len(disagree_roots)} disagree) in {p2_sec:.1f}s", flush=True)

    # --- Phase 3a: Non-Circular Independent Adjudication (`J_strong` & `J_alt`) on disagreement roots ---
    t_p3a = time.perf_counter()
    for r_i, uniq_mvs in disagree_roots:
        rt = roots[r_i]
        eval_vec.load_cgp(rt["pub_cgp"], slot=0, turn_number=rt["turn_number"])
        obs_r, csr_r = eval_vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
        root_mover = int(obs_r.player_on_turn[0])
        bag_sz = int(obs_r.bag_size[0])
        c_arr = np.asarray(uniq_mvs, dtype=np.int32)

        # J_strong (disjoint AS12-b, Q12, blood_eg0, Blood 4000) on fresh stream J
        rng_j = np.random.default_rng(_dseed("r28_J_strong", base_seed, rt["game_idx"], rt["ply"]))
        seeds_j = rng_j.integers(1, (1 << 63) - 1, size=judge_worlds, dtype=np.uint64)
        lv_j, ex_j = _sample_judge_worlds(rt["opp_post"], judge_worlds, rng_j)
        wp_js = j_strong._eval_worlds_for_cands(
            eval_vec,
            root_mover,
            bag_sz,
            c_arr,
            seeds_j,
            world_opp_leaves=lv_j,
            world_opp_exch=ex_j,
            parent_obs=obs_r,
            parent_csr=csr_r,
            allow_late_as=True,
        )
        half = judge_worlds // 2
        root_records[r_i]["j_strong_means"] = {
            int(c_arr[m]): float(wp_js[m].mean()) for m in range(c_arr.size)
        }
        root_records[r_i]["j_strong_j1"] = {
            int(c_arr[m]): float(wp_js[m, :half].mean()) for m in range(c_arr.size)
        }
        root_records[r_i]["j_strong_j2"] = {
            int(c_arr[m]): float(wp_js[m, half:].mean()) for m in range(c_arr.size)
        }

        # J_alt (AS-4L160, Q4, blood_eg0, Blood 4000) on independent stream J'
        rng_ja = np.random.default_rng(_dseed("r28_J_alt", base_seed, rt["game_idx"], rt["ply"]))
        seeds_ja = rng_ja.integers(1, (1 << 63) - 1, size=judge_worlds, dtype=np.uint64)
        lv_ja, ex_ja = _sample_judge_worlds(rt["opp_post"], judge_worlds, rng_ja)
        wp_ja = j_alt._eval_worlds_for_cands(
            eval_vec,
            root_mover,
            bag_sz,
            c_arr,
            seeds_ja,
            world_opp_leaves=lv_ja,
            world_opp_exch=ex_ja,
            parent_obs=obs_r,
            parent_csr=csr_r,
            allow_late_as=True,
        )
        root_records[r_i]["j_alt_means"] = {
            int(c_arr[m]): float(wp_ja[m].mean()) for m in range(c_arr.size)
        }

    p3a_sec = time.perf_counter() - t_p3a
    if int(cfg.get("worker_id", gpu_id)) == 0:
        print(f"[w0] Phase 3a done: {len(disagree_roots)} disagree roots adjudicated in {p3a_sec:.1f}s", flush=True)

    # --- Phase 3b: Variance, Split-Half Clean R^2, Learnability Probe, & Inner-Ply Q4 Recall ---
    t_p3b = time.perf_counter()
    var_samples: list[dict[str, Any]] = []
    inner_recall_rows: list[dict[str, Any]] = []
    band_counts = {"3..7": 0, "8..14": 0}
    step_vec = VecGameEnv(eng.ctx, batch_size=1, num_threads=1, include_diagnostics=False)

    for r_i, rt in enumerate(roots):
        band = rt["band"]
        if band_counts[band] >= var_cap_per_band:
            continue
        band_counts[band] += 1

        eval_vec.load_cgp(rt["pub_cgp"], slot=0, turn_number=rt["turn_number"])
        obs_r, csr_r = eval_vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
        root_mover = int(obs_r.player_on_turn[0])
        bag_sz = int(obs_r.bag_size[0])
        lo_r, hi_r = int(csr_r.move_offsets[0]), int(csr_r.move_offsets[1])
        n_legal = hi_r - lo_r

        # Score Q11-S on all legal moves
        q_all = _q_all_wp_slot0(eng.as_ens3.proposal_policy, obs_r, csr_r)
        # Candidate pool K=12: top-8 by production Stage-0 (AS12-ens3+TTA over all-legal on 3..7 or Q24 on 8..14) + 4 random outside top-8
        live1 = np.array([True], dtype=np.bool_)
        s0_k = n_legal if bag_sz <= 7 else min(24, n_legal)
        _, s0_loc, _, _, s0_nc = eng.as_ens3.score_top_k(
            obs_r, csr_r, live1, top_k=s0_k, use_coarse_filter=False
        )
        top8 = s0_loc[0, : min(8, int(s0_nc[0]))].astype(np.int32).tolist()
        top8_set = set(top8)
        rem_moves = [m for m in range(n_legal) if m not in top8_set]
        rng_v = np.random.default_rng(_dseed("r28_var", base_seed, rt["game_idx"], rt["ply"]))
        if rem_moves:
            take_rand = min(4, len(rem_moves))
            rand_m = rng_v.choice(rem_moves, size=take_rand, replace=False).astype(np.int32).tolist()
        else:
            rand_m = []
        cand_locs = np.asarray(top8 + rand_m, dtype=np.int32)
        if cand_locs.size < 2:
            continue

        # Score exact K candidates with all 4 models
        p_q = q_all[cand_locs]
        p_as4 = _score_selected_as_wp(eng.rollout_as, obs_r, csr_r, cand_locs, fast_single=True, model_idx=0)
        p_as10a = _score_selected_as_wp(eng.as_single, obs_r, csr_r, cand_locs, fast_single=True, model_idx=0)
        p_ens3 = _score_selected_as_wp(eng.as_ens3, obs_r, csr_r, cand_locs, fast_single=False, model_idx=0)

        is_emptying = np.array(
            [
                int(csr_r.move_type[lo_r + int(m)]) == 0 and int(csr_r.tiles_played[lo_r + int(m)]) >= bag_sz
                for m in cand_locs
            ],
            dtype=bool,
        )

        # Evaluate on R=var_worlds (split A=R/2, B=R/2) with J_strong
        seeds_v = rng_v.integers(1, (1 << 63) - 1, size=var_worlds, dtype=np.uint64)
        lv_v, ex_v = _sample_judge_worlds(rt["opp_post"], var_worlds, rng_v)
        t_v0 = time.perf_counter()
        wp_v = j_strong._eval_worlds_for_cands(
            eval_vec,
            root_mover,
            bag_sz,
            cand_locs,
            seeds_v,
            world_opp_leaves=lv_v,
            world_opp_exch=ex_v,
            parent_obs=obs_r,
            parent_csr=csr_r,
            allow_late_as=True,
        )
        v_ms = (time.perf_counter() - t_v0) * 1000.0
        half_v = var_worlds // 2
        var_samples.append(
            {
                "game_idx": rt["game_idx"],
                "bag": bag_sz,
                "band": band,
                "k": int(cand_locs.size),
                "n_top8": len(top8),
                "is_emptying": is_emptying.tolist(),
                "p_q": p_q.tolist(),
                "p_as4": p_as4.tolist(),
                "p_as10a": p_as10a.tolist(),
                "p_ens3": p_ens3.tolist(),
                "y_a": wp_v[:, :half_v].mean(axis=1).tolist(),
                "y_b": wp_v[:, half_v:].mean(axis=1).tolist(),
                "world_var_mean": float(wp_v.var(axis=1, ddof=1).mean()),
                "pair_diff_var_mean": float(
                    np.mean(
                        [
                            float(np.var(wp_v[i] - wp_v[0], ddof=1))
                            for i in range(1, cand_locs.size)
                        ]
                    )
                ),
                "eval_ms": float(v_ms),
            }
        )

        # Inner-ply Q4 / Q12 recall of all-legal AS12-a argmax on actual ply+1 and ply+2 states
        # Fork 1 CRN world after B's chosen move, then step 1 ply with AS12-a!
        mv_B = int(root_records[r_i]["arm_moves"]["B"])
        s_in = np.array([int(seeds_v[0])], dtype=np.uint64)
        if lv_v is not None:
            obs_i, csr_i = step_vec.fork_crn_opp_leave_csr(
                eval_vec,
                np.array([0], dtype=np.int32),
                np.array([mv_B], dtype=np.int32),
                s_in,
                lv_v[0:1],
                ex_v[0:1] if ex_v is not None else None,
                sort_by_equity=False,
                sort_moves=False,
            )
        else:
            obs_i, csr_i = step_vec.fork_crn_csr(
                eval_vec,
                np.array([0], dtype=np.int32),
                np.array([mv_B], dtype=np.int32),
                s_in,
                sort_by_equity=False,
                sort_moves=False,
                preserve_opp_leave=False,
            )
        for inner_ply in (1, 2):
            if bool(obs_i.game_over[0]):
                break
            ibag = int(obs_i.bag_size[0])
            ilo, ihi = int(csr_i.move_offsets[0]), int(csr_i.move_offsets[1])
            in_leg = ihi - ilo
            if 1 <= ibag <= 14 and in_leg > 1:
                iq_wp = _q_all_wp_slot0(eng.as_ens3.proposal_policy, obs_i, csr_i)
                q_ord = np.argsort(-iq_wp)
                # Score ALL legal moves with AS12-a (single model, no TTA)
                _, al_loc, al_wp, _, al_nc = eng.as_single.score_top_k(
                    obs_i, csr_i, live1, top_k=in_leg, fast_single=True, model_idx=0, use_coarse_filter=False
                )
                n_al = int(al_nc[0])
                as_map = {int(al_loc[0, j]): float(al_wp[0, j]) for j in range(n_al)}
                best_al_mv = int(al_loc[0, 0])
                best_al_wp = float(al_wp[0, 0])
                # Also score Q4 and Q12 with AS4 and AS10a
                q4 = q_ord[: min(4, in_leg)]
                q12 = q_ord[: min(12, in_leg)]
                as4_q4 = _score_selected_as_wp(eng.rollout_as, obs_i, csr_i, q4, fast_single=True, model_idx=0)
                as4_q12 = _score_selected_as_wp(eng.rollout_as, obs_i, csr_i, q12, fast_single=True, model_idx=0)
                mv_q4_as4 = int(q4[int(np.argmax(as4_q4))])
                mv_q12_as4 = int(q12[int(np.argmax(as4_q12))])
                mv_q4_as10 = int(q4[int(np.argmax([as_map[int(m)] for m in q4]))])
                mv_q12_as10 = int(q12[int(np.argmax([as_map[int(m)] for m in q12]))])
                inner_recall_rows.append(
                    {
                        "root_band": band,
                        "inner_ply": inner_ply,
                        "inner_bag": ibag,
                        "inner_band": "1..2" if ibag <= 2 else ("3..7" if ibag <= 7 else "8..14"),
                        "n_legal": in_leg,
                        "in_q4": bool(best_al_mv in set(q4.tolist())),
                        "in_q12": bool(best_al_mv in set(q12.tolist())),
                        "regret_q4_as4_bps": float((best_al_wp - as_map[mv_q4_as4]) * 10000.0),
                        "regret_q4_as10_bps": float((best_al_wp - as_map[mv_q4_as10]) * 10000.0),
                        "regret_q12_as4_bps": float((best_al_wp - as_map[mv_q12_as4]) * 10000.0),
                        "regret_q12_as10_bps": float((best_al_wp - as_map[mv_q12_as10]) * 10000.0),
                    }
                )
                # Step using AS12-a best move to inspect ply+2
                obs_i, csr_i = step_vec.step_obs_gen_csr(
                    np.array([best_al_mv], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            else:
                break

    p3b_sec = time.perf_counter() - t_p3b

    # Clean up C handles
    j_strong.close()
    j_alt.close()
    as10_b.close()
    vec.close()
    for pv in prev_vecs:
        pv.close()
    eval_vec.close()
    step_vec.close()
    eng.close()

    return {
        "gpu_id": gpu_id,
        "n_games": len(game_ids),
        "n_roots": len(root_records),
        "n_disagree_roots": len(disagree_roots),
        "timings_sec": {
            "init": round(init_sec, 2),
            "phase1_selfplay": round(p1_sec, 2),
            "phase2_interventions": round(p2_sec, 2),
            "phase3a_adjudicate": round(p3a_sec, 2),
            "phase3b_var_recall": round(p3b_sec, 2),
        },
        "root_records": root_records,
        "var_samples": var_samples,
        "inner_recall_rows": inner_recall_rows,
    }


def _clustered_stats(per_game_vals: list[float]) -> dict[str, float]:
    arr = np.asarray(per_game_vals, dtype=np.float64)
    n = int(arr.size)
    if n <= 1:
        m = float(arr[0]) if n == 1 else 0.0
        return {"mean": m, "se": 0.0, "ci95": 0.0, "z": 0.0, "n_games": n}
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(n))
    return {
        "mean": m,
        "se": se,
        "ci95": 1.96 * se,
        "z": (m / se) if se > 1e-12 else 0.0,
        "n_games": n,
    }


def _analyze_interventions(
    records: list[dict[str, Any]],
    all_game_ids: list[int],
    band_filter: str | None,
) -> dict[str, Any]:
    recs = [r for r in records if band_filter is None or r["band"] == band_filter]
    n_roots = len(recs)
    n_games = len(all_game_ids)
    out: dict[str, Any] = {"n_roots": n_roots, "n_games": n_games, "arms": {}}
    b_ms_sum = sum(r["arm_ms"]["B"] for r in recs)

    for arm in ARMS_ORDER:
        changed = [r for r in recs if r["arm_moves"][arm] != r["arm_moves"]["B"]]
        n_chg = len(changed)
        chg_pct = (100.0 * n_chg / n_roots) if n_roots > 0 else 0.0
        arm_ms_sum = sum(r["arm_ms"][arm] for r in recs)
        rt_mult = (arm_ms_sum / b_ms_sum) if b_ms_sum > 0 else 1.0

        # Game-clustered sum (bps/game) across ALL games (agreements contribute exact 0!)
        game_js: dict[int, float] = {g: 0.0 for g in all_game_ids}
        game_ja: dict[int, float] = {g: 0.0 for g in all_game_ids}
        imp_js: list[float] = []
        imp_ja: list[float] = []
        for r in changed:
            m_b = r["arm_moves"]["B"]
            m_a = r["arm_moves"][arm]
            d_js = (r["j_strong_means"][m_a] - r["j_strong_means"][m_b]) * 10000.0
            d_ja = (r["j_alt_means"][m_a] - r["j_alt_means"][m_b]) * 10000.0
            game_js[r["game_idx"]] += d_js
            game_ja[r["game_idx"]] += d_ja
            imp_js.append(d_js)
            imp_ja.append(d_ja)

        st_js_pg = _clustered_stats([game_js[g] for g in all_game_ids])
        st_ja_pg = _clustered_stats([game_ja[g] for g in all_game_ids])
        imp_js_m = float(np.mean(imp_js)) if imp_js else 0.0
        imp_js_ci = (1.96 * float(np.std(imp_js, ddof=1)) / math.sqrt(len(imp_js))) if len(imp_js) > 1 else 0.0
        imp_ja_m = float(np.mean(imp_ja)) if imp_ja else 0.0

        out["arms"][arm] = {
            "n_changed": n_chg,
            "change_pct": round(chg_pct, 2),
            "runtime_mult": round(rt_mult, 3),
            "j_strong_bps_per_impacted": round(imp_js_m, 1),
            "j_strong_impacted_ci95": round(imp_js_ci, 1),
            "j_strong_bps_pg": round(st_js_pg["mean"], 2),
            "j_strong_ci95_pg": round(st_js_pg["ci95"], 2),
            "j_strong_z": round(st_js_pg["z"], 2),
            "j_alt_bps_per_impacted": round(imp_ja_m, 1),
            "j_alt_bps_pg": round(st_ja_pg["mean"], 2),
            "j_alt_ci95_pg": round(st_ja_pg["ci95"], 2),
            "j_alt_z": round(st_ja_pg["z"], 2),
        }
    return out


def _analyze_variance(
    var_samples: list[dict[str, Any]],
    band_filter: str | None,
    *,
    top8_only: bool = False,
) -> dict[str, Any]:
    samps = [s for s in var_samples if band_filter is None or s["band"] == band_filter]
    if not samps:
        return {"n_roots": 0}
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ps: dict[str, list[np.ndarray]] = {m: [] for m in ("q", "as4", "as10a", "ens3")}
    wvars: list[float] = []
    pdiff_vars: list[float] = []
    eval_ms: list[float] = []
    emp_xs, emp_ys, nonemp_xs, nonemp_ys = [], [], [], []
    regrets: dict[str, list[float]] = {m: [] for m in ("q", "as4", "as10a", "ens3", "j1_oracle")}

    for s in samps:
        lim = int(s["n_top8"]) if top8_only else int(s["k"])
        if lim < 2:
            continue
        ya = np.asarray(s["y_a"][:lim], dtype=np.float64)
        yb = np.asarray(s["y_b"][:lim], dtype=np.float64)
        x = ya - ya.mean()
        y = yb - yb.mean()
        xs.append(x)
        ys.append(y)
        wvars.append(float(s["world_var_mean"]))
        pdiff_vars.append(float(s["pair_diff_var_mean"]))
        eval_ms.append(float(s["eval_ms"]))

        emp = np.asarray(s["is_emptying"][:lim], dtype=bool)
        if np.any(emp):
            emp_xs.append(x[emp])
            emp_ys.append(y[emp])
        if np.any(~emp):
            nonemp_xs.append(x[~emp])
            nonemp_ys.append(y[~emp])

        j1_best = int(np.argmax(ya))
        j2_at_j1 = float(yb[j1_best])
        regrets["j1_oracle"].append(0.0)
        for m, key in (("q", "p_q"), ("as4", "p_as4"), ("as10a", "p_as10a"), ("ens3", "p_ens3")):
            p = np.asarray(s[key][:lim], dtype=np.float64)
            ps[m].append(p - p.mean())
            pick = int(np.argmax(p))
            regrets[m].append((j2_at_j1 - float(yb[pick])) * 10000.0)

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    S_hat = float(np.mean(x_all * y_all))
    var_half = 0.5 * float(np.mean(x_all**2) + np.mean(y_all**2))
    noise_half = max(0.0, var_half - S_hat)
    rel_half = (S_hat / var_half) if var_half > 1e-12 else 0.0
    rel_full = (2.0 * rel_half / (1.0 + rel_half)) if (1.0 + rel_half) > 1e-12 else 0.0

    models_out: dict[str, Any] = {}
    p_cat: dict[str, np.ndarray] = {}
    for m in ("q", "as4", "as10a", "ens3"):
        pc = np.concatenate(ps[m])
        p_cat[m] = pc
        E_hat = float(np.mean((pc - x_all) * (pc - y_all)))
        r2_clean = (1.0 - E_hat / S_hat) if S_hat > 1e-12 else 0.0
        rmse_clean = math.sqrt(max(0.0, E_hat)) * 10000.0
        models_out[m] = {
            "r2_clean": round(r2_clean, 4),
            "rmse_clean_bps": round(rmse_clean, 1),
            "j1_to_j2_regret_bps": round(float(np.mean(regrets[m])), 1),
        }

    # Astra learnability probe: how much of AS4's clean terminal residual `(y_clean - p_as4)` is predicted by `p_as10a - p_as4` and `p_ens3 - p_as4`?
    # Clean residual variance of AS4: E_as4 = E[(x - p_as4)(y - p_as4)]
    r_as4_a = x_all - p_cat["as4"]
    r_as4_b = y_all - p_cat["as4"]
    E_as4 = float(np.mean(r_as4_a * r_as4_b))
    learn_probe: dict[str, Any] = {}
    for teacher_m in ("as10a", "ens3"):
        d_pred = p_cat[teacher_m] - p_cat["as4"]
        # Cross-fitted linear slope on A -> evaluated on B (and vice versa)
        denom = float(np.mean(d_pred**2))
        if denom > 1e-12 and E_as4 > 1e-12:
            b_a = float(np.mean(d_pred * r_as4_a)) / denom
            b_b = float(np.mean(d_pred * r_as4_b)) / denom
            # Unbiased clean residual after linear correction using opposite-half slope
            err_after = float(np.mean((r_as4_a - b_b * d_pred) * (r_as4_b - b_a * d_pred)))
            frac_expl = 1.0 - err_after / E_as4
            learn_probe[f"{teacher_m}_predicts_as4_resid"] = {
                "slope_mean": round(0.5 * (b_a + b_b), 3),
                "clean_resid_r2": round(frac_expl, 4),
            }

    return {
        "n_roots": len(samps),
        "n_cands_total": int(x_all.size),
        "marginal_wSD_bps": round(math.sqrt(max(0.0, float(np.mean(wvars)))) * 10000.0, 1),
        "paired_sib_diff_SD_bps": round(math.sqrt(max(0.0, float(np.mean(pdiff_vars)))) * 10000.0, 1),
        "clean_sib_signal_SD_bps": round(math.sqrt(max(0.0, S_hat)) * 10000.0, 1),
        "half_noise_SD_bps": round(math.sqrt(noise_half) * 10000.0, 1),
        "split_half_rel_R64": round(rel_half, 4),
        "spearman_brown_rel_R128": round(rel_full, 4),
        "mean_eval_ms_K12_R128": round(float(np.mean(eval_ms)), 1),
        "models": models_out,
        "learnability_probe": learn_probe,
    }


def _analyze_inner_recall(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("ALL", "1..2", "3..7", "8..14"):
        sub = rows if key == "ALL" else [r for r in rows if r["inner_band"] == key]
        if not sub:
            continue
        out[key] = {
            "n": len(sub),
            "q4_recall_pct": round(100.0 * float(np.mean([r["in_q4"] for r in sub])), 2),
            "q12_recall_pct": round(100.0 * float(np.mean([r["in_q12"] for r in sub])), 2),
            "regret_q4_as4_bps": round(float(np.mean([r["regret_q4_as4_bps"] for r in sub])), 1),
            "regret_q4_as10_bps": round(float(np.mean([r["regret_q4_as10_bps"] for r in sub])), 1),
            "regret_q12_as4_bps": round(float(np.mean([r["regret_q12_as4_bps"] for r in sub])), 1),
            "regret_q12_as10_bps": round(float(np.mean([r["regret_q12_as10_bps"] for r in sub])), 1),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Rung 28 Gate 0 Pre-Endgame Search Attribution & Variance Audit")
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--pair-offset", type=int, default=600_000)
    ap.add_argument("--judge-worlds", type=int, default=256)
    ap.add_argument("--var-roots-per-band", type=int, default=128)
    ap.add_argument("--var-worlds", type=int, default=128)
    ap.add_argument("--weights-dir", type=str, default="artifacts/weights/v1.6/nwl23")
    ap.add_argument("--out-dir", type=str, default="runs/r28-gate0-pre-endgame-audit")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = max(1, min(int(args.gpus), torch.cuda.device_count()))
    n_workers = max(1, n_gpus * max(1, int(args.workers_per_gpu)))
    all_game_ids = list(range(int(args.games)))
    shards = [all_game_ids[i::n_workers] for i in range(n_workers)]
    var_cap_w = max(1, math.ceil(int(args.var_roots_per_band) / n_workers))

    t0 = time.perf_counter()
    worker_cfgs = [
        {
            "worker_id": wi,
            "gpu_id": wi % n_gpus,
            "game_ids": shards[wi],
            "base_seed": int(VAL_SEED),
            "pair_offset": int(args.pair_offset),
            "threads_per_worker": int(args.threads_per_worker),
            "judge_worlds": int(args.judge_worlds),
            "var_cap_per_band_worker": int(var_cap_w),
            "var_worlds": int(args.var_worlds),
            "weights_dir": str(args.weights_dir),
        }
        for wi in range(n_workers)
        if shards[wi]
    ]

    if len(worker_cfgs) == 1:
        results = [_worker_run(worker_cfgs[0])]
    else:
        ctx_mp = mp.get_context("spawn")
        with ctx_mp.Pool(processes=len(worker_cfgs)) as pool:
            results = pool.map(_worker_run, worker_cfgs)

    wall_sec = time.perf_counter() - t0
    all_records = [r for res in results for r in res["root_records"]]
    all_var = [v for res in results for v in res["var_samples"]]
    all_inner = [x for res in results for x in res["inner_recall_rows"]]

    report = {
        "experiment": "R28.0_pre_endgame_search_attribution_and_variance_audit",
        "split": f"VAL_SEED={VAL_SEED}, pair_offset={args.pair_offset}, games={args.games}",
        "weights_dir": args.weights_dir,
        "gpus": n_gpus,
        "workers": len(worker_cfgs),
        "threads_per_worker": args.threads_per_worker,
        "judge_worlds": args.judge_worlds,
        "var_worlds": args.var_worlds,
        "wall_sec": round(wall_sec, 2),
        "worker_timings": [res["timings_sec"] for res in results],
        "n_roots_total": len(all_records),
        "n_disagree_roots": sum(res["n_disagree_roots"] for res in results),
        "interventions": {
            "ALL_3_14": _analyze_interventions(all_records, all_game_ids, None),
            "BAG_3_7": _analyze_interventions(all_records, all_game_ids, "3..7"),
            "BAG_8_14": _analyze_interventions(all_records, all_game_ids, "8..14"),
        },
        "variance_and_clean_r2_top8": {
            "ALL_3_14": _analyze_variance(all_var, None, top8_only=True),
            "BAG_3_7": _analyze_variance(all_var, "3..7", top8_only=True),
            "BAG_8_14": _analyze_variance(all_var, "8..14", top8_only=True),
        },
        "variance_and_clean_r2_all12": {
            "ALL_3_14": _analyze_variance(all_var, None, top8_only=False),
            "BAG_3_7": _analyze_variance(all_var, "3..7", top8_only=False),
            "BAG_8_14": _analyze_variance(all_var, "8..14", top8_only=False),
        },
        "inner_ply_q_recall": _analyze_inner_recall(all_inner),
    }

    rep_path = out_dir / "r28_gate0_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "r28_gate0_records.json").write_text(
        json.dumps({"root_records": all_records, "var_samples": all_var, "inner_recall_rows": all_inner}),
        encoding="utf-8",
    )

    print(f"\n=== R28.0 Gate 0 COMPLETE ({wall_sec:.1f}s across {n_gpus} GPUs / {len(worker_cfgs)}w, {args.games} games, {len(all_records)} roots) ===")
    for band_k in ("ALL_3_14", "BAG_3_7", "BAG_8_14"):
        sec = report["interventions"][band_k]
        print(f"\n--- Interventions [{band_k}] (n_roots={sec['n_roots']}, n_games={sec['n_games']}) ---")
        print(f"{'Arm':12s} {'Chg%':>6s} {'RTx':>5s} | {'J_str/imp':>9s} {'J_str/pg':>15s} {'z':>5s} | {'J_alt/pg':>15s} {'z':>5s}")
        for arm in ARMS_ORDER:
            a = sec["arms"][arm]
            print(
                f"{arm:12s} {a['change_pct']:6.2f} {a['runtime_mult']:5.2f} | "
                f"{a['j_strong_bps_per_impacted']:+9.1f} {a['j_strong_bps_pg']:+7.2f}±{a['j_strong_ci95_pg']:<6.2f} {a['j_strong_z']:+5.2f} | "
                f"{a['j_alt_bps_pg']:+7.2f}±{a['j_alt_ci95_pg']:<6.2f} {a['j_alt_z']:+5.2f}"
            )

    for vtag in ("variance_and_clean_r2_top8", "variance_and_clean_r2_all12"):
        print(f"\n--- Variance, Clean R^2, & Learnability Probe ({vtag}) ---")
        for band_k in ("BAG_3_7", "BAG_8_14"):
            v = report[vtag][band_k]
            if v.get("n_roots", 0) == 0:
                continue
            print(
                f"[{band_k}] n={v['n_roots']} wSD={v['marginal_wSD_bps']}bps, pairSD={v['paired_sib_diff_SD_bps']}bps, "
                f"sigSD={v['clean_sib_signal_SD_bps']}bps, rel64={v['split_half_rel_R64']}, rel128={v['spearman_brown_rel_R128']}"
            )
            for m, md in v["models"].items():
                print(f"   {m:6s}: clean_R2={md['r2_clean']:+.4f}, clean_RMSE={md['rmse_clean_bps']:6.1f}bps, J1->J2_regret={md['j1_to_j2_regret_bps']:+6.1f}bps")
            for lp_k, lp_v in v["learnability_probe"].items():
                print(f"   probe {lp_k}: slope={lp_v['slope_mean']}, clean_resid_R2={lp_v['clean_resid_r2']:+.4f}")

    print("\n--- Inner-Ply Q4/Q12 Recall of All-Legal AS12-a Argmax ---")
    for k, r in report["inner_ply_q_recall"].items():
        print(
            f"  inner_bag={k:5s} (n={r['n']:4d}): Q4_rec={r['q4_recall_pct']:5.1f}%, Q12_rec={r['q12_recall_pct']:5.1f}%, "
            f"regret(Q4+AS4)={r['regret_q4_as4_bps']:5.1f}, (Q4+AS10)={r['regret_q4_as10_bps']:5.1f}, "
            f"(Q12+AS4)={r['regret_q12_as4_bps']:5.1f}, (Q12+AS10)={r['regret_q12_as10_bps']:5.1f} bps"
        )
    print(f"\nSaved report -> {rep_path}")


if __name__ == "__main__":
    main()
