#!/usr/bin/env python3
"""Rung 28 Gate 1 (`R28.1`): Pre-Registered 512-Game Fresh Confirmation Bank for Zero-Training Late Levers.

Following the unanimous Fable + Astra 6.3 verdict on `R28.0`:
  - Closes neural distillation for Rung 28 (0 GPU-hours).
  - Runs a fresh, disjoint, pre-registered 512-game (`~1,600` unselected `bag 3..14` roots,
    `VAL_SEED=100_000, pair_offset=700_000`) confirmation bank using the newly upgraded Track 2
    pure-MIT Blood solver (`iter10_audit_clean`).
  - Cleanly decomposes `Tau_0` (`T_pure`, `E_only`, `P_only`, `EP_only`, `TEP`) and tests
    `Budget_2x_eoc` (reinvesting Track 2 Blood speedup with `late_eoc=True`) and `Stack_TEP_B2x`.
  - Adjudicates ONLY changed decisions with dual independent judges (`J_strong` disjoint AS12-b+Q12
    and `J_alt` AS-4L160+Q4, `R_J=256` each) and reports game-clustered CI95, z, sign-flip
    permutation p-value (10,000 draws), sign count over changed roots, and leave-one-game-out range.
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
    "T_pure",
    "E_only",
    "P_only",
    "EP_only",
    "TEP",
    "Budget_2x_eoc",
    "Stack_TEP_B2x",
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


def _worker_run(cfg: dict[str, Any]) -> dict[str, Any]:
    worker_id = int(cfg["worker_id"])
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
    weights_dir = str(cfg["weights_dir"])
    full_search_bag = int(cfg["full_search_bag"])

    t_init0 = time.perf_counter()
    eng = LocalZeroberryEngine(
        weights_dir=weights_dir,
        device=f"cuda:{gpu_id}",
        num_threads=threads,
    )
    as10_b = AfterStateRerankerPolicy(
        ctx=eng.ctx,
        proposal_policy=eng.as_ens3.proposal_policy,
        as_model=eng.as_ens3.extra_as_models[0],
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

    # --- Phase 1: Generate fresh unselected bag 3..14 roots ---
    # Fast AS12-ens3+TTA for bag > full_search_bag (18), full v1.6 + NML2 lagged belief for bag <= 18.
    t_p1 = time.perf_counter()
    roots: list[dict[str, Any]] = []
    hist_len = int(eng.belief_pol.model.config.hist_len)
    live1 = np.array([True], dtype=np.bool_)

    for g_idx in game_ids:
        g_seed = base_seed + pair_offset + g_idx
        vec.reset_paired(
            np.array([g_seed], dtype=np.uint64),
            np.array([g_idx % 2], dtype=np.int32),
        )
        obs, csr = vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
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
                bag_sz <= full_search_bag
                and has_prev_opp[mover]
                and last_opp_pub[mover] is not None
                and last_opp_board[mover] is not None
                and int(eng.belief_pol.min_bag) <= bag_sz <= int(eng.belief_pol.max_bag)
            ):
                eng.belief_pol._prev_state = prev_belief_states[mover]
                inf_s = _dseed("r281_belief", base_seed, g_idx, ply)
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

            if 3 <= bag_sz <= 14 and n_legal > 1:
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
                        "pub_cgp": _obs_slot_to_public_cgp(obs, 0),
                        "opp_post": opp_post,
                    }
                )

            if bag_sz > full_search_bag:
                move_local = int(eng.as_ens3(obs, csr, live1)[0])
            elif bag_sz <= 2:
                # Stop collecting once bag <= 2; no need to play out exact bag 0..2 endgames
                break
            else:
                det_s = _dseed("r281_play", base_seed, g_idx, ply)
                move_local = int(
                    eng.search_full.choose_move(vec, obs, csr, det_seed=det_s, opp_posterior=opp_post)
                )

            move_idx = lo + int(move_local)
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
    if worker_id == 0:
        print(f"[w0] Phase 1 done: {len(game_ids)} games -> {len(roots)} bag 3..14 roots in {p1_sec:.1f}s", flush=True)

    # --- Phase 2: 8-Arm Pre-Registered Confirmation & Tau_0 Decomposition ---
    t_p2 = time.perf_counter()
    base_cfg = eng.search_full.cfg
    cal_base = tuple(base_cfg.calibrated_tau) if base_cfg.calibrated_tau is not None else (0.0098, 0.0176, 0.0341, 0.0861)
    cal_t0 = (cal_base[0], cal_base[1], 0.0, 0.0)

    root_records: list[dict[str, Any]] = []
    disagree_roots: list[tuple[int, list[int]]] = []

    for r_i, rt in enumerate(roots):
        eval_vec.load_cgp(rt["pub_cgp"], slot=0, turn_number=rt["turn_number"])
        obs_r, csr_r = eval_vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
        bag_sz = int(obs_r.bag_size[0])
        assert bag_sz == rt["bag"]
        opp_post = rt["opp_post"]
        s_stream = _dseed("r281_S", base_seed, rt["game_idx"], rt["ply"])

        def _run_arm(cfg_override: dict[str, Any]) -> tuple[int, float, dict[str, Any]]:
            eng.search_full.cfg = replace(base_cfg, **cfg_override) if cfg_override else base_cfg
            det: dict[str, Any] = {}
            torch.cuda.synchronize(eng.device)
            t0 = time.perf_counter()
            mv = eng.search_full.choose_move(
                eval_vec, obs_r, csr_r, det_seed=s_stream, opp_posterior=opp_post, out_details=det
            )
            torch.cuda.synchronize(eng.device)
            ms = (time.perf_counter() - t0) * 1000.0
            eng.search_full.cfg = base_cfg
            return int(mv), float(ms), det

        mv_B, ms_B, det_B = _run_arm({})
        arm_moves: dict[str, int] = {"B": mv_B}
        arm_ms: dict[str, float] = {"B": ms_B}
        arm_worlds: dict[str, int] = {"B": int(det_B.get("worlds_evaluated", 0))}
        arm_early: dict[str, bool] = {"B": det_B.get("mode") == "early_exit"}

        # T_pure: pure tau=0 only (keeps early_exit=0.08, prune=0.07 untouched!)
        mv, ms, det = _run_arm({"calibrated_tau": cal_t0})
        arm_moves["T_pure"] = mv; arm_ms["T_pure"] = ms; arm_worlds["T_pure"] = int(det.get("worlds_evaluated", 0)); arm_early["T_pure"] = det.get("mode") == "early_exit"

        # E_only, P_only, EP_only: only affect bag 8..14 (on bag 3..7, skip_gap_exit is already True & prune=0.40)
        if bag_sz >= 8:
            mv, ms, det = _run_arm({"early_exit_wp_gap": 0.0})
            arm_moves["E_only"] = mv; arm_ms["E_only"] = ms; arm_worlds["E_only"] = int(det.get("worlds_evaluated", 0)); arm_early["E_only"] = det.get("mode") == "early_exit"

            mv, ms, det = _run_arm({"prune_wp_gap": 0.25})
            arm_moves["P_only"] = mv; arm_ms["P_only"] = ms; arm_worlds["P_only"] = int(det.get("worlds_evaluated", 0)); arm_early["P_only"] = det.get("mode") == "early_exit"

            mv, ms, det = _run_arm({"early_exit_wp_gap": 0.0, "prune_wp_gap": 0.25})
            arm_moves["EP_only"] = mv; arm_ms["EP_only"] = ms; arm_worlds["EP_only"] = int(det.get("worlds_evaluated", 0)); arm_early["EP_only"] = det.get("mode") == "early_exit"
        else:
            for k_ep in ("E_only", "P_only", "EP_only"):
                arm_moves[k_ep] = mv_B; arm_ms[k_ep] = ms_B; arm_worlds[k_ep] = arm_worlds["B"]; arm_early[k_ep] = arm_early["B"]

        # TEP: late_prior_tau_wp=0.0 (Tau_0 bundle)
        mv, ms, det = _run_arm({"late_prior_tau_wp": 0.0})
        arm_moves["TEP"] = mv; arm_ms["TEP"] = ms; arm_worlds["TEP"] = int(det.get("worlds_evaluated", 0)); arm_early["TEP"] = det.get("mode") == "early_exit"

        # Budget_2x_eoc: 2x caps with late_eoc=True retained
        mv, ms, det = _run_arm({"worlds_r1": 128, "late_worlds_cap": 320, "late_worlds_r2": 512})
        arm_moves["Budget_2x_eoc"] = mv; arm_ms["Budget_2x_eoc"] = ms; arm_worlds["Budget_2x_eoc"] = int(det.get("worlds_evaluated", 0)); arm_early["Budget_2x_eoc"] = det.get("mode") == "early_exit"

        # Stack_TEP_B2x: TEP + Budget_2x_eoc
        mv, ms, det = _run_arm({"late_prior_tau_wp": 0.0, "worlds_r1": 128, "late_worlds_cap": 320, "late_worlds_r2": 512})
        arm_moves["Stack_TEP_B2x"] = mv; arm_ms["Stack_TEP_B2x"] = ms; arm_worlds["Stack_TEP_B2x"] = int(det.get("worlds_evaluated", 0)); arm_early["Stack_TEP_B2x"] = det.get("mode") == "early_exit"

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
                "arm_moves": arm_moves,
                "arm_ms": arm_ms,
                "arm_worlds": arm_worlds,
                "arm_early": arm_early,
                "j_strong_means": None,
                "j_alt_means": None,
            }
        )

    p2_sec = time.perf_counter() - t_p2
    if worker_id == 0:
        print(f"[w0] Phase 2 done: {len(roots)} roots x 8 arms ({len(disagree_roots)} disagree) in {p2_sec:.1f}s", flush=True)

    # --- Phase 3: Dual Independent Adjudication (`J_strong` & `J_alt`, R=256) on disagreement roots ONLY ---
    t_p3 = time.perf_counter()
    for r_i, uniq_mvs in disagree_roots:
        rt = roots[r_i]
        eval_vec.load_cgp(rt["pub_cgp"], slot=0, turn_number=rt["turn_number"])
        obs_r, csr_r = eval_vec.step_obs_gen_csr(None, sort_moves=False, sort_by_equity=False)
        root_mover = int(obs_r.player_on_turn[0])
        bag_sz = int(obs_r.bag_size[0])
        c_arr = np.asarray(uniq_mvs, dtype=np.int32)

        rng_j = np.random.default_rng(_dseed("r281_J_strong", base_seed, rt["game_idx"], rt["ply"]))
        seeds_j = rng_j.integers(1, (1 << 63) - 1, size=judge_worlds, dtype=np.uint64)
        lv_j, ex_j = _sample_judge_worlds(rt["opp_post"], judge_worlds, rng_j)
        wp_js = j_strong._eval_worlds_for_cands(
            eval_vec, root_mover, bag_sz, c_arr, seeds_j,
            world_opp_leaves=lv_j, world_opp_exch=ex_j,
            parent_obs=obs_r, parent_csr=csr_r, allow_late_as=True,
        )
        root_records[r_i]["j_strong_means"] = {
            int(c_arr[m]): float(wp_js[m].mean()) for m in range(c_arr.size)
        }

        rng_ja = np.random.default_rng(_dseed("r281_J_alt", base_seed, rt["game_idx"], rt["ply"]))
        seeds_ja = rng_ja.integers(1, (1 << 63) - 1, size=judge_worlds, dtype=np.uint64)
        lv_ja, ex_ja = _sample_judge_worlds(rt["opp_post"], judge_worlds, rng_ja)
        wp_ja = j_alt._eval_worlds_for_cands(
            eval_vec, root_mover, bag_sz, c_arr, seeds_ja,
            world_opp_leaves=lv_ja, world_opp_exch=ex_ja,
            parent_obs=obs_r, parent_csr=csr_r, allow_late_as=True,
        )
        root_records[r_i]["j_alt_means"] = {
            int(c_arr[m]): float(wp_ja[m].mean()) for m in range(c_arr.size)
        }

    p3_sec = time.perf_counter() - t_p3
    if worker_id == 0:
        print(f"[w0] Phase 3 done: {len(disagree_roots)} disagree roots adjudicated in {p3_sec:.1f}s", flush=True)

    j_strong.close()
    j_alt.close()
    as10_b.close()
    vec.close()
    for pv in prev_vecs:
        pv.close()
    eval_vec.close()
    eng.close()

    return {
        "worker_id": worker_id,
        "gpu_id": gpu_id,
        "n_games": len(game_ids),
        "n_roots": len(root_records),
        "n_disagree": len(disagree_roots),
        "timings_sec": {
            "init": round(init_sec, 2),
            "phase1": round(p1_sec, 2),
            "phase2": round(p2_sec, 2),
            "phase3": round(p3_sec, 2),
        },
        "root_records": root_records,
    }


def _sign_flip_perm_p(arr: np.ndarray, n_perm: int = 10000, seed: int = 281001) -> float:
    """One-sided cluster sign-flip permutation p-value: P(mean(s * arr) >= mean(arr))."""
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return 1.0
    obs_sum = float(nz.sum())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, nz.size))
    perm_sums = signs @ nz
    return float((1 + np.sum(perm_sums >= obs_sum - 1e-12)) / (n_perm + 1))


def _analyze_band(
    records: list[dict[str, Any]],
    all_game_ids: list[int],
    band_filter: str | None,
) -> dict[str, Any]:
    recs = [r for r in records if band_filter is None or r["band"] == band_filter]
    n_roots = len(recs)
    n_games = len(all_game_ids)
    b_ms_sum = sum(r["arm_ms"]["B"] for r in recs)
    out: dict[str, Any] = {
        "n_roots": n_roots,
        "n_games": n_games,
        "base_mean_ms_per_game": round(b_ms_sum / max(1, n_games), 1),
        "arms": {},
    }

    for arm in ARMS_ORDER:
        changed = [r for r in recs if r["arm_moves"][arm] != r["arm_moves"]["B"]]
        n_chg = len(changed)
        arm_ms_sum = sum(r["arm_ms"][arm] for r in recs)
        delta_ms_pg = (arm_ms_sum - b_ms_sum) / max(1, n_games)

        g_js = {g: 0.0 for g in all_game_ids}
        g_ja = {g: 0.0 for g in all_game_ids}
        imp_js: list[float] = []
        imp_ja: list[float] = []
        pos_js = 0
        neg_js = 0
        for r in changed:
            mb, ma = r["arm_moves"]["B"], r["arm_moves"][arm]
            d_js = (r["j_strong_means"][ma] - r["j_strong_means"][mb]) * 10000.0
            d_ja = (r["j_alt_means"][ma] - r["j_alt_means"][mb]) * 10000.0
            g_js[r["game_idx"]] += d_js
            g_ja[r["game_idx"]] += d_ja
            imp_js.append(d_js)
            imp_ja.append(d_ja)
            if d_js > 0:
                pos_js += 1
            elif d_js < 0:
                neg_js += 1

        arr_js = np.asarray([g_js[g] for g in all_game_ids], dtype=np.float64)
        arr_ja = np.asarray([g_ja[g] for g in all_game_ids], dtype=np.float64)
        m_js = float(arr_js.mean())
        se_js = float(arr_js.std(ddof=1) / math.sqrt(n_games)) if n_games > 1 else 0.0
        m_ja = float(arr_ja.mean())
        se_ja = float(arr_ja.std(ddof=1) / math.sqrt(n_games)) if n_games > 1 else 0.0

        # Leave-one-game-out min mean (bps/pg)
        if n_games > 1:
            tot_js = float(arr_js.sum())
            logo_means = (tot_js - arr_js) / float(n_games - 1)
            logo_min_js = float(logo_means.min())
            logo_max_js = float(logo_means.max())
        else:
            logo_min_js = m_js
            logo_max_js = m_js

        out["arms"][arm] = {
            "n_changed": n_chg,
            "change_pct": round(100.0 * n_chg / max(1, n_roots), 2),
            "runtime_mult": round(arm_ms_sum / max(1e-9, b_ms_sum), 3),
            "delta_ms_pg": round(delta_ms_pg, 1),
            "mean_worlds": round(float(np.mean([r["arm_worlds"][arm] for r in recs])) if recs else 0.0, 1),
            "early_exit_pct": round(100.0 * float(np.mean([r["arm_early"][arm] for r in recs])) if recs else 0.0, 1),
            "sign_pos_neg_js": [pos_js, neg_js],
            "j_strong_bps_imp": round(float(np.mean(imp_js)) if imp_js else 0.0, 1),
            "j_strong_bps_pg": round(m_js, 2),
            "j_strong_ci95_pg": round(1.96 * se_js, 2),
            "j_strong_z": round((m_js / se_js) if se_js > 1e-12 else 0.0, 2),
            "j_strong_perm_p1": round(_sign_flip_perm_p(arr_js), 4),
            "j_strong_logo_min_max": [round(logo_min_js, 2), round(logo_max_js, 2)],
            "j_alt_bps_pg": round(m_ja, 2),
            "j_alt_ci95_pg": round(1.96 * se_ja, 2),
            "j_alt_z": round((m_ja / se_ja) if se_ja > 1e-12 else 0.0, 2),
            "j_alt_perm_p1": round(_sign_flip_perm_p(arr_ja), 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Rung 28 Gate 1 Pre-Registered 512-Game Late Lever Confirmation")
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--pair-offset", type=int, default=700_000)
    ap.add_argument("--judge-worlds", type=int, default=256)
    ap.add_argument("--full-search-bag", type=int, default=18)
    ap.add_argument("--weights-dir", type=str, default="artifacts/weights/v1.6/nwl23")
    ap.add_argument("--out-dir", type=str, default="runs/r28-gate1-late-confirm-512g")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = max(1, min(int(args.gpus), torch.cuda.device_count()))
    n_workers = max(1, n_gpus * max(1, int(args.workers_per_gpu)))
    all_game_ids = list(range(int(args.games)))
    shards = [all_game_ids[i::n_workers] for i in range(n_workers)]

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
            "full_search_bag": int(args.full_search_bag),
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

    report = {
        "experiment": "R28.1_preregistered_late_lever_confirm_512g",
        "split": f"VAL_SEED={VAL_SEED}, pair_offset={args.pair_offset}, games={args.games}",
        "weights_dir": args.weights_dir,
        "gpus": n_gpus,
        "workers": len(worker_cfgs),
        "threads_per_worker": args.threads_per_worker,
        "judge_worlds": args.judge_worlds,
        "full_search_bag": args.full_search_bag,
        "wall_sec": round(wall_sec, 2),
        "worker_timings_sample": [res["timings_sec"] for res in results[:4]],
        "n_roots_total": len(all_records),
        "n_disagree_roots": sum(res["n_disagree"] for res in results),
        "results": {
            "ALL_3_14": _analyze_band(all_records, all_game_ids, None),
            "BAG_3_7": _analyze_band(all_records, all_game_ids, "3..7"),
            "BAG_8_14": _analyze_band(all_records, all_game_ids, "8..14"),
        },
    }

    rep_path = out_dir / "r28_gate1_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== R28.1 Pre-Registered Confirm COMPLETE ({wall_sec:.1f}s across {n_gpus} GPUs / {len(worker_cfgs)}w, {args.games} games, {len(all_records)} roots) ===")
    for band_k in ("ALL_3_14", "BAG_3_7", "BAG_8_14"):
        sec = report["results"][band_k]
        print(f"\n--- [{band_k}] (n_roots={sec['n_roots']}, n_games={sec['n_games']}, base={sec['base_mean_ms_per_game']:.0f} ms/g) ---")
        print(f"{'Arm':14s} {'Chg%':>5s} {'+/-':>7s} {'dMs/g':>7s} {'RTx':>5s} | {'J_str/pg':>15s} {'z':>5s} {'p1':>6s} {'LOGO':>13s} | {'J_alt/pg':>15s} {'z':>5s} {'p1':>6s}")
        for arm in ARMS_ORDER:
            a = sec["arms"][arm]
            pn = f"{a['sign_pos_neg_js'][0]}/{a['sign_pos_neg_js'][1]}"
            lg = f"[{a['j_strong_logo_min_max'][0]:+.1f},{a['j_strong_logo_min_max'][1]:+.1f}]"
            print(
                f"{arm:14s} {a['change_pct']:5.2f} {pn:>7s} {a['delta_ms_pg']:+7.0f} {a['runtime_mult']:5.2f} | "
                f"{a['j_strong_bps_pg']:+7.2f}±{a['j_strong_ci95_pg']:<6.2f} {a['j_strong_z']:+5.2f} {a['j_strong_perm_p1']:6.4f} {lg:>13s} | "
                f"{a['j_alt_bps_pg']:+7.2f}±{a['j_alt_ci95_pg']:<6.2f} {a['j_alt_z']:+5.2f} {a['j_alt_perm_p1']:6.4f}"
            )
    print(f"\nSaved report -> {rep_path}")


if __name__ == "__main__":
    main()
