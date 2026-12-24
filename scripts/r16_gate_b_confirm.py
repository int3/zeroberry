#!/usr/bin/env python3
"""Rung 16 — Gate B Step 3: One-Shot Confirmation of Locked Zero-Prior Winner `B1_linear_sp`.

Pre-registered locked zero-prior winner (selected strictly on 480 fresh zero-prior games `seed >= 8.5M`
via Rockafellar-Uryasev convex CVaR5-safe minimax regret + Fable's 1-SE simplicity rule; ZERO human,
Macondo, or ALLETEN data used in selection or fitting!):
  - Primary locked candidate: `B1_linear_sp` (spread utility `q_sp`, linear Bernstein `w(b) = (1-x)w0 + x*w1`, `x=b/86`)
      w0 = [0.2933, 0.0, 0.0, 0.0, 0.0337, 0.0543, 0.0674, 0.1612, 0.3901]
      w1 = [0.3539, 0.0, 0.0, 0.0, 0.0077, 0.0,    0.0,    0.0,    0.6384]
  - Diagnostic controls only (not used for selection): `B0_static_sp`, `B3_linear_sp_lv`.

Pre-registered pass criteria (before running!):
  1. Brand-new never-seen Macondo 256g (`phase1a_traces.jsonl[512:768]`): paired 95% CI vs `v1.3` strictly > 0.
  2. `human_dev_repaired` (58g/531t): `CVaR5` no worse than `v1.3`, mean bits non-inferior.
  3. All 69 `human_sealed_test` games remain 100% SEALED and UNTOUCHED.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    compute_lagged_neural_log_prior_ratios,
    extract_public_opp_move,
)

EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)

# Locked full-96g/fam zero-prior CVaR5-safe minimax regret parameters (exact from Gate B cache!)
LOCKED_MODELS: dict[str, tuple[str, dict[str, Any]]] = {
    "B1_linear_sp": (
        "sp",
        {
            "mode": "linear",
            "w0": [0.2933, 0.0, 0.0, 0.0, 0.0337, 0.0543, 0.0674, 0.1612, 0.3901],
            "w1": [0.3539, 0.0, 0.0, 0.0, 0.0077, 0.0, 0.0, 0.0, 0.6384],
        },
    ),
    "B0_static_sp": (
        "sp",
        {
            "mode": "static",
            "w": [0.31, 0.0, 0.0, 0.0, 0.0308, 0.0234, 0.097, 0.0188, 0.5201],
        },
    ),
    "B3_linear_sp_lv": (
        "sp_lv",
        {
            "mode": "linear",
            "w0": [0.2674, 0.0, 0.0, 0.0, 0.0, 0.0025, 0.0784, 0.0936, 0.3961, 0.162],
            "w1": [0.3543, 0.0, 0.0, 0.0, 0.0038, 0.0, 0.0, 0.0, 0.6419, 0.0],
        },
    ),
}


def _det_seed(tag: str, salt: int = 0) -> int:
    return (zlib.crc32(tag.encode("utf-8")) + int(salt) * 2654435761) & 0x7FFFFFFF


def _worker(args: tuple) -> list[tuple[str, list[dict[str, Any]]]]:
    gpu_id, weights_dir, n_prop, jobs = args
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()

    out_bundle: list[tuple[str, list[dict[str, Any]]]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:
            for pop, items in jobs:
                games_out: list[dict[str, Any]] = []
                for it in items:
                    g_turns: list[dict[str, Any]] = []
                    if pop == "macondo_brandnew_256g":
                        seed = int(it["seed"])
                        g = it["game"]
                        rng = np.random.default_rng(_det_seed(str(it["gid"]), 19))
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([int(g["start_seat"])], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        hist = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                        prev_v5_st: dict | None = None
                        for t in g["turns"]:
                            if bool(obs.game_over[0]):
                                break
                            lo = int(csr.move_offsets[0])
                            bt_b = obs.board_tiles[0].copy()
                            bb_b = obs.board_is_blank[0].copy()
                            mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                            if mi < lo:
                                break
                            ml = mi - lo
                            if int(t["mover"]) == 1:
                                prev_vec.copy_slot_from(vec, 0, 0)
                                sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                                pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                                last_sc = int(csr.score[mi])
                                lv_true = csr.leave_counts[mi].copy()
                                hist.push(pub, last_sc, sc_b, int(lv_true.sum()))
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                    if int(pub.move_type) == 0:
                                        rec = gb._eval_turn_multiunit(
                                            work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                            public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                            prev_v5_state=prev_v5_st, log_comb_cpu=log_comb_cpu,
                                            n_prop=n_prop, rng=rng, score_diff_before=sc_b,
                                        )
                                        if rec is not None:
                                            g_turns.append(rec)
                                    prev_v5_st = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hist, rng)
                            else:
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if g_turns:
                            games_out.append({"gid": str(it["gid"]), "turns": g_turns})
                    else:  # human_dev_repaired
                        gcg_path = Path(str(it))
                        headers, raw_turns = elb._clean_gcg_lines(gcg_path.read_text(encoding="utf-8", errors="replace"))
                        ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                        if not ok_rep or len(states) < 4:
                            continue
                        rng = np.random.default_rng(_det_seed(gcg_path.name, 31))
                        hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                        prev_v5s: list[dict | None] = [None, None]
                        bt_cur = np.zeros((15, 15), dtype=np.uint8)
                        bb_cur = np.zeros((15, 15), dtype=np.uint8)

                        def _find_next_rack(start_idx: int, want_seat: int) -> str:
                            for j in range(start_idx, len(states)):
                                if int(states[j]["seat"]) == want_seat:
                                    return str(states[j]["my_rack"])
                            return ""

                        for idx_s, st_tr in enumerate(states):
                            seat = int(st_tr["seat"])
                            opp_r = _find_next_rack(idx_s + 1, 1 - seat)
                            if not opp_r:
                                break
                            cgp = elb._cgp_from_board_racks(
                                bt_cur, bb_cur, str(st_tr["my_rack"]), opp_r,
                                int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]),
                            )
                            try:
                                vec.load_cgp(cgp, slot=0, turn_number=idx_s)
                            except Exception:
                                break
                            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            ml = int(st_tr["played_ml"])
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if ml < 0 or ml >= (hi - lo):
                                break
                            mi = lo + ml
                            bt_b = obs.board_tiles[0].copy()
                            prev_vec.copy_slot_from(vec, 0, 0)
                            sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            last_sc = int(csr.score[mi])
                            lv_true = csr.leave_counts[mi].copy()
                            hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                            if idx_s + 1 < len(states) and not bool(obs_a.game_over[0]):
                                if int(states[idx_s + 1]["seat"]) == 1 - seat:
                                    st_us = states[idx_s + 1]
                                    opp_r_after = _find_next_rack(idx_s + 2, seat)
                                    if opp_r_after:
                                        cgp_us = elb._cgp_from_board_racks(
                                            bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_after,
                                            int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                        )
                                        try:
                                            vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                            obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                            if int(obs_us.bag_size[0]) >= 1:
                                                if int(pub.move_type) == 0:
                                                    rec = gb._eval_turn_multiunit(
                                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                                        public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                                        prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                                        n_prop=n_prop, rng=rng, score_diff_before=sc_b,
                                                    )
                                                    if rec is not None:
                                                        g_turns.append(rec)
                                                prev_v5s[seat] = _update_v5_state(v5_pol, obs_us, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                                        except Exception:
                                            prev_v5s[seat] = None
                                    else:
                                        prev_v5s[seat] = None
                                else:
                                    prev_v5s[seat] = None
                        if g_turns:
                            games_out.append({"gid": gcg_path.name, "turns": g_turns})
                out_bundle.append((pop, games_out))
    finally:
        v5_pol.close()
        ctx.close()
    return out_bundle


def _collect_human_repaired_in_worker(
    gpu_id: int,
    weights_dir: str,
    n_prop: int,
    gcg_paths: list[str],
) -> list[dict[str, Any]]:
    """Exact repaired human_dev replay matching `r16_conditional_stacking_gate.py`."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    games_out: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:
            for gcg_s in gcg_paths:
                p_gcg = Path(gcg_s)
                rng = np.random.default_rng(_det_seed(p_gcg.name, 23))
                text = p_gcg.read_text(encoding="utf-8", errors="replace")
                lines = text.splitlines()
                turn_lines = [i for i, l in enumerate(lines) if l.startswith(">")]
                g_turns: list[dict[str, Any]] = []
                prev_v5_by_seat: dict[int, dict | None] = {0: None, 1: None}
                for ti in range(1, len(turn_lines)):
                    cur_idx = turn_lines[ti]
                    cur_line = lines[cur_idx]
                    parts = cur_line.split()
                    if len(parts) < 3:
                        continue
                    my_rack_str = parts[1]
                    prefix = "\n".join(lines[:cur_idx])
                    try:
                        payload = redact_gcg_to_public_payload(prefix, my_rack_str)
                        pub_st = reconstruct_public_state(payload, hist_len=int(v5_pol.model.config.hist_len))
                    except Exception:
                        continue
                    if pub_st.last_public_opp_move is None or pub_st.prev_opp_cgp is None:
                        continue
                    prev_line = lines[turn_lines[ti - 1]]
                    p_parts = prev_line.split()
                    if len(p_parts) < 3:
                        continue
                    opp_rack_before = rack_str_to_counts(p_parts[1])
                    pm = pub_st.last_public_opp_move
                    seat_opp = (ti - 1) & 1
                    vec.load_cgp(pub_st.current_cgp, slot=0, turn_number=pub_st.turn_number)
                    obs, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    prev_vec.load_cgp(pub_st.prev_opp_cgp, slot=0, turn_number=pub_st.prev_opp_turn_number)
                    prev_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    if int(obs.bag_size[0]) >= 1 and int(pm.move_type) == 0 and pm.placed_counts is not None:
                        lv_true = opp_rack_before.astype(np.int64) - pm.placed_counts.astype(np.int64)
                        if np.all(lv_true >= 0):
                            rec = gb._eval_turn_multiunit(
                                work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                public_move=pm, true_leave=lv_true.astype(np.uint8), q_pol=q_pol,
                                prev_v5_state=prev_v5_by_seat[seat_opp], log_comb_cpu=log_comb_cpu,
                                n_prop=n_prop, rng=rng, score_diff_before=int(pub_st.last_opp_spread_before),
                            )
                            if rec is not None:
                                g_turns.append(rec)
                    # Update lagged v5 state for opp seat
                    v5_p: dict = {}
                    v5_pol.infer(obs, prev_vec, pub_st.prev_opp_board_tiles, pm, int(pub_st.last_opp_score), pub_st.opp_hist_array, rng, out_params=v5_p)
                    if int(pm.move_type) == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                        eff_sc = float(v5_p.get("eff_scale", 1.0))
                        prev_v5_by_seat[seat_opp] = {
                            "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                            "f_logits": (v5_p["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                            "k_keep": int(v5_p["k_keep"]),
                            "eps": float(v5_p.get("eps", v5_pol.defensive_eps)),
                            "u_after": obs.unseen_counts[0].copy(),
                        }
                    else:
                        prev_v5_by_seat[seat_opp] = None
                if g_turns:
                    games_out.append({"gid": p_gcg.name, "turns": g_turns})
    finally:
        v5_pol.close()
        ctx.close()
    return games_out


def _alleten_sp_marginals(weights_dir: str, gpu_id: int) -> dict[str, Any]:
    """Exact ALLETEN Ply 22 (`U = 1,201`) marginals for locked `B1_linear_sp`, `B0_static_sp`, `B3_linear_sp_lv`, and `v1.3`."""
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)

    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(42)
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_p, \
             VecGameEnv(ctx, batch_size=512, num_threads=2) as work_vec:
            vec_a.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number)
            obs_20, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vec_p.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            v5_p20: dict = {}
            v5_pol.infer(obs_20, vec_p, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
            prev_v5 = {
                "pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0),
                "f_logits": (v5_p20["f_keep"].detach().cpu().float() * float(v5_p20["eff_scale"])).unsqueeze(0),
                "k_keep": int(v5_p20["k_keep"]),
                "u_after": obs_20.unseen_counts[0].copy(),
                "eps": float(v5_pol.defensive_eps),
            }

            vec_a.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number)
            obs_22, _ = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vec_p.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number)
            vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

            unseen = obs_22.unseen_counts[0].copy()
            bag_bef = int(pub_22.last_public_opp_move.bag_before)
            uniq_lvs = g2b._enumerate_multiset_leaves(unseen, 6)
            log_p0 = g2b._log_p0_leaves(uniq_lvs, unseen, 6)
            p0 = np.exp(log_p0); p0 /= p0.sum()
            U = uniq_lvs.shape[0]
            placed = pub_22.last_public_opp_move.placed_counts.astype(np.uint8)
            racks = uniq_lvs + placed[None, :]
            log_jac = g2b._log_rack_leave_jacobian(uniq_lvs, placed)
            log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb)

            lp_lgt = np.full((8, U), -1e9, dtype=np.float64)
            lp_sp = np.full((8, U), -1e9, dtype=np.float64)
            lp_lv_sp = np.full((8, U), -1e9, dtype=np.float64)
            for st in range(0, U, 512):
                en = min(st + 512, U); nu = en - st
                src = np.full((512,), -1, dtype=np.int32); src[:nu] = 0
                rp = np.zeros((512, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[st:en]
                oi, ci = work_vec.fork_set_mover_rack_csr(vec_p, src, rp, sort_by_equity=False, sort_moves=False)
                with torch.inference_mode():
                    _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(512, dtype=np.int32))
                q_wp = q_wp_t.cpu().numpy().astype(np.float64)
                q_sp = q_sp_t.cpu().numpy().astype(np.float64)
                offs = ci.move_offsets; mt_a = ci.move_type.astype(np.int64); lv_a = ci.leave_counts.astype(np.int64)
                for i in range(nu):
                    lo, hi = int(offs[i]), int(offs[i + 1])
                    ml = _match_placement_in_csr(ci, lo, hi, pub_22.last_public_opp_move)
                    seg_w = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
                    seg_l = np.log(seg_w / (1.0 - seg_w))
                    seg_s = q_sp[lo:hi]
                    bl = float(seg_l.max()); dl = seg_l - bl; adl = float(seg_l[ml]) - bl
                    lp_lgt[:, st + i] = gb.BETA_LGT * adl - np.log(np.sum(np.exp(np.clip(gb.BETA_LGT[:, None] * dl[None, :], -700.0, 0.0)), axis=1))
                    bs = float(seg_s.max()); ds = seg_s - bs; ads = float(seg_s[ml]) - bs
                    lp_sp[:, st + i] = gb.BETA_SP * ads - np.log(np.sum(np.exp(np.clip(gb.BETA_SP[:, None] * ds[None, :], -700.0, 0.0)), axis=1))
                    hv = mt_a[lo:hi] * gb._H28[0] + lv_a[lo:hi] @ gb._H28[1:]
                    _, inv = np.unique(hv, return_inverse=True)
                    nc = int(inv.max()) + 1; oc = int(inv[ml])
                    vm = np.full((nc,), -1e9); np.maximum.at(vm, inv, seg_s)
                    vmx = float(vm.max()); vd = vm - vmx; ovd = float(vm[oc]) - vmx
                    lp_lv_sp[:, st + i] = gb.BETA_SP * ovd - np.log(np.sum(np.exp(np.clip(gb.BETA_SP[:, None] * vd[None, :], -700.0, 0.0)), axis=1))

            base = log_p0 + log_jac + log_v5_lag
            def _norm_mat(lp_m):
                B = np.empty((8, U), dtype=np.float64)
                evs = np.empty((8,), dtype=np.float64)
                for k in range(8):
                    lk = base + lp_m[k]; evs[k] = float(_lse(lk, axis=0))
                    B[k] = np.exp(lk - evs[k])
                return B, evs
            B_lgt, ev_lgt = _norm_mat(lp_lgt)
            B_sp, _ = _norm_mat(lp_sp)
            B_lv, _ = _norm_mat(lp_lv_sp)
            B_lv_eq = B_lv.mean(axis=0)
            ev_lgt -= float(_lse(ev_lgt, axis=0))
            wm = np.exp(ev_lgt); wm /= wm.sum()
            p_v13 = (1.0 - EPS_V13) * (wm @ B_lgt) + EPS_V13 * p0

            eirstu = rack_str_to_counts("EIRSTU")
            ti = int(np.flatnonzero(np.all(uniq_lvs == eirstu[None, :], axis=1))[0])
            has_S = uniq_lvs[:, 19] > 0
            has_E = uniq_lvs[:, 5] > 0
            has_R = uniq_lvs[:, 18] > 0
            has_ERS = has_S & has_E & has_R

            def _summ(pr):
                pr = pr / pr.sum()
                return {
                    "P_S": round(100.0 * float(pr[has_S].sum()), 1),
                    "P_E": round(100.0 * float(pr[has_E].sum()), 1),
                    "P_ERS": round(100.0 * float(pr[has_ERS].sum()), 1),
                    "EIRSTU_pct": round(100.0 * float(pr[ti]), 2),
                    "EIRSTU_bits": round(math.log2(float(pr[ti] / p0[ti])), 3),
                }

            x = float(bag_bef) / 86.0
            out = {"v13_ctrl": _summ(p_v13)}
            for name, (basis, p) in LOCKED_MODELS.items():
                if basis == "sp":
                    Bm = np.vstack([p0[None, :], B_sp])
                else:
                    Bm = np.vstack([p0[None, :], B_sp, B_lv_eq[None, :]])
                if p["mode"] == "static":
                    w = np.asarray(p["w"], dtype=np.float64)
                else:
                    w = (1.0 - x) * np.asarray(p["w0"], dtype=np.float64) + x * np.asarray(p["w1"], dtype=np.float64)
                out[name] = _summ(w @ Bm)
            return out
    finally:
        v5_pol.close()
        ctx.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out-dir", default="runs/r16-gate-b-confirm")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    # Load 256 BRAND-NEW never-seen Macondo games (`512..768`)
    all_tr = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_new_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(all_tr) >= 768:
                break
    mac_new = all_tr[512:768]

    # Load 58 repaired human_dev games (STRICTLY excluding 69 human_sealed_test!)
    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    assert len(hum_sealed) == 69
    for p in hum_dev:
        assert Path(p).name not in hum_sealed

    print(f"Confirming locked zero-prior `B1_linear_sp` on {len(mac_new)} BRAND-NEW Macondo games (512..768) + {len(hum_dev)} human_dev (69 sealed UNTOUCHED)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    # Run BOTH Macondo (256 brand-new) and human_dev_repaired in ONE single 8-GPU pool!
    w_all = [
        (
            gpus[gi],
            args.weights_dir,
            int(args.n_prop),
            [("macondo_brandnew_256g", mac_new[gi::len(gpus)]), ("human_dev_repaired", hum_dev[gi::len(gpus)])],
        )
        for gi in range(len(gpus))
    ]
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        all_res = pool.map(_worker, w_all)
    mac_games: list[dict[str, Any]] = []
    hum_games: list[dict[str, Any]] = []
    for r in all_res:
        for pop, gs in r:
            if pop == "macondo_brandnew_256g":
                mac_games.extend(gs)
            else:
                hum_games.extend(gs)

    # 3. ALLETEN Ply 22 exact marginals
    alleten_m = _alleten_sp_marginals(args.weights_dir, gpus[0])

    rep: dict[str, Any] = {"locked_models": LOCKED_MODELS, "eval": {}, "alleten_marginals": alleten_m}
    for pname, games in [("macondo_brandnew_256g", mac_games), ("human_dev_repaired", hum_games)]:
        print(f"\n=== {pname} ({len(games)} games, {sum(len(g['turns']) for g in games)} turns) ===")
        rep["eval"][pname] = {}
        for filt in ("all", "le14", "ge15"):
            print(f"  [{filt}]")
            rep["eval"][pname][filt] = {}
            for mname, (basis, params) in LOCKED_MODELS.items():
                st = gb._paired_game_stats(games, basis, params, None, None, filt)
                rep["eval"][pname][filt][mname] = st
                print(f"    {mname:18s}: mean={st['mean']:+.4f} vs v1.3={st['base_mean']:+.4f} | delta={st['delta']:+.4f} ± {st['se']:.4f} {st['ci95']} | CVaR5={st['cvar5']:+.3f} (v1.3 {st['cvar5_base']:+.3f})")

    print("\n=== ALLETEN Ply 22 Exact Marginals (U=1,201) ===")
    for k, v in alleten_m.items():
        print(f"  {k:18s}: P(S)={v['P_S']:5.1f}%  P(E)={v['P_E']:5.1f}%  P(ERS)={v['P_ERS']:5.1f}%  EIRSTU={v['EIRSTU_pct']:4.2f}% ({v['EIRSTU_bits']:+.3f}b)")

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"\nSaved Gate B confirmation report to {out_dir / 'report.json'} ({rep['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
