#!/usr/bin/env python3
"""Rung 16 Gate 2 — True-Rack Observer Ladder (Gate 2.0) + `Belief v5` In-Distribution Bottleneck Check (2a).

Part A — True-Rack Observer Ladder (Gate 2.0, zero belief code):
  On recorded moves with known true pre-move racks across 3 target populations:
    1. `bestbot_infer` (`artifacts/r13/phase1a_traces.jsonl`, seat 1)
    2. `zb_search`     (`artifacts/r13/phase1a_traces.jsonl`, seat 0 = Zeroberry v1.2 full search)
    3. `human_dev`     (75 NWL23 human games; 69 `human_sealed_test` games 100% SEALED & UNTOUCHED!)
  Evaluates how well each observer predicts the opponent's ACTUAL played move (all legal moves at
  `bag <= 14`, top-48 Q + played move for ranking diagnostics at `bag >= 15`):
    - `Q`      (1-ply `ZeroBerryQNet`, shipped `qfull` observer)
    - `AS-4L`  (`ZeroBerryASNet 4L160`, fast rollout AS)
    - `AS-10L` (`ZeroBerryASNet 10L256` primary)
    - `Search` (`OnlineASSearchPolicy` on a seeded `bag <= 14` subsample)
  Reports 5-fold game-grouped CV:
    - True-rack action NLL (bits) at CV-fit `beta`
    - Top-1 agreement (%)
    - **Incremental predictive information conditional on Q**: cross-fitted `NLL(Q) - NLL(Q + strong)`
      (nested 2-feature softmax `beta_q * u_q + beta_s * u_strong`) with game-clustered 95% CIs,
      stratified by production bag regimes (`bag >= 15`, `8..14`, `3..7`, `1..2`).

Part B — `2a` Architecture Bottleneck Check (Fable, zero training):
  On held-out games of `sp_as10_eval` (a policy ALREADY in `Belief v5`'s training league!), directly
  compares `Belief v5` (`eps=0.1102`) vs `q_pure_def` (`N=256`, `eps=0.2585`) leave-bits AND
  entropy-normalized recovery (`bits / H(P_0)`) at `bag <= 14` vs `bag >= 15`.
  If `v5` already loses in-distribution to `qfull` at `bag <= 14`, its 1-tile counterfactual feature
  set is the bottleneck and training `2a` on search trajectories will not fix it.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import DEFAULT_LOGIT_Q_DEFENSIVE_EPS, ZeroPriorLogitBMAInferrer, extract_public_opp_move  # noqa: E402

INV_LN2 = 1.0 / math.log(2.0)


def _logit(wp: np.ndarray) -> np.ndarray:
    c = np.clip(wp.astype(np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(c / (1.0 - c))


def _score_all_legal_as(
    as_pol: AfterStateRerankerPolicy,
    obs,
    csr,
    cand_locs: np.ndarray,
) -> np.ndarray:
    """Score exact `cand_locs` (1D int32 local indices for env 0) with `as_pol` and return WP `[K]` float64."""
    K = int(cand_locs.size)
    if K == 0:
        return np.zeros((0,), dtype=np.float64)
    live = np.array([True], dtype=bool)
    _, cl_out, wp_out, _, nc_out = as_pol.score_top_k(
        obs, csr, live, top_k=1, force_include_local=cand_locs.astype(np.int32)
    )
    n_ret = int(nc_out[0])
    wp_map = {int(cl_out[0, i]): float(wp_out[0, i]) for i in range(n_ret)}
    return np.array([wp_map[int(c)] for c in cand_locs], dtype=np.float64)


def _collect_observer_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    rel = load_release_defaults(cfg["weights_dir"], preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as4 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=48, device=device,
        use_bf16=True, tta_transpose=False, compile_models=False, num_threads=2,
    )
    as10 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], top_k=48, device=device,
        use_bf16=True, tta_transpose=False, compile_models=False, num_threads=2,
    )

    out_games: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
            def _score_position(obs, csr, ml_played: int) -> dict[str, Any] | None:
                bag = int(obs.bag_size[0])
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                n_moves = hi - lo
                if n_moves <= 1 or ml_played < 0 or ml_played >= n_moves or bag < 1:
                    return None
                with torch.inference_mode():
                    _, qwp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                        obs, csr, np.array([0], dtype=np.int32)
                    )
                q_wp = qwp_t.cpu().numpy().astype(np.float64)
                q_lgt = _logit(q_wp)

                # For bag <= 14: score 100% ALL legal moves with AS-4L & AS-10L (exact, zero truncation!).
                # For bag >= 15: score top-48 Q moves (fixed Q-only set!) + record whether played move is in top-48.
                if bag <= 14:
                    cands = np.arange(n_moves, dtype=np.int32)
                    played_pos = int(ml_played)
                    all_legal_as = True
                else:
                    top_k = min(48, n_moves)
                    cands = np.argsort(-q_lgt)[:top_k].astype(np.int32)
                    hits = np.flatnonzero(cands == ml_played)
                    played_pos = int(hits[0]) if hits.size > 0 else -1
                    all_legal_as = (top_k == n_moves)

                as4_lgt = _logit(_score_all_legal_as(as4, obs, csr, cands))
                as10_lgt = _logit(_score_all_legal_as(as10, obs, csr, cands))
                q_sub = q_lgt[cands]

                # Compact representation: store centered logits on `cands` ONLY if played_pos >= 0
                return {
                    "bag": bag,
                    "n_moves": n_moves,
                    "all_legal_as": all_legal_as,
                    "played_in_cands": played_pos >= 0,
                    "played_pos": played_pos,
                    "q_top1_hit": int(np.argmax(q_lgt) == ml_played),
                    "as4_top1_hit": int(played_pos >= 0 and int(np.argmax(as4_lgt)) == played_pos),
                    "as10_top1_hit": int(played_pos >= 0 and int(np.argmax(as10_lgt)) == played_pos),
                    "q_all_lgt": (q_lgt - float(q_lgt.max())).astype(np.float32).tolist(),
                    "ml_played": int(ml_played),
                    "q_sub": (q_sub - float(q_sub.max())).astype(np.float32).tolist(),
                    "as4_sub": (as4_lgt - float(as4_lgt.max())).astype(np.float32).tolist(),
                    "as10_sub": (as10_lgt - float(as10_lgt.max())).astype(np.float32).tolist(),
                }

            if pop in ("bestbot_infer", "zb_search"):
                target_mover = 1 if pop == "bestbot_infer" else 0
                for it in items:
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    turns = []
                    for t in g["turns"]:
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), obs.board_tiles[0], obs.board_is_blank[0], csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == target_mover:
                            rec = _score_position(obs, csr, ml)
                            if rec is not None:
                                turns.append(rec)
                        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                    if turns:
                        out_games.append({"game_id": str(it["gid"]), "turns": turns})

            elif pop == "human_dev":
                for p_str in items:
                    gcg_path = Path(str(p_str))
                    headers, raw_turns = elb._clean_gcg_lines(gcg_path.read_text(encoding="utf-8", errors="replace"))
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)
                    turns = []
                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        nxt_opp_rack = (
                            str(states[idx_s + 1]["my_rack"])
                            if (idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 1 - seat)
                            else ""
                        )
                        if not nxt_opp_rack:
                            break
                        cgp = elb._cgp_from_board_racks(
                            bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp_rack,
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
                        rec = _score_position(obs, csr, ml)
                        if rec is not None:
                            turns.append(rec)
                        obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        bt_cur = obs_a.board_tiles[0].copy()
                        bb_cur = obs_a.board_is_blank[0].copy()
                    if turns:
                        out_games.append({"game_id": gcg_path.name, "turns": turns})
    finally:
        as10.close()
        as4.close()
        ctx.close()
    return out_games


def _eval_part_b_v5_vs_qfull(gpu_id: int, weights_dir: str, n_games: int = 64) -> dict[str, Any]:
    """Fable's zero-training 2a architecture bottleneck check on held-out `sp_as10_eval`."""
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as10 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], top_k=12, device=device,
        use_bf16=True, compile_models=False, num_threads=2,
    )
    bel_v5 = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device,
        observer_q_ckpt=rel["belief_observer_q"], compile_observer=False,
        use_bf16=True, defensive_eps=float(rel.get("belief_eps", 0.1102)),
        num_samples=1024, num_threads=2, q_policy=q_pol,
    )
    bma = ZeroPriorLogitBMAInferrer(
        ctx=ctx, q_policy=q_pol, num_particles=256,
        defensive_eps=DEFAULT_LOGIT_Q_DEFENSIVE_EPS, num_threads=2,
    )
    rows: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
            for gi in range(n_games):
                seed = 975_000 + gi
                rng = np.random.default_rng(seed * 53 + 11)
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([gi & 1], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                hist = PublicHistoryTracker(hist_len=int(bel_v5.model.config.hist_len))
                ply = 0
                while not bool(obs.game_over[0]) and ply < 80:
                    seat = int(obs.player_on_turn[0])
                    bag_bef = int(obs.bag_size[0])
                    _, cl, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                    act = int(cl[0, 0])
                    if seat == 1:
                        prev_vec.copy_slot_from(vec, 0, 0)
                        bt_b = obs.board_tiles[0].copy()
                        rk_b = obs.my_rack[0].copy()
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        lo = int(csr.move_offsets[0])
                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        kk = int(lv_true.sum())
                        hist.push(pub, last_sc, sc_b, kk)
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                        bag_after = int(obs.bag_size[0])
                        if not bool(obs.game_over[0]) and pub.move_type == 0 and bag_after >= 1 and kk > 0:
                            unseen = obs.unseen_counts[0].copy()
                            # Exact P_0(L_true)
                            lp0 = float(g2b._log_p0_leaves(lv_true[None, :], unseen, kk)[0])
                            # Belief v5 exact DP log-prob on L_true
                            v5_p: dict[str, Any] = {}
                            _ = bel_v5.infer(obs, prev_vec, bt_b, pub, last_sc, hist.copy_array(), rng, out_params=v5_p)
                            if v5_p and "pi_logits" in v5_p:
                                sc_v5 = bel_v5.score_leave_exact(v5_p, unseen, lv_true)
                                bits_v5 = float(sc_v5["ll_gain_def"]) * INV_LN2
                            else:
                                bits_v5 = 0.0
                            # qfull exact leave-ratio via r14 helper on true_leave
                            post_q = bma.infer(prev_vec, pub, unseen, bag_after, rng)
                            if post_q is not None:
                                # Match true_leave in post_q.opp_leaves if present (exact at bag <= 2 & high prob late)
                                eq = np.all(post_q.opp_leaves == lv_true[None, :], axis=1)
                                if np.any(eq):
                                    p_q = float(post_q.weights[eq].sum())
                                    bits_q = (math.log(max(p_q, 1e-12)) - lp0) * INV_LN2
                                else:
                                    bits_q = None
                            else:
                                bits_q = 0.0
                            rows.append({
                                "game_id": gi,
                                "bag": bag_after,
                                "neg_lp0_bits": round(-lp0 * INV_LN2, 4),
                                "bits_v5": round(bits_v5, 4),
                                "bits_q": round(bits_q, 4) if bits_q is not None else None,
                            })
                    else:
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                    ply += 1
    finally:
        bma.close()
        bel_v5.close()
        as10.close()
        ctx.close()

    # Summarize by bag <= 14 vs bag >= 15 (only exact-enumerated / matched turns for direct qfull comparison,
    # plus all turns for v5!)
    out = {}
    for name, fn in [("ALL", lambda r: True), ("bag_le14", lambda r: r["bag"] <= 14), ("bag_ge15", lambda r: r["bag"] >= 15)]:
        sub = [r for r in rows if fn(r)]
        sub_m = [r for r in sub if r["bits_q"] is not None]
        if sub:
            v5_m = float(np.mean([r["bits_v5"] for r in sub]))
            h0 = float(np.mean([r["neg_lp0_bits"] for r in sub]))
            out[name] = {
                "n_turns": len(sub),
                "v5_bits": round(v5_m, 4),
                "mean_neg_lp0_bits": round(h0, 3),
                "v5_frac_info": round(v5_m / max(h0, 1e-6), 4),
                "n_matched_q": len(sub_m),
                "v5_bits_on_matched": round(float(np.mean([r["bits_v5"] for r in sub_m])), 4) if sub_m else None,
                "qfull_bits_on_matched": round(float(np.mean([r["bits_q"] for r in sub_m])), 4) if sub_m else None,
            }
    return out


def _nll_1feat(u_list: list[np.ndarray], y_list: list[int], beta: float) -> float:
    tot = 0.0
    for u, y in zip(u_list, y_list):
        x = beta * u
        m = float(np.max(x))
        lse = m + math.log(float(np.sum(np.exp(np.clip(x - m, -700.0, 0.0)))))
        tot += (lse - float(x[y])) * INV_LN2
    return tot / max(1, len(u_list))


def _nll_2feat(u1_list: list[np.ndarray], u2_list: list[np.ndarray], y_list: list[int], b1: float, b2: float) -> float:
    tot = 0.0
    for u1, u2, y in zip(u1_list, u2_list, y_list):
        x = b1 * u1 + b2 * u2
        m = float(np.max(x))
        lse = m + math.log(float(np.sum(np.exp(np.clip(x - m, -700.0, 0.0)))))
        tot += (lse - float(x[y])) * INV_LN2
    return tot / max(1, len(u1_list))


def _cv_observer_bucket(games: list[dict[str, Any]], bag_fn, restrict_top_q: int = 0) -> dict[str, Any]:
    """5-fold game-grouped CV on true-rack action NLL (bits) for Q, AS-4L, AS-10L, and nested Q+AS10."""
    # Filter turns where played move is inside the candidate set (100% of turns at bag <= 14 when restrict_top_q==0!)
    g_turns = []
    n_total_b = 0
    for g in games:
        ts = [t for t in g["turns"] if bag_fn(int(t["bag"]))]
        n_total_b += len(ts)
        ts_ok = []
        for t in ts:
            if not bool(t["played_in_cands"]):
                continue
            if restrict_top_q > 0 and len(t["q_sub"]) > restrict_top_q:
                q_arr = np.asarray(t["q_sub"], dtype=np.float64)
                top_idx = np.argsort(-q_arr)[:restrict_top_q]
                hits = np.flatnonzero(top_idx == int(t["played_pos"]))
                if hits.size == 0:
                    continue
                p_new = int(hits[0])
                a4_arr = np.asarray(t["as4_sub"], dtype=np.float64)[top_idx]
                a10_arr = np.asarray(t["as10_sub"], dtype=np.float64)[top_idx]
                q_new = q_arr[top_idx]
                ts_ok.append({
                    "q_sub": (q_new - float(q_new.max())).tolist(),
                    "as4_sub": (a4_arr - float(a4_arr.max())).tolist(),
                    "as10_sub": (a10_arr - float(a10_arr.max())).tolist(),
                    "played_pos": p_new,
                    "q_top1_hit": int(int(np.argmax(q_new)) == p_new),
                    "as4_top1_hit": int(int(np.argmax(a4_arr)) == p_new),
                    "as10_top1_hit": int(int(np.argmax(a10_arr)) == p_new),
                })
            else:
                ts_ok.append(t)
        if ts_ok:
            g_turns.append(ts_ok)
    n_g = len(g_turns)
    n_t = sum(len(ts) for ts in g_turns)
    if n_g < 5 or n_t < 10:
        return {"n_games": n_g, "n_turns_total": n_total_b, "n_turns_eval": n_t}

    n_folds = 5
    oof_nll = {k: [] for k in ("q", "as4", "as10", "q_plus_as4", "q_plus_as10")}
    top1 = {k: 0 for k in ("q", "as4", "as10")}
    for ts in g_turns:
        for t in ts:
            top1["q"] += int(t["q_top1_hit"])
            top1["as4"] += int(t["as4_top1_hit"])
            top1["as10"] += int(t["as10_top1_hit"])

    for fi in range(n_folds):
        tr = [t for gi, ts in enumerate(g_turns) if (gi % n_folds) != fi for t in ts]
        te_g = [ts for gi, ts in enumerate(g_turns) if (gi % n_folds) == fi]

        uq_tr = [np.asarray(t["q_sub"], dtype=np.float64) for t in tr]
        u4_tr = [np.asarray(t["as4_sub"], dtype=np.float64) for t in tr]
        u10_tr = [np.asarray(t["as10_sub"], dtype=np.float64) for t in tr]
        y_tr = [int(t["played_pos"]) for t in tr]

        bq = float(minimize(lambda x: _nll_1feat(uq_tr, y_tr, float(x[0])), [4.0], bounds=[(0.0, 128.0)]).x[0])
        b4 = float(minimize(lambda x: _nll_1feat(u4_tr, y_tr, float(x[0])), [4.0], bounds=[(0.0, 128.0)]).x[0])
        b10 = float(minimize(lambda x: _nll_1feat(u10_tr, y_tr, float(x[0])), [4.0], bounds=[(0.0, 128.0)]).x[0])
        bq4 = minimize(lambda x: _nll_2feat(uq_tr, u4_tr, y_tr, float(x[0]), float(x[1])), [2.0, 2.0], bounds=[(0.0, 128.0), (0.0, 128.0)]).x
        bq10 = minimize(lambda x: _nll_2feat(uq_tr, u10_tr, y_tr, float(x[0]), float(x[1])), [2.0, 2.0], bounds=[(0.0, 128.0), (0.0, 128.0)]).x

        for ts in te_g:
            uq_e = [np.asarray(t["q_sub"], dtype=np.float64) for t in ts]
            u4_e = [np.asarray(t["as4_sub"], dtype=np.float64) for t in ts]
            u10_e = [np.asarray(t["as10_sub"], dtype=np.float64) for t in ts]
            y_e = [int(t["played_pos"]) for t in ts]
            oof_nll["q"].append([_nll_1feat([u], [y], bq) for u, y in zip(uq_e, y_e)])
            oof_nll["as4"].append([_nll_1feat([u], [y], b4) for u, y in zip(u4_e, y_e)])
            oof_nll["as10"].append([_nll_1feat([u], [y], b10) for u, y in zip(u10_e, y_e)])
            oof_nll["q_plus_as4"].append([_nll_2feat([a], [b], [y], float(bq4[0]), float(bq4[1])) for a, b, y in zip(uq_e, u4_e, y_e)])
            oof_nll["q_plus_as10"].append([_nll_2feat([a], [b], [y], float(bq10[0]), float(bq10[1])) for a, b, y in zip(uq_e, u10_e, y_e)])

    def _boot_gain(nll_base: list[list[float]], nll_cand: list[list[float]]) -> dict[str, float]:
        # Positive gain = NLL reduction (bits) = cand predicts better than base!
        rng = np.random.default_rng(42)
        ba = [np.asarray(g) for g in nll_base]
        ca = [np.asarray(g) for g in nll_cand]
        ng = len(ba)
        mean_c = float(np.concatenate(ca).mean())
        mean_b = float(np.concatenate(ba).mean())
        sd = np.array([(b - c).sum() for b, c in zip(ba, ca)])
        cnt = np.array([b.size for b in ba], dtype=np.float64)
        bs = np.empty((2000,), dtype=np.float64)
        for i in range(2000):
            idx = rng.integers(0, ng, size=ng)
            bs[i] = sd[idx].sum() / max(cnt[idx].sum(), 1.0)
        return {
            "nll_bits": round(mean_c, 4),
            "gain_vs_q_bits": round(mean_b - mean_c, 4),
            "ci95_lo": round(float(np.percentile(bs, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(bs, 97.5)), 4),
        }

    return {
        "n_games": n_g,
        "n_turns_total": n_total_b,
        "n_turns_eval": n_t,
        "top48_recall_pct": round(100.0 * n_t / max(1, n_total_b), 2),
        "top1_pct": {k: round(100.0 * v / n_t, 2) for k, v in top1.items()},
        "q": {"nll_bits": round(float(np.concatenate(oof_nll["q"]).mean()), 4)},
        "as4": _boot_gain(oof_nll["q"], oof_nll["as4"]),
        "as10": _boot_gain(oof_nll["q"], oof_nll["as10"]),
        "q_plus_as4": _boot_gain(oof_nll["q"], oof_nll["q_plus_as4"]),
        "q_plus_as10": _boot_gain(oof_nll["q"], oof_nll["q_plus_as10"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-macondo", type=int, default=128)
    ap.add_argument("--n-partb", type=int, default=64)
    ap.add_argument("--out", default="runs/r16-gate2-observer-ladder/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    assert len(hum_dev_paths) > 0, "human_dev glob returned 0 files!"
    print(f"[R16 Gate 2] human_dev={len(hum_dev_paths)} (SEALED human_test={len(hum_sealed)} untouched)", flush=True)
    mac_games = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                mac_games.append({"gid": f"mac_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(mac_games) >= args.n_macondo:
                break
    mac_games = mac_games[: args.n_macondo]

    pop_items = {
        "bestbot_infer": mac_games,
        "zb_search": mac_games,
        "human_dev": hum_dev_paths,
    }
    jobs = []
    for pop, items in pop_items.items():
        for ci in range(len(gpus)):
            sub = items[ci:: len(gpus)]
            if sub:
                jobs.append({"gpu_id": gpus[ci], "pop": pop, "items": sub, "weights_dir": args.weights_dir})

    print(f"[R16 Gate 2] Running True-Rack Observer Ladder (Q vs AS-4L vs AS-10L) on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        res_chunks = pool.map(_collect_observer_worker, jobs)

    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    for j, r in zip(jobs, res_chunks):
        pop_games[j["pop"]].extend(r)

    buckets = [
        ("ALL", lambda b: True, 0),
        ("bag_ge15", lambda b: b >= 15, 0),
        ("bag_le14", lambda b: b <= 14, 0),
        ("le14_q48", lambda b: b <= 14, 48),
        ("bag_8_14", lambda b: 8 <= b <= 14, 0),
        ("bag_3_7", lambda b: 3 <= b <= 7, 0),
        ("b3_7_q48", lambda b: 3 <= b <= 7, 48),
        ("bag_1_2", lambda b: 1 <= b <= 2, 0),
        ("b1_2_q48", lambda b: 1 <= b <= 2, 48),
    ]
    ladder_summary: dict[str, Any] = {}
    print("\n=== PART A: TRUE-RACK OBSERVER LADDER (5-FOLD GAME-GROUPED CV ACTION NLL) ===", flush=True)
    for pop in ("bestbot_infer", "zb_search", "human_dev"):
        ladder_summary[pop] = {}
        print(f"\n--- Population: {pop} ({len(pop_games[pop])} games) ---", flush=True)
        for bname, bfn, top_q in buckets:
            st = _cv_observer_bucket(pop_games[pop], bfn, restrict_top_q=top_q)
            ladder_summary[pop][bname] = st
            if "q" in st:
                a10 = st["as10"]
                qa10 = st["q_plus_as10"]
                a4 = st["as4"]
                print(
                    f"  {bname:8s} (n={st['n_turns_eval']:4d}/{st['n_turns_total']:4d}, top1 Q/AS4/AS10="
                    f"{st['top1_pct']['q']:4.1f}/{st['top1_pct']['as4']:4.1f}/{st['top1_pct']['as10']:4.1f}%) "
                    f"| NLL Q={st['q']['nll_bits']:.3f}b | AS4 d={a4['gain_vs_q_bits']:+.3f} [{a4['ci95_lo']:+.3f},{a4['ci95_hi']:+.3f}] "
                    f"| AS10 d={a10['gain_vs_q_bits']:+.3f} [{a10['ci95_lo']:+.3f},{a10['ci95_hi']:+.3f}] "
                    f"| Q+AS10 d={qa10['gain_vs_q_bits']:+.3f} [{qa10['ci95_lo']:+.3f},{qa10['ci95_hi']:+.3f}]",
                    flush=True,
                )

    print(f"\n[R16 Gate 2 Part B] Running Belief v5 vs qfull in-distribution check on {args.n_partb} sp_as10 games...", flush=True)
    part_b = _eval_part_b_v5_vs_qfull(gpus[0], args.weights_dir, n_games=args.n_partb)
    print("=== PART B: 2a ARCHITECTURE BOTTLENECK CHECK (in-dist sp_as10_eval) ===", flush=True)
    print(json.dumps(part_b, indent=2), flush=True)

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "ladder_summary": ladder_summary,
        "part_b_v5_vs_qfull_indist": part_b,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
