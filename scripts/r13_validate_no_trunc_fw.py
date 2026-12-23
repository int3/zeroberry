#!/usr/bin/env python3
"""Controlled 4-Arm Bank A + Bank B Validation of `late_eg_no_trunc_fw` (Fable + Astra 6.3).

Compares 4 rotated, explicitly warmed arms on identical VAL slices (`offset 80000`, zero TEST touch):
  1. `v12_current`    (`late_eg_retry=False, late_eg_no_trunc_fw=False`)
  2. `retry_only`     (`late_eg_retry=True,  late_eg_no_trunc_fw=False`)
  3. `no_trunc_only`  (`late_eg_retry=False, late_eg_no_trunc_fw=True`)
  4. `retry_no_trunc` (`late_eg_retry=True,  late_eg_no_trunc_fw=True`)

Bank A (`bag 1-2`, 210 non-decided turns: 103 fresh unsampled split + 107 regression):
  - Clean `2M`-budget (`retry=True, no_trunc_fw=True, bnb=False`) reference on all disagreeing turns.
  - Reports BOTH strictly ply-0-exact turns (zero ref fallbacks -> exact game-theoretic ground truth)
    AND all disagreeing turns (including hard truncated turns like pair=80508/80244), plus exact
    proven vs unproven retry world telemetry and paired wall-clock latency (`mean / p50 / p95`).

Bank B (`bag 3..14`, 128 fresh roots = 16,384 worlds at `8k`):
  - Clean `256k`-budget (`retry=True, no_trunc_fw=True, late_max_plies=20`) reference.
  - Reports world WDL flip %, MAE, diff error, signed bias (`arm_wp - ref_wp`), and paired latency
    deltas vs both `v12_current` and `retry_only`.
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
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

ARM_NAMES = ("v12_current", "retry_only", "no_trunc_only", "retry_no_trunc")
ARM_FLAGS = {
    "v12_current": {"late_eg_retry": False, "late_eg_no_trunc_fw": False},
    "retry_only": {"late_eg_retry": True, "late_eg_no_trunc_fw": False},
    "no_trunc_only": {"late_eg_retry": False, "late_eg_no_trunc_fw": True},
    "retry_no_trunc": {"late_eg_retry": True, "late_eg_no_trunc_fw": True},
}


def _dseed(tag: str, seed: int, start_seat: int, ply: int, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}:{extra}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _sample_leaves(opp_post, n_w: int, rng: np.random.Generator):
    if opp_post is None or opp_post.weights.size == 0:
        return None, None
    n_p = int(opp_post.opp_leaves.shape[0])
    idx = rng.permutation(n_p)[:n_w] if n_w <= n_p else rng.choice(n_p, size=n_w, replace=True)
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
        eg_movegen_budget=256_000,
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8_000)),
        late_eg_retry=bool(spec.get("late_eg_retry", False)),
        late_eg_no_trunc_fw=bool(spec.get("late_eg_no_trunc_fw", False)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32_000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32_000)),
        bag12_branch_and_bound=bool(spec.get("search_bag12_bnb", True)),
        num_threads=num_threads,
    )


def _reset_eg_counters(sr: OnlineASSearchPolicy) -> None:
    sr.bag1_exact_worlds = sr.bag1_fallback_worlds = sr.bag1_retry_exact_worlds = 0
    sr.bag1_proven_worlds = sr.bag1_unproven_worlds = 0
    sr.bag1_retry_proven_worlds = sr.bag1_retry_unproven_worlds = 0
    sr.bag2_exact_worlds = sr.bag2_fallback_worlds = sr.bag2_retry_exact_worlds = 0
    sr.bag2_proven_worlds = sr.bag2_unproven_worlds = 0
    sr.bag2_retry_proven_worlds = sr.bag2_retry_unproven_worlds = 0


def _replay_to_ply(vec: VecGameEnv, pv0: VecGameEnv, g: dict[str, Any], seed: int, target_ply: int, hist_len: int):
    start_seat = int(g["start_seat"])
    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    ht = PublicHistoryTracker(hist_len=hist_len)
    has_prev = False; last_pub = None; last_board = None; last_sc = 0; last_sp_bef = 0
    for t in g["turns"]:
        ply = int(t["ply"]); lo = int(csr.move_offsets[0])
        board_before = obs.board_tiles[0].copy()
        blank_before = obs.board_is_blank[0].copy()
        if ply == target_ply:
            return obs, csr, has_prev, last_pub, last_board, last_sc, ht.copy_array(), t
        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
        ml = mi - lo
        if int(t["mover"]) == 1:
            pv0.copy_slot_from(vec, 0, 0)
            last_board = board_before.copy()
            last_pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
            last_sc = int(csr.score[mi])
            last_sp_bef = int(obs.my_score[0]) - int(obs.opp_score[0])
            has_prev = True
        obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
        if int(t["mover"]) == 1 and last_pub is not None and not bool(obs.game_over[0]):
            mt_o = int(last_pub.move_type); opp_rs_o = int(obs.opp_rack_size[0])
            if mt_o == 0:
                kk_o = max(0, opp_rs_o - min(int(last_pub.bag_before), int(last_pub.tiles_played)))
            elif mt_o == 1:
                kk_o = max(0, 7 - int(last_pub.tiles_played))
            else:
                kk_o = opp_rs_o
            ht.push(last_pub, last_sc, last_sp_bef, kk_o)
    return None


def _worker(wid: int, gpu_id: int, weights_dir: str, ref_budget_a: int, task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
            use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
            max_bag=86, min_bag=1, num_threads=2, q_policy=as_pol.proposal_policy,
        )
        srs = {
            name: OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, flags), rollout_as_policy=ro_pol)
            for name, flags in ARM_FLAGS.items()
        }
        sr_ref_a = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {
                "late_eg_retry": True, "late_eg_no_trunc_fw": True, "search_bag12_bnb": False,
                "search_bag1_eg_movegen_budget": int(ref_budget_a),
                "search_bag2_eg_movegen_budget": int(ref_budget_a),
            }),
            rollout_as_policy=ro_pol,
        )
        sr_ref_b = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(rel, 2, {
                "late_eg_retry": True, "late_eg_no_trunc_fw": True,
                "search_late_eg_movegen_budget": 256_000, "search_late_max_plies": 20,
            }),
            rollout_as_policy=ro_pol,
        )
        # Explicit worker warmup before timing any arm
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as wv:
            wv.reset_paired(np.array([100001], dtype=np.uint64), np.array([0], dtype=np.int32))
            w_obs, w_csr = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            _ = as_pol.score_top_k(w_obs, w_csr, np.array([True], dtype=np.bool_), top_k=4)
            _ = ro_pol.score_top_k(w_obs, w_csr, np.array([True], dtype=np.bool_), top_k=4)
            torch.cuda.synchronize(device)

        live1 = np.array([True], dtype=np.bool_)
        hl = int(belief_pol.model.config.hist_len)
        item_idx = 0
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
                while True:
                    it = task_q.get()
                    if it is None:
                        break
                    kind = it["kind"]
                    pair_idx = int(it["pair_idx"]); seed = int(it["seed"])
                    g_idx = int(it["g_idx"]); ply = int(it["ply"]); g = it["game"]
                    start_seat = int(g["start_seat"])
                    st = _replay_to_ply(vec, pv0, g, seed, ply, hl)
                    if st is None:
                        continue
                    obs, csr, has_prev, last_pub, last_board, last_sc, hist_arr, turn_rec = st
                    bag = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    rm = int(obs.player_on_turn[0])
                    opp_post = None
                    if has_prev and last_pub is not None and last_board is not None:
                        inf_s = _dseed("r13_nt_bel", seed, start_seat, ply)
                        opp_post = belief_pol.infer(obs, pv0, last_board, last_pub, last_sc, hist_arr, np.random.default_rng(inf_s))

                    rot = (wid + item_idx) % len(ARM_NAMES)
                    arm_order = ARM_NAMES[rot:] + ARM_NAMES[:rot]
                    item_idx += 1

                    if kind == "bank_a":
                        n_moves = hi - lo
                        pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                        f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                        _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_moves, force_include_local=f_inc)
                        nc = int(nc2[0])
                        c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
                        if float(c_wp[0]) >= 0.99 or float(c_wp[0]) <= 0.01:
                            continue
                        m_cap = min(48 if bag == 1 else 28, nc)
                        keep = np.arange(m_cap, dtype=np.int64)
                        if f_inc is not None:
                            fpos = [i for i in range(nc) if int(c_loc[i]) == int(f_inc[0]) and i >= m_cap]
                            if fpos:
                                keep = np.concatenate([keep, np.asarray(fpos, dtype=np.int64)])
                        cl_k, cw_k, cs_k = c_loc[keep], c_wp[keep], c_sp[keep]

                        arm_picks: dict[str, int] = {}
                        arm_ms: dict[str, float] = {}
                        arm_stats: dict[str, dict[str, int]] = {}
                        for aname in arm_order:
                            sr = srs[aname]
                            _reset_eg_counters(sr)
                            torch.cuda.synchronize(device)
                            t0 = time.perf_counter()
                            if bag == 1:
                                pk = sr._solve_bag1_exact(vec, obs, rm, cl_k, cw_k, cs_k, opp_posterior=opp_post)
                            else:
                                pk = sr._solve_bag2_exact(vec, obs, csr, rm, cl_k, cw_k, cs_k, opp_posterior=opp_post)
                            torch.cuda.synchronize(device)
                            arm_ms[aname] = round((time.perf_counter() - t0) * 1000.0, 2)
                            arm_picks[aname] = int(pk)
                            arm_stats[aname] = {
                                "exact_ply0": int(sr.bag1_exact_worlds if bag == 1 else sr.bag2_exact_worlds),
                                "fallback_ply0": int(sr.bag1_fallback_worlds if bag == 1 else sr.bag2_fallback_worlds),
                                "retry_exact": int(sr.bag1_retry_exact_worlds if bag == 1 else sr.bag2_retry_exact_worlds),
                                "proven_total": int(sr.bag1_proven_worlds if bag == 1 else sr.bag2_proven_worlds),
                                "unproven_total": int(sr.bag1_unproven_worlds if bag == 1 else sr.bag2_unproven_worlds),
                                "retry_proven": int(sr.bag1_retry_proven_worlds if bag == 1 else sr.bag2_retry_proven_worlds),
                                "retry_unproven": int(sr.bag1_retry_unproven_worlds if bag == 1 else sr.bag2_retry_unproven_worlds),
                            }

                        all_ply0_exact = (arm_stats["v12_current"]["fallback_ply0"] == 0)
                        parity_ok = (len(set(arm_picks.values())) == 1) if all_ply0_exact else True

                        uniq_picks = sorted(set(arm_picks.values()))
                        ref_eval = None
                        if len(uniq_picks) >= 2:
                            _reset_eg_counters(sr_ref_a)
                            u_arr = np.asarray(uniq_picks, dtype=np.int32)
                            p0 = np.full((len(uniq_picks),), 0.5, dtype=np.float32)
                            s0 = np.zeros((len(uniq_picks),), dtype=np.float32)
                            o_ref: dict[str, Any] = {}
                            if bag == 1:
                                sr_ref_a._solve_bag1_exact(vec, obs, rm, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_ref)
                            else:
                                sr_ref_a._solve_bag2_exact(vec, obs, csr, rm, u_arr, p0, s0, opp_posterior=opp_post, out_exact_wp=o_ref)
                            fb_ref = int(sr_ref_a.bag1_fallback_worlds if bag == 1 else sr_ref_a.bag2_fallback_worlds)
                            unp_ref = int(sr_ref_a.bag1_unproven_worlds if bag == 1 else sr_ref_a.bag2_unproven_worlds)
                            tot_ref = int((sr_ref_a.bag1_exact_worlds + sr_ref_a.bag1_fallback_worlds) if bag == 1 else (sr_ref_a.bag2_exact_worlds + sr_ref_a.bag2_fallback_worlds))
                            prov_ref = int(sr_ref_a.bag1_proven_worlds if bag == 1 else sr_ref_a.bag2_proven_worlds)
                            wp_map = {int(u_arr[i]): float(o_ref["exact_wp"][i]) for i in range(len(uniq_picks))}
                            best_wp = max(wp_map.values())
                            ref_eval = {
                                "ref_all_ply0_exact": (fb_ref == 0 and unp_ref == 0),
                                "ref_all_proven": (unp_ref == 0 and prov_ref == tot_ref),
                                "ref_fallback_ply0": fb_ref,
                                "ref_unproven": unp_ref,
                                "regret_bps": {k: round((best_wp - wp_map[v]) * 1e4, 2) for k, v in arm_picks.items()},
                                "wp_by_arm": {k: round(wp_map[v], 6) for k, v in arm_picks.items()},
                            }
                        res_q.put({
                            "kind": "bank_a", "pair_idx": pair_idx, "g_idx": g_idx, "ply": ply, "bag": bag,
                            "split_tag": it["split_tag"], "all_ply0_exact": all_ply0_exact, "parity_ok": parity_ok,
                            "disagree": len(uniq_picks) >= 2, "arm_ms": arm_ms, "arm_stats": arm_stats, "ref_eval": ref_eval,
                        })

                    elif kind == "bank_b":
                        scands = turn_rec.get("zb_searched_cands") or []
                        if len(scands) < 2:
                            continue
                        c0 = siu_move_to_csr_idx(scands[0][0], obs.board_tiles[0], obs.board_is_blank[0], csr, 0) - lo
                        c1 = siu_move_to_csr_idx(scands[1][0], obs.board_tiles[0], obs.board_is_blank[0], csr, 0) - lo
                        cands = np.array([c0, c1], dtype=np.int32)
                        rng_b = np.random.default_rng(_dseed("r13_vb_w", seed, start_seat, ply))
                        seeds_b = rng_b.integers(1, (1 << 63) - 1, size=64, dtype=np.uint64)
                        lv_b, ex_b = _sample_leaves(opp_post, 64, rng_b)

                        w_arms: dict[str, np.ndarray] = {}
                        ms_arms: dict[str, float] = {}
                        for aname in arm_order:
                            sr = srs[aname]
                            torch.cuda.synchronize(device)
                            t0 = time.perf_counter()
                            w_arms[aname] = sr._eval_worlds_for_cands(
                                vec, rm, bag, cands, seeds_b,
                                leaf_mode_override="", use_spread=False,
                                world_opp_leaves=lv_b, world_opp_exch=ex_b, parent_obs=obs, parent_csr=csr,
                            )
                            torch.cuda.synchronize(device)
                            ms_arms[aname] = round((time.perf_counter() - t0) * 1000.0, 2)

                        w_ref = sr_ref_b._eval_worlds_for_cands(
                            vec, rm, bag, cands, seeds_b,
                            leaf_mode_override="", use_spread=False,
                            world_opp_leaves=lv_b, world_opp_exch=ex_b, parent_obs=obs, parent_csr=csr,
                        )
                        flips = {a: int(np.sum(np.abs(w_arms[a] - w_ref) > 0.25)) for a in ARM_NAMES}
                        mae_bps = {a: round(float(np.mean(np.abs(w_arms[a] - w_ref))) * 1e4, 2) for a in ARM_NAMES}
                        bias_bps = {a: round(float(np.mean(w_arms[a] - w_ref)) * 1e4, 2) for a in ARM_NAMES}
                        diff_ref = float(w_ref[0].mean() - w_ref[1].mean())
                        diff_err_bps = {a: round(abs(float(w_arms[a][0].mean() - w_arms[a][1].mean()) - diff_ref) * 1e4, 2) for a in ARM_NAMES}
                        res_q.put({
                            "kind": "bank_b", "pair_idx": pair_idx, "g_idx": g_idx, "ply": ply, "bag": bag,
                            "n_worlds": int(w_ref.size), "ms": ms_arms, "flips": flips,
                            "mae_bps": mae_bps, "bias_bps": bias_bps, "diff_err_bps": diff_err_bps,
                        })
        finally:
            sr_ref_b.close(); sr_ref_a.close()
            for sr in srs.values():
                sr.close()
            belief_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def _paired_ci(arr: np.ndarray) -> dict[str, Any]:
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "ci95": [0.0, 0.0]}
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {"n": int(arr.size), "mean": round(m, 3), "se": round(se, 3), "ci95": [round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--meta", default="artifacts/r13/phase1b_meta.json")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--ref-budget-a", type=int, default=2_000_000)
    ap.add_argument("--out", default="runs/r13-no-trunc-fw-val/report.json")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()
    t0 = time.perf_counter()

    meta = json.loads(Path(args.meta).read_text())
    sampled_set = set(int(x) for x in meta["sampled_pair_indices"])
    pairs = [json.loads(l) for l in open(args.traces, encoding="utf-8") if l.strip()]

    tasks = []
    # Bank A: all bag 1-2 ZB turns across all 512 pairs (same exact Bank A as r13_validate_retry_eg.py)
    for p in pairs:
        pid = int(p["pair_idx"])
        stag = "regression_sampled" if pid in sampled_set else "fresh_unsampled_split"
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) == 0 and int(t["bag_before"]) in (1, 2):
                    tasks.append({"kind": "bank_a", "pair_idx": pid, "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g, "split_tag": stag})

    # Bank B: 128 fresh unsampled split bag 3..14 roots (64 bag 3..7 + 64 bag 8..14)
    c37, c814 = 0, 0
    for p in pairs:
        pid = int(p["pair_idx"])
        if pid in sampled_set:
            continue
        for gi, g in enumerate(p["games"]):
            for t in g["turns"]:
                if int(t["mover"]) != 0 or t.get("zb_mode") != "late_peg":
                    continue
                b = int(t["bag_before"])
                if 3 <= b <= 7 and c37 < 64:
                    tasks.append({"kind": "bank_b", "pair_idx": pid, "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    c37 += 1
                elif 8 <= b <= 14 and c814 < 64:
                    tasks.append({"kind": "bank_b", "pair_idx": pid, "seed": int(p["seed"]), "g_idx": gi, "ply": int(t["ply"]), "game": g})
                    c814 += 1

    print(f"[R13 no_trunc_fw 4-Arm Val] Launching {len(tasks)} tasks (A_raw={sum(x['kind']=='bank_a' for x in tasks)}, B={c37+c814})", flush=True)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), len(tasks))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for it in tasks:
        tq.put(it)
    for _ in range(nw):
        tq.put(None)
    procs = [ctx_mp.Process(target=_worker, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, int(args.ref_budget_a), tq, rq)) for w in range(nw)]
    for pr in procs:
        pr.start()

    rows_a, rows_b = [], []
    dw = 0
    while dw < nw:
        m = rq.get()
        if m["kind"] == "error":
            tq.cancel_join_thread(); rq.cancel_join_thread()
            for pr in procs:
                if pr.is_alive():
                    pr.kill()
            print(f"FATAL worker {m['wid']}:\n{m['error']}", flush=True)
            os._exit(1)
        if m["kind"] == "done":
            dw += 1
        elif m["kind"] == "bank_a":
            rows_a.append(m)
            if len(rows_a) % 50 == 0:
                print(f"  [Bank A] {len(rows_a)} non-decided turns ({time.perf_counter()-t0:.1f}s)...", flush=True)
        else:
            rows_b.append(m)
    for pr in procs:
        pr.join()

    def _sum_a(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        par_el = [x for x in sub if x["all_ply0_exact"]]
        par_ok = sum(1 for x in par_el if x["parity_ok"])
        out_arms = {}
        for a in ARM_NAMES:
            ms = np.array([x["arm_ms"][a] for x in sub], dtype=np.float64)
            ex0 = sum(x["arm_stats"][a]["exact_ply0"] for x in sub)
            fb0 = sum(x["arm_stats"][a]["fallback_ply0"] for x in sub)
            ret = sum(x["arm_stats"][a]["retry_exact"] for x in sub)
            prov = sum(x["arm_stats"][a]["retry_proven"] for x in sub)
            unp = sum(x["arm_stats"][a]["retry_unproven"] for x in sub)
            tot = max(ex0 + fb0, 1)
            r_ply0, r_prov, r_all = [], [], []
            for x in sub:
                if not x["disagree"]:
                    r_ply0.append(0.0); r_prov.append(0.0); r_all.append(0.0)
                elif x["ref_eval"] is not None:
                    rv = float(x["ref_eval"]["regret_bps"][a])
                    r_all.append(rv)
                    if x["ref_eval"]["ref_all_ply0_exact"]:
                        r_ply0.append(rv)
                    if x["ref_eval"]["ref_all_proven"]:
                        r_prov.append(rv)
            out_arms[a] = {
                "mean_ms": round(float(ms.mean()), 1),
                "p50_ms": round(float(np.percentile(ms, 50)), 1),
                "p95_ms": round(float(np.percentile(ms, 95)), 1),
                "exact_ply0_pct": round(100.0 * ex0 / tot, 2),
                "retry_proven_pct": round(100.0 * (ex0 + prov) / tot, 2),
                "retry_unproven_pct": round(100.0 * unp / tot, 2),
                "eventual_exact_pct": round(100.0 * (ex0 + ret) / tot, 2),
                "regret_ply0_exact_ref_bps": _paired_ci(np.asarray(r_ply0, dtype=np.float64)),
                "regret_proven_ref_bps": _paired_ci(np.asarray(r_prov, dtype=np.float64)),
                "regret_all_ref_bps": _paired_ci(np.asarray(r_all, dtype=np.float64)),
            }
        # Paired deltas: retry_no_trunc vs v12_current & vs retry_only on ALL ref turns and proven turns
        paired = {}
        for base in ("v12_current", "retry_only"):
            d_all, d_prov = [], []
            for x in sub:
                if not x["disagree"]:
                    d_all.append(0.0); d_prov.append(0.0)
                elif x["ref_eval"] is not None:
                    rg = x["ref_eval"]["regret_bps"]
                    dv = float(rg[base]) - float(rg["retry_no_trunc"])
                    d_all.append(dv)
                    if x["ref_eval"]["ref_all_proven"]:
                        d_prov.append(dv)
            paired[f"rnt_gain_over_{base}_all_bps"] = _paired_ci(np.asarray(d_all, dtype=np.float64))
            paired[f"rnt_gain_over_{base}_proven_bps"] = _paired_ci(np.asarray(d_prov, dtype=np.float64))
        return {
            "n_turns": len(sub),
            "n_disagree": sum(1 for x in sub if x["disagree"]),
            "parity_ply0_exact": f"{par_ok}/{len(par_el)}",
            "arms": out_arms,
            "paired": paired,
        }

    def _sum_b(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        tot_w = sum(x["n_worlds"] for x in sub)
        out_arms = {}
        for a in ARM_NAMES:
            ms = np.array([x["ms"][a] for x in sub], dtype=np.float64)
            fl = sum(x["flips"][a] for x in sub)
            out_arms[a] = {
                "mean_ms": round(float(ms.mean()), 1),
                "p50_ms": round(float(np.percentile(ms, 50)), 1),
                "p95_ms": round(float(np.percentile(ms, 95)), 1),
                "world_flip_pct": round(100.0 * fl / max(tot_w, 1), 3),
                "mae_bps": round(float(np.mean([x["mae_bps"][a] for x in sub])), 2),
                "signed_bias_bps": round(float(np.mean([x["bias_bps"][a] for x in sub])), 2),
                "mean_diff_err_bps": round(float(np.mean([x["diff_err_bps"][a] for x in sub])), 2),
            }
        paired = {}
        for base in ("v12_current", "retry_only"):
            ms_d = np.array([x["ms"][base] - x["ms"]["retry_no_trunc"] for x in sub], dtype=np.float64)
            fl_d = np.array([100.0 * (x["flips"]["retry_no_trunc"] - x["flips"][base]) / max(x["n_worlds"], 1) for x in sub], dtype=np.float64)
            de_d = np.array([x["diff_err_bps"]["retry_no_trunc"] - x["diff_err_bps"][base] for x in sub], dtype=np.float64)
            paired[f"rnt_vs_{base}"] = {
                "ms_saved": _paired_ci(ms_d),
                "flip_pct_delta": _paired_ci(fl_d),
                "diff_err_bps_delta": _paired_ci(de_d),
            }
        return {"n_roots": len(sub), "n_worlds": tot_w, "arms": out_arms, "paired": paired}

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "ref_budget_a": int(args.ref_budget_a),
        "bank_a_bag12": {
            "fresh_unsampled_split": _sum_a([x for x in rows_a if x["split_tag"] == "fresh_unsampled_split"]),
            "regression_sampled": _sum_a([x for x in rows_a if x["split_tag"] == "regression_sampled"]),
            "pooled_all_512p": _sum_a(rows_a),
        },
        "bank_b_bag314": {
            "ALL_3_14": _sum_b(rows_b),
            "bag_3_7": _sum_b([x for x in rows_b if 3 <= x["bag"] <= 7]),
            "bag_8_14": _sum_b([x for x in rows_b if 8 <= x["bag"] <= 14]),
        },
        "disagreeing_bank_a_rows": [x for x in rows_a if x["disagree"]],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE | {report['elapsed_sec']}s] Wrote {out_p}", flush=True)
    print("Bank A Pooled:", json.dumps(report["bank_a_bag12"]["pooled_all_512p"], indent=2), flush=True)
    print("Bank B ALL:", json.dumps(report["bank_b_bag314"]["ALL_3_14"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
