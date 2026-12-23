#!/usr/bin/env python3
"""Rung 15 Kill-Gate G0 (Zero-Training): Measure Belief-Conditioned `AS-10L` Headroom on VAL.

Implements Fable's exact pre-training G0 gate on untouched `VAL` games (`offset 94000`):
  - Channel (a) — Stage-1 Candidate Recall under Sharp Belief:
      Compares the best move across wide top-48 Q candidates (evaluated by `true_leave`-rooted
      W1-exact CRN rollouts) vs the best move inside blind `AS-10L` top-18 and top-24.
  - Channel (b) — Within-Root Between-Candidate Reordering (`Var_within(V_true - V_unif)`):
      On top-18 candidates, compares paired `true_leave`-rooted CRN WP (`V_true`) vs
      `uniform`-rooted CRN WP (`V_unif`) using identical CRN seeds, measuring within-root std,
      top-1 flip rate, regret of picking `argmax V_unif` under `V_true`, and dose-response
      vs `KL(lagged_v5_x_qfull || uniform)`!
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
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.rack_infer import (
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    extract_public_opp_move,
)


def _rollout_eval_cands(
    *,
    pvec: VecGameEnv,
    sim_vec: VecGameEnv,
    obs0,
    cands_ml: np.ndarray,
    as_ro: AfterStateRerankerPolicy,
    seeds: np.ndarray,
    opp_leaves: np.ndarray | None,
    eg_budget: int,
) -> np.ndarray:
    """Return `[M, R]` WP matrix (0/0.5/1 or leaf WP) for `cands_ml` under `seeds` & optional `opp_leaves`."""
    M = int(cands_ml.size)
    R = int(seeds.size)
    S = int(sim_vec.batch_size)
    root_mover = int(obs0.player_on_turn[0])
    bag0 = int(obs0.bag_size[0])
    # For bag <= 14 roll out to exact bag==0 alpha-beta; for midgame (bag >= 15) run 2-ply rollout + AS-4L leaf!
    max_plies = 24 if bag0 <= 14 else 2

    out_wp = np.full((M, R), 0.5, dtype=np.float64)
    all_m = np.repeat(np.arange(M, dtype=np.int32), R)
    all_r = np.tile(np.arange(R, dtype=np.int32), M)
    src_buf = np.full((S,), -1, dtype=np.int32)
    c_buf = np.zeros((S,), dtype=np.int32)
    s_buf = np.zeros((S,), dtype=np.uint64)
    lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)

    for st in range(0, all_m.size, S):
        en = min(st + S, all_m.size)
        nu = en - st
        bm, br = all_m[st:en], all_r[st:en]
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        c_buf[:nu] = cands_ml[bm]
        s_buf[:nu] = seeds[br]
        if opp_leaves is not None:
            lv_buf[:nu] = opp_leaves[br]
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

        fin0 = active & (obs_s.game_over != 0)
        if np.any(fin0):
            sp = np.where(obs_s.player_on_turn[fin0] == root_mover, obs_s.my_score[fin0] - obs_s.opp_score[fin0], obs_s.opp_score[fin0] - obs_s.my_score[fin0])
            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))

        for _ply in range(max_plies):
            if np.all(done):
                break
            eg_m = (~done) & (obs_s.bag_size == 0)
            if np.any(eg_m):
                eb_i, eb_sp, _, eb_st = sim_vec.solve_endgame(
                    env_mask=eg_m.astype(np.uint8), plies=0, movegen_budget=eg_budget,
                    first_win=True, return_stats=True,
                )
                for idx_e in np.flatnonzero(eg_m):
                    bi = int(idx_e)
                    if int(eb_i[bi]) >= 0 and bool(eb_st["is_exact"][bi]):
                        lead_m = int(obs_s.my_score[bi]) - int(obs_s.opp_score[bi])
                        fin_m = lead_m + int(eb_sp[bi])
                        rsp = fin_m if int(obs_s.player_on_turn[bi]) == root_mover else -fin_m
                        w_res[bi] = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                        done[bi] = True
            rem_m = ~done
            if not np.any(rem_m):
                break
            _, cl, cw, _, _ = as_ro.score_top_k(obs_s, csr_s, rem_m, top_k=4)
            if _ply == max_plies - 1 and bag0 > 14:
                # 2-ply leaf evaluation: cw[ri, 0] is best WP for player_on_turn at leaf!
                for ri, si in enumerate(np.flatnonzero(rem_m)):
                    si_i = int(si)
                    wp_m = float(cw[ri, 0])
                    w_res[si_i] = wp_m if int(obs_s.player_on_turn[si_i]) == root_mover else (1.0 - wp_m)
                    done[si_i] = True
                break
            acts = np.zeros((S,), dtype=np.int32)
            for ri, si in enumerate(np.flatnonzero(rem_m)):
                acts[int(si)] = int(cl[ri, 0])
            obs_s, csr_s = sim_vec.step_obs_gen_csr(
                acts, auto_reply_policy=Policy.NONE, env_mask=rem_m.astype(np.uint8),
                sort_by_equity=False, sort_moves=False,
            )
            nf = rem_m & (obs_s.game_over != 0)
            if np.any(nf):
                sp = np.where(obs_s.player_on_turn[nf] == root_mover, obs_s.my_score[nf] - obs_s.opp_score[nf], obs_s.opp_score[nf] - obs_s.my_score[nf])
                w_res[nf] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                done[nf] = True

        # Fallback leaf eval for any rare non-terminal late games
        rem_f = ~done
        if np.any(rem_f):
            _, _, cw, _, _ = as_ro.score_top_k(obs_s, csr_s, rem_f, top_k=4)
            for ri, si in enumerate(np.flatnonzero(rem_f)):
                si_i = int(si)
                wp_m = float(cw[ri, 0])
                w_res[si_i] = wp_m if int(obs_s.player_on_turn[si_i]) == root_mover else (1.0 - wp_m)

        for k_i in range(nu):
            out_wp[int(bm[k_i]), int(br[k_i])] = float(w_res[k_i])
    return out_wp


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    seeds_games = list(cfg["game_seeds"])
    v5_ckpt = str(cfg["v5_ckpt"])
    n_worlds = int(cfg["n_worlds"])
    eg_budget = int(cfg["eg_budget"])

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = "cuda:0"
    rel = load_release_defaults("artifacts/weights/v1.2/nwl23", preset="search")
    ctx = GameContext()
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=48, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, num_threads=2,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
    as_ro = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["rollout_as_checkpoint"],
        top_k=4, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False, num_threads=2,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
    bel_v5 = NeuralRackBeliefPolicy.from_checkpoint(
        v5_ckpt, ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        use_bf16=False, amp_dtype=torch.float32, num_samples=256, defensive_eps=0.1102,
        logit_scale=1.0, num_threads=2, q_policy=as_ens.proposal_policy,
    )
    bma_inf = ZeroPriorLogitBMAInferrer(
        ctx=ctx, q_policy=as_ens.proposal_policy, num_particles=128,
        defensive_eps=DEFAULT_LOGIT_Q_DEFENSIVE_EPS, num_threads=2,
    )
    lag_pol = ZeroPriorLaggedBMAPolicy(bel_v5, bma_inf)

    recs: list[dict[str, Any]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=128, num_threads=2) as sim_vec:

            for gseed in seeds_games:
                lag_pol.reset()
                vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([gseed & 1], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = PublicHistoryTracker(hist_len=12)
                has_prev = False
                last_pub = None
                last_bt = None
                last_sc = 0
                true_opp_leave = None
                ply = 0

                while not bool(obs.game_over[0]) and ply < 70:
                    mover = int(obs.player_on_turn[0])
                    bag_sz = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    if mover == 0:
                        # Evaluate G0 on non-trivial turns where opponent kept a leave (bag 3..75)
                        if (
                            has_prev and last_pub is not None and last_bt is not None
                            and true_opp_leave is not None and last_pub.move_type == 0
                            and 3 <= bag_sz <= 75 and int(true_opp_leave.sum()) > 0
                            and (hi - lo) >= 6
                        ):
                            rng_t = np.random.default_rng(gseed * 1009 + ply * 37)
                            post_b = lag_pol.infer(obs, prev_vec, last_bt, last_pub, last_sc, ht.copy_array(), rng_t)
                            # Compute KL(B || U) over kept leaves (approx via ESS / weights vs prior)
                            kl_bits = 0.0
                            if post_b is not None and post_b.weights.size > 0:
                                w = post_b.weights
                                wp = post_b.prior_weights
                                m_ok = (w > 1e-12) & (wp > 1e-12)
                                if np.any(m_ok):
                                    kl_bits = float(np.sum(w[m_ok] * np.log2(w[m_ok] / wp[m_ok])))

                            # Wide top-48 Q candidates scored by blind AS-10L
                            _, cl_as, cw_as, _, nc_as = as_ens.score_top_k(obs, csr, np.array([True]), top_k=48)
                            k_w = int(nc_as[0])
                            cands_w = cl_as[0, :k_w].astype(np.int32)
                            as_top1_wp = float(cw_as[0, 0])
                            if 0.03 < as_top1_wp < 0.97 and k_w >= 6:
                                crn_seeds = rng_t.integers(1, (1 << 63) - 1, size=n_worlds, dtype=np.uint64)
                                lv_true_rep = np.repeat(true_opp_leave[None, :], n_worlds, axis=0)

                                # Channel (a) & (b): evaluate wide top-48 under true_leave, and top-18 under uniform & belief!
                                wp_true_w = _rollout_eval_cands(
                                    pvec=vec, sim_vec=sim_vec, obs0=obs, cands_ml=cands_w,
                                    as_ro=as_ro, seeds=crn_seeds, opp_leaves=lv_true_rep, eg_budget=eg_budget,
                                )
                                m18 = min(18, k_w)
                                m24 = min(24, k_w)
                                wp_unif_18 = _rollout_eval_cands(
                                    pvec=vec, sim_vec=sim_vec, obs0=obs, cands_ml=cands_w[:m18],
                                    as_ro=as_ro, seeds=crn_seeds, opp_leaves=None, eg_budget=eg_budget,
                                )
                                wp_bel_18 = None
                                if post_b is not None:
                                    b_idx = rng_t.choice(post_b.weights.size, size=n_worlds, replace=True, p=post_b.weights)
                                    lv_bel = post_b.opp_leaves[b_idx].copy()
                                    wp_bel_18 = _rollout_eval_cands(
                                        pvec=vec, sim_vec=sim_vec, obs0=obs, cands_ml=cands_w[:m18],
                                        as_ro=as_ro, seeds=crn_seeds, opp_leaves=lv_bel, eg_budget=eg_budget,
                                    )

                                mu_t_w = wp_true_w.mean(axis=1)
                                mu_t_18 = mu_t_w[:m18]
                                mu_u_18 = wp_unif_18.mean(axis=1)
                                best_w_wp = float(np.max(mu_t_w))
                                reg_top18 = max(0.0, best_w_wp - float(np.max(mu_t_18)))
                                reg_top24 = max(0.0, best_w_wp - float(np.max(mu_t_w[:m24])))
                                reg_as1 = max(0.0, best_w_wp - float(mu_t_w[0]))

                                # Within-root centered delta (V_true - V_unif) across top-18
                                diff_tu = mu_t_18 - mu_u_18
                                std_within_tu = float(np.std(diff_tu - diff_tu.mean()))
                                pick_u = int(np.argmax(mu_u_18))
                                reg_u_vs_t18 = max(0.0, float(np.max(mu_t_18)) - float(mu_t_18[pick_u]))

                                std_within_bu = 0.0
                                reg_b_vs_t18 = reg_u_vs_t18
                                if wp_bel_18 is not None:
                                    mu_b_18 = wp_bel_18.mean(axis=1)
                                    diff_bu = mu_b_18 - mu_u_18
                                    std_within_bu = float(np.std(diff_bu - diff_bu.mean()))
                                    pick_b = int(np.argmax(mu_b_18))
                                    reg_b_vs_t18 = max(0.0, float(np.max(mu_t_18)) - float(mu_t_18[pick_b]))

                                recs.append({
                                    "game_seed": gseed, "ply": ply, "bag": bag_sz,
                                    "kl_bits": round(kl_bits, 4),
                                    "reg_top18_bps": round(reg_top18 * 10000.0, 2),
                                    "reg_top24_bps": round(reg_top24 * 10000.0, 2),
                                    "reg_as1_bps": round(reg_as1 * 10000.0, 2),
                                    "std_within_tu_bps": round(std_within_tu * 10000.0, 2),
                                    "std_within_bu_bps": round(std_within_bu * 10000.0, 2),
                                    "reg_u_vs_t18_bps": round(reg_u_vs_t18 * 10000.0, 2),
                                    "reg_b_vs_t18_bps": round(reg_b_vs_t18 * 10000.0, 2),
                                })

                        _, cl0, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=12)
                        act = int(cl0[0, 0])
                        has_prev = False
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                    else:
                        prev_vec.copy_slot_from(vec, 0, 0)
                        bt_b = obs.board_tiles[0].copy()
                        rk_b = obs.my_rack[0].copy()
                        _, cl1, _, _, _ = as_ens.score_top_k(obs, csr, np.array([True]), top_k=12)
                        act = int(cl1[0, 0])
                        mi = lo + act
                        pub = extract_public_opp_move(bt_b, bag_sz, csr, mi)
                        lsc = int(csr.score[mi])
                        lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                        lv_t = (rk_b.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8) if pub.move_type == 0 else None
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                        if not bool(obs.game_over[0]):
                            has_prev = True
                            last_pub = pub
                            last_bt = bt_b
                            last_sc = lsc
                            true_opp_leave = lv_t
                            mt_o = int(pub.move_type)
                            kk_o = max(0, int(obs.opp_rack_size[0]) - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else int(obs.opp_rack_size[0]))
                            ht.push(pub, lsc, lsp, kk_o)
                    ply += 1
    finally:
        lag_pol.close()
        as_ro.close()
        as_ens.close()
        ctx.close()
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--games", type=int, default=96)
    ap.add_argument("--pair-offset", type=int, default=94000)
    ap.add_argument("--n-worlds", type=int, default=96)
    ap.add_argument("--eg-budget", type=int, default=16000)
    ap.add_argument("--v5-ckpt", default="artifacts/checkpoints/r14-belief-v5-ep4-s1/ckpt_final.pt")
    ap.add_argument("--out", default="runs/r15-belief-as-g0-gate/report.json")
    args = ap.parse_args()
    t0 = time.perf_counter()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    all_seeds = [100_000 + args.pair_offset + i for i in range(args.games)]
    n_w = len(gpus) * 2
    jobs = [
        {"gpu_id": gpus[i % len(gpus)], "game_seeds": all_seeds[i::n_w], "v5_ckpt": args.v5_ckpt, "n_worlds": args.n_worlds, "eg_budget": args.eg_budget}
        for i in range(n_w) if all_seeds[i::n_w]
    ]
    print(f"[R15 G0 Gate] Running {args.games} VAL games ({args.n_worlds} worlds/cand) across {len(jobs)} workers on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    recs: list[dict[str, Any]] = []
    with ctx_mp.Pool(processes=len(jobs)) as pool:
        for res in pool.map(_worker, jobs):
            recs.extend(res)

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        keys = ["kl_bits", "reg_top18_bps", "reg_top24_bps", "reg_as1_bps", "std_within_tu_bps", "std_within_bu_bps", "reg_u_vs_t18_bps", "reg_b_vs_t18_bps"]
        out = {"n": len(sub), "turns_per_game": round(len(sub) / max(1, args.games), 2)}
        for k in keys:
            arr = np.array([r[k] for r in sub], dtype=np.float64)
            out[k] = round(float(arr.mean()), 2)
        out["top18_gt100_pct"] = round(100.0 * np.mean([r["reg_top18_bps"] > 100.0 for r in sub]), 2)
        return out

    summary = {
        "ALL": _agg(recs),
        "bag_3_7": _agg([r for r in recs if 3 <= r["bag"] <= 7]),
        "bag_8_14": _agg([r for r in recs if 8 <= r["bag"] <= 14]),
        "bag_15_34": _agg([r for r in recs if 15 <= r["bag"] <= 34]),
        "bag_35_75": _agg([r for r in recs if r["bag"] >= 35]),
        "kl_high_top25": _agg(sorted(recs, key=lambda r: r["kl_bits"], reverse=True)[: max(1, len(recs) // 4)]),
        "kl_low_bot25": _agg(sorted(recs, key=lambda r: r["kl_bits"])[: max(1, len(recs) // 4)]),
    }
    print(f"\n=== R15 G0 ZERO-TRAINING HEADROOM GATE ({time.perf_counter()-t0:.1f}s, {len(recs)} turns / {args.games}g) ===")
    for k, v in summary.items():
        if v["n"] == 0: continue
        print(
            f"  {k:14s} (n={v['n']:4d}, {v['turns_per_game']:4.2f}/g) | "
            f"KL={v['kl_bits']:4.2f}b | top18_reg={v['reg_top18_bps']:5.1f}bps (>100:{v['top18_gt100_pct']:4.1f}%) "
            f"top24={v['reg_top24_bps']:5.1f} AS1={v['reg_as1_bps']:5.1f} | "
            f"std_w(T-U)={v['std_within_tu_bps']:5.1f} std_w(B-U)={v['std_within_bu_bps']:5.1f} | "
            f"reg(U->T)={v['reg_u_vs_t18_bps']:5.1f} reg(B->T)={v['reg_b_vs_t18_bps']:5.1f}"
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 1), "summary": summary, "turns": recs}, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
