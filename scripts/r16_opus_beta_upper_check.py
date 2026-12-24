#!/usr/bin/env python3
"""Rung 16 — Opus Pre-Seal Check: Does extending BETA_SP above 1.0/pt (`2.0, 4.0 / pt`) improve zero-prior LOFO?

Directly answers Opus's statistical spot-check before unsealing the 69 `human_sealed_test` games:
  - In `C1_linear_sp`, `58%` of `w1` (`bag=86`) and `31%` of `w0` (`bag=0`) sit on the top grid tier
    `beta = 1.0 / pt` (`T = 1 pt`), and Gate B's `FINE_SP` diagnostic peaked at `4.0 / pt` in `bag 46..86`.
  - Evaluates the EXACT SAME 8 zero-prior families (`ALL8_FAMS`, 48 games/family = 384 games,
    fresh disjoint seeds `seed >= 9_300_000`) with BOTH:
      (a) `SP8`:  `BETA_SP_8  = 2**(-7..0)` (`1/128 .. 1.0 / pt`, 8 tiers — current `C1_linear_sp` grid)
      (b) `SP10`: `BETA_SP_10 = 2**(-7..2)` (`1/128 .. 4.0 / pt`, 10 tiers — adds `2.0, 4.0 / pt`)
    computed on the **IDENTICAL** games, boards, and MC/exact proposals (100% paired!).
  - Fits the IDENTICAL Rockafellar-Uryasev convex `CVaR5 >= v1.3` minimax regret solver on:
      1. 50/50 interleaved FIT -> VAL (`24g -> 24g` per family), and
      2. Strict 8-fold Leave-One-Family-Out (LOFO, `48g/fam`).
  - Pre-registered strictly zero-prior decision rule:
      Only adopt `SP10` if `SP10` improves 8-fold LOFO `WstEnvRg` by `> 0.015b` without regressing
      `le14_Wst` or `WstCVaR5`; otherwise keep `C1_linear_sp` (`SP8`) locked as-is.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
import r16_gate_c_valuation_diversity as gc  # noqa: E402
from r16_consideration_set_gate import _extract_move_formed_words, _word_recognized  # noqa: E402
from r16_crab1_stratified_gate import _build_v13_search_cfg  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

BETA_SP_10 = 2.0 ** np.arange(-7, 3, dtype=np.float64)  # [1/128..1.0, 2.0, 4.0] / pt
BETA_LGT = gb.BETA_LGT
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)


def _eval_turn_sp10(
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    public_move: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_state: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    bag_after = int(obs_after.bag_size[0])
    bag_before = int(public_move.bag_before)
    if bag_after < 1 or bag_before <= 0 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(bag_before, int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=n_prop)
    if 0 < n_dist <= n_prop:
        prop_leaves = enumerate_multiset_leaves(unseen, k_keep)
        log_q_w = log_hypergeom_leaves(prop_leaves, unseen, k_keep)
    else:
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        if int(pool.size) < k_keep:
            return None
        raw = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool[rng.choice(pool.size, size=k_keep, replace=False)]
            raw[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        prop_leaves, counts = np.unique(raw, axis=0, return_counts=True)
        log_q_w = np.log(counts.astype(np.float64)) - math.log(float(n_prop))

    U = int(prop_leaves.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([prop_leaves, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    B_w = int(work_vec.batch_size)
    src = np.full((B_w,), -1, dtype=np.int32); src[:M_tot] = 0
    rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:M_tot] = all_racks
    obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
        prev_vec, src, rp, sort_by_equity=False, sort_moves=False
    )
    with torch.inference_mode():
        _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
            obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
        )

    dev = q_wp_t.device
    offsets = csr_inf.move_offsets
    total_m = int(offsets[M_tot])
    if total_m <= 0:
        return None
    act_idx = np.zeros((M_tot,), dtype=np.int64)
    valid = np.zeros((M_tot,), dtype=bool)
    for i in range(M_tot):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi <= lo:
            continue
        ml = _match_placement_in_csr(csr_inf, lo, hi, public_move)
        if ml >= 0:
            act_idx[i] = lo + ml
            valid[i] = True
    if not bool(valid[U]):
        return None

    env_ids = np.repeat(np.arange(M_tot, dtype=np.int64), np.diff(offsets[: M_tot + 1]))
    ei_t = torch.from_numpy(env_ids).to(dev)
    act_t = torch.from_numpy(act_idx).to(dev)
    val_t = torch.from_numpy(valid).to(dev)

    wp_f = q_wp_t[:total_m].double().clamp(1e-4, 1.0 - 1e-4)
    lgt_f = torch.log(wp_f / (1.0 - wp_f))
    sp_f = q_sp_t[:total_m].double()

    lp_lgt = gb._gpu_batch_lse(lgt_f, ei_t, M_tot, torch.from_numpy(BETA_LGT).to(dev), act_t, val_t)
    lp_sp10 = gb._gpu_batch_lse(sp_f, ei_t, M_tot, torch.from_numpy(BETA_SP_10).to(dev), act_t, val_t)

    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    if prev_v5_state is not None:
        u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
        log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5_state, u_bef, all_racks, log_comb_cpu)
    else:
        log_v5 = np.zeros((M_tot,), dtype=np.float64)

    r_lgt, ev_lgt = gb._posterior_ratios_from_lp(log_q_w, log_jac, log_v5, lp_lgt)
    r_sp10, _ = gb._posterior_ratios_from_lp(log_q_w, log_jac, log_v5, lp_sp10)
    lw = ev_lgt - _lse(ev_lgt, axis=0)
    w_bma = np.exp(np.clip(lw, -700.0, 0.0)); w_bma /= float(w_bma.sum())
    r_bma = float(np.dot(w_bma, r_lgt))

    return {
        "bag_before": bag_before,
        "bag_after": bag_after,
        "r_bma": r_bma,
        "r_lgt": r_lgt,
        "r_sp10": r_sp10,
    }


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
    q_nlv1 = NeuralQPolicy.from_checkpoint(
        rel["agent"], device=device, use_bf16=True, compile_model=False,
        coarse_head_ckpt="artifacts/checkpoints/r11-a2-coarse-q/prefix_wp_nlv1.pt",
        coarse_filter_k=1,
    )
    as10 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=12, device=device, use_bf16=True, rank_mode="wp", hybrid_bag_threshold=21,
        tta_transpose=False, compile_models=False, num_threads=2,
    )
    as4 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=12, device=device, use_bf16=True,
        rank_mode="wp", hybrid_bag_threshold=21, tta_transpose=False, compile_models=False, num_threads=2,
    )
    cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
        rel["cached_vleaf_checkpoint"], ctx=ctx,
        base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
        device=device, use_bf16=True, num_threads=2,
    )
    scfg = _build_v13_search_cfg(rel, stratified=False)
    scfg.search_m = 12; scfg.worlds_r1 = 64; scfg.halve_m2 = 4; scfg.worlds_r2 = 64
    scfg.halve_m3 = 2; scfg.worlds_r3 = 64
    scfg.late_worlds_cap = 32; scfg.late_worlds_r2 = 32; scfg.late_peg_all_legal = False
    scfg.bag1_m = 12; scfg.bag2_m = 10
    scfg.late_eg_movegen_budget = 4000; scfg.bag1_eg_movegen_budget = 4000; scfg.bag2_eg_movegen_budget = 4000
    scfg.num_threads = 16
    sp_search = OnlineASSearchPolicy(ctx, as10, scfg, cached_vleaf=cached_vleaf, rollout_as_policy=as4)

    out_bundle = []
    try:
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec,
            VecGameEnv(ctx, batch_size=n_prop + 1, num_threads=2) as work_vec,
        ):
            for pop, seed_list in jobs:
                t_pop = time.time()
                games_out = []
                for idx_s, seed in enumerate(seed_list):
                    rng = np.random.default_rng(gc._det_seed(f"opus_sp10_{pop}_{seed}"))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hists = [PublicHistoryTracker(hist_len=12), PublicHistoryTracker(hist_len=12)]
                    prev_v5s: list[dict | None] = [None, None]
                    p_know = 0.35 + 0.55 * (idx_s / max(1, len(seed_list) - 1)) if pop == "sp_partial_dict" else 1.0
                    g_turns = []

                    while not bool(obs.game_over[0]):
                        seat = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        if bag_bef <= 0:
                            break
                        prev_vec.copy_slot_from(vec, 0, 0)
                        bt_b = obs.board_tiles[0].copy()
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if hi <= lo:
                            break

                        if pop == "sp_as10":
                            act = int(as10(obs, csr, np.array([True]))[0])
                        elif pop == "sp_as4":
                            act = int(as4(obs, csr, np.array([True]))[0])
                        elif pop == "sp_late_search":
                            if bag_bef <= 14:
                                act = int(sp_search.choose_move(vec, obs, csr, det_seed=int(rng.integers(1, 1 << 30))))
                            else:
                                act = int(as10(obs, csr, np.array([True]))[0])
                        elif pop == "sp_full_search":
                            act = int(sp_search.choose_move(vec, obs, csr, det_seed=int(rng.integers(1, 1 << 30))))
                        elif pop == "sp_greedy":
                            act = int(np.argmax(csr.score[lo:hi]))
                        elif pop == "sp_coarse_nlv1":
                            with torch.inference_mode():
                                bt_t = torch.from_numpy(obs.board_tiles[:1].astype(np.int64)).to(device).reshape(1, 225)
                                bb_t = torch.from_numpy(obs.board_is_blank[:1].astype(np.int64)).to(device).reshape(1, 225)
                                cs_t = torch.from_numpy(obs.cross_sets[:1].astype(np.int32)).to(device).reshape(1, 225, 2)
                                csc_t = torch.from_numpy(obs.cross_scores[:1].astype(np.int32)).to(device).reshape(1, 225, 2)
                                anc_t = torch.from_numpy(obs.anchors[:1].astype(np.int32)).to(device).reshape(1, 225, 2)
                                rk_t = torch.from_numpy(obs.my_rack[:1].astype(np.int64)).to(device)
                                un_t = torch.from_numpy(obs.unseen_counts[:1].astype(np.int64)).to(device)
                                sc_t = torch.from_numpy(obs.scalars[:1, :6].astype(np.float32)).to(device)
                                cls_h, sq_q, tc_q, _, _ = q_nlv1.model.encode_board_with_perim(
                                    board_tiles=bt_t, board_is_blank=bb_t, cross_sets=cs_t, cross_scores=csc_t,
                                    anchors=anc_t, my_rack=rk_t, unseen_counts=un_t, scalars=sc_t,
                                )
                                pre_c = q_nlv1.coarse_head.precompute_board_tables(cls_h, sq_q, tc_q)
                                n_m = hi - lo
                                ei = torch.zeros((n_m,), dtype=torch.long, device=device)
                                c_sc = q_nlv1.coarse_head(
                                    cls_h, sq_q, tc_q, ei,
                                    torch.from_numpy(csr.move_type[lo:hi]).to(device),
                                    torch.from_numpy(csr.row[lo:hi]).to(device),
                                    torch.from_numpy(csr.col[lo:hi]).to(device),
                                    torch.from_numpy(csr.dir[lo:hi]).to(device),
                                    torch.from_numpy(csr.tiles_length[lo:hi]).to(device),
                                    torch.from_numpy(csr.tiles_played[lo:hi]).to(device),
                                    torch.from_numpy(csr.tiles[lo:hi]).to(device),
                                    torch.from_numpy(csr.tile_is_blank[lo:hi]).to(device),
                                    torch.from_numpy(csr.score[lo:hi]).to(device),
                                    torch.from_numpy(csr.leave_counts[lo:hi]).to(device),
                                    torch.from_numpy(csr.is_bingo[lo:hi]).to(device),
                                    max_move_len=max(1, min(15, int(csr.tiles_length[lo:hi].max()))),
                                    precomputed=pre_c,
                                )
                                act = int(torch.argmax(c_sc).item())
                        elif pop == "sp_vocab":
                            _, cl_o, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=12)
                            cands = [int(x) for x in cl_o[0] if x >= 0]
                            act = cands[0]
                            if len(cands) > 1 and rng.random() < 0.25:
                                act = int(cands[int(rng.integers(1, min(6, len(cands))))])
                        elif pop == "sp_partial_dict":
                            _, cl_o, _, _, _ = as10.score_top_k(obs, csr, np.array([True]), top_k=24)
                            cands = [int(x) for x in cl_o[0] if x >= 0]
                            act = cands[-1]
                            for c_loc in cands:
                                g_i = lo + c_loc
                                if int(csr.move_type[g_i]) != 0:
                                    act = c_loc; break
                                bt2d = bt_b.reshape(15, 15)
                                words = _extract_move_formed_words(
                                    bt2d, int(csr.row[g_i]), int(csr.col[g_i]),
                                    int(csr.dir[g_i]), int(csr.tiles_length[g_i]), csr.tiles[g_i],
                                )
                                if all(_word_recognized(w, seed, p_know) for w in words):
                                    act = c_loc; break
                        else:
                            raise ValueError(pop)

                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            if int(pub.move_type) == 0:
                                rec = _eval_turn_sp10(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                    n_prop=n_prop, rng=rng,
                                )
                                if rec is not None:
                                    g_turns.append(rec)
                            prev_v5s[seat] = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                    if g_turns:
                        games_out.append({"seed": seed, "turns": g_turns})
                print(f"  [gpu{gpu_id}] {pop:16s}: {len(games_out)}g in {time.time()-t_pop:.1f}s", flush=True)
                out_bundle.append((pop, games_out))
    finally:
        sp_search.close(); cached_vleaf.close(); as10.close(); as4.close(); v5_pol.close(); ctx.close()
    return out_bundle


def _build_mat(gs: list[dict], mode: str) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    if mode == "sp8":
        R = np.vstack([np.concatenate([[1.0], t["r_sp10"][:8]]) for g in gs for t in g["turns"]])
    elif mode == "sp10":
        R = np.vstack([np.concatenate([[1.0], t["r_sp10"]]) for g in gs for t in g["turns"]])
    elif mode == "lgt":
        R = np.vstack([np.concatenate([[1.0], t["r_lgt"]]) for g in gs for t in g["turns"]])
    else:
        raise ValueError(mode)
    x = np.asarray([min(1.0, float(t["bag_before"]) / 86.0) for g in gs for t in g["turns"]], dtype=np.float64)
    bags = np.asarray([int(t["bag_after"]) for g in gs for t in g["turns"]], dtype=np.int32)
    v13 = np.asarray(
        [math.log2(max(1e-12, (1.0 - EPS_V13) * float(t["r_bma"]) + EPS_V13)) for g in gs for t in g["turns"]],
        dtype=np.float64,
    )
    k5 = max(1, int(math.ceil(0.05 * v13.size)))
    return R, x, float(np.sort(v13)[:k5].mean()), bags


def _eval_linear(R: np.ndarray, x: np.ndarray, bags: np.ndarray, p: dict) -> dict[str, float]:
    w0 = np.asarray(p["w0"], dtype=np.float64)
    w1 = np.asarray(p["w1"], dtype=np.float64)
    mx = np.maximum(1e-12, (1.0 - x) * (R @ w0) + x * (R @ w1))
    sc = np.log2(mx)
    k5 = max(1, int(math.ceil(0.05 * sc.size)))
    le14 = sc[bags <= 14]
    return {
        "mean": float(sc.mean()),
        "le14": float(le14.mean()) if le14.size > 0 else 0.0,
        "cvar5": float(np.sort(sc)[:k5].mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--n-games", type=int, default=48)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out", default="runs/r16-opus-beta-upper-check/report.json")
    args = ap.parse_args()

    t0 = time.time()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    fams = list(gc.ALL8_FAMS)
    bundles = [[] for _ in gpus]
    for fi, fam in enumerate(fams):
        seeds = [9_300_000 + fi * 10_000 + i for i in range(int(args.n_games))]
        for gi in range(len(gpus)):
            sh = seeds[gi::len(gpus)]
            if sh:
                bundles[gi].append((fam, sh))

    print(f"[Opus Upper-Beta Check] {len(fams)} zero-prior families x {args.n_games}g ({len(fams)*args.n_games}g) paired SP8 vs SP10 on GPUs {gpus}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(len(gpus)) as pool:
        res = pool.map(_worker, [(gpus[i], args.weights_dir, args.n_prop, bundles[i]) for i in range(len(gpus))])

    pop_games: dict[str, list[dict]] = {f: [] for f in fams}
    for b in res:
        for fam, gs in b:
            pop_games[fam].extend(gs)
    for f in fams:
        pop_games[f].sort(key=lambda g: g["seed"])

    # Common true envelope benchmark per family: max(SP10_static, LGT_static)
    fit_g = {f: pop_games[f][0::2] for f in fams}
    val_g = {f: pop_games[f][1::2] for f in fams}

    bench_fit, bench_val, floors_fit, floors_full, bench_full = {}, {}, {}, {}, {}
    for f in fams:
        R_f, x_f, cv_f, _ = _build_mat(fit_g[f], "sp10")
        Rl_f, xl_f, _, _ = _build_mat(fit_g[f], "lgt")
        p_sp = gc.fit_cvar_safe({f: (R_f, x_f)}, {f: 0.0}, {f: cv_f}, linear=False)
        p_lg = gc.fit_cvar_safe({f: (Rl_f, xl_f)}, {f: 0.0}, {f: cv_f}, linear=False)
        bench_fit[f] = max(
            float(np.mean(np.log2(np.maximum(1e-12, R_f @ np.asarray(p_sp["w"]))))),
            float(np.mean(np.log2(np.maximum(1e-12, Rl_f @ np.asarray(p_lg["w"]))))),
        )
        floors_fit[f] = cv_f

        R_v, x_v, cv_v, _ = _build_mat(val_g[f], "sp10")
        Rl_v, xl_v, _, _ = _build_mat(val_g[f], "lgt")
        p_spv = gc.fit_cvar_safe({f: (R_v, x_v)}, {f: 0.0}, {f: cv_v}, linear=False)
        p_lgv = gc.fit_cvar_safe({f: (Rl_v, xl_v)}, {f: 0.0}, {f: cv_v}, linear=False)
        bench_val[f] = max(
            float(np.mean(np.log2(np.maximum(1e-12, R_v @ np.asarray(p_spv["w"]))))),
            float(np.mean(np.log2(np.maximum(1e-12, Rl_v @ np.asarray(p_lgv["w"]))))),
        )

        R_a, x_a, cv_a, _ = _build_mat(pop_games[f], "sp10")
        Rl_a, xl_a, _, _ = _build_mat(pop_games[f], "lgt")
        p_spa = gc.fit_cvar_safe({f: (R_a, x_a)}, {f: 0.0}, {f: cv_a}, linear=False)
        p_lga = gc.fit_cvar_safe({f: (Rl_a, xl_a)}, {f: 0.0}, {f: cv_a}, linear=False)
        bench_full[f] = max(
            float(np.mean(np.log2(np.maximum(1e-12, R_a @ np.asarray(p_spa["w"]))))),
            float(np.mean(np.log2(np.maximum(1e-12, Rl_a @ np.asarray(p_lga["w"]))))),
        )
        floors_full[f] = cv_a

    rep: dict[str, Any] = {"beta_sp10": BETA_SP_10.tolist(), "val": {}, "lofo8": {}, "full_fit": {}}
    for mode in ("sp8", "sp10"):
        fit_m = {f: _build_mat(fit_g[f], mode)[:2] for f in fams}
        p_fit = gc.fit_cvar_safe(fit_m, bench_fit, floors_fit, linear=True)
        val_res = {}
        for f in fams:
            Rv, xv, _, bv = _build_mat(val_g[f], mode)
            ev = _eval_linear(Rv, xv, bv, p_fit)
            ev["env_regret"] = ev["mean"] - bench_val[f]
            val_res[f] = ev
        rep["val"][mode] = {
            "params": p_fit,
            "WstEnvRg": min(v["env_regret"] for v in val_res.values()),
            "MeanBits": float(np.mean([v["mean"] for v in val_res.values()])),
            "le14_Wst": min(v["le14"] for v in val_res.values()),
            "WstCVaR5": min(v["cvar5"] for v in val_res.values()),
            "families": val_res,
        }

        # Strict 8-fold LOFO on full 48g/fam
        lofo_res = {}
        for hold in fams:
            tr = [f for f in fams if f != hold]
            tr_m = {f: _build_mat(pop_games[f], mode)[:2] for f in tr}
            p_tr = gc.fit_cvar_safe(tr_m, {f: bench_full[f] for f in tr}, {f: floors_full[f] for f in tr}, linear=True)
            Rh, xh, _, bh = _build_mat(pop_games[hold], mode)
            ev = _eval_linear(Rh, xh, bh, p_tr)
            ev["env_regret"] = ev["mean"] - bench_full[hold]
            lofo_res[hold] = ev
        rep["lofo8"][mode] = {
            "WstEnvRg": min(v["env_regret"] for v in lofo_res.values()),
            "MeanBits": float(np.mean([v["mean"] for v in lofo_res.values()])),
            "le14_Wst": min(v["le14"] for v in lofo_res.values()),
            "WstCVaR5": min(v["cvar5"] for v in lofo_res.values()),
            "families": lofo_res,
        }

        full_m = {f: _build_mat(pop_games[f], mode)[:2] for f in fams}
        rep["full_fit"][mode] = gc.fit_cvar_safe(full_m, bench_full, floors_full, linear=True)

    print("\n=== OPUS UPPER-BETA CHECK SUMMARY (8 zero-prior families, paired SP8 vs SP10) ===", flush=True)
    for sec in ("val", "lofo8"):
        print(f"\n[{sec.upper()}]", flush=True)
        for mode in ("sp8", "sp10"):
            s = rep[sec][mode]
            print(
                f"  {mode:5s}: WstEnvRg={s['WstEnvRg']:+.4f} | MeanBits={s['MeanBits']:+.4f} | "
                f"le14_Wst={s['le14_Wst']:+.4f} | WstCVaR5={s['WstCVaR5']:+.4f}",
                flush=True,
            )
    for mode in ("sp8", "sp10"):
        pf = rep["full_fit"][mode]
        print(f"\n  FULL {mode} w0 = {[round(x, 4) for x in pf['w0']]}", flush=True)
        print(f"  FULL {mode} w1 = {[round(x, 4) for x in pf['w1']]}", flush=True)

    delta_lofo = rep["lofo8"]["sp10"]["WstEnvRg"] - rep["lofo8"]["sp8"]["WstEnvRg"]
    print(f"\nLOFO WstEnvRg delta (SP10 - SP8) = {delta_lofo:+.4f}b (pre-registered switch threshold: > +0.0150b)", flush=True)
    rep["elapsed_sec"] = round(time.time() - t0, 1)
    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Saved {out_p} in {rep['elapsed_sec']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
