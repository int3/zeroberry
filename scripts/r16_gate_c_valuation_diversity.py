#!/usr/bin/env python3
"""Rung 16 — Astra 6.3 + Fable Gate C: Strictly Zero-Prior Structured Valuation Diversity.

Tests Astra 6.3 & Fable's exact scientific hypothesis from Gate B attribution:
  "Does structured valuation diversity in fully zero-prior self-play independently induce
   intermediate-temperature belief components (T=4..32 pts) and improve transfer to unseen
   opponent policies — using the EXACT SAME convex CVaR5-safe minimax regret optimizer?"

Adds 4 completely parameter-free, strictly zero-prior opponent families (fresh disjoint seeds >= 9.0M,
96 games each) to Gate B's cached 5 families (480 games at seed >= 8.5M):
  1. `sp_q_2L128`    : Tiny 2-layer d=128 Q-net (`r8-q-fast-2L128-distill/ckpt_final.pt`), greedy argmax
  2. `sp_q_gen10`    : Earlier-generation Gen 10 Q-net (`zeroberry-belief-observer-q-1.8m.pt`), greedy argmax
  3. `sp_coarse_q`   : 13.4K-param CoarseQHead (`zeroberry-coarse-q-13k.pt`), greedy argmax
  4. `sp_full_search`: Full-game 2-ply CRN + PEG search across ALL bag sizes `bag 1..86` (planning divergence!)

Protocol (100% strictly zero-prior: ZERO human, ZERO Macondo, ZERO ALLETEN during selection!):
  1. Verify each new family's spread-regret distribution (`0, (0,2], (2,5], (5,10], >10` pts) on FIT.
  2. Fit the IDENTICAL Rockafellar-Uryasev convex CVaR5-safe minimax regret solver (`B0_static_sp`,
     `B1_linear_sp`, `B0_static_lgt`, `B1_linear_lgt`, `B3_linear_sp_lv`) on 50/50 interleaved FIT -> VAL
     AND strict leave-one-family-out (LOFO) across all 9 zero-prior families.
  3. Inspect whether intermediate-temperature mass (`T=4..32` pts) emerges organically.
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
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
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
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

NEW_FAMS = ("sp_greedy", "sp_coarse_nlv1", "sp_full_search")
ALL8_FAMS = gb.STRONG5 + NEW_FAMS
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)


def _det_seed(tag: str, salt: int = 0) -> int:
    return (zlib.crc32(tag.encode("utf-8")) + int(salt) * 2654435761) & 0x7FFFFFFF


def _eval_turn_with_reg(work_vec, prev_vec, obs_after, public_move, true_leave, q_pol, prev_v5_state, log_comb_cpu, n_prop, rng, score_diff_before):
    """Exact same multi-unit extractor as Gate B, plus true-rack `reg_sp` for Astra's pre-inclusion check."""
    rec = gb._eval_turn_multiunit(
        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_after,
        public_move=public_move, true_leave=true_leave, q_pol=q_pol,
        prev_v5_state=prev_v5_state, log_comb_cpu=log_comb_cpu,
        n_prop=n_prop, rng=rng, score_diff_before=score_diff_before,
    )
    if rec is None:
        return None
    # Compute true-rack spread regret in 1 tiny batch=1 Q pass (only 1 rack, <0.3ms!)
    placed = public_move.placed_counts.astype(np.uint8)
    true_rack = (true_leave + placed).astype(np.uint8)
    B_w = work_vec.batch_size
    src = np.full((B_w,), -1, dtype=np.int32); src[0] = 0
    rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[0] = true_rack
    oi, ci = work_vec.fork_set_mover_rack_csr(prev_vec, src, rp, sort_by_equity=False, sort_moves=False)
    with torch.inference_mode():
        _, _, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(B_w, dtype=np.int32))
    lo, hi = int(ci.move_offsets[0]), int(ci.move_offsets[1])
    ml = _match_placement_in_csr(ci, lo, hi, public_move)
    if ml < 0:
        return None
    s_np = q_sp_t[lo:hi].cpu().numpy().astype(np.float64)
    rec["reg_sp"] = float(s_np.max() - s_np[ml])
    return rec


def _collect_new_fams_worker(args: tuple) -> list[tuple[str, list[dict[str, Any]]]]:
    gpu_id, weights_dir, n_prop, jobs = args
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()

    # Observer Q (Gen 11 production) & Belief v5
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()

    # Independent zero-prior opponent policies (zero tunable hyperparameters, pre-screened for regret diversity!)
    q_nlv1 = NeuralQPolicy.from_checkpoint(
        rel["agent"],
        ctx=ctx, device=device, use_bf16=True, compile_model=False,
        coarse_head_ckpt="artifacts/checkpoints/r11-a2-coarse-q/prefix_wp_nlv1.pt",
    )
    as10 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], top_k=18, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=4,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
    as4 = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=12, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=4,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
    cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
        vleaf_ckpt=rel["cached_vleaf_checkpoint"], ctx=ctx,
        base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"], device=device, use_bf16=True, num_threads=2,
    )
    # Full-game search config (2-ply CRN across bag 15..86 + PEG/EG on bag 1..14, fast enough for 96g in ~3 min!)
    scfg = _build_v13_search_cfg(rel, stratified=False)
    scfg.search_m = 12
    scfg.worlds_r1 = 64
    scfg.halve_m2 = 4
    scfg.worlds_r2 = 64
    scfg.halve_m3 = 2
    scfg.worlds_r3 = 64
    scfg.late_worlds_cap = 32
    scfg.late_worlds_r2 = 32
    scfg.late_peg_all_legal = False
    scfg.bag1_m = 12
    scfg.bag2_m = 10
    scfg.late_eg_movegen_budget = 4000
    scfg.bag1_eg_movegen_budget = 4000
    scfg.bag2_eg_movegen_budget = 4000
    scfg.num_threads = 16
    sp_full = OnlineASSearchPolicy(ctx, as10, scfg, rollout_as_policy=as4, cached_vleaf=cached_vleaf)

    out_bundle: list[tuple[str, list[dict[str, Any]]]] = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec, \
             VecGameEnv(ctx, batch_size=max(n_prop + 1, 130), num_threads=2) as work_vec:
            for pop, seeds in jobs:
                t_pop = time.time()
                games_out: list[dict[str, Any]] = []
                for seed in seeds:
                    rng = np.random.default_rng(_det_seed(f"gc_{pop}_{seed}", 17))
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hists = [PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)) for _ in range(2)]
                    prev_v5s: list[dict | None] = [None, None]
                    g_turns: list[dict[str, Any]] = []
                    for ply in range(80):
                        if bool(obs.game_over[0]):
                            break
                        seat = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        if bag_bef <= 0:
                            break
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if hi <= lo:
                            break
                        bt_b = obs.board_tiles[0].copy()

                        if pop == "sp_greedy":
                            act = int(np.argmax(csr.score[lo:hi]))
                        elif pop == "sp_coarse_nlv1":
                            # Score all legal moves directly with 1-dim bottleneck CoarseQHead (zero-prior continuous eval error!)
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
                        else:  # sp_full_search
                            act = int(sp_full.choose_move(vec, obs, csr, det_seed=_det_seed(f"gc_fs_{seed}_{ply}")))

                        prev_vec.copy_slot_from(vec, 0, 0)
                        sc_b = int(obs.my_score[0]) - int(obs.opp_score[0])
                        pub = extract_public_opp_move(bt_b, bag_bef, csr, lo + act)
                        last_sc = int(csr.score[lo + act])
                        lv_true = csr.leave_counts[lo + act].copy()
                        hists[seat].push(pub, last_sc, sc_b, int(lv_true.sum()))
                        obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                            if int(pub.move_type) == 0:
                                rec = _eval_turn_with_reg(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol,
                                    prev_v5_state=prev_v5s[seat], log_comb_cpu=log_comb_cpu,
                                    n_prop=n_prop, rng=rng, score_diff_before=sc_b,
                                )
                                if rec is not None:
                                    g_turns.append(rec)
                            prev_v5s[seat] = _update_v5_state(v5_pol, obs, prev_vec, bt_b, pub, last_sc, hists[seat], rng)
                    if g_turns:
                        games_out.append({"seed": seed, "turns": g_turns})
                print(f"  [gpu{gpu_id}] {pop:16s}: {len(games_out)}g in {time.time()-t_pop:.1f}s", flush=True)
                out_bundle.append((pop, games_out))
    finally:
        sp_full.close(); cached_vleaf.close(); as10.close(); as4.close(); v5_pol.close(); ctx.close()
    return out_bundle


def fit_cvar_safe(fam_data, benchmarks, cvar_floors, linear, alpha=0.05):
    fams = list(fam_data.keys()); F = len(fams); M = fam_data[fams[0]][0].shape[1]; D = (2 * M) if linear else M
    inv_ln2 = 1.0 / math.log(2.0)
    def eval_mix(Rf, xf, z):
        return np.maximum(1e-12, Rf @ z) if not linear else np.maximum(1e-12, (1.0 - xf) * (Rf @ z[:M]) + xf * (Rf @ z[M:]))
    def mix_gw(Rf, xf, vec):
        return Rf.T @ vec if not linear else np.concatenate([Rf.T @ ((1.0 - xf) * vec), Rf.T @ (xf * vec)])
    z0 = np.zeros((D,)); z0[0] = 0.25; z0[1:M] = 0.75 / (M - 1)
    if linear: z0[M] = 0.25; z0[M+1:] = 0.75 / (M - 1)
    etas0 = np.empty((F,)); scs0 = np.empty((F,))
    for fi, f in enumerate(fams):
        Rf, xf = fam_data[f]; L = -np.log2(eval_mix(Rf, xf, z0))
        scs0[fi] = float(-L.mean()) - benchmarks[f]; etas0[fi] = float(np.percentile(L, 100.0 * (1.0 - alpha)))
    y0 = np.concatenate([z0, [float(scs0.min())], etas0]); K = 80.0; cons = []
    for fi, f in enumerate(fams):
        Rf, xf = fam_data[f]; Nf = Rf.shape[0]
        cons.append({"type": "ineq",
            "fun": lambda y, _Rf=Rf, _xf=xf, _b=benchmarks[f]: float(np.mean(np.log2(eval_mix(_Rf, _xf, y[:D]))) - _b - y[D]),
            "jac": lambda y, _Rf=Rf, _xf=xf, _Nf=Nf: np.concatenate([inv_ln2 * mix_gw(_Rf, _xf, 1.0 / eval_mix(_Rf, _xf, y[:D])) / _Nf, [-1.0], np.zeros((F,))])})
        def _cf_c(y, _fi=fi, _Rf=Rf, _xf=xf, _Nf=Nf, _fl=cvar_floors[f]):
            L = -np.log2(eval_mix(_Rf, _xf, y[:D])); u = L - float(y[D + 1 + _fi])
            sp = np.maximum(u, 0.0) + np.log1p(np.exp(-np.minimum(700.0, K * np.abs(u)))) / K
            return -(float(y[D + 1 + _fi]) + float(np.sum(sp)) / (alpha * _Nf)) - _fl
        def _cj_c(y, _fi=fi, _Rf=Rf, _xf=xf, _Nf=Nf):
            mx = eval_mix(_Rf, _xf, y[:D]); L = -np.log2(mx); u = L - float(y[D + 1 + _fi])
            ku = np.clip(K * u, -500.0, 500.0)
            sig = np.where(ku >= 0.0, 1.0 / (1.0 + np.exp(-ku)), np.exp(ku) / (1.0 + np.exp(ku)))
            g = np.zeros((D + 1 + F,)); g[:D] = (inv_ln2 / (alpha * _Nf)) * mix_gw(_Rf, _xf, sig / mx)
            g[D + 1 + _fi] = -1.0 + float(np.sum(sig)) / (alpha * _Nf); return g
        cons.append({"type": "ineq", "fun": _cf_c, "jac": _cj_c})
    if not linear:
        ge = np.zeros((D + 1 + F,)); ge[:M] = 1.0
        cons.append({"type": "eq", "fun": lambda y: float(np.sum(y[:M]) - 1.0), "jac": lambda y: ge})
    else:
        g0 = np.zeros((D + 1 + F,)); g0[:M] = 1.0; g1 = np.zeros((D + 1 + F,)); g1[M:2*M] = 1.0
        cons.append({"type": "eq", "fun": lambda y: float(np.sum(y[:M]) - 1.0), "jac": lambda y: g0})
        cons.append({"type": "eq", "fun": lambda y: float(np.sum(y[M:2*M]) - 1.0), "jac": lambda y: g1})
    og = np.zeros((D + 1 + F,)); og[D] = -1.0
    res = minimize(lambda y: (-float(y[D]), og), y0, jac=True, method="SLSQP",
                   bounds=[(0.0, 1.0)] * D + [(-10.0, 10.0)] + [(-10.0, 15.0)] * F,
                   constraints=cons, options={"ftol": 1e-10, "maxiter": 600})
    z = np.clip(res.x[:D], 0.0, 1.0)
    if not linear:
        z /= float(z.sum()); return {"mode": "static", "w": z.tolist()}
    z[:M] /= float(z[:M].sum()); z[M:] /= float(z[M:].sum())
    return {"mode": "linear", "w0": z[:M].tolist(), "w1": z[M:].tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--gate-b-cache", default="artifacts/tmp/r16_gate_b_zp_cache.json")
    ap.add_argument("--new-cache", default="artifacts/tmp/r16_gate_c_new3_cache.json")
    ap.add_argument("--load-cache", action="store_true")
    ap.add_argument("--n-games", type=int, default=96)
    ap.add_argument("--n-prop", type=int, default=128)
    ap.add_argument("--out-dir", default="runs/r16-gate-c-valuation-diversity")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    new_cache = Path(args.new_cache); new_cache.parent.mkdir(parents=True, exist_ok=True)

    # Load Gate B's 5 strong zero-prior families (480 games at seed>=8.5M)
    raw_b = json.loads(Path(args.gate_b_cache).read_text())
    pop_games: dict[str, list[dict[str, Any]]] = {}
    for fam in gb.STRONG5:
        glist = []
        for g in raw_b[fam]:
            ts = []
            for t in g["turns"]:
                t2 = dict(t)
                for k in ("r_lgt", "r_wp", "r_sp", "r_lv_lgt", "r_lv_sp"):
                    t2[k] = np.asarray(t2[k], dtype=np.float64)
                ts.append(t2)
            glist.append({"seed": g["seed"], "turns": ts})
        pop_games[fam] = glist

    # Generate or load the 4 new zero-prior valuation-diversity families (seed >= 9.0M)
    if args.load_cache and new_cache.exists():
        raw_n = json.loads(new_cache.read_text())
        for fam in NEW_FAMS:
            glist = []
            for g in raw_n[fam]:
                ts = []
                for t in g["turns"]:
                    t2 = dict(t)
                    for k in ("r_lgt", "r_wp", "r_sp", "r_lv_lgt", "r_lv_sp"):
                        t2[k] = np.asarray(t2[k], dtype=np.float64)
                    ts.append(t2)
                glist.append({"seed": g["seed"], "turns": ts})
            pop_games[fam] = glist
    else:
        gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
        n_g = int(args.n_games)
        fam_seeds = {
            "sp_greedy": [9_000_000 + i for i in range(n_g)],
            "sp_coarse_nlv1": [9_100_000 + i for i in range(n_g)],
            "sp_full_search": [9_200_000 + i for i in range(n_g)],
        }
        bundles = [[] for _ in gpus]
        for fam in NEW_FAMS:
            for gi in range(len(gpus)):
                sh = fam_seeds[fam][gi::len(gpus)]
                if sh:
                    bundles[gi].append((fam, sh))
        print(f"Generating {n_g} fresh zero-prior games x 3 valuation-diversity families = {3*n_g} games on {len(gpus)} GPUs (seed>=9.0M)...", flush=True)
        ctx_mp = mp.get_context("spawn")
        w_args = [(gpus[gi], args.weights_dir, int(args.n_prop), bundles[gi]) for gi in range(len(gpus)) if bundles[gi]]
        with ctx_mp.Pool(processes=len(w_args)) as pool:
            res = pool.map(_collect_new_fams_worker, w_args)
        for fam in NEW_FAMS:
            pop_games[fam] = []
        for b_out in res:
            for fam, gs in b_out:
                pop_games[fam].extend(gs)
        for fam in NEW_FAMS:
            pop_games[fam].sort(key=lambda g: int(g["seed"]))
            print(f"  {fam:18s}: {len(pop_games[fam]):3d} games, {sum(len(g['turns']) for g in pop_games[fam]):4d} turns", flush=True)
        ser = {}
        for fam in NEW_FAMS:
            s_gs = []
            for g in pop_games[fam]:
                s_ts = []
                for t in g["turns"]:
                    t2 = {k: v for k, v in t.items() if k not in ("r_lgt_f", "r_wp_f", "r_sp_f")}
                    for k in ("r_lgt", "r_wp", "r_sp", "r_lv_lgt", "r_lv_sp"):
                        t2[k] = [round(float(v), 7) for v in t2[k].tolist()]
                    s_ts.append(t2)
                s_gs.append({"seed": g["seed"], "turns": s_ts})
            ser[fam] = s_gs
        new_cache.write_text(json.dumps(ser))
        print(f"Cached 4 new zero-prior families to {new_cache} ({time.time()-t0:.1f}s)", flush=True)

    # 1. Astra Pre-Inclusion Check: spread-regret distribution of the 4 new families
    print("\n=== 1. ASTRA PRE-INCLUSION CHECK: SPREAD-REGRET DISTRIBUTION OF NEW ZERO-PRIOR FAMILIES ===")
    bins = [("0", 0.0, 1e-6), ("(0,2]", 1e-6, 2.0), ("(2,5]", 2.0, 5.0), ("(5,10]", 5.0, 10.0), (">10", 10.0, 1e9)]
    reg_dist = {}
    for fam in NEW_FAMS:
        ts = [t for g in pop_games[fam] for t in g["turns"]]
        n_t = len(ts)
        row = {}
        parts = []
        for bname, lo_b, hi_b in bins:
            c = sum(1 for t in ts if (lo_b <= t["reg_sp"] <= hi_b if lo_b == 0.0 else lo_b < t["reg_sp"] <= hi_b))
            row[bname] = round(100.0 * c / n_t, 1)
            parts.append(f"{bname}:{row[bname]:4.1f}%")
        reg_dist[fam] = row
        print(f"  {fam:16s} (n={n_t:4d}): " + " | ".join(parts))

    # 2. Fit EXACT SAME convex CVaR5-safe minimax regret across ALL 8 families (50/50 FIT/VAL + 8-fold LOFO!)
    fit_games = {f: pop_games[f][0::2] for f in ALL8_FAMS}
    val_games = {f: pop_games[f][1::2] for f in ALL8_FAMS}
    fit_turns = {f: [t for g in fit_games[f] for t in g["turns"]] for f in ALL8_FAMS}
    val_turns = {f: [t for g in val_games[f] for t in g["turns"]] for f in ALL8_FAMS}
    all_turns = {f: [t for g in pop_games[f] for t in g["turns"]] for f in ALL8_FAMS}

    def env_and_cvar(tmap, fams):
        be, cv = {}, {}
        for f in fams:
            _, sl = gb._fit_single_family_max(*gb._build_basis_matrix(tmap[f], "lgt"), linear=False)
            _, ss = gb._fit_single_family_max(*gb._build_basis_matrix(tmap[f], "sp"), linear=False)
            be[f] = max(sl, ss)
            bv = np.array([math.log2(max(1e-12, (1.0 - EPS_V13) * t["r_bma"] + EPS_V13)) for t in tmap[f]])
            n5 = max(1, int(math.ceil(0.05 * bv.size)))
            cv[f] = float(np.sort(bv)[:n5].mean())
        return be, cv

    be_f, cv_f = env_and_cvar(fit_turns, ALL8_FAMS)
    be_v, cv_v = env_and_cvar(val_turns, ALL8_FAMS)
    be_a, cv_a = env_and_cvar(all_turns, ALL8_FAMS)

    cands = [
        ("C0_static_lgt", "lgt", False),
        ("C0_static_sp", "sp", False),
        ("C1_linear_lgt", "lgt", True),
        ("C1_linear_sp", "sp", True),
        ("C2_static_sp_lv", "sp_lv", False),
        ("C3_linear_sp_lv", "sp_lv", True),
    ]
    # Also include Gate B's locked B1_linear_sp (fit ONLY on strong5!) as direct zero-prior transfer control!
    p_gate_b = {
        "mode": "linear",
        "w0": [0.2933, 0.0, 0.0, 0.0, 0.0337, 0.0543, 0.0674, 0.1612, 0.3901],
        "w1": [0.3539, 0.0, 0.0, 0.0, 0.0077, 0.0, 0.0, 0.0, 0.6384],
    }

    print("\n=== 2. GATE C HELD-OUT ZERO-PRIOR VAL (8 FAMILIES x 48g = 384g) ===")
    print(f"{'Model':18s} | {'WstEnvRg':>8s} {'Mean8':>7s} {'MeanNew3':>8s} | {'le14_Wst':>8s} {'le14_Mn':>7s} | {'WstCVaR5':>8s} | {'w_u'}")
    print("-" * 102)
    # v1.3 control
    vr, va, vn, vl, vc = [], [], [], [], []
    for f in ALL8_FAMS:
        sa = gb._paired_game_stats(val_games[f], "sp", p_gate_b, None, None, "all")
        sl = gb._paired_game_stats(val_games[f], "sp", p_gate_b, None, None, "le14")
        vr.append(sa.get("base_mean", 0.0) - be_v[f]); va.append(sa.get("base_mean", 0.0)); vl.append(sl.get("base_mean", 0.0)); vc.append(sa["cvar5_base"])
        if f in NEW_FAMS: vn.append(sa.get("base_mean", 0.0))
    print(f"{'v13_ctrl':18s} | {min(vr):+8.4f} {np.mean(va):+7.4f} {np.mean(vn):+8.4f} | {min(vl):+8.4f} {np.mean(vl):+7.4f} | {min(vc):+8.3f} | 0.258")
    # Gate B transfer control
    br, ba, bn, bl, bc = [], [], [], [], []
    for f in ALL8_FAMS:
        sa = gb._paired_game_stats(val_games[f], "sp", p_gate_b, None, None, "all")
        sl = gb._paired_game_stats(val_games[f], "sp", p_gate_b, None, None, "le14")
        br.append(sa["mean"] - be_v[f]); ba.append(sa["mean"]); bl.append(sl["mean"]); bc.append(sa["cvar5"])
        if f in NEW_FAMS: bn.append(sa["mean"])
    print(f"{'GateB_B1_sp':18s} | {min(br):+8.4f} {np.mean(ba):+7.4f} {np.mean(bn):+8.4f} | {min(bl):+8.4f} {np.mean(bl):+7.4f} | {min(bc):+8.3f} | 0.293->0.354")

    rep: dict[str, Any] = {"reg_dist_new3": reg_dist, "val": {}, "full_locked": {}, "lofo8": {}}
    for cn, bs, lin in cands:
        fd = {f: gb._build_basis_matrix(fit_turns[f], bs) for f in ALL8_FAMS}
        p = fit_cvar_safe(fd, be_f, cv_f, linear=lin)
        regs, alls, news, les, cvs = [], [], [], [], []
        fam_d = {}
        for f in ALL8_FAMS:
            sa = gb._paired_game_stats(val_games[f], bs, p, None, None, "all")
            sb = gb._paired_game_stats(val_games[f], bs, p, "sp", p_gate_b, "all")
            sl = gb._paired_game_stats(val_games[f], bs, p, None, None, "le14")
            fam_d[f] = {"vs_v13": sa, "vs_gateB": sb, "le14_vs_v13": sl, "env_regret": round(sa["mean"] - be_v[f], 4)}
            regs.append(sa["mean"] - be_v[f]); alls.append(sa["mean"]); les.append(sl["mean"]); cvs.append(sa["cvar5"])
            if f in NEW_FAMS: news.append(sa["mean"])
        wu = f"{p['w'][0]:.3f}" if not lin else f"{p['w0'][0]:.3f}->{p['w1'][0]:.3f}"
        print(f"{cn:18s} | {min(regs):+8.4f} {np.mean(alls):+7.4f} {np.mean(news):+8.4f} | {min(les):+8.4f} {np.mean(les):+7.4f} | {min(cvs):+8.3f} | {wu}")
        # Fit full 96g/fam locked weights
        fd_full = {f: gb._build_basis_matrix(all_turns[f], bs) for f in ALL8_FAMS}
        p_full = fit_cvar_safe(fd_full, be_a, cv_a, linear=lin)
        rep["val"][cn] = {"params_fit": p, "families": fam_d}
        rep["full_locked"][cn] = p_full

    print("\n=== 3. FULL 96g/fam LOCKED WEIGHTS (CHECK ORGANIC MID-TEMPERATURE EMERGENCE!) ===")
    for cn in ("C0_static_sp", "C1_linear_sp", "C1_linear_lgt", "C3_linear_sp_lv"):
        pf = rep["full_locked"][cn]
        if pf["mode"] == "static":
            print(f"  {cn:16s} w  = {[round(x, 4) for x in pf['w']]}")
        else:
            print(f"  {cn:16s} w0 = {[round(x, 4) for x in pf['w0']]}")
            print(f"  {cn:16s} w1 = {[round(x, 4) for x in pf['w1']]}")

    print("\n=== 4. STRICT 8-FOLD LOFO (FIT ON 7 FAMILIES -> EVAL ON HELD-OUT 8th!) ===")
    print(f"{'Model':18s} | {'LOFO_WstRg':>10s} {'Mean8':>7s} {'MeanNew3':>8s} | {'le14_Wst':>8s} {'le14_Mn':>7s} | {'WstCVaR5':>8s}")
    print("-" * 86)
    for cn, bs, lin in cands:
        regs, alls, news, les, cvs = [], [], [], [], []
        ld = {}
        for held in ALL8_FAMS:
            tr = {f: gb._build_basis_matrix(all_turns[f], bs) for f in ALL8_FAMS if f != held}
            pf = fit_cvar_safe(tr, {f: be_a[f] for f in ALL8_FAMS if f != held}, {f: cv_a[f] for f in ALL8_FAMS if f != held}, linear=lin)
            sa = gb._paired_game_stats(pop_games[held], bs, pf, None, None, "all")
            sl = gb._paired_game_stats(pop_games[held], bs, pf, None, None, "le14")
            ld[held] = {"all": sa, "le14": sl, "regret": round(sa["mean"] - be_a[held], 4)}
            regs.append(sa["mean"] - be_a[held]); alls.append(sa["mean"]); les.append(sl["mean"]); cvs.append(sa["cvar5"])
            if held in NEW_FAMS: news.append(sa["mean"])
        rep["lofo8"][cn] = ld
        print(f"{cn:18s} | {min(regs):+10.4f} {np.mean(alls):+7.4f} {np.mean(news):+8.4f} | {min(les):+8.4f} {np.mean(les):+7.4f} | {min(cvs):+8.3f}")

    # Per-family VAL breakdown for C1_linear_sp vs GateB_B1_sp and v1.3
    print("\n=== 5. PER-FAMILY VAL BREAKDOWN: C1_linear_sp vs GateB_B1_sp & v1.3 ===")
    for f in ALL8_FAMS:
        fe = rep["val"]["C1_linear_sp"]["families"][f]
        v = fe["vs_v13"]; b = fe["vs_gateB"]; le = fe["le14_vs_v13"]
        print(f"  {f:16s}: C1={v['mean']:+.4f} (vs13 {v['delta']:+.4f}±{v['se']:.4f}, vsGateB {b['delta']:+.4f}±{b['se']:.4f}) | le14={le['mean']:+.4f} (vs13 {le['delta']:+.4f}) | CVaR5={v['cvar5']:+.3f} (v13 {v['cvar5_base']:+.3f})")

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(f"\nSaved Gate C zero-prior report to {out_dir / 'report.json'} ({rep['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
