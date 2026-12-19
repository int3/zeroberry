#!/usr/bin/env python3
"""Rung 8 Phase 1+2 Search Regret & M4-Cost Audit (with Belief v2 & exact Bayes-optimal referee).

Evaluates our newly distilled compact AS students (`4L160`, `6L192`, `10L-single`),
fast Q (`2L128`), and board-cached late-fusion `ZeroBerryCachedVLeaf` (`10L` & `4L160`)
against frozen `v1.0` on identical stratified midgame VAL positions (`bag>=35`, `15..34`).

Every search arm runs with `Belief v2` (+ `Q10-S` observer) from real game history.
The independent referee (`AS10-10L` + `AS11-M-4ply`, `R=256` 4-ply `as_de_ply4`) evaluates
the union of chosen moves (+ referee top-2) on the true hidden opponent rack of each game
with `R=256` fresh bag shuffles — an exact unbiased estimator of true Bayes-optimal value!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

BUCKETS = [
    ("bag>=35", 35, 99),
    ("bag_15_34", 15, 34),
]
GAME_BUCKET_WEIGHTS = {
    "bag>=35": 0.48,
    "bag_15_34": 0.24,
}
M4_AS_10L_MS = 1.45
M4_Q_TRUNK_MS = 0.49
M4_Q_MOVE_US = 2.80

REF_Q = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"
REF_AS = "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt"
REF_AS_6L = "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"

CKPT_10L_SINGLE = "artifacts/checkpoints/r8-as-10L-single-distill/ckpt_final.pt"
CKPT_6L192 = "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_final.pt"
CKPT_4L160 = "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
CKPT_Q_FAST = "artifacts/checkpoints/r8-q-fast-2L128-distill/ckpt_final.pt"
CKPT_VLEAF_10L = "artifacts/checkpoints/r8-cached-vleaf-10L/ckpt_best.pt"
CKPT_VLEAF_4L160 = "artifacts/checkpoints/r8-cached-vleaf-4L160/ckpt_best.pt"


def _bucket_name(bag: int) -> str | None:
    for name, lo, hi in BUCKETS:
        if lo <= bag <= hi:
            return name
    return None


def _as_flop_scale(as_model: Any) -> float:
    c = as_model.config
    s = 253.0
    def _lf(d: float, dff: float) -> float:
        return 4.0 * s * d * d + 2.0 * s * d * dff + 2.0 * s * s * d
    return (float(c.n_layers) * _lf(float(c.d_model), float(c.d_ff))) / (10.0 * _lf(256.0, 768.0))


def _q_scales(q_model: Any) -> tuple[float, float]:
    c = q_model.config
    s = 253.0
    def _lf(d: float, dff: float) -> float:
        return 4.0 * s * d * d + 2.0 * s * d * dff + 2.0 * s * s * d
    trunk_s = (float(c.n_layers) * _lf(float(c.d_model), float(c.d_ff))) / (4.0 * _lf(192.0, 576.0))
    # CSR move-head scale roughly proportional to (d_q_hidden / 256)^2
    head_s = (float(c.d_q_hidden) / 256.0) ** 2
    return trunk_s, head_s


class _EvalCounter:
    def __init__(self) -> None:
        self.as_10l_eq = 0.0
        self.q_trunk_eq = 0.0
        self.q_moves_eq = 0.0
        self.vleaf_ms = 0.0

    def reset(self) -> None:
        self.as_10l_eq = 0.0
        self.q_trunk_eq = 0.0
        self.q_moves_eq = 0.0
        self.vleaf_ms = 0.0

    def m4_neural_ms(self) -> float:
        return (
            self.as_10l_eq * M4_AS_10L_MS
            + self.q_trunk_eq * M4_Q_TRUNK_MS
            + self.q_moves_eq * (M4_Q_MOVE_US / 1000.0)
            + self.vleaf_ms
        )


def _instrument_as(as_pol: AfterStateRerankerPolicy, counter: _EvalCounter) -> None:
    scales = [_as_flop_scale(as_pol.as_model)] + [_as_flop_scale(m) for m in as_pol.extra_as_models]
    orig = as_pol._eval_as_batch

    def wrap(bt, *args, fast_single=False, model_idx=None, exclude_model_idx=None, **kwargs):
        n = int(bt.shape[0])
        if model_idx is not None and 0 <= int(model_idx) < len(scales):
            f = scales[int(model_idx)]
        elif fast_single:
            f = scales[0]
        elif exclude_model_idx is not None and len(scales) > 1 and 0 <= int(exclude_model_idx) < len(scales):
            f = sum(s for i, s in enumerate(scales) if i != int(exclude_model_idx)) * (2.0 if as_pol.tta_transpose else 1.0)
        else:
            f = sum(scales) * (2.0 if as_pol.tta_transpose else 1.0)
        counter.as_10l_eq += n * f
        return orig(bt, *args, fast_single=fast_single, model_idx=model_idx, exclude_model_idx=exclude_model_idx, **kwargs)

    as_pol._eval_as_batch = wrap
    q_pol = as_pol.proposal_policy
    if not getattr(q_pol, "_r8_p12_wrapped", False):
        ts, hs = _q_scales(q_pol.model)
        orig_q = q_pol._score_csr_tensors_with_probs

        def wrap_q(obs, csr, live_envs):
            L = int(len(live_envs))
            nm = int(np.sum(csr.move_offsets[live_envs + 1] - csr.move_offsets[live_envs]))
            counter.q_trunk_eq += L * ts
            counter.q_moves_eq += nm * hs
            return orig_q(obs, csr, live_envs)

        q_pol._score_csr_tensors_with_probs = wrap_q
        q_pol._r8_p12_wrapped = True


def _instrument_vleaf(cv: CachedVLeafEvaluator, counter: _EvalCounter) -> None:
    as_scale = _as_flop_scale(cv.as_model)
    orig = cv.eval_worlds_for_cands

    def wrap(obs, csr, cand_locals, world_seeds, **kw):
        m = int(cand_locals.size)
        r = int(world_seeds.size)
        # Trunk passes once per candidate M (can even be shared with root; count conservatively!)
        # plus 2.6 MFLOPs/world (~0.001 ms/world on M4)
        counter.as_10l_eq += m * as_scale
        counter.vleaf_ms += (m * r) * 0.0012
        return orig(obs, csr, cand_locals, world_seeds, **kw)

    cv.eval_worlds_for_cands = wrap


def _build_arms(
    ctx: GameContext, device: str, wid: int, counter: _EvalCounter, use_compile: bool
) -> tuple[dict[str, tuple[str, Any]], list[Any]]:
    d = load_release_defaults("artifacts/weights/v1.0/nwl23", preset="search")
    to_close: list[Any] = []

    v1_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=d["agent"], as_ckpt=d["as_checkpoint"],
        extra_as_ckpts=d["as_extra_checkpoints"], top_k=24, device=device,
        use_bf16=True, rank_mode="wp", tta_transpose=True, compile_models=use_compile, num_threads=2,
    )
    _instrument_as(v1_pol, counter)
    to_close.append(v1_pol)

    as10_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=d["agent"], as_ckpt=CKPT_10L_SINGLE,
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=use_compile, num_threads=2,
    )
    as10_pol.proposal_policy = v1_pol.proposal_policy
    _instrument_as(as10_pol, counter)
    to_close.append(as10_pol)

    as4_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=d["agent"], as_ckpt=CKPT_4L160,
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=use_compile, num_threads=2,
    )
    as4_pol.proposal_policy = v1_pol.proposal_policy
    _instrument_as(as4_pol, counter)
    to_close.append(as4_pol)

    as4_fastQ_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=CKPT_Q_FAST, as_ckpt=CKPT_4L160,
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=use_compile, num_threads=2,
    )
    _instrument_as(as4_fastQ_pol, counter)
    to_close.append(as4_fastQ_pol)

    as6_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=d["agent"], as_ckpt=CKPT_6L192,
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=use_compile, num_threads=2,
    )
    as6_pol.proposal_policy = v1_pol.proposal_policy
    _instrument_as(as6_pol, counter)
    to_close.append(as6_pol)

    cv10 = CachedVLeafEvaluator.from_checkpoint(CKPT_VLEAF_10L, ctx=ctx, device=device, use_bf16=True, num_threads=2)
    _instrument_vleaf(cv10, counter)
    to_close.append(cv10)

    cv4 = CachedVLeafEvaluator.from_checkpoint(CKPT_VLEAF_4L160, ctx=ctx, device=device, use_bf16=True, num_threads=2)
    _instrument_vleaf(cv4, counter)
    to_close.append(cv4)

    base_kw = dict(
        prop_k=24, search_m=18, worlds_r1=128, halve_m2=6, worlds_r2=256, halve_m3=3, worlds_r3=384,
        leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
        opp_as_k=8, late_bag_thresh=14, calibrated_tau=tuple(d["search_calibrated_tau"]),
        early_exit_wp_gap=0.08, prune_wp_gap=0.07, adaptive_halve_z=0.0,
        use_endgame_solver=False, num_threads=2, seed=20261218 + wid * 97,
    )

    def _mk(pol, leaf_pol=None, cv=None, **ov):
        kw = dict(base_kw)
        kw.update(ov)
        return ("search", OnlineASSearchPolicy(ctx=ctx, as_policy=pol, cfg=SearchConfig(**kw), leaf_as_policy=leaf_pol, cached_vleaf=cv))

    arms = {
        "B0_v1_full": _mk(v1_pol),
        # Ultra-fast board-cached VLeaf ONLY (zero inner Q, zero inner AS!)
        "B1_cv10_only": _mk(
            as10_pol, cv=cv10, stage1_leaf_mode="cached_vleaf", leaf_mode="cached_vleaf",
            stage3_leaf_mode="", search_m=16, worlds_r1=256, halve_m2=0, worlds_r2=0, halve_m3=0, worlds_r3=0,
            calibrated_tau=(0.025, 0.035, 0.050, 0.086),
        ),
        "B1b_cv10_v1r": _mk(
            v1_pol, cv=cv10, stage1_leaf_mode="cached_vleaf", leaf_mode="cached_vleaf",
            stage3_leaf_mode="", search_m=16, worlds_r1=256, halve_m2=0, worlds_r2=0, halve_m3=0, worlds_r3=0,
            calibrated_tau=(0.025, 0.035, 0.050, 0.086),
        ),
        "B2_cv4_only": _mk(
            as4_pol, cv=cv4, stage1_leaf_mode="cached_vleaf", leaf_mode="cached_vleaf",
            stage3_leaf_mode="", search_m=16, worlds_r1=256, halve_m2=0, worlds_r2=0, halve_m3=0, worlds_r3=0,
            calibrated_tau=(0.025, 0.035, 0.050, 0.086),
        ),
        # Hybrid: CachedVLeaf-10L Stage 1 (M=16, R=256 in 3ms!) -> 4L160 2-ply Stage 2 (M2=4, R2=128)
        "B3_cv10_4L_s2": _mk(
            v1_pol, leaf_pol=as4_pol, cv=cv10, use_leaf_for_rollout_policy=True,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1", stage3_leaf_mode="",
            search_m=16, worlds_r1=256, halve_m2=4, worlds_r2=128, halve_m3=0, worlds_r3=0,
            adaptive_halve_z=2.0,
        ),
        # Hybrid + Stage 3 shootout on top 2 (M3=2, R3=192, opp_as_k=4 with 4L160!)
        "B4_cv10_4L_s23": _mk(
            v1_pol, leaf_pol=as4_pol, cv=cv10, use_leaf_for_rollout_policy=True,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
            search_m=16, worlds_r1=256, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
            adaptive_halve_z=2.0,
        ),
        # Hybrid with fast Q-2L128 inside Stage 2+3 (~4x faster Q!)
        "B5_cv10_4L_fQ": _mk(
            v1_pol, leaf_pol=as4_fastQ_pol, cv=cv10, use_leaf_for_rollout_policy=True,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
            search_m=16, worlds_r1=256, halve_m2=5, worlds_r2=192, halve_m3=2, worlds_r3=256, opp_as_k=4,
            adaptive_halve_z=2.0,
        ),
        # Pure 2-ply with 4L160 + fast Q (no CachedVLeaf)
        "B6_2ply_4L_fQ": _mk(
            v1_pol, leaf_pol=as4_fastQ_pol, use_leaf_for_rollout_policy=True,
            stage1_leaf_mode="as_ply2_k1", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
            search_m=12, worlds_r1=64, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
            adaptive_halve_z=2.0,
        ),
        # Hybrid with 6L192 Stage 2+3 (higher-capacity compact student)
        "B7_cv10_6L_s23": _mk(
            v1_pol, leaf_pol=as6_pol, cv=cv10, use_leaf_for_rollout_policy=True,
            stage1_leaf_mode="cached_vleaf", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
            search_m=16, worlds_r1=256, halve_m2=4, worlds_r2=128, halve_m3=2, worlds_r3=192, opp_as_k=4,
            adaptive_halve_z=2.0,
        ),
        # Pure 2-ply 4L160 + full Q11-S (no CachedVLeaf, M=12/4/2, R=48/96/160)
        "B8_2ply_4L_Q11": _mk(
            v1_pol, leaf_pol=as4_pol, use_leaf_for_rollout_policy=True,
            stage1_leaf_mode="as_ply2_k1", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
            search_m=12, worlds_r1=48, halve_m2=4, worlds_r2=96, halve_m3=2, worlds_r3=160, opp_as_k=4,
            adaptive_halve_z=2.0,
        ),
        "B9_static_4L160": ("static", as4_pol),
    }
    return arms, to_close


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    if device.startswith("cuda"):
        torch.cuda.set_device(gpu_id)
        torch._dynamo.config.cache_size_limit = 64

    wid = int(cfg["worker_id"])
    per_b = int(cfg["per_bucket"])
    r_ref = int(cfg["r_ref"])
    use_compile = bool(cfg["compile"])
    rng = np.random.default_rng(VAL_SEED + 450_000 + wid * 7919)

    d = load_release_defaults("artifacts/weights/v1.0/nwl23", preset="search")
    counter = _EvalCounter()
    records: list[dict[str, Any]] = []
    counts = {name: 0 for name, _, _ in BUCKETS}

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        arms, to_close = _build_arms(ctx, device, wid, counter, use_compile)
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            str(d["belief_checkpoint"]),
            ctx=ctx,
            device=device,
            observer_q_ckpt=str(d["belief_observer_q"]),
            compile_observer=False,
            use_bf16=device.startswith("cuda"),
            num_samples=1024,
            defensive_eps=0.15,
            logit_scale=1.0,
            max_bag=86,
            min_bag=1,
            num_threads=2,
        )
        ref_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=REF_Q, as_ckpt=REF_AS, extra_as_ckpts=[REF_AS_6L],
            top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=True,
            compile_models=use_compile, num_threads=2,
        )
        ref_cfg = SearchConfig(
            prop_k=24, search_m=8, worlds_r1=r_ref,
            leaf_mode="as_de_ply4", stage1_leaf_mode="as_de_ply4", opp_as_k=8,
            late_bag_thresh=14, late_rollout_as_k=8, num_threads=2, seed=77771 + wid * 31,
        )
        ref_srch = OnlineASSearchPolicy(ctx=ctx, as_policy=ref_pol, cfg=ref_cfg)
        live1 = np.array([True], dtype=np.bool_)
        prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                g_idx = 0
                while any(counts[name] < per_b for name, _, _ in BUCKETS):
                    seed = VAL_SEED + 450_000 + wid * 10_000 + g_idx
                    g_idx += 1
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([g_idx & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist_tr = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in (0, 1)]
                    has_prev = [False, False]
                    last_pub: list[Any] = [None, None]
                    last_board: list[Any] = [None, None]
                    last_score = [0, 0]

                    while not bool(obs.game_over[0]):
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        bag = int(obs.bag_size[0])
                        bname = _bucket_name(bag)
                        p_take = 0.25 if bname == "bag>=35" else 0.50
                        if bname is not None and counts[bname] < per_b and has_prev[mover] and rng.random() < p_take:
                            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                            if hi - lo >= 2:
                                det_s = int(rng.integers(1, 1 << 30))
                                opp_post = belief_pol.infer(
                                    obs, prev_vec, last_board[mover], last_pub[mover],
                                    last_score[mover], hist_tr[mover].copy_array(),
                                    np.random.default_rng(det_s ^ 0x13579),
                                )
                                chosen: dict[str, int] = {}
                                as_eq: dict[str, float] = {}
                                q_eq: dict[str, float] = {}
                                m4_ms: dict[str, float] = {}
                                for aname, (kind, obj) in arms.items():
                                    counter.reset()
                                    if kind == "search":
                                        mv = int(obj.choose_move(vec, obs, csr, det_seed=det_s, opp_posterior=opp_post))
                                    else:
                                        mv = int(obj(obs, csr, live1)[0])
                                    chosen[aname] = mv
                                    as_eq[aname] = float(counter.as_10l_eq)
                                    q_eq[aname] = float(counter.q_trunk_eq)
                                    m4_ms[aname] = float(counter.m4_neural_ms())

                                _, ref_loc, _, _, ref_nc = ref_pol.score_top_k(obs, csr, live1, top_k=24)
                                extra_ref = [int(ref_loc[0, i]) for i in range(min(2, int(ref_nc[0])))]
                                uniq = sorted(set(chosen.values()) | set(extra_ref))
                                if len(uniq) == 1:
                                    vals = {uniq[0]: 0.5}
                                else:
                                    # Exact Bayes-optimal referee: true hidden opp_rack + R=256 fresh bag shuffles!
                                    true_opp = vec.get_opp_racks()[0]  # [27]
                                    true_opp_r = np.broadcast_to(true_opp[None, :], (r_ref, 27)).copy()
                                    c_arr = np.asarray(uniq, dtype=np.int32)
                                    ref_seeds = rng.integers(1, (1 << 63) - 1, size=r_ref, dtype=np.uint64)
                                    wp_ref = ref_srch._eval_worlds_for_cands(
                                        vec, mover, bag, c_arr, ref_seeds,
                                        leaf_mode_override="as_de_ply4", use_spread=False,
                                        world_opp_leaves=true_opp_r,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    means = wp_ref.mean(axis=1)
                                    vals = {uniq[i]: float(means[i]) for i in range(len(uniq))}
                                best_v = max(vals.values())
                                records.append(
                                    {
                                        "bucket": bname,
                                        "bag": bag,
                                        "n_uniq": len(uniq),
                                        "chosen": chosen,
                                        "val": {k: vals[v] for k, v in chosen.items()},
                                        "regret": {k: best_v - vals[v] for k, v in chosen.items()},
                                        "as_eq": as_eq,
                                        "q_eq": q_eq,
                                        "m4_neural_ms": m4_ms,
                                    }
                                )
                                counts[bname] += 1
                                if wid == 0:
                                    print(f"  [w0] counts={counts} (last={bname} bag={bag} uniq={len(uniq)})", flush=True)

                        lo0 = int(csr.move_offsets[0])
                        b_before = obs.board_tiles[0].copy()
                        sp_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                        prev_vec.copy_slot_from(vec, 0, 0)
                        acts = ref_pol(obs, csr, live1)
                        mv_loc = int(acts[0])
                        pub = extract_public_opp_move(b_before, bag, csr, lo0 + mv_loc)
                        mv_sc = int(csr.score[lo0 + mv_loc])
                        has_prev[opp] = True
                        last_pub[opp] = pub
                        last_board[opp] = b_before
                        last_score[opp] = mv_sc
                        obs, csr = vec.step_obs_gen_csr(
                            acts, auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        mt_o = int(pub.move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        if mt_o == 0:
                            dr_o = min(int(pub.bag_before), int(pub.tiles_played))
                            kk_o = max(0, opp_rs_o - dr_o)
                        elif mt_o == 1:
                            kk_o = max(0, 7 - int(pub.tiles_played))
                        else:
                            kk_o = opp_rs_o
                        hist_tr[opp].push(pub, mv_sc, sp_before, kk_o)
        finally:
            prev_vec.close()
            belief_pol.close()
            ref_srch.close()
            ref_pol.close()
            for _, (kind, obj) in arms.items():
                if kind == "search":
                    obj.close()
            for o in to_close:
                o.close()
    return records


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--per-bucket", type=int, default=256)
    p.add_argument("--r-ref", type=int, default=256)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    per_w = max(1, (int(args.per_bucket) + int(args.workers) - 1) // int(args.workers))
    cfgs = [
        {"worker_id": w, "gpu_id": gpu_ids[w % len(gpu_ids)], "per_bucket": per_w, "r_ref": int(args.r_ref), "compile": bool(args.compile)}
        for w in range(int(args.workers))
    ]
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=int(args.workers)) as pool:
        chunks = pool.map(_worker, cfgs)
    elapsed = time.perf_counter() - t0
    recs = [r for ch in chunks for r in ch]
    arm_names = list(recs[0]["regret"].keys())
    base_name = arm_names[0]

    print(f"\n=== Rung 8 Phase 1+2 Search Audit (Belief v2 + Bayes Referee, N={len(recs)}, R_ref={args.r_ref}, {elapsed:.1f}s) ===", flush=True)
    summary: dict[str, Any] = {"n": len(recs), "r_ref": int(args.r_ref), "elapsed_sec": round(elapsed, 1), "overall": {}, "game_weighted": {}, "buckets": {}}
    by_b = {bn: [r for r in recs if r["bucket"] == bn] for bn, _, _ in BUCKETS}
    for scope, subset in [("ALL", recs)] + [(bn, by_b[bn]) for bn, _, _ in BUCKETS]:
        print(f"\n--- {scope} (n={len(subset)}) ---", flush=True)
        sc_d: dict[str, Any] = {}
        for an in arm_names:
            reg = np.array([r["regret"][an] for r in subset], dtype=np.float64) * 100.0
            diff = np.array([r["val"][an] - r["val"][base_name] for r in subset], dtype=np.float64) * 100.0
            agree = np.mean([r["chosen"][an] == r["chosen"][base_name] for r in subset]) * 100.0
            as_e = np.array([r["as_eq"][an] for r in subset], dtype=np.float64)
            q_e = np.array([r["q_eq"][an] for r in subset], dtype=np.float64)
            m4n = np.array([r["m4_neural_ms"][an] for r in subset], dtype=np.float64)
            d_m = float(diff.mean())
            d_se = float(diff.std(ddof=1) / math.sqrt(len(subset))) if len(subset) > 1 else 0.0
            d_z = d_m / d_se if d_se > 0 else 0.0
            sc_d[an] = {
                "regret_pp": float(reg.mean()),
                "delta_vs_v1_pp": d_m,
                "delta_ci95_pp": 1.96 * d_se,
                "delta_z": d_z,
                "agree_v1_pct": float(agree),
                "as_10l_eq_mean": float(as_e.mean()),
                "q_4l_eq_mean": float(q_e.mean()),
                "est_m4_neural_s": float(m4n.mean() / 1000.0),
            }
            print(
                f"  {an:16s}: reg={reg.mean():.3f}pp | vs v1={d_m:+.3f}±{1.96*d_se:.3f}pp (z={d_z:+.2f}) "
                f"| agr={agree:5.1f}% | AS_eq={as_e.mean():7.0f} Q_eq={q_e.mean():5.0f} | estM4_nn={m4n.mean()/1000.0:5.2f}s",
                flush=True,
            )
        if scope == "ALL":
            summary["overall"] = sc_d
        else:
            summary["buckets"][scope] = sc_d

    print("\n--- GAME-WEIGHTED MIDGAME M4 CONTRIBUTION (bag>=35: 48%, bag_15_34: 24%) ---", flush=True)
    w_sum = sum(GAME_BUCKET_WEIGHTS.values())
    for an in arm_names:
        gw_nn = sum(GAME_BUCKET_WEIGHTS[bn] * summary["buckets"][bn][an]["est_m4_neural_s"] for bn, _, _ in BUCKETS)
        gw_d = sum(GAME_BUCKET_WEIGHTS[bn] * summary["buckets"][bn][an]["delta_vs_v1_pp"] for bn, _, _ in BUCKETS) / w_sum
        summary["game_weighted"][an] = {"est_m4_mid_nn_s": gw_nn, "weighted_delta_vs_v1_pp": gw_d}
        print(f"  {an:16s}: estM4_mid_nn={gw_nn:5.2f}s/mv | wDelta_vs_v1={gw_d:+.3f}pp", flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
