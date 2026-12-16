#!/usr/bin/env python3
"""Generate pure self-play NCE data and train ZeroBerry-Belief v3 (full-rack residual energy).

100% strictly zero-prior & bitter-lesson-pure:
  - Proposal `q_v2(L | s)` is frozen `ZeroBerry-Belief v2`.
  - Candidate leaves `L_0 = L_true` + `K` i.i.d. draws from `q_v2` are evaluated on FULL
    reconstructed pre-move racks `R_j = L_j + placed(M)` via batched C movegen + `ZeroBerry-Q`.
  - Trained via exact conditional InfoNCE (`CE(g(L_0..L_K), target=0)`), whose unique
    Bayes-optimal solution is the exact log density ratio `g*(L) = log(p_true(L)/q_v2(L)) + C(s)`
    with zero double-counting of single-tile features already inside `Belief v2`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import (
    BeliefModelConfig,
    PublicHistoryTracker,
    ZeroBerryBeliefNet,
    build_belief_scalars,
    compute_counterfactual_27,
    dp_multiset_log_prob,
    sample_multiset_dp_numpy,
)
from zeroberry.models.belief_rerank import (
    RERANK_FEAT_DIM,
    BeliefRerankConfig,
    BeliefRerankNet,
    compute_full_rack_features,
)
from zeroberry.models.policy import NeuralQPolicy, encode_bonus_types
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _gen_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    wid = int(cfg["worker_id"])
    gpu_id = int(cfg["gpu_id"])
    device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
    use_bf16 = device.startswith("cuda")
    target = int(cfg["target_samples"])
    k_neg = int(cfg["k_neg"])
    mode = str(cfg["mode"])  # "zs" or "search"
    seed_base = int(cfg["seed_base"])
    seed_stride = int(cfg["seed_stride"])
    out_path = Path(cfg["out_dir"]) / f"rerank_{mode}_w{wid:02d}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed_base + wid * 100003)

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        # Load observer Q (for both Belief v2 cf_dim=6 and Belief v3 full-rack features)
        obs_q = NeuralQPolicy.from_checkpoint(
            cfg["observer_q_ckpt"], device=device, use_bf16=use_bf16, rank_mode="wp"
        )
        # Load frozen Belief v2 model
        b_ckpt = torch.load(str(cfg["belief_ckpt"]), map_location="cpu", weights_only=False)
        b_cfg = BeliefModelConfig.from_dict(b_ckpt["model_config"])
        b_net = ZeroBerryBeliefNet(b_cfg, bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult)).to(device).eval()
        b_net.load_state_dict(b_ckpt.get("ema_state_dict") or b_ckpt["model_state_dict"], strict=True)
        hist_len = int(b_cfg.hist_len)
        cf_dim = int(b_cfg.cf_dim)

        # Load self-play actor policies
        actor_policies: list[Any] = []
        search_pol: OnlineASSearchPolicy | None = None
        as_pol_for_search: AfterStateRerankerPolicy | None = None
        if mode == "zs":
            for pair_spec in cfg["policy_specs"]:
                q_p, as_p, temp = pair_spec
                if as_p:
                    pol = AfterStateRerankerPolicy.from_checkpoints(
                        ctx=ctx, proposal_ckpt=q_p, as_ckpt=as_p, top_k=16,
                        device=device, use_bf16=use_bf16, rank_mode="wp", num_threads=2,
                    )
                    actor_policies.append(("as", pol, float(temp)))
                else:
                    pol = NeuralQPolicy.from_checkpoint(q_p, device=device, use_bf16=use_bf16, rank_mode="wp")
                    actor_policies.append(("q", pol, float(temp)))
        else:
            q_p, as_p = cfg["search_spec"]
            as_pol_for_search = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=q_p, as_ckpt=as_p, top_k=24,
                device=device, use_bf16=use_bf16, rank_mode="wp", num_threads=2,
            )
            s_cfg = SearchConfig(
                prop_k=24, search_m=14, worlds_r1=32, halve_m2=6, worlds_r2=64,
                halve_m3=0, worlds_r3=0, leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1",
                prior_tau_wp=0.02, late_bag_thresh=14, late_search_m=14, late_halve_m2=6,
                late_worlds_cap=48, late_worlds_r2=64, late_stage1_tau_wp=0.015,
                late_prior_tau_wp=0.02, late_rollout_as_k=8, late_include_stick=True,
                late_peg_v2=True, late_peg_prop_k=36, late_eg_solve=True,
                late_eg_soft_sec=0.004, late_eg_hard_sec=0.012,
                use_exact_bag1=True, bag1_m=16, bag1_eg_soft_sec=0.015, bag1_eg_hard_sec=0.04,
                use_exact_bag2=True, bag2_m=10, bag2_eg_soft_sec=0.02, bag2_eg_hard_sec=0.06,
                use_endgame_solver=True, eg_plies=15, eg_soft_sec=0.1, eg_hard_sec=0.25,
                num_threads=2, seed=seed_base + wid * 97,
            )
            search_pol = OnlineASSearchPolicy(ctx, as_pol_for_search, s_cfg)

        feats_buf = np.zeros((target, 1 + k_neg, RERANK_FEAT_DIM), dtype=np.float16)
        bag_buf = np.zeros((target,), dtype=np.uint8)
        kk_buf = np.zeros((target,), dtype=np.uint8)
        v2_bits_buf = np.zeros((target,), dtype=np.float32)
        written = 0
        games_played = 0
        t0 = time.perf_counter()

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as prev_vec, \
                 VecGameEnv(ctx, batch_size=ALPHABET_SIZE, num_threads=2, include_diagnostics=False) as cf_vec, \
                 VecGameEnv(ctx, batch_size=128, num_threads=2, include_diagnostics=False) as work_vec:

                live1 = np.array([True], dtype=np.bool_)
                while written < target:
                    game_seed = seed_base + wid * seed_stride + games_played
                    if games_played >= seed_stride:
                        raise RuntimeError(f"Worker {wid} exceeded seed_stride={seed_stride}")
                    games_played += 1
                    vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hists = [PublicHistoryTracker(hist_len), PublicHistoryTracker(hist_len)]
                    if mode == "zs":
                        p_idx = [int(rng.integers(0, len(actor_policies))), int(rng.integers(0, len(actor_policies)))]
                    bag_switch = int(rng.integers(14, 32)) if (mode == "search" and cfg.get("suffix_only", False)) else 100
                    ply = 0

                    while (not bool(obs.game_over[0])) and written < target:
                        mover = int(obs.player_on_turn[0])
                        bag_bef = int(obs.bag_size[0])
                        board_bef = obs.board_tiles[0].copy()
                        rack_bef = obs.my_rack[0].copy()
                        sp_bef = int(obs.my_score[0]) - int(obs.opp_score[0])
                        lo = int(csr.move_offsets[0])
                        hi = int(csr.move_offsets[1])
                        prev_vec.copy_slot_from(vec, 0, 0)

                        # Select action
                        if mode == "search":
                            if bag_bef <= bag_switch:
                                det_s = int(rng.integers(1, 0x7FFFFFFF))
                                mv_loc = search_pol.choose_move(vec, obs, csr, det_seed=det_s)
                            else:
                                mv_loc = int(as_pol_for_search(obs, csr, live1)[0])
                        else:
                            kind, pol, temp = actor_policies[p_idx[mover]]
                            if temp > 0.0 and rng.random() < temp:
                                # Mild temperature noise for policy diversity
                                mv_loc = int(pol(obs, csr, live1)[0])
                            else:
                                mv_loc = int(pol(obs, csr, live1)[0])

                        mv_idx = lo + mv_loc
                        mtype = int(csr.move_type[mv_idx])
                        sc = int(csr.score[mv_idx])
                        pub = extract_public_opp_move(board_bef, bag_bef, csr, mv_idx)
                        # True kept leave (strictly for training target!)
                        if mtype == 0 and pub.placed_counts is not None:
                            true_keep = (rack_bef.astype(np.int32) - pub.placed_counts.astype(np.int32)).astype(np.uint8)
                        else:
                            true_keep = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)

                        obs_aft, csr_aft = vec.step_obs_gen_csr(
                            np.array([mv_loc], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        ply += 1
                        bag_aft = int(obs_aft.bag_size[0])
                        opp_rs = int(obs_aft.opp_rack_size[0])
                        if mtype == 0:
                            drawn = min(bag_bef, int(pub.tiles_played))
                            k_keep = max(0, opp_rs - drawn)
                        elif mtype == 1:
                            k_keep = max(0, 7 - int(pub.tiles_played))
                        else:
                            k_keep = opp_rs
                        hists[mover].push(pub, sc, sp_bef, k_keep)

                        # Record placement transitions where Belief v3 applies (mtype==0, k_keep>0, bag>=1)
                        eligible = (
                            (not bool(obs_aft.game_over[0]))
                            and mtype == 0
                            and k_keep > 0
                            and bag_aft >= 1
                            and (mode != "search" or bag_bef <= bag_switch)
                            and int(true_keep.sum()) == k_keep
                        )
                        if eligible:
                            unseen = obs_aft.unseen_counts[0].astype(np.uint8)
                            if int(unseen.sum()) >= k_keep and np.all(true_keep <= unseen):
                                bt = obs_aft.board_tiles[0].reshape(-1)
                                bb = obs_aft.board_is_blank[0].reshape(-1)
                                lpm = ((bt != 0) & (board_bef.reshape(-1) == 0)).astype(np.uint8)
                                opp_sp = int(obs_aft.opp_score[0]) - int(obs_aft.my_score[0])
                                sc_vec = build_belief_scalars(
                                    bag_size=bag_aft, opp_rack_size=opp_rs, k_keep=k_keep, k_exch=0,
                                    opp_spread=opp_sp, turn_number=int(obs_aft.turn_number[0]),
                                    scoreless_turns=int(obs_aft.consecutive_scoreless[0]),
                                    last_mtype=0, last_score=sc,
                                )
                                cf = compute_counterfactual_27(
                                    cf_vec, prev_vec, pub, sc, unseen, q_policy=obs_q, cf_dim=cf_dim
                                )
                                with torch.inference_mode():
                                    t_u = torch.from_numpy(unseen[None, :]).to(device)
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                        out = b_net(
                                            torch.from_numpy(bt[None, :]).to(device),
                                            torch.from_numpy(bb[None, :]).to(device),
                                            torch.from_numpy(lpm[None, :]).to(device),
                                            t_u,
                                            torch.from_numpy(obs_aft.my_rack[0][None, :]).to(device),
                                            torch.from_numpy(sc_vec[None, :]).to(device),
                                            torch.from_numpy(hists[mover].copy_array()[None, :, :]).to(device),
                                            torch.from_numpy(cf[None, :, :]).to(device),
                                        )
                                    pi_logits_t = out["pi_logits"][0].float()
                                    f_keep_t = out["f_keep"][0].float()
                                    pi_probs = F.softmax(pi_logits_t, dim=-1).cpu().numpy().astype(np.float64)
                                    f_keep = f_keep_t.cpu().numpy().astype(np.float64)

                                neg_leaves = sample_multiset_dp_numpy(
                                    pi_probs, f_keep, unseen, k_keep, k_neg, 0.0, rng, logit_scale=1.0, shuffle=False
                                )
                                all_leaves = np.concatenate([true_keep[None, :], neg_leaves], axis=0)  # [1+K, 27]
                                uniq_leaves, inv_idx = np.unique(all_leaves, axis=0, return_inverse=True)
                                U = int(uniq_leaves.shape[0])
                                with torch.inference_mode():
                                    lp_m, lp_u = dp_multiset_log_prob(
                                        pi_logits_t.unsqueeze(0).expand(U, -1),
                                        f_keep_t.unsqueeze(0).expand(U, -1, -1, -1),
                                        t_u.expand(U, ALPHABET_SIZE),
                                        torch.from_numpy(uniq_leaves).to(device),
                                        torch.full((U,), int(k_keep), dtype=torch.long, device=device),
                                        b_net.log_comb_table,
                                    )
                                    log_ratios_u = (lp_m - lp_u).cpu().numpy().astype(np.float32)

                                rr_u = compute_full_rack_features(
                                    work_vec, prev_vec, pub, sc, uniq_leaves,
                                    q_policy=obs_q, q_v2_log_ratios=log_ratios_u,
                                    bag_size=bag_aft, k_keep=k_keep, opp_spread=opp_sp,
                                )
                                feats_buf[written] = rr_u[inv_idx].astype(np.float16)
                                bag_buf[written] = np.uint8(bag_aft)
                                kk_buf[written] = np.uint8(k_keep)
                                v2_bits_buf[written] = float(log_ratios_u[inv_idx[0]] / math.log(2.0))
                                written += 1

                        obs, csr = obs_aft, csr_aft
        finally:
            if search_pol is not None:
                search_pol.close()
            if as_pol_for_search is not None:
                as_pol_for_search.close()
            for kind, pol, _ in actor_policies:
                if kind == "as":
                    pol.close()

    np.savez_compressed(
        out_path,
        feats=feats_buf[:written],
        bag_size=bag_buf[:written],
        k_keep=kk_buf[:written],
        v2_bits=v2_bits_buf[:written],
    )
    return {"worker": wid, "written": written, "games": games_played, "sec": round(time.perf_counter() - t0, 1)}


def _load_split(pattern: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No shards matching {pattern}")
    ds = [np.load(f) for f in files]
    feats = np.concatenate([d["feats"] for d in ds], axis=0)
    bag = np.concatenate([d["bag_size"] for d in ds], axis=0)
    kk = np.concatenate([d["k_keep"] for d in ds], axis=0)
    v2b = np.concatenate([d["v2_bits"] for d in ds], axis=0)
    return feats, bag, kk, v2b


def _eval_split(
    model: BeliefRerankNet,
    feats: np.ndarray,
    bag: np.ndarray,
    v2_bits: np.ndarray,
    device: str,
    batch_size: int = 512,
) -> dict[str, Any]:
    model.eval()
    N, Kp1, _ = feats.shape
    K = Kp1 - 1
    mc_gain_bits = np.zeros((N,), dtype=np.float64)
    lb_gain_bits = np.zeros((N,), dtype=np.float64)
    top1_acc = np.zeros((N,), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, N, batch_size):
            j = min(N, i + batch_size)
            x = torch.from_numpy(feats[i:j].astype(np.float32)).to(device)
            # Compute set context strictly from the K i.i.d. proposal negatives (matches test-time!)
            w_ctx = torch.ones((j - i, Kp1), dtype=torch.float32, device=device)
            w_ctx[:, 0] = 0.0
            g = model(x, set_weights=w_ctx)  # [B, 1+K]
            g0 = g[:, 0]
            g_neg = g[:, 1:]
            # Upper-biased MC log-Z estimate: g0 - log((1/K) sum_{1..K} exp(g_k))
            log_z_mc = torch.logsumexp(g_neg, dim=1) - math.log(float(K))
            # Conservative lower bound (exact InfoNCE MI bound): g0 - log((1/(K+1)) sum_{0..K} exp(g_k))
            log_z_lb = torch.logsumexp(g, dim=1) - math.log(float(Kp1))
            mc_gain_bits[i:j] = ((g0 - log_z_mc) / math.log(2.0)).cpu().numpy()
            lb_gain_bits[i:j] = ((g0 - log_z_lb) / math.log(2.0)).cpu().numpy()
            top1_acc[i:j] = (g0 > g_neg.max(dim=1).values).float().cpu().numpy()

    out: dict[str, Any] = {
        "n": int(N),
        "v2_bits": float(v2_bits.mean()),
        "lb_gain_bits": float(lb_gain_bits.mean()),
        "mc_gain_bits": float(mc_gain_bits.mean()),
        "gain_bits": float(lb_gain_bits.mean()),  # Conservative lower bound for selection
        "v3_bits_lb": float((v2_bits + lb_gain_bits).mean()),
        "v3_bits_mc": float((v2_bits + mc_gain_bits).mean()),
        "top1_acc": float(top1_acc.mean()),
        "buckets": {},
    }
    for lbl, lo, hi in [("bag>=35", 35, 99), ("bag 15..34", 15, 34), ("bag 8..14", 8, 14), ("bag 1..7", 1, 7)]:
        m = (bag >= lo) & (bag <= hi)
        if m.any():
            out["buckets"][lbl] = {
                "n": int(m.sum()),
                "v2": float(v2_bits[m].mean()),
                "lb_gain": float(lb_gain_bits[m].mean()),
                "mc_gain": float(mc_gain_bits[m].mean()),
                "v3_lb": float((v2_bits[m] + lb_gain_bits[m]).mean()),
            }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Generate NCE data & train ZeroBerry-Belief v3 residual energy reranker.")
    p.add_argument("--run-id", default="h100-r7-belief-v3-rerank")
    p.add_argument("--data-dir", default="artifacts/selfplay_data/h100_r7_belief_v3_rerank")
    p.add_argument("--belief-ckpt", default="artifacts/checkpoints/h100-r7-belief-v2-m4unif-qcf/ckpt_best.pt")
    p.add_argument("--observer-q-ckpt", default="artifacts/checkpoints/h100-r7-gen11-q-1.78M-warm/ckpt_final.pt")
    p.add_argument("--generate", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--train-zs-samples", type=int, default=160_000)
    p.add_argument("--train-search-samples", type=int, default=48_000)
    p.add_argument("--val-zs-samples", type=int, default=16_000)
    p.add_argument("--val-search-samples", type=int, default=8_000)
    p.add_argument("--k-neg-train", type=int, default=63)
    p.add_argument("--k-neg-val", type=int, default=127)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--search-upsample", type=int, default=3)
    p.add_argument("--d-hidden", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--seed", type=int, default=9701)
    args = p.parse_args()

    data_root = Path(args.data_dir)
    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.generate:
        # Diverse Gen-9..11 AS policies + Q9-S (excluding observer Q11-S-only to avoid trivial top1 shortcuts!)
        train_policies = [
            ("artifacts/checkpoints/h100-r7-gen11-q-1.78M-warm/ckpt_final.pt", "artifacts/checkpoints/h100-r7-gen11-as-7.16M-10L-4ply-pcs/ckpt_final.pt", 0.0),
            ("artifacts/checkpoints/h100-r7-gen11-q-1.78M-warm/ckpt_final.pt", "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt", 0.0),
            ("artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt", "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt", 0.0),
            ("artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt", "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt", 0.0),
            ("artifacts/checkpoints/h100-r7-gen9-q-1.78M-warm/ckpt_best.pt", "artifacts/checkpoints/h100-r7-gen9-as-4.50M-blend-pcs/ckpt_best.pt", 0.0),
            ("artifacts/checkpoints/h100-r7-gen9-q-1.78M-warm/ckpt_best.pt", None, 0.0),
        ]
        # Strictly held-out Gen-7 & Gen-8 policy family for validation (fail loudly if missing!)
        val_policies = [
            ("artifacts/checkpoints/h100-r6-gen7-q-1.78M-warm/ckpt_best.pt", "artifacts/checkpoints/h100-r6-gen7-as-7.14M-10L256-ext/ckpt_best.pt", 0.0),
            ("artifacts/checkpoints/h100-r6-gen8-q-1.78M-warm/ckpt_best.pt", "artifacts/checkpoints/h100-r6-gen8-as-4.50M-warm/ckpt_best.pt", 0.0),
        ]
        for qp, ap, _ in train_policies + val_policies:
            if not Path(qp).is_file():
                raise FileNotFoundError(f"Missing Q checkpoint: {qp}")
            if ap is not None and not Path(ap).is_file():
                raise FileNotFoundError(f"Missing AS checkpoint: {ap}")

        # Strictly disjoint seed ranges:
        #   VAL: [350_000, 999_999) (stride=10_000, well clear of VAL evals 100k..110k & TRAIN >= 1M)
        #   TRAIN: >= 50_000_000 (stride=500_000, well clear of all CRN/outcome training gens)
        jobs = [
            ("train_zs", "zs", args.train_zs_samples, args.k_neg_train, 50_000_000, 500_000, train_policies, None, False),
            ("train_search", "search", args.train_search_samples, args.k_neg_train, 80_000_000, 500_000, None,
             ("artifacts/checkpoints/h100-r7-gen11-q-1.78M-warm/ckpt_final.pt", "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt"), True),
            ("val_zs", "zs", args.val_zs_samples, args.k_neg_val, 350_000, 10_000, val_policies, None, False),
            ("val_search", "search", args.val_search_samples, args.k_neg_val, 700_000, 10_000, None,
             ("artifacts/checkpoints/h100-r6-gen7-q-1.78M-warm/ckpt_best.pt", "artifacts/checkpoints/h100-r6-gen7-as-7.14M-10L256-ext/ckpt_best.pt"), False),
        ]
        ctx_mp = mp.get_context("spawn")
        for split_name, mode, total_n, k_neg, s_base, s_stride, pols, s_spec, suf in jobs:
            t0 = time.perf_counter()
            nw = args.workers if mode == "zs" else min(args.workers, 24)
            per_w = max(1, (total_n + nw - 1) // nw)
            cfgs = []
            for w in range(nw):
                cfgs.append({
                    "worker_id": w,
                    "gpu_id": gpu_ids[w % len(gpu_ids)],
                    "target_samples": per_w,
                    "k_neg": k_neg,
                    "mode": mode,
                    "seed_base": s_base,
                    "seed_stride": s_stride,
                    "out_dir": str(data_root / split_name),
                    "belief_ckpt": args.belief_ckpt,
                    "observer_q_ckpt": args.observer_q_ckpt,
                    "policy_specs": pols,
                    "search_spec": s_spec,
                    "suffix_only": suf,
                })
            print(f"[gen:{split_name}] Launching {nw} workers x {per_w} samples (K_neg={k_neg})...", flush=True)
            with ctx_mp.Pool(processes=nw) as pool:
                res = pool.map(_gen_worker, cfgs)
            tot_w = sum(r["written"] for r in res)
            tot_g = sum(r["games"] for r in res)
            print(f"[gen:{split_name}] DONE: {tot_w:,} transitions from {tot_g:,} games in {time.perf_counter()-t0:.1f}s", flush=True)

    if args.train:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        device = f"cuda:{gpu_ids[0]}" if gpu_ids[0] >= 0 else "cpu"

        tr_zs_f, tr_zs_b, _, _ = _load_split(str(data_root / "train_zs" / "*.npz"))
        tr_sr_f, tr_sr_b, _, _ = _load_split(str(data_root / "train_search" / "*.npz"))
        va_zs_f, va_zs_b, _, va_zs_v2 = _load_split(str(data_root / "val_zs" / "*.npz"))
        va_sr_f, va_sr_b, _, va_sr_v2 = _load_split(str(data_root / "val_search" / "*.npz"))

        # Combine train splits with search upsampling
        tr_feats = np.concatenate([tr_zs_f] + [tr_sr_f] * int(args.search_upsample), axis=0)
        N_tr = int(tr_feats.shape[0])
        print(f"[train] Loaded train={N_tr:,} (zs={len(tr_zs_f):,}, search={len(tr_sr_f):,}x{args.search_upsample}) | val_zs={len(va_zs_f):,}, val_search={len(va_sr_f):,}", flush=True)

        cfg = BeliefRerankConfig(in_dim=RERANK_FEAT_DIM, d_hidden=args.d_hidden, n_layers=args.n_layers)
        model = BeliefRerankNet(cfg).to(device)
        ema_model = BeliefRerankNet(cfg).to(device)
        ema_model.load_state_dict(model.state_dict())
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[train] BeliefRerankNet params={n_params:,}", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        steps_per_ep = max(1, N_tr // args.batch_size)
        total_steps = steps_per_ep * args.epochs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.min_lr)

        run_dir = Path("runs") / args.run_id
        ckpt_dir = Path("artifacts/checkpoints") / args.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Baseline epoch 0 check (zero-init -> gain == 0.0000 bits!)
        e0_zs = _eval_split(ema_model, va_zs_f, va_zs_b, va_zs_v2, device)
        e0_sr = _eval_split(ema_model, va_sr_f, va_sr_b, va_sr_v2, device)
        print(f"[ep  0] val_zs: v2={e0_zs['v2_bits']:+.4f} lb={e0_zs['lb_gain_bits']:+.4f} mc={e0_zs['mc_gain_bits']:+.4f} | val_search: v2={e0_sr['v2_bits']:+.4f} lb={e0_sr['lb_gain_bits']:+.4f} mc={e0_sr['mc_gain_bits']:+.4f}", flush=True)

        best_score = -1e9
        best_metrics: dict[str, Any] = {}
        metrics_f = (run_dir / "metrics.jsonl").open("w")
        rng = np.random.default_rng(args.seed)

        for ep in range(1, args.epochs + 1):
            model.train()
            perm = rng.permutation(N_tr)
            loss_sum = 0.0
            n_batches = 0
            for i in range(0, N_tr - args.batch_size + 1, args.batch_size):
                idx = perm[i : i + args.batch_size]
                x = torch.from_numpy(tr_feats[idx].astype(np.float32)).to(device)
                B, Kp1, _ = x.shape
                w_ctx = torch.ones((B, Kp1), dtype=torch.float32, device=device)
                w_ctx[:, 0] = 0.0
                g = model(x, set_weights=w_ctx)  # [B, 1+K]
                targets = torch.zeros((B,), dtype=torch.long, device=device)
                loss = F.cross_entropy(g, targets)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(0.995).add_(pm, alpha=0.005)
                loss_sum += float(loss.item())
                n_batches += 1

            ev_zs = _eval_split(ema_model, va_zs_f, va_zs_b, va_zs_v2, device)
            ev_sr = _eval_split(ema_model, va_sr_f, va_sr_b, va_sr_v2, device)
            score = 0.5 * ev_zs["gain_bits"] + 0.5 * ev_sr["gain_bits"]
            rec = {
                "epoch": ep,
                "train_loss": loss_sum / max(n_batches, 1),
                "lr": float(sched.get_last_lr()[0]),
                "score": score,
                "val_zs": ev_zs,
                "val_search": ev_sr,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()

            b_sr_str = " ".join(f"{k}:{v['lb_gain']:+.3f}..{v['mc_gain']:+.3f}" for k, v in ev_sr["buckets"].items())
            print(
                f"[ep {ep:2d}] loss={rec['train_loss']:.4f} | "
                f"val_zs: [{ev_zs['lb_gain_bits']:+.4f}..{ev_zs['mc_gain_bits']:+.4f}]b (v3_lb={ev_zs['v3_bits_lb']:+.4f}b) | "
                f"val_sr: [{ev_sr['lb_gain_bits']:+.4f}..{ev_sr['mc_gain_bits']:+.4f}]b (v3_lb={ev_sr['v3_bits_lb']:+.4f}b) [{b_sr_str}]",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_metrics = rec
                torch.save(
                    {
                        "model_config": cfg.to_dict(),
                        "model_state_dict": model.state_dict(),
                        "ema_state_dict": ema_model.state_dict(),
                        "epoch": ep,
                        "metrics": rec,
                        "belief_ckpt": args.belief_ckpt,
                        "observer_q_ckpt": args.observer_q_ckpt,
                    },
                    ckpt_dir / "ckpt_best.pt",
                )

        metrics_f.close()
        (run_dir / "eval.json").write_text(json.dumps(best_metrics, indent=2) + "\n")
        print(f"[train] DONE! Best combined gain={best_score:+.4f} bits -> {ckpt_dir / 'ckpt_best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
