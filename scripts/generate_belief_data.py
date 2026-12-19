#!/usr/bin/env python3
"""Generate strictly zero-prior diverse-policy + search/PEG self-play dataset for ZeroBerry-Belief v2.

Modes (100% pure ZeroBerry self-play, ZERO Macondo data):
  - `train_zs`: 8 distinct ZeroBerry policies across Gen-7..10 + softmax exploration.
  - `train_search`: genuine ZeroBerry CRN search + PEG v2 (Q48) + exact bag 1..2 self-play
      (50% full-game search-vs-search, 50% randomized search/PEG suffixes from bag_switch in [12..24]).
  - `val_zs`: genuinely held-out generation (Q7-S + AS7-10L) on disjoint VAL seeds 140000+.
  - `val_search`: genuinely held-out 10L search + PEG v2 (Q10-S + AS10-10L) on disjoint VAL seeds 150000+.

All counterfactual Q-regret features (cf_dim=6) are computed using the observer's fixed
zero-prior Q10-S network on pre-move boards (hidden rack erased) for exact train/inference parity.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import (
    HIST_FEAT_DIM,
    PublicHistoryTracker,
    SCALAR_DIM,
    _match_placement_in_csr,
    build_belief_scalars,
    compute_counterfactual_27,
)
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.rack_infer import PublicOppMove, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


OBSERVER_Q_CKPT = "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt"
V4_OBSERVER_Q_CKPT = "artifacts/weights/v1.0/nwl23/zeroberry-belief-observer-q-1.8m.pt"

TRAIN_ZS_POLICIES_V4: list[dict[str, Any]] = [
    {"name": "v1_as12a_t0", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt", "temp": 0.0},
    {"name": "v1_as12b_t0", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt", "temp": 0.0},
    {"name": "v1_as12c_t0", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-c.pt", "temp": 0.0},
    {"name": "r8_4l160_t0", "q": "artifacts/checkpoints/r8-q-fast-3L160-distill/ckpt_final.pt", "as": "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt", "temp": 0.0},
    {"name": "r8_6l192_t0", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_final.pt", "temp": 0.0},
    {"name": "r8_10l_t0", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/checkpoints/r8-as-10L-single-distill/ckpt_final.pt", "temp": 0.0},
    {"name": "v1_as12a_t015", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt", "temp": 0.015},
    {"name": "v1_as12a_t035", "q": "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", "as": "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt", "temp": 0.035},
    {"name": "r8_4l160_t025", "q": "artifacts/checkpoints/r8-q-fast-2L128-distill/ckpt_final.pt", "as": "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt", "temp": 0.025},
    {"name": "v1_as12b_t050", "q": "artifacts/checkpoints/r8-q-fast-2L128-distill/ckpt_final.pt", "as": "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-b.pt", "temp": 0.050},
]

VAL_ZS_POLICIES_V4: list[dict[str, Any]] = [
    {"name": "heldout_as10_10l", "q": V4_OBSERVER_Q_CKPT, "as": "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt", "temp": 0.0},
    {"name": "heldout_as11_6l4p", "q": V4_OBSERVER_Q_CKPT, "as": "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_final.pt", "temp": 0.0},
]

TRAIN_ZS_POLICIES: list[dict[str, Any]] = [
    {
        "name": "as10_blend",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as10_10l",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as10_4ply",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-4ply-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as9_blend",
        "q": "artifacts/checkpoints/h100-r7-gen9-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen9-as-4.50M-blend-pcs/ckpt_final.pt",
        "temp": 0.0,
    },
    {
        "name": "as8_warm",
        "q": "artifacts/checkpoints/h100-r6-gen8-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r6-gen8-as-4.50M-warm/ckpt_best.pt",
        "temp": 0.0,
    },
    {
        "name": "as7_warm",
        "q": "artifacts/checkpoints/h100-r6-gen7-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r6-gen7-as-4.50M-warm/ckpt_best.pt",
        "temp": 0.0,
    },
    {
        "name": "as10_blend_t015",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt",
        "temp": 0.015,
    },
    {
        "name": "as10_blend_t030",
        "q": "artifacts/checkpoints/h100-r7-gen10-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt",
        "temp": 0.030,
    },
]

# Genuinely held-out generation (different Q AND different 10L AS, NEVER in TRAIN_ZS_POLICIES!)
VAL_ZS_POLICIES: list[dict[str, Any]] = [
    {
        "name": "as7_10l_heldout",
        "q": "artifacts/checkpoints/h100-r6-gen7-q-1.78M-warm/ckpt_best.pt",
        "as": "artifacts/checkpoints/h100-r6-gen7-as-7.14M-10L256-ext/ckpt_best.pt",
        "temp": 0.0,
    },
]


def _batch_counterfactual_27(
    cf_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    env_ids: list[int],
    pub_moves: list[PublicOppMove],
    actual_scores: list[int],
    unseen_after_list: list[np.ndarray],
    *,
    q_policy: NeuralQPolicy | None = None,
    cf_dim: int = 6,
) -> np.ndarray:
    """Compute `[len(env_ids), 27, cf_dim]` counterfactual features in ONE C + Q batch call."""
    K = len(env_ids)
    out = np.zeros((K, ALPHABET_SIZE, int(cf_dim)), dtype=np.float32)
    if K == 0:
        return out
    S = cf_vec.batch_size
    assert S >= K * ALPHABET_SIZE, f"cf_vec batch_size {S} < {K * ALPHABET_SIZE}"

    src_idx = np.full((S,), -1, dtype=np.int32)
    racks = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)
    slot_meta: list[tuple[int, int, int, int, int]] = []  # (sl, row_k, tile_c, p, actual_score)

    for row_k in range(K):
        pub = pub_moves[row_k]
        if (
            pub.move_type != 0
            or pub.placed_counts is None
            or pub.tiles_played <= 0
            or pub.tiles_played >= 7
        ):
            continue
        p = int(pub.tiles_played)
        placed = pub.placed_counts.astype(np.uint8)
        u_after = unseen_after_list[row_k]
        sc_act = actual_scores[row_k]
        env_b = env_ids[row_k]
        base_slot = row_k * ALPHABET_SIZE
        for c in np.flatnonzero(u_after > 0):
            ci = int(c)
            sl = base_slot + ci
            src_idx[sl] = env_b
            racks[sl] = placed
            racks[sl, ci] += 1
            slot_meta.append((sl, row_k, ci, p, sc_act))

    if not slot_meta:
        return out

    obs_cf, csr_cf = cf_vec.fork_set_mover_rack_csr(
        prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False
    )
    offsets = csr_cf.move_offsets
    scores = csr_cf.score
    tplays = csr_cf.tiles_played
    mtypes = csr_cf.move_type

    for sl, row_k, ci, p, sc_act in slot_meta:
        lo = int(offsets[sl])
        hi = int(offsets[sl + 1])
        if hi <= lo:
            continue
        pm = mtypes[lo:hi] == 0
        if not np.any(pm):
            continue
        sc = scores[lo:hi][pm]
        tp = tplays[lo:hi][pm]
        max_sc = int(sc.max())
        max_tp = int(tp.max())
        n_higher = int(np.sum(sc > sc_act))
        out[row_k, ci, 0] = float(np.clip((max_sc - sc_act) / 50.0, -1.0, 3.0))
        out[row_k, ci, 1] = float(np.clip((max_tp - p) / 7.0, 0.0, 1.0))
        out[row_k, ci, 2] = float(math.log1p(n_higher) / 5.0)
        out[row_k, ci, 3] = 1.0 if (p == 6 and max_tp == 7) else 0.0

    if int(cf_dim) >= 6 and q_policy is not None:
        active_slots = np.asarray([m[0] for m in slot_meta], dtype=np.int32)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, valid_mask = q_policy._score_csr_tensors_with_probs(
                obs_cf, csr_cf, active_slots
            )
        if valid_mask is None:
            q_wp = q_wp_t.cpu().numpy()
            q_sp = q_sp_t.cpu().numpy()
            for sl, row_k, ci, _, _ in slot_meta:
                lo = int(offsets[sl])
                hi = int(offsets[sl + 1])
                if hi <= lo:
                    continue
                m_loc = _match_placement_in_csr(csr_cf, lo, hi, pub_moves[row_k])
                if m_loc < 0:
                    continue
                seg_wp = q_wp[lo:hi]
                seg_sp = q_sp[lo:hi]
                out[row_k, ci, 4] = float(np.clip(float(seg_wp.max()) - float(seg_wp[m_loc]), 0.0, 1.0))
                out[row_k, ci, 5] = float(np.clip((float(seg_sp.max()) - float(seg_sp[m_loc])) / 50.0, 0.0, 3.0))
    return out


def _worker_zs(cfg: dict[str, Any]) -> dict[str, Any]:
    gpu_id = int(cfg["gpu_id"])
    w_id = int(cfg["worker_id"])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    pol_spec: dict[str, Any] = cfg["policy_spec"]
    pol_id = int(cfg["policy_id"])
    target_samples = int(cfg["target_samples"])
    batch_games = int(cfg["batch_games"])
    base_seed = int(cfg["base_seed"])
    out_path = Path(cfg["out_path"])
    top_k = int(cfg["top_k"])
    hist_len = int(cfg["hist_len"])
    cf_dim = int(cfg["cf_dim"])
    temp = float(pol_spec["temp"])

    rng = np.random.default_rng(base_seed + w_id * 1000003)

    buf_bt = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_bb = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_lpm = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_u = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_mr = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_sc = np.empty((target_samples, SCALAR_DIM), dtype=np.float16)
    buf_hist = np.empty((target_samples, hist_len, HIST_FEAT_DIM), dtype=np.float16)
    buf_cf = np.empty((target_samples, ALPHABET_SIZE, cf_dim), dtype=np.float16)
    buf_lv = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_ex = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_kk = np.empty((target_samples,), dtype=np.uint8)
    buf_ke = np.empty((target_samples,), dtype=np.uint8)
    buf_mt = np.empty((target_samples,), dtype=np.uint8)
    buf_bag = np.empty((target_samples,), dtype=np.uint8)
    buf_pid = np.full((target_samples,), pol_id, dtype=np.uint8)

    n_written = 0
    n_games = 0
    t0 = time.perf_counter()

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            pol_spec["q"],
            pol_spec["as"],
            ctx=ctx,
            top_k=top_k,
            num_threads=4,
            device="cuda:0",
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            seed=base_seed + w_id,
        )
        obs_q_ckpt = str(cfg.get("observer_q_ckpt") or OBSERVER_Q_CKPT)
        # Always compute counterfactual Q-regrets with observer's fixed Q10-S!
        if cf_dim >= 6:
            if pol_spec["q"] == obs_q_ckpt:
                obs_q = as_pol.proposal_policy
            else:
                obs_q = NeuralQPolicy.from_checkpoint(
                    obs_q_ckpt, ctx=ctx, device="cuda:0", use_bf16=True, rank_mode="wp"
                )
        else:
            obs_q = None

        vec = VecGameEnv(ctx, batch_size=batch_games, num_threads=4, include_diagnostics=False)
        prev_vec = VecGameEnv(ctx, batch_size=batch_games, num_threads=2, include_diagnostics=False)
        cf_vec = VecGameEnv(
            ctx, batch_size=batch_games * ALPHABET_SIZE, num_threads=4, include_diagnostics=False
        )

        try:
            game_seed_cursor = base_seed + w_id * 100000
            while n_written < target_samples:
                seeds = np.arange(game_seed_cursor, game_seed_cursor + batch_games, dtype=np.uint64)
                game_seed_cursor += batch_games
                vec.reset_paired(seeds, np.zeros((batch_games,), dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                hist_by_player = [
                    [PublicHistoryTracker(hist_len), PublicHistoryTracker(hist_len)]
                    for _ in range(batch_games)
                ]

                while n_written < target_samples:
                    live = obs.game_over == 0
                    if not np.any(live):
                        break

                    acts = np.zeros((batch_games,), dtype=np.int32)
                    a_envs, a_loc, a_wp, _, a_nc = as_pol.score_top_k(obs, csr, live, top_k=top_k)
                    for row_i, env_i in enumerate(a_envs):
                        eb = int(env_i)
                        nc = int(a_nc[row_i])
                        if nc <= 0:
                            acts[eb] = 0
                        elif temp <= 0.0 or nc == 1:
                            acts[eb] = int(a_loc[row_i, 0])
                        else:
                            w_v = a_wp[row_i, :nc].astype(np.float64)
                            logits = (w_v - w_v.max()) / temp
                            probs = np.exp(np.clip(logits, -30.0, 0.0))
                            probs /= probs.sum()
                            pick = int(rng.choice(nc, p=probs))
                            acts[eb] = int(a_loc[row_i, pick])

                    prev_bt = obs.board_tiles.copy()
                    prev_bag = obs.bag_size.copy()
                    prev_mover = obs.player_on_turn.copy()
                    prev_rack = obs.my_rack.copy()
                    prev_sp_mover = (obs.my_score.astype(np.int32) - obs.opp_score.astype(np.int32)).copy()
                    offsets = csr.move_offsets

                    pub_by_env: dict[int, PublicOppMove] = {}
                    sc_by_env: dict[int, int] = {}
                    lv_by_env: dict[int, np.ndarray] = {}
                    ex_by_env: dict[int, np.ndarray] = {}

                    for eb in np.flatnonzero(live):
                        b = int(eb)
                        prev_vec.copy_slot_from(vec, b, b)
                        g_idx = int(offsets[b]) + int(acts[b])
                        pub = extract_public_opp_move(prev_bt[b], int(prev_bag[b]), csr, g_idx)
                        sc_mv = int(csr.score[g_idx])
                        mt = int(pub.move_type)
                        if mt == 0:
                            lv = csr.leave_counts[g_idx].astype(np.uint8).copy()
                            ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                        elif mt == 1:
                            lv = csr.leave_counts[g_idx].astype(np.uint8).copy()
                            ex = (prev_rack[b].astype(np.int32) - lv.astype(np.int32)).clip(0).astype(np.uint8)
                        else:
                            lv = prev_rack[b].astype(np.uint8).copy()
                            ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                        pub_by_env[b] = pub
                        sc_by_env[b] = sc_mv
                        lv_by_env[b] = lv
                        ex_by_env[b] = ex

                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=acts,
                        auto_reply_policy=Policy.NONE,
                        env_mask=live.astype(np.uint8),
                        sort_by_equity=False,
                        sort_moves=False,
                    )

                    rec_envs: list[int] = []
                    rec_pubs: list[PublicOppMove] = []
                    rec_scs: list[int] = []
                    rec_unseen: list[np.ndarray] = []
                    rec_meta: list[tuple[int, int, int, int, np.ndarray]] = []

                    for b, pub in pub_by_env.items():
                        mover_p = int(prev_mover[b])
                        mt = int(pub.move_type)
                        opp_rs_after = int(obs.opp_rack_size[b])
                        if mt == 0:
                            drawn = min(int(pub.bag_before), int(pub.tiles_played))
                            k_keep = max(0, opp_rs_after - drawn)
                            k_exch = 0
                        elif mt == 1:
                            k_exch = int(pub.tiles_played)
                            k_keep = max(0, 7 - k_exch)
                        else:
                            k_keep = opp_rs_after
                            k_exch = 0

                        hist_by_player[b][mover_p].push(pub, sc_by_env[b], int(prev_sp_mover[b]), k_keep)

                        if bool(obs.game_over[b]) or int(obs.bag_size[b]) <= 0:
                            continue
                        if k_keep <= 0 and k_exch <= 0:
                            continue

                        u_after = obs.unseen_counts[b].astype(np.uint8)
                        lv = lv_by_env[b]
                        ex = ex_by_env[b]
                        assert int(lv.sum()) == k_keep and int(ex.sum()) == k_exch
                        assert np.all(lv.astype(np.int32) + ex.astype(np.int32) <= u_after.astype(np.int32))

                        rec_envs.append(b)
                        rec_pubs.append(pub)
                        rec_scs.append(sc_by_env[b])
                        rec_unseen.append(u_after.copy())
                        rec_meta.append((b, k_keep, k_exch, mt, hist_by_player[b][mover_p].copy_array()))

                    if rec_envs:
                        cf_batch = _batch_counterfactual_27(
                            cf_vec, prev_vec, rec_envs, rec_pubs, rec_scs, rec_unseen,
                            q_policy=obs_q, cf_dim=cf_dim,
                        )
                        for idx_r, (b, k_keep, k_exch, mt, h_arr) in enumerate(rec_meta):
                            if n_written >= target_samples:
                                break
                            bt_now = obs.board_tiles[b].reshape(-1)
                            lpm = ((bt_now != 0) & (prev_bt[b].reshape(-1) == 0)).astype(np.uint8)
                            opp_sp_now = int(obs.opp_score[b]) - int(obs.my_score[b])
                            sc_vec = build_belief_scalars(
                                bag_size=int(obs.bag_size[b]),
                                opp_rack_size=int(obs.opp_rack_size[b]),
                                k_keep=k_keep,
                                k_exch=k_exch,
                                opp_spread=opp_sp_now,
                                turn_number=int(obs.turn_number[b]),
                                scoreless_turns=int(obs.consecutive_scoreless[b]),
                                last_mtype=mt,
                                last_score=rec_scs[idx_r],
                            )
                            buf_bt[n_written] = bt_now
                            buf_bb[n_written] = obs.board_is_blank[b].reshape(-1)
                            buf_lpm[n_written] = lpm
                            buf_u[n_written] = rec_unseen[idx_r]
                            buf_mr[n_written] = obs.my_rack[b]
                            buf_sc[n_written] = sc_vec.astype(np.float16)
                            buf_hist[n_written] = h_arr.astype(np.float16)
                            buf_cf[n_written] = cf_batch[idx_r].astype(np.float16)
                            buf_lv[n_written] = lv_by_env[b]
                            buf_ex[n_written] = ex_by_env[b]
                            buf_kk[n_written] = k_keep
                            buf_ke[n_written] = k_exch
                            buf_mt[n_written] = mt
                            buf_bag[n_written] = int(obs.bag_size[b])
                            n_written += 1

                n_games += batch_games
        finally:
            cf_vec.close()
            prev_vec.close()
            vec.close()
            as_pol.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        board_tiles=buf_bt[:n_written],
        board_is_blank=buf_bb[:n_written],
        last_placed_mask=buf_lpm[:n_written],
        unseen=buf_u[:n_written],
        my_rack=buf_mr[:n_written],
        scalars=buf_sc[:n_written],
        hist=buf_hist[:n_written],
        cf_feats=buf_cf[:n_written],
        true_kept_leave=buf_lv[:n_written],
        true_exchanged=buf_ex[:n_written],
        k_keep=buf_kk[:n_written],
        k_exch=buf_ke[:n_written],
        mtype=buf_mt[:n_written],
        bag_size=buf_bag[:n_written],
        policy_id=buf_pid[:n_written],
    )
    return {
        "worker_id": w_id,
        "policy": pol_spec["name"],
        "samples": n_written,
        "games": n_games,
        "elapsed_sec": time.perf_counter() - t0,
        "path": str(out_path),
    }


def _worker_search(cfg: dict[str, Any]) -> dict[str, Any]:
    """Generate genuine ZeroBerry search + PEG v2 + exact bag 1..2 self-play belief transitions."""
    gpu_id = int(cfg["gpu_id"])
    w_id = int(cfg["worker_id"])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    target_samples = int(cfg["target_samples"])
    base_seed = int(cfg["base_seed"])
    out_path = Path(cfg["out_path"])
    hist_len = int(cfg["hist_len"])
    cf_dim = int(cfg["cf_dim"])
    suffix_only = bool(cfg["suffix_only"])
    as_ckpt = str(cfg["as_ckpt"])
    pol_name = str(cfg["policy_name"])
    pol_id = int(cfg["policy_id"])

    rng = np.random.default_rng(base_seed + w_id * 1000003)

    buf_bt = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_bb = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_lpm = np.empty((target_samples, BOARD_SQUARES), dtype=np.uint8)
    buf_u = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_mr = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_sc = np.empty((target_samples, SCALAR_DIM), dtype=np.float16)
    buf_hist = np.empty((target_samples, hist_len, HIST_FEAT_DIM), dtype=np.float16)
    buf_cf = np.empty((target_samples, ALPHABET_SIZE, cf_dim), dtype=np.float16)
    buf_lv = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_ex = np.empty((target_samples, ALPHABET_SIZE), dtype=np.uint8)
    buf_kk = np.empty((target_samples,), dtype=np.uint8)
    buf_ke = np.empty((target_samples,), dtype=np.uint8)
    buf_mt = np.empty((target_samples,), dtype=np.uint8)
    buf_bag = np.empty((target_samples,), dtype=np.uint8)
    buf_pid = np.full((target_samples,), pol_id, dtype=np.uint8)

    n_written = 0
    n_games = 0
    t0 = time.perf_counter()

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        obs_q_ckpt = str(cfg.get("observer_q_ckpt") or OBSERVER_Q_CKPT)
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            obs_q_ckpt,
            as_ckpt,
            ctx=ctx,
            top_k=24,
            num_threads=2,
            device="cuda:0",
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            seed=base_seed + w_id,
        )
        obs_q = as_pol.proposal_policy if cf_dim >= 6 else None

        s_cfg = SearchConfig(
            prop_k=24,
            search_m=10,
            worlds_r1=32,
            halve_m2=4,
            worlds_r2=64,
            stage1_leaf_mode="as_ply2_k1",
            leaf_mode="as_ply2_k1",
            opp_as_k=1,
            use_draw_cv=False,
            late_bag_thresh=14,
            late_worlds_cap=32,
            late_rollout_as_k=0,
            late_peg_v2=True,
            late_peg_prop_k=48,
            late_search_m=24,
            late_halve_m2=6,
            late_worlds_r2=64,
            late_stage1_tau_wp=0.08,
            late_prior_tau_wp=0.0,
            late_eg_solve=True,
            late_eg_max_bag=7,
            late_eg_soft_sec=0.002,
            late_eg_hard_sec=0.006,
            use_exact_bag1=True,
            bag1_m=16,
            bag1_eg_soft_sec=0.004,
            bag1_eg_hard_sec=0.012,
            use_exact_bag2=True,
            bag2_m=10,
            bag2_eg_soft_sec=0.005,
            bag2_eg_hard_sec=0.015,
            use_endgame_solver=True,
            eg_soft_sec=0.040,
            eg_hard_sec=0.120,
            eg_close_fw_margin=12,
            eg_margin=0,
            prior_tau_wp=0.045,
            se_floor_wp=0.005,
            early_exit_wp_gap=0.08,
            prune_wp_gap=0.07,
            num_threads=2,
            seed=base_seed + w_id * 97,
        )
        search_pol = OnlineASSearchPolicy(ctx, as_pol, s_cfg)
        vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        cf_vec = VecGameEnv(ctx, batch_size=ALPHABET_SIZE, num_threads=2, include_diagnostics=False)
        live1 = np.array([True], dtype=np.bool_)

        try:
            game_seed_cursor = base_seed + w_id * 100000
            while n_written < target_samples:
                seed = game_seed_cursor
                game_seed_cursor += 1
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                hist_by_p = [PublicHistoryTracker(hist_len), PublicHistoryTracker(hist_len)]
                # Randomized suffix threshold when suffix_only=True -> packs genuine bag 1..29 search/PEG!
                bag_switch = int(rng.integers(14, 30)) if suffix_only else 100
                ply = 0

                while (not bool(obs.game_over[0])) and n_written < target_samples:
                    bag_before = int(obs.bag_size[0])
                    mover_p = int(obs.player_on_turn[0])
                    lo = int(csr.move_offsets[0])
                    prev_bt = obs.board_tiles[0].copy()
                    prev_rack = obs.my_rack[0].copy()
                    prev_sp = int(obs.my_score[0]) - int(obs.opp_score[0])

                    use_search_now = bag_before <= bag_switch
                    if use_search_now:
                        det_s = ((seed * 2654435761) ^ (ply * 1009)) & 0x7FFFFFFF
                        mv_local = int(search_pol.choose_move(vec, obs, csr, det_seed=max(1, det_s)))
                    else:
                        _, a_loc, _, _, a_nc = as_pol.score_top_k(obs, csr, live1, top_k=16)
                        mv_local = int(a_loc[0, 0]) if int(a_nc[0]) > 0 else 0

                    prev_vec.copy_slot_from(vec, 0, 0)
                    g_idx = lo + mv_local
                    pub = extract_public_opp_move(prev_bt, bag_before, csr, g_idx)
                    sc_mv = int(csr.score[g_idx])
                    mt = int(pub.move_type)
                    if mt == 0:
                        lv = csr.leave_counts[g_idx].astype(np.uint8).copy()
                        ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                    elif mt == 1:
                        lv = csr.leave_counts[g_idx].astype(np.uint8).copy()
                        ex = (prev_rack.astype(np.int32) - lv.astype(np.int32)).clip(0).astype(np.uint8)
                    else:
                        lv = prev_rack.astype(np.uint8).copy()
                        ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)

                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=np.array([mv_local], dtype=np.int32),
                        auto_reply_policy=Policy.NONE,
                        sort_by_equity=False,
                        sort_moves=False,
                    )

                    opp_rs_after = int(obs.opp_rack_size[0])
                    if mt == 0:
                        drawn = min(bag_before, int(pub.tiles_played))
                        k_keep = max(0, opp_rs_after - drawn)
                        k_exch = 0
                    elif mt == 1:
                        k_exch = int(pub.tiles_played)
                        k_keep = max(0, 7 - k_exch)
                    else:
                        k_keep = opp_rs_after
                        k_exch = 0

                    hist_by_p[mover_p].push(pub, sc_mv, prev_sp, k_keep)
                    ply += 1

                    bag_after = int(obs.bag_size[0])
                    if (not use_search_now) or bool(obs.game_over[0]) or bag_after <= 0:
                        continue
                    if k_keep <= 0 and k_exch <= 0:
                        continue

                    u_after = obs.unseen_counts[0].astype(np.uint8)
                    assert int(lv.sum()) == k_keep and int(ex.sum()) == k_exch
                    assert np.all(lv.astype(np.int32) + ex.astype(np.int32) <= u_after.astype(np.int32))

                    cf = compute_counterfactual_27(
                        cf_vec, prev_vec, pub, sc_mv, u_after, q_policy=obs_q, cf_dim=cf_dim
                    )
                    bt_now = obs.board_tiles[0].reshape(-1)
                    lpm = ((bt_now != 0) & (prev_bt.reshape(-1) == 0)).astype(np.uint8)
                    opp_sp_now = int(obs.opp_score[0]) - int(obs.my_score[0])
                    sc_vec = build_belief_scalars(
                        bag_size=bag_after,
                        opp_rack_size=opp_rs_after,
                        k_keep=k_keep,
                        k_exch=k_exch,
                        opp_spread=opp_sp_now,
                        turn_number=int(obs.turn_number[0]),
                        scoreless_turns=int(obs.consecutive_scoreless[0]),
                        last_mtype=mt,
                        last_score=sc_mv,
                    )
                    buf_bt[n_written] = bt_now
                    buf_bb[n_written] = obs.board_is_blank[0].reshape(-1)
                    buf_lpm[n_written] = lpm
                    buf_u[n_written] = u_after
                    buf_mr[n_written] = obs.my_rack[0]
                    buf_sc[n_written] = sc_vec.astype(np.float16)
                    buf_hist[n_written] = hist_by_p[mover_p].copy_array().astype(np.float16)
                    buf_cf[n_written] = cf.astype(np.float16)
                    buf_lv[n_written] = lv
                    buf_ex[n_written] = ex
                    buf_kk[n_written] = k_keep
                    buf_ke[n_written] = k_exch
                    buf_mt[n_written] = mt
                    buf_bag[n_written] = bag_after
                    n_written += 1

                n_games += 1
        finally:
            cf_vec.close()
            prev_vec.close()
            vec.close()
            search_pol.close()
            as_pol.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        board_tiles=buf_bt[:n_written],
        board_is_blank=buf_bb[:n_written],
        last_placed_mask=buf_lpm[:n_written],
        unseen=buf_u[:n_written],
        my_rack=buf_mr[:n_written],
        scalars=buf_sc[:n_written],
        hist=buf_hist[:n_written],
        cf_feats=buf_cf[:n_written],
        true_kept_leave=buf_lv[:n_written],
        true_exchanged=buf_ex[:n_written],
        k_keep=buf_kk[:n_written],
        k_exch=buf_ke[:n_written],
        mtype=buf_mt[:n_written],
        bag_size=buf_bag[:n_written],
        policy_id=buf_pid[:n_written],
    )
    return {
        "worker_id": w_id,
        "policy": pol_name,
        "samples": n_written,
        "games": n_games,
        "elapsed_sec": time.perf_counter() - t0,
        "path": str(out_path),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Generate zero-prior ZeroBerry-Belief v2 self-play dataset.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--preset", choices=["v2", "v4"], default="v2")
    p.add_argument("--observer-q-ckpt", default=None)
    p.add_argument("--mode", choices=["train_zs", "train_search", "val_zs", "val_search"], default="train_zs")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--samples-per-worker", type=int, default=30000)
    p.add_argument("--batch-games", type=int, default=16)
    p.add_argument("--top-k", type=int, default=12)
    p.add_argument("--hist-len", type=int, default=12)
    p.add_argument("--cf-dim", type=int, default=6)
    p.add_argument("--base-seed", type=int, default=0)
    args = p.parse_args()

    is_train = args.mode.startswith("train")
    if args.base_seed <= 0:
        defaults = {
            "train_zs": 5000000,
            "train_search": 6000000,
            "val_zs": 140000,
            "val_search": 150000,
        }
        args.base_seed = defaults[args.mode]
    if is_train and args.base_seed < 1_000_000:
        raise ValueError(f"Training base_seed ({args.base_seed}) must be >= 1_000_000")
    if (not is_train) and args.base_seed >= 1_000_000:
        raise ValueError(f"VAL base_seed ({args.base_seed}) must be < 1_000_000")

    t0 = time.perf_counter()
    n_gpus = max(1, torch.cuda.device_count())
    cfgs: list[dict[str, Any]] = []

    obs_q_ckpt = args.observer_q_ckpt or (V4_OBSERVER_Q_CKPT if args.preset == "v4" else OBSERVER_Q_CKPT)
    if args.mode in ("train_zs", "val_zs"):
        if args.preset == "v4":
            pols = TRAIN_ZS_POLICIES_V4 if args.mode == "train_zs" else VAL_ZS_POLICIES_V4
        else:
            pols = TRAIN_ZS_POLICIES if args.mode == "train_zs" else VAL_ZS_POLICIES
        for w in range(args.workers):
            pi = w % len(pols)
            cfgs.append({
                "gpu_id": w % n_gpus,
                "worker_id": w,
                "policy_spec": pols[pi],
                "policy_id": pi if is_train else (100 + pi),
                "observer_q_ckpt": obs_q_ckpt,
                "target_samples": args.samples_per_worker,
                "batch_games": args.batch_games,
                "base_seed": args.base_seed,
                "top_k": args.top_k,
                "hist_len": args.hist_len,
                "cf_dim": args.cf_dim,
                "out_path": str(Path(args.out_dir) / f"belief_{args.mode}_w{w:02d}.npz"),
            })
        fn = _worker_zs
    else:
        for w in range(args.workers):
            if args.mode == "train_search":
                suffix_only = (w % 2 == 1)
                if args.preset == "v4":
                    as_ckpt = (
                        "artifacts/checkpoints/r8-as-4L160-leaf-distill/ckpt_final.pt"
                        if (w // 2) % 2 == 0
                        else "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
                    )
                    pname = ("v4_srch_suf" if suffix_only else "v4_srch_full") + ("_4l" if "4L160" in as_ckpt else "_12a")
                else:
                    as_ckpt = (
                        "artifacts/checkpoints/h100-r7-gen10-as-4.52M-blend-pcs/ckpt_final.pt"
                        if (w // 2) % 2 == 0
                        else "artifacts/checkpoints/h100-r7-gen10-as-4.52M-4ply-pcs/ckpt_final.pt"
                    )
                    pname = ("search_suffix" if suffix_only else "search_full") + ("_b" if "blend" in as_ckpt else "_4p")
                pid = 20 + (1 if suffix_only else 0)
            else:
                # Genuinely held-out 10L search policy for val_search!
                suffix_only = False
                as_ckpt = "artifacts/checkpoints/h100-r7-gen10-as-7.16M-10L-blend-pcs/ckpt_final.pt"
                pname = "val_search_10l_heldout"
                pid = 120
            cfgs.append({
                "gpu_id": w % n_gpus,
                "worker_id": w,
                "observer_q_ckpt": obs_q_ckpt,
                "target_samples": args.samples_per_worker,
                "base_seed": args.base_seed,
                "hist_len": args.hist_len,
                "cf_dim": args.cf_dim,
                "suffix_only": suffix_only,
                "as_ckpt": as_ckpt,
                "policy_name": pname,
                "policy_id": pid,
                "out_path": str(Path(args.out_dir) / f"belief_{args.mode}_w{w:02d}.npz"),
            })
        fn = _worker_search

    ctx_mp = mp.get_context("spawn")
    tot_samples = 0
    tot_games = 0
    with ctx_mp.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(fn, cfgs):
            tot_samples += res["samples"]
            tot_games += res["games"]
            print(
                f"[belief-gen:{args.mode} w{res['worker_id']:02d} {res['policy']:<22}] "
                f"{res['samples']:,} samples ({res['games']:,} games) in {res['elapsed_sec']:.1f}s "
                f"({res['samples']/max(res['elapsed_sec'],1e-6):.1f} samp/s)",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    print(
        f"\nDONE belief-gen ({args.mode}): {tot_samples:,} samples ({tot_games:,} games) in {elapsed:.1f}s "
        f"({tot_samples/max(elapsed,1e-6):.1f} samp/s) -> {args.out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
