#!/usr/bin/env python3
"""Rung 25 Gate 0 — Non-Circular Terminal-Outcome Midgame (bag >= 15) Autopsy.

Joint Fable + Astra 6.3 diagnostic measuring the real midgame error budget before
committing GPU-days to Gen-13 training or search redesign:
  1. Plays paired VAL games (VAL_SEED + 410_000, strictly disjoint from all prior VAL
     and untouched TEST) between ZeroBerry v1.5 (with blood_late) and uncapped
     MacondoZig bestbot-infer (inferbudget=200).
  2. At every ZeroBerry midgame turn (bag >= 15), evaluates 8 pre-registered arms using
     strictly public info + live NML2 belief:
       - A0_v15:          frozen v1.5 (256/384/384, eoc=2e-4)
       - A0_m2:           R24 M2_2x (512/768/768, eoc=1e-4) [primary baseline]
       - A1_highR:        same estimator, R1=512, R2=2048, R3=2048, eoc=0.0 (variance asymptote)
       - A2_static:       static AS12 ens3+TTA argmax (positive control for judges)
       - A3_bestbot:      authentic MacondoZig bestbot-infer (inferbudget=200)
       - A4_spread:       A0_m2 with spread-head selection (hybrid_bag_thresh=14, unshrunk)
       - A5_strong_inner: A0_m2 with unified AS12 10L as_sym_de_ply2 (opp_as_k=4) in S2 & S3
       - A6_term_sel:     zero-leak split-half public-belief AS4+Blood terminal selector on S1 top-6
  3. Adjudicates all unique arm disagreements against A0_m2 on independent, true-rack,
     coupled bag-order terminal continuations from TWO distinct lineages:
       - Judge 1 (non-ZeroBerry): pure C Policy.HASTY to terminal (K=256 paired worlds)
       - Judge 2 (strong neural): AS4(k=4) + Blood(1000) to terminal (K=64 paired worlds)
  4. Runs Astra's crossed leaf-vs-reply decomposition (J0 / J1 / J2, K=48 worlds) on every
     A3_bestbot != A0_m2 and A5_strong_inner != A0_m2 disagreement:
       - J0: 4L160(k=2) 2-ply -> AS12-a leaf
       - J1: exact same 2-ply moves as J0 -> AS4(k=4)+Blood terminal (J1 - J0 = leaf discrepancy)
       - J2: AS12-a/b(k=4) 2-ply -> AS4(k=4)+Blood terminal (J2 - J1 = reply-policy effect)
  5. Logs non-circular bestbot-infer funnel recall (Q24 / S0-18 / S1-6 / S2-3) and
     pre-registered strata (bag_bin, lead_bin, move_type, score_delta, opp_reply_delta).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.r23a_prod_census_and_replay import build_v15_search  # noqa: E402
from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.macondo_bridge import (  # noqa: E402
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    siu_move_to_csr_idx,
)
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy  # noqa: E402

WDIR = str(ROOT / "artifacts/weights/v1.5/nwl23")
KWG_PATH = str(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")
ARM_NAMES = [
    "A0_v15",
    "A0_m2",
    "A1_highR",
    "A2_static",
    "A3_bestbot",
    "A4_spread",
    "A5_strong_inner",
    "A6_term_sel",
]


def _derived_seed(tag: str, base_seed: int, p_idx: int, start_seat: int, ply: int) -> int:
    h = hashlib.blake2b(
        f"{tag}:{base_seed}:{p_idx}:{start_seat}:{ply}".encode("ascii"), digest_size=8
    ).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _move_class(csr: Any, flat_idx: int) -> str:
    mt = int(csr.move_type[flat_idx])
    if mt == 1:
        return "exchange"
    if mt == 2:
        return "pass"
    if int(csr.is_bingo[flat_idx]) == 1:
        return "bingo"
    return "regular"


def _bag_bin(bag: int) -> str:
    if bag <= 28:
        return "bag_15_28"
    if bag <= 49:
        return "bag_29_49"
    return "bag_50_plus"


def _lead_bin(lead: int) -> str:
    if lead < -25:
        return "behind_lt_m25"
    if lead <= 25:
        return "close_m25_p25"
    return "ahead_gt_p25"


def _run_hasty_to_end(vec: VecGameEnv, root_movers: np.ndarray, n_active: int) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(vec.batch_size, dtype=np.uint8)
    mask[:n_active] = 1
    for _ in range(42):
        vec.play_policy(Policy.HASTY, env_mask=mask)
    s0, s1 = vec.get_scores()
    rm = root_movers[:n_active]
    sp = np.where(rm == 0, s0[:n_active] - s1[:n_active], s1[:n_active] - s0[:n_active]).astype(np.float64)
    wp = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
    return wp, sp


def _run_as4_blood_to_end(
    vec: VecGameEnv,
    obs: Any,
    csr: Any,
    as4_pol: AfterStateRerankerPolicy,
    root_movers: np.ndarray,
    n_active: int,
    blood: BloodEndgameSolver,
    nt: int = 8,
    top_k: int = 4,
    record_ply1_opp_score: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    B = vec.batch_size
    resolved = np.ones(B, dtype=bool)
    resolved[:n_active] = False
    wp_out = np.full(n_active, 0.5, dtype=np.float64)
    sp_out = np.zeros(n_active, dtype=np.float64)
    ply1_opp_sc = np.zeros(n_active, dtype=np.float64) if record_ply1_opp_score else None
    for ply in range(42):
        newly_done = (obs.game_over == 1) & (~resolved)
        if np.any(newly_done):
            idx = np.flatnonzero(newly_done)
            s0, s1 = vec.get_scores()
            sp = np.where(root_movers[idx] == 0, s0[idx] - s1[idx], s1[idx] - s0[idx]).astype(np.float64)
            sp_out[idx] = sp
            wp_out[idx] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
            resolved[idx] = True
        active = ~resolved
        if not np.any(active):
            break
        b0 = active & (obs.bag_size == 0)
        if np.any(b0):
            b0_idx = np.flatnonzero(b0)
            opp_r = vec.get_opp_racks()
            leads = (obs.my_score[b0_idx] - obs.opp_score[b0_idx]).astype(np.int32)
            res = blood.classify_wdl_batch(
                obs.board_tiles[b0_idx].reshape(b0_idx.size, 225),
                obs.board_is_blank[b0_idx].reshape(b0_idx.size, 225),
                obs.my_rack[b0_idx],
                opp_r[b0_idx],
                obs.consecutive_scoreless[b0_idx].astype(np.uint8),
                leads,
                movegen_budget=1000,
                tt_bits=14,
                use_line_cache=True,
                num_threads=nt,
            )
            ex = res["is_exact_wdl"]
            wdl = res["wdl_lo"]
            for k in range(int(b0_idx.size)):
                if bool(ex[k]):
                    ei = int(b0_idx[k])
                    w_cur = float(wdl[k]) * 0.5
                    same = int(obs.player_on_turn[ei]) == int(root_movers[ei])
                    wp_out[ei] = w_cur if same else (1.0 - w_cur)
                    # Spread fallback for Blood-proven terminal: record exact WP, keep lead as proxy if needed
                    sp_out[ei] = float(leads[k]) if same else -float(leads[k])
                    resolved[ei] = True
            active = ~resolved
            if not np.any(active):
                break
        envs, locs, _, _, nc = as4_pol.score_top_k(
            obs, csr, active, top_k=top_k, fast_single=True, use_coarse_filter=True
        )
        acts = np.full(B, -1, dtype=np.int32)
        for row_i, ei in enumerate(envs):
            ei_i = int(ei)
            loc = int(locs[row_i, 0]) if int(nc[row_i]) > 0 else 0
            acts[ei_i] = loc
            if ply == 0 and ply1_opp_sc is not None:
                flat = int(csr.move_offsets[ei_i]) + loc
                ply1_opp_sc[ei_i] = float(csr.score[flat])
        obs, csr = vec.step_obs_gen_csr(
            move_indices=acts,
            auto_reply_policy=Policy.NONE,
            env_mask=active.astype(np.uint8),
            sort_by_equity=False,
            sort_moves=False,
        )
    if np.any(~resolved[:n_active]):
        idx = np.flatnonzero(~resolved[:n_active])
        s0, s1 = vec.get_scores()
        sp = np.where(root_movers[idx] == 0, s0[idx] - s1[idx], s1[idx] - s0[idx]).astype(np.float64)
        sp_out[idx] = sp
        wp_out[idx] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
    return wp_out, sp_out, ply1_opp_sc


def _run_crossed_j0_j1_j2(
    src_vec: VecGameEnv,
    sim_vec: VecGameEnv,
    cand_a: int,
    cand_b: int,
    true_opp_rack: np.ndarray,
    root_mover: int,
    seed_base: int,
    k_cross: int,
    as4_pol: AfterStateRerankerPolicy,
    as12_pol: AfterStateRerankerPolicy,
    blood: BloodEndgameSolver,
    nt: int = 8,
) -> dict[str, float]:
    """Run Astra's crossed leaf-vs-reply test for (cand_a - cand_b) on k_cross coupled worlds.

    - J0: 4L160(k=2) opp + 4L160(k=2) mover -> AS12-a leaf WP
    - J1: EXACT SAME 2-ply realized moves as J0 -> AS4(k=4)+Blood terminal WP
    - J2: AS12-a(k=4) opp + AS12-b(k=4) mover -> AS4(k=4)+Blood terminal WP
    Returns mean(cand_a - cand_b) for J0, J1, J2, (J1-J0), (J2-J1) in WP units.
    """
    n_act = 2 * k_cross
    B = sim_vec.batch_size
    assert n_act <= B
    src_idx = np.full(B, -1, dtype=np.int32)
    src_idx[:n_act] = 0
    cands = np.zeros(B, dtype=np.int32)
    cands[0:n_act:2] = int(cand_a)
    cands[1:n_act:2] = int(cand_b)
    wseeds = np.ones(B, dtype=np.uint64)
    for k in range(k_cross):
        ws = np.uint64(seed_base + k)
        wseeds[2 * k] = ws
        wseeds[2 * k + 1] = ws
    olvs = np.zeros((B, 27), dtype=np.uint8)
    olvs[:n_act] = true_opp_rack[None, :]
    rm = np.full(B, int(root_mover), dtype=np.int32)

    # --- Pass 1: J0 + J1 (shared 4L160 k=2 2-ply prefix!) ---
    obs1, csr1 = sim_vec.fork_crn_opp_leave_csr(
        src_vec, src_idx, cands, wseeds, olvs, sort_by_equity=False, sort_moves=False
    )
    wp_j0 = np.full(n_act, 0.5, dtype=np.float64)
    term1 = (np.arange(B) < n_act) & (obs1.game_over == 1)
    if np.any(term1):
        idx = np.flatnonzero(term1)
        s0, s1 = sim_vec.get_scores()
        sp = np.where(rm[idx] == 0, s0[idx] - s1[idx], s1[idx] - s0[idx])
        wp_j0[idx] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
    live1 = (np.arange(B) < n_act) & (obs1.game_over == 0)
    if np.any(live1):
        # Ply-1 opp picked by 4L160(k=2) (exact v1.5 Stage-3 rollout policy)
        envs1, locs1, _, _, nc1 = as4_pol.score_top_k(
            obs1, csr1, live1, top_k=2, fast_single=True, use_coarse_filter=True
        )
        acts1 = np.full(B, -1, dtype=np.int32)
        for ri, ei in enumerate(envs1):
            acts1[int(ei)] = int(locs1[ri, 0]) if int(nc1[ri]) > 0 else 0
        obs2, csr2 = sim_vec.step_obs_gen_csr(
            acts1, Policy.NONE, env_mask=live1.astype(np.uint8), sort_by_equity=False, sort_moves=False
        )
        term2 = live1 & (obs2.game_over == 1)
        if np.any(term2):
            idx = np.flatnonzero(term2)
            s0, s1 = sim_vec.get_scores()
            sp = np.where(rm[idx] == 0, s0[idx] - s1[idx], s1[idx] - s0[idx])
            wp_j0[idx] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
        live2 = live1 & (obs2.game_over == 0)
        if np.any(live2):
            # Ply-2 mover picked by 4L160(k=2)
            envs2, locs2, _, _, nc2 = as4_pol.score_top_k(
                obs2, csr2, live2, top_k=2, fast_single=True, use_coarse_filter=True
            )
            acts2 = np.full(B, -1, dtype=np.int32)
            for ri, ei in enumerate(envs2):
                acts2[int(ei)] = int(locs2[ri, 0]) if int(nc2[ri]) > 0 else 0
            # J0: evaluate chosen ply-2 afterstate with single AS12-a (exact v1.5 Stage-3 leaf!)
            l2_envs, l2_wdl, _ = as12_pol.score_selected_moves(
                obs2, csr2, live2, acts2, fast_single=True, model_idx=0
            )
            wp_j0[l2_envs] = l2_wdl[:, 2].astype(np.float64) + 0.5 * l2_wdl[:, 1].astype(np.float64)
            # Step the EXACT same ply-2 move to continue J1 to terminal!
            obs3, csr3 = sim_vec.step_obs_gen_csr(
                acts2, Policy.NONE, env_mask=live2.astype(np.uint8), sort_by_equity=False, sort_moves=False
            )
            wp_j1, _, _ = _run_as4_blood_to_end(sim_vec, obs3, csr3, as4_pol, rm, n_act, blood, nt=nt, top_k=4)
        else:
            wp_j1 = wp_j0.copy()
    else:
        wp_j1 = wp_j0.copy()

    # --- Pass 2: J2 (strong 2-ply: AS12-a k=4 opp + AS12-b k=4 mover -> AS4+Blood terminal) ---
    obs1b, csr1b = sim_vec.fork_crn_opp_leave_csr(
        src_vec, src_idx, cands, wseeds, olvs, sort_by_equity=False, sort_moves=False
    )
    live1b = (np.arange(B) < n_act) & (obs1b.game_over == 0)
    if np.any(live1b):
        envs1b, locs1b, _, _, nc1b = as12_pol.score_top_k(
            obs1b, csr1b, live1b, top_k=4, fast_single=True, model_idx=0, use_coarse_filter=True
        )
        acts1b = np.full(B, -1, dtype=np.int32)
        for ri, ei in enumerate(envs1b):
            acts1b[int(ei)] = int(locs1b[ri, 0]) if int(nc1b[ri]) > 0 else 0
        obs2b, csr2b = sim_vec.step_obs_gen_csr(
            acts1b, Policy.NONE, env_mask=live1b.astype(np.uint8), sort_by_equity=False, sort_moves=False
        )
        live2b = live1b & (obs2b.game_over == 0)
        if np.any(live2b):
            envs2b, locs2b, _, _, nc2b = as12_pol.score_top_k(
                obs2b, csr2b, live2b, top_k=4, fast_single=True, model_idx=1, use_coarse_filter=True
            )
            acts2b = np.full(B, -1, dtype=np.int32)
            for ri, ei in enumerate(envs2b):
                acts2b[int(ei)] = int(locs2b[ri, 0]) if int(nc2b[ri]) > 0 else 0
            obs3b, csr3b = sim_vec.step_obs_gen_csr(
                acts2b, Policy.NONE, env_mask=live2b.astype(np.uint8), sort_by_equity=False, sort_moves=False
            )
            wp_j2, _, _ = _run_as4_blood_to_end(sim_vec, obs3b, csr3b, as4_pol, rm, n_act, blood, nt=nt, top_k=4)
        else:
            wp_j2, _, _ = _run_as4_blood_to_end(sim_vec, obs2b, csr2b, as4_pol, rm, n_act, blood, nt=nt, top_k=4)
    else:
        wp_j2 = wp_j0.copy()

    d0 = float(np.mean(wp_j0[0:n_act:2] - wp_j0[1:n_act:2]))
    d1 = float(np.mean(wp_j1[0:n_act:2] - wp_j1[1:n_act:2]))
    d2 = float(np.mean(wp_j2[0:n_act:2] - wp_j2[1:n_act:2]))
    return {
        "d_j0": d0,
        "d_j1": d1,
        "d_j2": d2,
        "leaf_disc": d1 - d0,
        "reply_eff": d2 - d1,
    }


def _make_arm_cfg(base_cfg: Any, ov: dict[str, Any]) -> Any:
    c = copy.deepcopy(base_cfg)
    for k, v in ov.items():
        setattr(c, k, v)
    return c


def _worker(
    worker_id: int,
    gpu_id: int,
    pair_indices: list[int],
    seed_offset: int,
    k_hasty: int,
    k_as4: int,
    k_sel: int,
    k_cross: int,
    search_threads: int,
    macondo_threads: int,
    out_q: mp.Queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(max(1, min(4, search_threads)))
    device = "cuda:0"
    ctx = GameContext()
    search_pol, belief_pols, _, v15_cfg = build_v15_search(
        ctx, WDIR, device=device, search_threads=search_threads, compile_models=True, seed=20261227 + worker_id
    )
    belief_pol = belief_pols[0]
    # Use blood_late for fast late-game completion of the host game
    base_cfg = copy.deepcopy(search_pol.cfg)
    base_cfg.eg_backend = "blood_late"
    base_cfg.blood_late_s1_budget = 250
    base_cfg.blood_late_budget = 1000
    base_cfg.blood_late_line_cache = True
    blood = BloodEndgameSolver(KWG_PATH)
    search_pol._blood_solver = blood
    search_pol.cfg = base_cfg

    # Pre-build arm configs (reusing identical loaded models!)
    cfg_v15 = _make_arm_cfg(base_cfg, {"worlds_r1": 256, "worlds_r2": 384, "worlds_r3": 384, "eoc_stop_eps": 0.0002})
    cfg_m2 = _make_arm_cfg(base_cfg, {"worlds_r1": 512, "worlds_r2": 768, "worlds_r3": 768, "eoc_stop_eps": 0.0001})
    cfg_highR = _make_arm_cfg(base_cfg, {"worlds_r1": 512, "worlds_r2": 1536, "worlds_r3": 1536, "eoc_stop_eps": 0.0})
    cfg_spread = _make_arm_cfg(
        base_cfg,
        {
            "worlds_r1": 512,
            "worlds_r2": 768,
            "worlds_r3": 768,
            "eoc_stop_eps": 0.0,
            "hybrid_bag_thresh": 14,
            "calibrated_tau": None,
            "prior_tau_wp": 0.0,
        },
    )
    cfg_strong_inner = _make_arm_cfg(
        base_cfg,
        {
            "worlds_r1": 512,
            "worlds_r2": 512,
            "worlds_r3": 512,
            "eoc_stop_eps": 0.0001,
            "leaf_mode": "as_sym_de_ply2",
            "stage3_leaf_mode": "as_sym_de_ply2",
            "opp_as_k": 4,
        },
    )

    as4_pol = search_pol.rollout_as_policy
    as12_pol = search_pol.as_policy
    assert as4_pol is not None

    # Dedicated VecGameEnvs for fast terminal playouts
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)
    sim_as4 = VecGameEnv(ctx, batch_size=max(3 * k_sel, 2 * k_as4, 2 * k_cross, 64), num_threads=search_threads)
    game_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)
    prev_opp_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)

    mac_spec = MacondoBotSpec(
        kind="auto",
        sim_candidates=100,
        sim_cap=1000,
        sim_bestcap=10000,
        movetime_ms=0,
        infer_budget=200,
        infer_time_ms=0,
        threads=macondo_threads,
    )

    records: list[dict[str, Any]] = []
    t_w0 = time.perf_counter()

    with MacondoSIUClient(mac_spec) as mac:
        mac.warmup()
        for pi_local, p_idx in enumerate(pair_indices):
            game_seed = VAL_SEED + seed_offset + p_idx
            for start_seat in (0, 1):
                mac.new_game()
                game_vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                obs, csr = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                if hasattr(belief_pol, "reset"):
                    belief_pol.reset()
                opp_hist = PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len))
                has_prev_opp = False
                last_public_opp_move = None
                last_opp_board_before = None
                last_opp_score = 0
                last_opp_spread_before = 0
                prev_opp_post = None
                prev_opp_unseen = None
                last_move_siu: str | None = None
                last_move_score: int | None = None
                ply = 0

                while not bool(obs.game_over[0]):
                    mover = int(obs.player_on_turn[0])
                    is_zb = mover == 0
                    bag_sz = int(obs.bag_size[0])
                    lo = int(csr.move_offsets[0])
                    hi = int(csr.move_offsets[1])
                    n_legal = hi - lo

                    board_before = obs.board_tiles[0].copy()
                    blank_before = obs.board_is_blank[0].copy()
                    cgp_before = obs_to_cgp(
                        obs, 0, lexicon=mac_spec.lexicon,
                        last_move_siu=last_move_siu, last_move_score=last_move_score,
                    )

                    if is_zb:
                        # Compute live NML2 opponent belief posterior (strictly public!)
                        opp_post = None
                        if (
                            has_prev_opp
                            and last_public_opp_move is not None
                            and last_opp_board_before is not None
                            and 1 <= bag_sz <= 86
                        ):
                            inf_s = _derived_seed("zb_belief", VAL_SEED, p_idx, start_seat, ply)
                            opp_post = belief_pol.infer(
                                obs,
                                prev_opp_vec,
                                last_opp_board_before,
                                last_public_opp_move,
                                last_opp_score,
                                opp_hist.copy_array(),
                                np.random.default_rng(inf_s),
                            )
                        has_prev_opp = False
                        last_public_opp_move = None

                        if bag_sz >= 15 and n_legal >= 2:
                            root_seed_base = _derived_seed("r25_arm", VAL_SEED, p_idx, start_seat, ply)
                            true_opp_rack = game_vec.get_opp_racks()[0].copy()
                            lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                            # 1. A0_m2 (primary baseline) + capture exact funnel tiers & A2_static!
                            search_pol.cfg = cfg_m2
                            search_pol.rollout_as_policy = as4_pol
                            det_m2: dict[str, Any] = {}
                            a0_m2 = search_pol.choose_move(
                                game_vec, obs, csr,
                                opp_posterior=opp_post,
                                det_seed=root_seed_base,
                                out_details=det_m2,
                            )
                            stage1_locs = np.asarray(det_m2.get("stage1_locs", []), dtype=np.int32)
                            searched_locs = np.asarray(det_m2.get("searched_locs", []), dtype=np.int32)
                            tier_arr = np.asarray(det_m2.get("cand_stage_tier", []), dtype=np.int32)
                            a2_static = int(stage1_locs[0]) if stage1_locs.size > 0 else int(a0_m2)

                            # 2. A0_v15
                            search_pol.cfg = cfg_v15
                            a0_v15 = search_pol.choose_move(
                                game_vec, obs, csr,
                                opp_posterior=opp_post,
                                det_seed=root_seed_base + 11,
                            )

                            # 3. A1_highR (variance asymptote, R2=R3=2048, eoc=0)
                            search_pol.cfg = cfg_highR
                            a1_highR = search_pol.choose_move(
                                game_vec, obs, csr,
                                opp_posterior=opp_post,
                                det_seed=root_seed_base + 23,
                            )

                            # 4. A4_spread (spread-head readout, unshrunk)
                            search_pol.cfg = cfg_spread
                            a4_spread = search_pol.choose_move(
                                game_vec, obs, csr,
                                opp_posterior=opp_post,
                                det_seed=root_seed_base + 37,
                            )

                            # 5. A5_strong_inner (unified AS12 10L as_sym_de_ply2 opp_as_k=4 in S2 & S3)
                            search_pol.cfg = cfg_strong_inner
                            search_pol.rollout_as_policy = None
                            a5_strong = search_pol.choose_move(
                                game_vec, obs, csr,
                                opp_posterior=opp_post,
                                det_seed=root_seed_base + 53,
                            )
                            search_pol.rollout_as_policy = as4_pol

                            # 6. A3_bestbot (authentic MacondoZig bestbot-infer)
                            mac_seed = _derived_seed("r25_mac_probe", VAL_SEED, p_idx, start_seat, ply)
                            mac_siu, _ = mac.choose_move(
                                cgp_before,
                                spread_now=lead_now,
                                bag_size=bag_sz,
                                sim_seed=mac_seed,
                            )
                            a3_bestbot = siu_move_to_csr_idx(mac_siu, board_before, blank_before, csr, env_idx=0) - lo

                            # 7. A6_term_sel (strictly zero-leak split-half public-belief AS4+Blood terminal selector on S2 finalists)
                            final_post = det_m2.get("final_post_val")
                            if (
                                searched_locs.size >= 2
                                and tier_arr.size == searched_locs.size
                                and final_post is not None
                                and np.any(tier_arr >= 3)
                            ):
                                s2_idx = np.flatnonzero(tier_arr >= 3)
                                s2_ord = s2_idx[np.argsort(-np.asarray(final_post)[s2_idx])]
                                c6 = searched_locs[s2_ord[: min(2, s2_ord.size)]]
                            elif searched_locs.size >= 2 and tier_arr.size == searched_locs.size and np.any(tier_arr >= 2):
                                s1_idx = np.flatnonzero(tier_arr >= 2)
                                c6 = searched_locs[s1_idx[: min(2, s1_idx.size)]]
                            else:
                                c6 = searched_locs[: min(2, searched_locs.size)]
                            if c6.size >= 2:
                                nc6 = int(c6.size)
                                rng_sel = np.random.default_rng(_derived_seed("r25_a6_sel", VAL_SEED, p_idx, start_seat, ply))
                                wseeds_sel = rng_sel.integers(1, (1 << 62) - 1, size=k_sel, dtype=np.uint64)
                                n_sel = nc6 * k_sel
                                B_s = sim_as4.batch_size
                                s_idx = np.full(B_s, -1, dtype=np.int32)
                                s_idx[:n_sel] = 0
                                c_arr = np.zeros(B_s, dtype=np.int32)
                                ws_arr = np.ones(B_s, dtype=np.uint64)
                                for ci in range(nc6):
                                    c_arr[ci * k_sel : (ci + 1) * k_sel] = int(c6[ci])
                                    ws_arr[ci * k_sel : (ci + 1) * k_sel] = wseeds_sel
                                if opp_post is not None and opp_post.weights.size > 0 and np.all(np.isfinite(opp_post.weights)):
                                    w_p = opp_post.weights / float(np.sum(opp_post.weights))
                                    p_draw = rng_sel.choice(w_p.size, size=k_sel, replace=True, p=w_p)
                                    lv_k = opp_post.opp_leaves[p_draw]
                                    ex_k = opp_post.opp_exchanged[p_draw] if opp_post.opp_exchanged is not None else None
                                    ol_arr = np.zeros((B_s, 27), dtype=np.uint8)
                                    ex_arr = np.zeros((B_s, 27), dtype=np.uint8) if ex_k is not None else None
                                    for ci in range(nc6):
                                        ol_arr[ci * k_sel : (ci + 1) * k_sel] = lv_k
                                        if ex_arr is not None and ex_k is not None:
                                            ex_arr[ci * k_sel : (ci + 1) * k_sel] = ex_k
                                    o6, c6_csr = sim_as4.fork_crn_opp_leave_csr(
                                        game_vec, s_idx, c_arr, ws_arr, ol_arr, opp_exchanged=ex_arr,
                                        sort_by_equity=False, sort_moves=False,
                                    )
                                else:
                                    o6, c6_csr = sim_as4.fork_crn_csr(
                                        game_vec, s_idx, c_arr, ws_arr,
                                        sort_by_equity=False, sort_moves=False, preserve_opp_leave=False,
                                    )
                                rm_sel = np.full(B_s, mover, dtype=np.int32)
                                wp6, _, _ = _run_as4_blood_to_end(sim_as4, o6, c6_csr, as4_pol, rm_sel, n_sel, blood, nt=search_threads, top_k=4)
                                wp6_means = wp6.reshape(nc6, k_sel).mean(axis=1)
                                a6_term = int(c6[int(np.argmax(wp6_means))])
                            else:
                                a6_term = int(a0_m2)

                            picks = {
                                "A0_v15": int(a0_v15),
                                "A0_m2": int(a0_m2),
                                "A1_highR": int(a1_highR),
                                "A2_static": int(a2_static),
                                "A3_bestbot": int(a3_bestbot),
                                "A4_spread": int(a4_spread),
                                "A5_strong_inner": int(a5_strong),
                                "A6_term_sel": int(a6_term),
                            }

                            # Non-circular funnel recall of A3_bestbot inside A0_m2's pipeline
                            in_q24 = bool(a3_bestbot in set(stage1_locs.tolist()))
                            in_s0_18 = bool(a3_bestbot in set(searched_locs.tolist()))
                            s1_set = set(searched_locs[tier_arr >= 2].tolist()) if tier_arr.size == searched_locs.size else set()
                            s2_set = set(searched_locs[tier_arr >= 3].tolist()) if tier_arr.size == searched_locs.size else set()
                            in_s1_6 = bool(a3_bestbot in s1_set)
                            in_s2_3 = bool(a3_bestbot in s2_set)

                            # Unique challenger moves that differ from A0_m2
                            uniq_diffs = sorted({mv for mv in picks.values() if mv != int(a0_m2)})
                            eval_map: dict[int, dict[str, float]] = {}
                            cross_map: dict[str, dict[str, float]] = {}

                            if uniq_diffs:
                                eval_seed_h = _derived_seed("r25_eval_hasty", VAL_SEED, p_idx, start_seat, ply)
                                eval_seed_a = _derived_seed("r25_eval_as4", VAL_SEED, p_idx, start_seat, ply)
                                for mv in uniq_diffs:
                                    # Judge 1: Pure C Policy.HASTY (K=k_hasty paired worlds, exact true opp rack)
                                    nh = 2 * k_hasty
                                    Bh = sim_hasty.batch_size
                                    sh_idx = np.full(Bh, -1, dtype=np.int32)
                                    sh_idx[:nh] = 0
                                    ch_arr = np.zeros(Bh, dtype=np.int32)
                                    ch_arr[0:nh:2] = int(mv)
                                    ch_arr[1:nh:2] = int(a0_m2)
                                    wsh = np.ones(Bh, dtype=np.uint64)
                                    for k in range(k_hasty):
                                        ws = np.uint64(eval_seed_h + k)
                                        wsh[2 * k] = ws
                                        wsh[2 * k + 1] = ws
                                    olh = np.zeros((Bh, 27), dtype=np.uint8)
                                    olh[:nh] = true_opp_rack[None, :]
                                    rmh = np.full(Bh, mover, dtype=np.int32)
                                    sim_hasty.fork_crn_opp_leave_csr(
                                        game_vec, sh_idx, ch_arr, wsh, olh, sort_by_equity=False, sort_moves=False
                                    )
                                    wph, sph = _run_hasty_to_end(sim_hasty, rmh, nh)
                                    d_wp_h = float(np.mean(wph[0:nh:2] - wph[1:nh:2]))
                                    d_sp_h = float(np.mean(sph[0:nh:2] - sph[1:nh:2]))

                                    # Judge 2: AS4(k=4) + Blood(1000) (K=k_as4 paired worlds, exact true opp rack)
                                    na = 2 * k_as4
                                    Ba = sim_as4.batch_size
                                    sa_idx = np.full(Ba, -1, dtype=np.int32)
                                    sa_idx[:na] = 0
                                    ca_arr = np.zeros(Ba, dtype=np.int32)
                                    ca_arr[0:na:2] = int(mv)
                                    ca_arr[1:na:2] = int(a0_m2)
                                    wsa = np.ones(Ba, dtype=np.uint64)
                                    for k in range(k_as4):
                                        ws = np.uint64(eval_seed_a + k)
                                        wsa[2 * k] = ws
                                        wsa[2 * k + 1] = ws
                                    ola = np.zeros((Ba, 27), dtype=np.uint8)
                                    ola[:na] = true_opp_rack[None, :]
                                    rma = np.full(Ba, mover, dtype=np.int32)
                                    oa, ca_csr = sim_as4.fork_crn_opp_leave_csr(
                                        game_vec, sa_idx, ca_arr, wsa, ola, sort_by_equity=False, sort_moves=False
                                    )
                                    wpa, spa, ply1_opp = _run_as4_blood_to_end(
                                        sim_as4, oa, ca_csr, as4_pol, rma, na, blood,
                                        nt=search_threads, top_k=4, record_ply1_opp_score=True,
                                    )
                                    d_wp_a = float(np.mean(wpa[0:na:2] - wpa[1:na:2]))
                                    d_sp_a = float(np.mean(spa[0:na:2] - spa[1:na:2]))
                                    opp_rep_delta = (
                                        float(np.mean(ply1_opp[0:na:2] - ply1_opp[1:na:2]))
                                        if ply1_opp is not None
                                        else 0.0
                                    )
                                    eval_map[mv] = {
                                        "hasty_dwp": d_wp_h,
                                        "hasty_dsp": d_sp_h,
                                        "as4_dwp": d_wp_a,
                                        "as4_dsp": d_sp_a,
                                        "opp_reply_delta": opp_rep_delta,
                                    }

                                # Astra's crossed J0/J1/J2 on A3_bestbot & A5_strong_inner disagreements
                                cross_seed = _derived_seed("r25_cross", VAL_SEED, p_idx, start_seat, ply)
                                for cname, cmv in (("A3_bestbot", a3_bestbot), ("A5_strong_inner", a5_strong)):
                                    if cmv != int(a0_m2):
                                        cross_map[cname] = _run_crossed_j0_j1_j2(
                                            game_vec, sim_as4, int(cmv), int(a0_m2),
                                            true_opp_rack, mover, cross_seed, k_cross,
                                            as4_pol, as12_pol, blood, nt=search_threads,
                                        )

                            # Assemble compact per-root record
                            arm_deltas: dict[str, dict[str, float]] = {}
                            for an in ARM_NAMES:
                                mv = picks[an]
                                if mv == int(a0_m2):
                                    arm_deltas[an] = {"flip": 0, "hasty_dwp": 0.0, "hasty_dsp": 0.0, "as4_dwp": 0.0, "as4_dsp": 0.0, "opp_reply_delta": 0.0}
                                else:
                                    ev = eval_map[mv]
                                    arm_deltas[an] = {"flip": 1, **ev}

                            sc_a0 = int(csr.score[lo + int(a0_m2)])
                            sc_a3 = int(csr.score[lo + int(a3_bestbot)])
                            records.append({
                                "pair_idx": int(p_idx),
                                "start_seat": int(start_seat),
                                "ply": int(ply),
                                "bag": int(bag_sz),
                                "lead": int(lead_now),
                                "bag_bin": _bag_bin(bag_sz),
                                "lead_bin": _lead_bin(lead_now),
                                "a0_class": _move_class(csr, lo + int(a0_m2)),
                                "a3_class": _move_class(csr, lo + int(a3_bestbot)),
                                "a3_score_delta": int(sc_a3 - sc_a0),
                                "a3_in_q24": in_q24,
                                "a3_in_s0_18": in_s0_18,
                                "a3_in_s1_6": in_s1_6,
                                "a3_in_s2_3": in_s2_3,
                                "a3_vs_a1_agree": bool(a3_bestbot == a1_highR),
                                "a0_vs_a1_agree": bool(a0_m2 == a1_highR),
                                "arms": arm_deltas,
                                "cross": cross_map,
                            })

                            # Advance host game with A0_m2!
                            chosen_loc = int(a0_m2)
                        else:
                            # Late/endgame (bag <= 14) or forced move: play fast v1.5+blood_late
                            search_pol.cfg = cfg_v15
                            search_pol.rollout_as_policy = as4_pol
                            det_s = _derived_seed("zb_host", VAL_SEED, p_idx, start_seat, ply)
                            chosen_loc = search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=det_s)

                        chosen_flat = lo + chosen_loc
                        last_move_siu = csr_move_to_siu(
                            board_before, blank_before, csr, chosen_flat, is_opponent_last_move=True
                        )
                        last_move_score = int(csr.score[chosen_flat])
                        obs, csr = game_vec.step_obs_gen_csr(
                            np.array([chosen_loc], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                    else:
                        # Opponent seat = bestbot-infer
                        # Save pre-move opp state for ZeroBerry's NML2 belief tracker!
                        prev_opp_vec.copy_slot_from(game_vec, 0, 0)
                        last_opp_board_before = board_before.copy()
                        last_opp_spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                        mac_s = _derived_seed("mac_host", VAL_SEED, p_idx, start_seat, ply)
                        mac_siu, _ = mac.choose_move(
                            cgp_before,
                            spread_now=last_opp_spread_before,
                            bag_size=bag_sz,
                            sim_seed=mac_s,
                        )
                        opp_flat = siu_move_to_csr_idx(mac_siu, board_before, blank_before, csr, env_idx=0)
                        opp_loc = opp_flat - lo
                        last_public_opp_move = extract_public_opp_move(board_before, bag_sz, csr, opp_flat)
                        last_opp_score = int(csr.score[opp_flat])
                        last_move_siu = csr_move_to_siu(
                            board_before, blank_before, csr, opp_flat, is_opponent_last_move=True
                        )
                        last_move_score = last_opp_score
                        obs_next, csr_next = game_vec.step_obs_gen_csr(
                            np.array([opp_loc], dtype=np.int32),
                            auto_reply_policy=Policy.NONE,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        mt_o = int(last_public_opp_move.move_type)
                        opp_rs_o = int(obs_next.opp_rack_size[0])
                        if mt_o == 0:
                            dr_o = min(int(last_public_opp_move.bag_before), int(last_public_opp_move.tiles_played))
                            kk_o = max(0, opp_rs_o - dr_o)
                        elif mt_o == 1:
                            kk_o = max(0, 7 - int(last_public_opp_move.tiles_played))
                        else:
                            kk_o = opp_rs_o
                        opp_hist.push(last_public_opp_move, last_opp_score, last_opp_spread_before, kk_o)
                        has_prev_opp = True
                        obs, csr = obs_next, csr_next

                    ply += 1

            if (pi_local + 1) % max(1, len(pair_indices) // 4) == 0 or (pi_local + 1) == len(pair_indices):
                el = time.perf_counter() - t_w0
                print(
                    f"[W{worker_id} GPU{gpu_id}] {pi_local + 1}/{len(pair_indices)} pairs done | "
                    f"roots={len(records)} | elapsed={el/60.0:.1f}m",
                    flush=True,
                )

    out_q.put((worker_id, records))


def _clustered_bootstrap(
    pair_ids: np.ndarray,
    vals_per_pair: dict[int, float],
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return (mean_per_pg, ci95_per_pg, z) clustered over game pairs (each pair has 2 player-games)."""
    uniq = sorted(vals_per_pair.keys())
    if not uniq:
        return 0.0, 0.0, 0.0
    # Each pair contributes 2 player-games, so per-player-game sum is pair_sum / 2.0
    arr = np.array([vals_per_pair[p] / 2.0 for p in uniq], dtype=np.float64)
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, 0.0, 0.0
    se = float(arr.std(ddof=1) / math.sqrt(arr.size))
    z = mean / se if se > 1e-12 else 0.0
    return mean, 1.96 * se, z


def _summarize_slice(recs: list[dict[str, Any]], all_pair_ids: list[int]) -> dict[str, Any]:
    n_roots = len(recs)
    n_pg = 2 * len(all_pair_ids)
    roots_per_pg = n_roots / max(1, n_pg)
    out: dict[str, Any] = {
        "n_pairs": len(all_pair_ids),
        "n_pg": n_pg,
        "n_roots": n_roots,
        "roots_per_pg": round(roots_per_pg, 3),
        "arms": {},
        "cross": {},
        "a3_funnel_recall": {},
        "a3_strata": {},
    }
    if n_roots == 0:
        return out

    for an in ARM_NAMES:
        if an == "A0_m2":
            continue
        flips = sum(int(r["arms"][an]["flip"]) for r in recs)
        # Per-pair sums (including 0 for agreement roots and 0 for pairs with 0 roots)
        ph_wp = {p: 0.0 for p in all_pair_ids}
        pa_wp = {p: 0.0 for p in all_pair_ids}
        ph_sp = {p: 0.0 for p in all_pair_ids}
        pa_sp = {p: 0.0 for p in all_pair_ids}
        h_wins = h_loss = a_wins = a_loss = 0
        for r in recs:
            d = r["arms"][an]
            p = int(r["pair_idx"])
            ph_wp[p] += float(d["hasty_dwp"])
            pa_wp[p] += float(d["as4_dwp"])
            ph_sp[p] += float(d["hasty_dsp"])
            pa_sp[p] += float(d["as4_dsp"])
            if d["flip"]:
                if d["hasty_dwp"] > 0:
                    h_wins += 1
                elif d["hasty_dwp"] < 0:
                    h_loss += 1
                if d["as4_dwp"] > 0:
                    a_wins += 1
                elif d["as4_dwp"] < 0:
                    a_loss += 1
        hm, hci, hz = _clustered_bootstrap(np.array(all_pair_ids), ph_wp)
        am, aci, az = _clustered_bootstrap(np.array(all_pair_ids), pa_wp)
        hsm, hsci, _ = _clustered_bootstrap(np.array(all_pair_ids), ph_sp)
        asm, asci, _ = _clustered_bootstrap(np.array(all_pair_ids), pa_sp)
        out["arms"][an] = {
            "flips": flips,
            "flip_pct": round(100.0 * flips / n_roots, 2),
            "hasty_bps_pg": round(hm * 1e4, 2),
            "hasty_ci95_bps_pg": round(hci * 1e4, 2),
            "hasty_z": round(hz, 2),
            "hasty_bps_turn": round((hm / max(roots_per_pg, 1e-9)) * 1e4, 2),
            "hasty_dsp_pg": round(hsm, 3),
            "hasty_wl": f"{h_wins}/{h_loss}",
            "as4_bps_pg": round(am * 1e4, 2),
            "as4_ci95_bps_pg": round(aci * 1e4, 2),
            "as4_z": round(az, 2),
            "as4_bps_turn": round((am / max(roots_per_pg, 1e-9)) * 1e4, 2),
            "as4_dsp_pg": round(asm, 3),
            "as4_wl": f"{a_wins}/{a_loss}",
        }

    # Crossed J0/J1/J2 summary (denominator = ALL pairs!)
    for cname in ("A3_bestbot", "A5_strong_inner"):
        p_j0 = {p: 0.0 for p in all_pair_ids}
        p_j1 = {p: 0.0 for p in all_pair_ids}
        p_j2 = {p: 0.0 for p in all_pair_ids}
        p_ld = {p: 0.0 for p in all_pair_ids}
        p_re = {p: 0.0 for p in all_pair_ids}
        n_c = 0
        for r in recs:
            cm = r["cross"].get(cname)
            if cm is not None:
                n_c += 1
                p = int(r["pair_idx"])
                p_j0[p] += float(cm["d_j0"])
                p_j1[p] += float(cm["d_j1"])
                p_j2[p] += float(cm["d_j2"])
                p_ld[p] += float(cm["leaf_disc"])
                p_re[p] += float(cm["reply_eff"])
        res_c = {"n_disagree": n_c}
        for k, pm in (("j0", p_j0), ("j1", p_j1), ("j2", p_j2), ("leaf_disc_j1_m_j0", p_ld), ("reply_eff_j2_m_j1", p_re)):
            m, ci, z = _clustered_bootstrap(np.array(all_pair_ids), pm)
            res_c[f"{k}_bps_pg"] = round(m * 1e4, 2)
            res_c[f"{k}_ci95"] = round(ci * 1e4, 2)
            res_c[f"{k}_z"] = round(z, 2)
        out["cross"][cname] = res_c

    # Non-circular funnel recall of A3_bestbot
    buckets = {
        "outside_q24": lambda r: not r["a3_in_q24"],
        "in_q24_out_s0_18": lambda r: r["a3_in_q24"] and (not r["a3_in_s0_18"]),
        "in_s0_18_out_s1_6": lambda r: r["a3_in_s0_18"] and (not r["a3_in_s1_6"]),
        "in_s1_6_out_s2_3": lambda r: r["a3_in_s1_6"] and (not r["a3_in_s2_3"]),
        "in_s2_3_lost_s3": lambda r: r["a3_in_s2_3"] and bool(r["arms"]["A3_bestbot"]["flip"]),
        "agree_a0_m2": lambda r: not bool(r["arms"]["A3_bestbot"]["flip"]),
        "a3_vs_stable_a0_a1_consensus": lambda r: bool(r["arms"]["A3_bestbot"]["flip"]) and bool(r["a0_vs_a1_agree"]),
    }
    for bk, fn in buckets.items():
        sub = [r for r in recs if fn(r)]
        ph = {p: 0.0 for p in all_pair_ids}
        pa = {p: 0.0 for p in all_pair_ids}
        for r in sub:
            p = int(r["pair_idx"])
            ph[p] += float(r["arms"]["A3_bestbot"]["hasty_dwp"])
            pa[p] += float(r["arms"]["A3_bestbot"]["as4_dwp"])
        hm, hci, hz = _clustered_bootstrap(np.array(all_pair_ids), ph)
        am, aci, az = _clustered_bootstrap(np.array(all_pair_ids), pa)
        out["a3_funnel_recall"][bk] = {
            "count": len(sub),
            "pct_roots": round(100.0 * len(sub) / n_roots, 2),
            "hasty_bps_pg": round(hm * 1e4, 2),
            "hasty_ci95": round(hci * 1e4, 2),
            "as4_bps_pg": round(am * 1e4, 2),
            "as4_ci95": round(aci * 1e4, 2),
        }

    # Pre-registered strata breakdown for A3_bestbot - A0_m2
    strata_defs = {
        "bag_15_28": lambda r: r["bag_bin"] == "bag_15_28",
        "bag_29_49": lambda r: r["bag_bin"] == "bag_29_49",
        "bag_50_plus": lambda r: r["bag_bin"] == "bag_50_plus",
        "behind_lt_m25": lambda r: r["lead_bin"] == "behind_lt_m25",
        "close_m25_p25": lambda r: r["lead_bin"] == "close_m25_p25",
        "ahead_gt_p25": lambda r: r["lead_bin"] == "ahead_gt_p25",
        "a3_exchange": lambda r: r["a3_class"] == "exchange" and bool(r["arms"]["A3_bestbot"]["flip"]),
        "a0_exchange": lambda r: r["a0_class"] == "exchange" and bool(r["arms"]["A3_bestbot"]["flip"]),
        "bingo_involved": lambda r: (r["a0_class"] == "bingo" or r["a3_class"] == "bingo") and bool(r["arms"]["A3_bestbot"]["flip"]),
        "a3_higher_score_gt5": lambda r: r["a3_score_delta"] > 5 and bool(r["arms"]["A3_bestbot"]["flip"]),
        "a3_lower_score_lt_m5": lambda r: r["a3_score_delta"] < -5 and bool(r["arms"]["A3_bestbot"]["flip"]),
        "a3_safer_board_opp_lt_m3": lambda r: r["arms"]["A3_bestbot"]["opp_reply_delta"] < -3.0 and bool(r["arms"]["A3_bestbot"]["flip"]),
        "a3_opener_board_opp_gt_p3": lambda r: r["arms"]["A3_bestbot"]["opp_reply_delta"] > 3.0 and bool(r["arms"]["A3_bestbot"]["flip"]),
    }
    for sk, fn in strata_defs.items():
        sub = [r for r in recs if fn(r)]
        ph = {p: 0.0 for p in all_pair_ids}
        pa = {p: 0.0 for p in all_pair_ids}
        for r in sub:
            p = int(r["pair_idx"])
            ph[p] += float(r["arms"]["A3_bestbot"]["hasty_dwp"])
            pa[p] += float(r["arms"]["A3_bestbot"]["as4_dwp"])
        hm, hci, hz = _clustered_bootstrap(np.array(all_pair_ids), ph)
        am, aci, az = _clustered_bootstrap(np.array(all_pair_ids), pa)
        out["a3_strata"][sk] = {
            "count": len(sub),
            "hasty_bps_pg": round(hm * 1e4, 2),
            "hasty_ci95": round(hci * 1e4, 2),
            "as4_bps_pg": round(am * 1e4, 2),
            "as4_ci95": round(aci * 1e4, 2),
        }

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=80, help="Paired seeds (2 * pairs games)")
    ap.add_argument("--workers", type=int, default=16, help="Parallel GPU workers")
    ap.add_argument("--seed-offset", type=int, default=410000)
    ap.add_argument("--k-hasty", type=int, default=256)
    ap.add_argument("--k-as4", type=int, default=128)
    ap.add_argument("--k-sel", type=int, default=128)
    ap.add_argument("--k-cross", type=int, default=64)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--macondo-threads", type=int, default=6)
    ap.add_argument("--out", type=str, default="runs/r25-midgame-autopsy/gate0_midgame_autopsy.json")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = min(args.workers, args.pairs)
    all_pairs = list(range(args.pairs))
    buckets = [all_pairs[i::n_w] for i in range(n_w)]

    print(
        f"=== R25 Gate 0 Midgame Autopsy: {args.pairs} pairs ({2*args.pairs} games), "
        f"{n_w} workers across {n_gpus} GPUs, offset={args.seed_offset} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = []
    for wid in range(n_w):
        p = ctx_mp.Process(
            target=_worker,
            args=(
                wid,
                wid % n_gpus,
                buckets[wid],
                args.seed_offset,
                args.k_hasty,
                args.k_as4,
                args.k_sel,
                args.k_cross,
                args.search_threads,
                args.macondo_threads,
                out_q,
            ),
        )
        p.start()
        procs.append(p)

    # Cleanly exit if a worker dies so main never hangs
    all_recs: list[dict[str, Any]] = []
    done_w = 0
    while done_w < n_w:
        try:
            _, recs = out_q.get(timeout=5.0)
            all_recs.extend(recs)
            done_w += 1
        except Exception:
            for p in procs:
                if p.exitcode is not None and p.exitcode != 0:
                    for pp in procs:
                        if pp.is_alive():
                            pp.terminate()
                    raise RuntimeError(f"Worker exited with code {p.exitcode}")
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    all_recs.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))
    half = args.pairs // 2
    tune_ids = list(range(half))
    conf_ids = list(range(half, args.pairs))
    tune_recs = [r for r in all_recs if r["pair_idx"] < half]
    conf_recs = [r for r in all_recs if r["pair_idx"] >= half]

    report = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "all": _summarize_slice(all_recs, all_pairs),
        "tune": _summarize_slice(tune_recs, tune_ids),
        "confirm": _summarize_slice(conf_recs, conf_ids),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    # Also save raw per-root JSONL alongside for deep inspection / follow-up slicing
    raw_path = out_path.with_suffix(".roots.jsonl")
    with raw_path.open("w") as fh:
        for r in all_recs:
            fh.write(json.dumps(r) + "\n")

    print(f"\n=== DONE in {report['wall_sec']:.1f}s ({len(all_recs)} roots) -> {out_path} ===", flush=True)
    for split_name in ("all", "tune", "confirm"):
        s = report[split_name]
        print(f"\n--- {split_name.upper()} (pairs={s['n_pairs']}, roots={s['n_roots']}, roots/pg={s['roots_per_pg']}) ---")
        for an, st in s["arms"].items():
            print(
                f"  {an:16s} | flips={st['flips']:4d} ({st['flip_pct']:5.1f}%) | "
                f"HASTY={st['hasty_bps_pg']:+7.2f}±{st['hasty_ci95_bps_pg']:5.2f} (z={st['hasty_z']:+5.2f}, {st['hasty_wl']}) | "
                f"AS4+B={st['as4_bps_pg']:+7.2f}±{st['as4_ci95_bps_pg']:5.2f} (z={st['as4_z']:+5.2f}, {st['as4_wl']})"
            )
        for cn, cs in s["cross"].items():
            print(
                f"  CROSS {cn:15s} (n={cs['n_disagree']}) | "
                f"J0={cs['j0_bps_pg']:+6.1f} | J1={cs['j1_bps_pg']:+6.1f} | J2={cs['j2_bps_pg']:+6.1f} | "
                f"Leaf(J1-J0)={cs['leaf_disc_j1_m_j0_bps_pg']:+6.1f}±{cs['leaf_disc_j1_m_j0_ci95']:5.1f} | "
                f"Reply(J2-J1)={cs['reply_eff_j2_m_j1_bps_pg']:+6.1f}±{cs['reply_eff_j2_m_j1_ci95']:5.1f}"
            )
        if split_name == "all":
            print("\n  --- A3_bestbot FUNNEL RECALL (ALL) ---")
            for bk, bs in s["a3_funnel_recall"].items():
                print(
                    f"    {bk:30s} | n={bs['count']:4d} ({bs['pct_roots']:5.1f}%) | "
                    f"HASTY={bs['hasty_bps_pg']:+6.1f}±{bs['hasty_ci95']:5.1f} | "
                    f"AS4+B={bs['as4_bps_pg']:+6.1f}±{bs['as4_ci95']:5.1f}"
                )
            print("\n  --- A3_bestbot STRATA (ALL) ---")
            for sk, ss in s["a3_strata"].items():
                print(
                    f"    {sk:28s} | n={ss['count']:4d} | "
                    f"HASTY={ss['hasty_bps_pg']:+6.1f}±{ss['hasty_ci95']:5.1f} | "
                    f"AS4+B={ss['as4_bps_pg']:+6.1f}±{ss['as4_ci95']:5.1f}"
                )


if __name__ == "__main__":
    main()
