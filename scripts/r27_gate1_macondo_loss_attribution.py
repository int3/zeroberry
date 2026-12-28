#!/usr/bin/env python3
"""Rung 27 Gate 1 (R27.1) — Per-Phase Loss Attribution vs MacondoZig & Neural Value Scaling Audit.

Plays full paired games (`bag 86 -> 0`, default 64 pairs = 128 games, fresh disjoint VAL_SEED + 520_000)
of frozen ZeroBerry v1.6 (`artifacts/weights/v1.6/nwl23`, dense leaves) vs uncapped MacondoZig
`bestbot-infer (inferbudget=200)`.

At EVERY turn (both ZB turns and Macondo turns, strictly zero-leak public information sets):
  1. Queries both engines' moves `(a_zb, a_mac)`.
  2. On every disagreement (`a_zb != a_mac`), adjudicates `ΔWP = WP(a_zb) - WP(a_mac)` using:
       - `bag == 0`: exact MIT Blood endgame WDL (deterministic exact!)
       - `bag >= 1`: TWO leaf-free terminal playout judges with exact pre-draw-leave redraw & disjoint seeds:
           * Judge 1: `AS4 + Blood (K=256)` (plays `AS4` to `bag == 0`, then exact Blood!)
           * Judge 2: `HASTY (K=512)` (cross-lineage MAGPIE Classic HastyBot to game end!)
  3. Audits the candidate funnel on every disagreement (`mac_rank_q`, `mac_in_s0_top18`).
  4. Scores 9 existing neural checkpoints (`Q11-S`, `4L160`, `6L192`, `6L256`, `10L256-a`, `10L256-ens3+TTA`,
     `R25-c1_l4`, `R25-h1_hyb28`, `R25-t1_term`) on `(a_zb, a_mac)` to map per-phase neural value scaling
     and teacher-error vs capacity bottlenecks against leaf-free terminal truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.r25_gate0_midgame_autopsy import _run_as4_blood_to_end, _run_hasty_to_end  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import VecGameEnv  # noqa: E402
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
from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, extract_public_opp_move  # noqa: E402
from zeroberry.web_server import LocalZeroberryEngine  # noqa: E402

V16_DIR = str(ROOT / "artifacts/weights/v1.6/nwl23")
EXTRA_AS_CKPTS = {
    "as_6l192": str(ROOT / "artifacts/checkpoints/r8-as-6L192-student-distill/ckpt_best.pt"),
    "as_6l256": str(ROOT / "artifacts/checkpoints/h100-r7-gen11-as-4.52M-4ply-pcs/ckpt_best.pt"),
    "r25_c1_l4": str(ROOT / "artifacts/checkpoints/r25-p1-as10-c1_l4/ckpt_best.pt"),
    "r25_h1_hyb28": str(ROOT / "artifacts/checkpoints/r25-p1-as10-h1_hyb28/ckpt_best.pt"),
    "r25_t1_term": str(ROOT / "artifacts/checkpoints/r25-p1-as10-t1_term/ckpt_best.pt"),
}
PHASES = [
    ("all", lambda b: True),
    ("bag_50_plus", lambda b: b >= 50),
    ("bag_29_49", lambda b: 29 <= b <= 49),
    ("bag_15_28", lambda b: 15 <= b <= 28),
    ("bag_8_14", lambda b: 8 <= b <= 14),
    ("bag_3_7", lambda b: 3 <= b <= 7),
    ("bag_1_2", lambda b: 1 <= b <= 2),
    ("bag_0", lambda b: b == 0),
]


def _dseed(tag: str, base: int, p_idx: int, seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{base}:{p_idx}:{seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _score_pair_as(pol: AfterStateRerankerPolicy, obs: Any, csr: Any, mv_a: int, mv_b: int, *, fast_single: bool = True, model_idx: int | None = 0) -> float:
    """Return `WP(mv_a) - WP(mv_b)` scored by an AfterStateRerankerPolicy on a single root."""
    live1 = np.array([True], dtype=bool)
    _, wdl_a, _ = pol.score_selected_moves(
        obs, csr, live1, np.array([mv_a], dtype=np.int32), fast_single=fast_single, model_idx=model_idx
    )
    _, wdl_b, _ = pol.score_selected_moves(
        obs, csr, live1, np.array([mv_b], dtype=np.int32), fast_single=fast_single, model_idx=model_idx
    )
    wp_a = float(wdl_a[0, 2] + 0.5 * wdl_a[0, 1])
    wp_b = float(wdl_b[0, 2] + 0.5 * wdl_b[0, 1])
    return wp_a - wp_b


def _adjudicate_bag0_blood(
    sim_b0: VecGameEnv,
    game_vec: VecGameEnv,
    blood: Any,
    as4_pol: AfterStateRerankerPolicy,
    mv_zb: int,
    mv_mac: int,
    root_mover: int,
    nt: int = 8,
) -> float:
    """Exact deterministic MIT Blood endgame adjudication of `WP(mv_zb) - WP(mv_mac)` at `bag == 0`."""
    B = sim_b0.batch_size
    src = np.full(B, -1, dtype=np.int32); src[:2] = 0
    cands = np.zeros(B, dtype=np.int32); cands[0] = mv_zb; cands[1] = mv_mac
    wseeds = np.ones(B, dtype=np.uint64)
    obs_a, csr_a = sim_b0.fork_crn_csr(game_vec, src, cands, wseeds, sort_by_equity=False, sort_moves=False)
    wps = np.full(2, 0.5, dtype=np.float64)
    need_b = []
    for i in range(2):
        if int(obs_a.game_over[i]) == 1:
            s0, s1 = sim_b0.get_scores()
            sp = int(s0[i] - s1[i]) if root_mover == 0 else int(s1[i] - s0[i])
            wps[i] = 1.0 if sp > 0 else (0.0 if sp < 0 else 0.5)
        else:
            need_b.append(i)
    if need_b:
        idx = np.asarray(need_b, dtype=np.int32)
        opp_r = sim_b0.get_opp_racks()
        leads = (obs_a.my_score[idx] - obs_a.opp_score[idx]).astype(np.int32)
        res = blood.classify_wdl_batch(
            obs_a.board_tiles[idx].reshape(idx.size, 225),
            obs_a.board_is_blank[idx].reshape(idx.size, 225),
            obs_a.my_rack[idx],
            opp_r[idx],
            obs_a.consecutive_scoreless[idx].astype(np.uint8),
            leads,
            movegen_budget=256000,
            tt_bits=15,
            use_line_cache=True,
            num_threads=nt,
        )
        ex = res["is_exact_wdl"]
        wdl = res["wdl_lo"]
        unsolved = []
        for j, i in enumerate(need_b):
            if bool(ex[j]):
                w_cur = float(wdl[j]) * 0.5
                same = int(obs_a.player_on_turn[i]) == root_mover
                wps[i] = w_cur if same else (1.0 - w_cur)
            else:
                unsolved.append(i)
        if unsolved:
            # Rare unresolved deep 7v7 fallback: play out with AS4 + Blood to terminal
            rm = np.full(B, root_mover, dtype=np.int32)
            wp_fb, _, _ = _run_as4_blood_to_end(sim_b0, obs_a, csr_a, as4_pol, rm, 2, blood, nt=nt, top_k=4)
            for i in unsolved:
                wps[i] = float(wp_fb[i])
    return float(wps[0] - wps[1])


def _worker(
    worker_id: int,
    gpu_id: int,
    pair_indices: list[int],
    seed_offset: int,
    k_as4: int,
    k_hasty: int,
    search_threads: int,
    macondo_threads: int,
    out_q: mp.Queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(max(1, min(4, search_threads)))

    eng = LocalZeroberryEngine(V16_DIR, device="cuda:0", num_threads=search_threads)
    ctx = eng.ctx
    search_pol = eng.search_full
    as_ens3 = eng.as_ens3
    as4_pol = eng.rollout_as
    q_pol = as_ens3.proposal_policy
    v5_pol = eng.belief_pol.belief_pol
    blood = search_pol._blood_solver
    assert as4_pol is not None and blood is not None

    # Independent belief tracker for counterfactual ZB evaluation on Macondo's seat
    bel_zb = ZeroPriorLaggedBMAPolicy(v5_pol, eng.belief_pol.bma_inferrer)
    bel_cf = ZeroPriorLaggedBMAPolicy(v5_pol, eng.belief_pol.bma_inferrer)

    # Load existing AS checkpoints for value-scaling audit (all sharing q_pol, no compile overhead needed)
    extra_pols: dict[str, AfterStateRerankerPolicy] = {}
    for name, ckpt_p in EXTRA_AS_CKPTS.items():
        if Path(ckpt_p).is_file():
            extra_pols[name] = AfterStateRerankerPolicy.from_checkpoints(
                proposal_ckpt="",
                as_ckpt=ckpt_p,
                ctx=ctx,
                top_k=24,
                device="cuda:0",
                use_bf16=True,
                compile_models=False,
                proposal_policy=q_pol,
                num_threads=2,
            )

    sim_as4 = VecGameEnv(ctx, batch_size=max(2 * k_as4, 64), num_threads=search_threads)
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)
    sim_b0 = VecGameEnv(ctx, batch_size=4, num_threads=1)
    game_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)
    prev_vecs = [VecGameEnv(ctx, batch_size=1, num_threads=1), VecGameEnv(ctx, batch_size=1, num_threads=1)]

    mac_spec = MacondoBotSpec(
        kind="auto",
        sim_candidates=100,
        sim_cap=1000,
        sim_bestcap=10000,
        movetime_ms=0,
        infer_budget=200,
        infer_time_ms=0,
        threads=macondo_threads,
        lexicon="NWL23",
    )

    turn_recs: list[dict[str, Any]] = []
    game_outcomes: list[dict[str, Any]] = []
    mac_diag: dict[str, Any] = {}
    t_w0 = time.perf_counter()

    try:
        with MacondoSIUClient(mac_spec) as mac_play, MacondoSIUClient(mac_spec) as mac_cf:
            mac_play.warmup()
            mac_cf.warmup()
            for pi_loc, p_idx in enumerate(pair_indices):
                game_seed = VAL_SEED + seed_offset + p_idx
                for start_seat in (0, 1):
                    game_vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    mac_play.new_game()
                    mac_cf.new_game()
                    obs, csr = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    bel_zb.reset()
                    bel_cf.reset()
                    hists = [
                        PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)),
                    ]
                    has_prev = [False, False]
                    last_pub = [None, None]
                    last_board = [None, None]
                    last_sc = [0, 0]
                    last_sp_bef = [0, 0]
                    # Last public SIU move played by the OPPONENT of each seat (for zero-leak CGP `lm`)
                    last_siu_for: list[str | None] = [None, None]
                    last_sc_for: list[int | None] = [None, None]
                    # True kept leave & exchanged tiles of the opponent who just moved (ONLY for offline judge!)
                    last_true_leave: list[np.ndarray | None] = [None, None]
                    last_true_exch: list[np.ndarray | None] = [None, None]
                    ply = 0

                    while not bool(obs.game_over[0]):
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        bag_sz = int(obs.bag_size[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_legal = hi - lo
                        board_bef = obs.board_tiles[0].copy()
                        blank_bef = obs.board_is_blank[0].copy()
                        spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                        # 1. Compute ZeroBerry's move (authentic on seat 0, counterfactual on seat 1)
                        bel_m = bel_zb if mover == 0 else bel_cf
                        opp_post = None
                        if has_prev[mover] and last_pub[mover] is not None and last_board[mover] is not None and 1 <= bag_sz <= 86:
                            inf_s = _dseed("r27g1_bel", VAL_SEED, p_idx, start_seat, ply)
                            opp_post = bel_m.infer(
                                obs, prev_vecs[mover], last_board[mover], last_pub[mover],
                                last_sc[mover], hists[mover].copy_array(), np.random.default_rng(inf_s),
                            )

                        if n_legal <= 1:
                            a_zb = 0
                            a_mac = 0
                        else:
                            zb_seed = _dseed("r27g1_zb", VAL_SEED, p_idx, start_seat, ply)
                            a_zb = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=zb_seed))

                            cgp_now = obs_to_cgp(
                                obs, env_idx=0, lexicon=mac_spec.lexicon,
                                last_move_siu=last_siu_for[mover], last_move_score=last_sc_for[mover],
                            )
                            mac_seed = _dseed("r27g1_mac", VAL_SEED, p_idx, start_seat, ply)
                            cli = mac_play if mover == 1 else mac_cf
                            mac_siu, _ = cli.choose_move(cgp_now, spread_now=spread_now, bag_size=bag_sz, sim_seed=mac_seed)
                            a_mac = siu_move_to_csr_idx(mac_siu, board_bef, blank_bef, csr, env_idx=0) - lo

                        rec: dict[str, Any] = {
                            "pair_idx": int(p_idx), "start_seat": int(start_seat),
                            "ply": int(ply), "mover": int(mover), "bag": int(bag_sz),
                            "lead": int(spread_now), "n_legal": int(n_legal),
                            "disagree": int(a_zb != a_mac),
                        }

                        if a_zb != a_mac:
                            # 2. Adjudicate ΔWP = WP(a_zb) - WP(a_mac) (leaf-free terminal / exact Blood!)
                            if bag_sz == 0:
                                dwp_as4 = _adjudicate_bag0_blood(sim_b0, game_vec, blood, as4_pol, a_zb, a_mac, mover, nt=search_threads)
                                dwp_as4_a = dwp_as4_b = dwp_as4
                                dwp_hasty = dwp_hasty_a = dwp_hasty_b = dwp_as4
                            else:
                                es_a = _dseed("r27g1_ja", VAL_SEED, p_idx, start_seat, ply)
                                es_h = _dseed("r27g1_jh", VAL_SEED, p_idx, start_seat, ply)
                                j_lv = last_true_leave[mover]
                                j_ex = last_true_exch[mover]
                                use_lv = j_lv is not None and int(j_lv.sum()) > 0
                                use_ex = use_lv and j_ex is not None and int(j_ex.sum()) > 0

                                na = 2 * k_as4
                                Ba = sim_as4.batch_size
                                sa_i = np.full(Ba, -1, dtype=np.int32); sa_i[:na] = 0
                                ca = np.zeros(Ba, dtype=np.int32); ca[0:na:2] = a_zb; ca[1:na:2] = a_mac
                                wsa = np.ones(Ba, dtype=np.uint64)
                                for k in range(k_as4):
                                    ws = np.uint64(es_a + k); wsa[2 * k] = ws; wsa[2 * k + 1] = ws
                                rma = np.full(Ba, mover, dtype=np.int32)
                                if use_lv:
                                    ola = np.zeros((Ba, ALPHABET_SIZE), dtype=np.uint8); ola[:na] = j_lv[None, :]
                                    oxa = None
                                    if use_ex:
                                        oxa = np.zeros((Ba, ALPHABET_SIZE), dtype=np.uint8); oxa[:na] = j_ex[None, :]
                                    oa, ca_csr = sim_as4.fork_crn_opp_leave_csr(
                                        game_vec, sa_i, ca, wsa, ola, opp_exchanged=oxa,
                                        sort_by_equity=False, sort_moves=False,
                                    )
                                else:
                                    oa, ca_csr = sim_as4.fork_crn_csr(
                                        game_vec, sa_i, ca, wsa, sort_by_equity=False, sort_moves=False,
                                    )
                                wpa, _, _ = _run_as4_blood_to_end(sim_as4, oa, ca_csr, as4_pol, rma, na, blood, nt=search_threads, top_k=4)
                                da_vec = wpa[0:na:2] - wpa[1:na:2]
                                ha = k_as4 // 2
                                dwp_as4_a = float(np.mean(da_vec[:ha]))
                                dwp_as4_b = float(np.mean(da_vec[ha:]))
                                dwp_as4 = 0.5 * (dwp_as4_a + dwp_as4_b)

                                nh = 2 * k_hasty
                                Bh = sim_hasty.batch_size
                                sh_i = np.full(Bh, -1, dtype=np.int32); sh_i[:nh] = 0
                                ch = np.zeros(Bh, dtype=np.int32); ch[0:nh:2] = a_zb; ch[1:nh:2] = a_mac
                                wsh = np.ones(Bh, dtype=np.uint64)
                                for k in range(k_hasty):
                                    ws = np.uint64(es_h + k); wsh[2 * k] = ws; wsh[2 * k + 1] = ws
                                rmh = np.full(Bh, mover, dtype=np.int32)
                                if use_lv:
                                    olh = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); olh[:nh] = j_lv[None, :]
                                    oxh = None
                                    if use_ex:
                                        oxh = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); oxh[:nh] = j_ex[None, :]
                                    sim_hasty.fork_crn_opp_leave_csr(
                                        game_vec, sh_i, ch, wsh, olh, opp_exchanged=oxh,
                                        sort_by_equity=False, sort_moves=False,
                                    )
                                else:
                                    sim_hasty.fork_crn_csr(
                                        game_vec, sh_i, ch, wsh, sort_by_equity=False, sort_moves=False,
                                    )
                                wph, _ = _run_hasty_to_end(sim_hasty, rmh, nh)
                                dh_vec = wph[0:nh:2] - wph[1:nh:2]
                                hh = k_hasty // 2
                                dwp_hasty_a = float(np.mean(dh_vec[:hh]))
                                dwp_hasty_b = float(np.mean(dh_vec[hh:]))
                                dwp_hasty = 0.5 * (dwp_hasty_a + dwp_hasty_b)

                            # 3. Candidate funnel recall audit (Q rank of a_mac, Stage-0 top-18 membership)
                            with torch.inference_mode():
                                rank_q_t, wp_q_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                                    obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False
                                )
                            q_scores = rank_q_t[:n_legal].float().cpu().numpy()
                            q_wps = wp_q_t[:n_legal].float().cpu().numpy()
                            mac_rank_q = int(np.sum(q_scores > q_scores[a_mac]))
                            zb_rank_q = int(np.sum(q_scores > q_scores[a_zb]))
                            _, s0_loc, _, _, s0_nc = as_ens3.score_top_k(obs, csr, np.array([True], dtype=bool), top_k=24)
                            s0_top18 = set(int(x) for x in s0_loc[0, : min(18, int(s0_nc[0]))])
                            mac_in_s0_18 = int(a_mac in s0_top18)

                            # 4. Score existing checkpoints on `(a_zb, a_mac)` -> `WP(a_zb) - WP(a_mac)`
                            m_diffs: dict[str, float] = {
                                "q_11s": round(float(q_wps[a_zb] - q_wps[a_mac]), 6),
                                "as_4l160": round(_score_pair_as(as4_pol, obs, csr, a_zb, a_mac, fast_single=True, model_idx=0), 6),
                                "as_10l_a": round(_score_pair_as(as_ens3, obs, csr, a_zb, a_mac, fast_single=True, model_idx=0), 6),
                                "as_10l_ens3_tta": round(_score_pair_as(as_ens3, obs, csr, a_zb, a_mac, fast_single=False, model_idx=None), 6),
                            }
                            for nm, epol in extra_pols.items():
                                m_diffs[nm] = round(_score_pair_as(epol, obs, csr, a_zb, a_mac, fast_single=True, model_idx=0), 6)

                            rec.update({
                                "dwp_as4": round(dwp_as4, 6),
                                "dwp_as4_a": round(dwp_as4_a, 6),
                                "dwp_as4_b": round(dwp_as4_b, 6),
                                "dwp_hasty": round(dwp_hasty, 6),
                                "dwp_hasty_a": round(dwp_hasty_a, 6),
                                "dwp_hasty_b": round(dwp_hasty_b, 6),
                                "mac_rank_q": mac_rank_q,
                                "zb_rank_q": zb_rank_q,
                                "mac_in_q24": int(mac_rank_q < 24),
                                "mac_in_s0_18": mac_in_s0_18,
                                "zb_mt": int(csr.move_type[lo + a_zb]),
                                "mac_mt": int(csr.move_type[lo + a_mac]),
                                "zb_sc": int(csr.score[lo + a_zb]),
                                "mac_sc": int(csr.score[lo + a_mac]),
                                "model_diffs": m_diffs,
                            })
                        turn_recs.append(rec)

                        # 5. Execute the actual player's move (seat 0 -> a_zb, seat 1 -> a_mac)
                        chosen_loc = a_zb if mover == 0 else a_mac
                        chosen_flat = lo + chosen_loc

                        # Capture true pre-draw leave & exchange for offline adjudication on the next ply
                        mt_c = int(csr.move_type[chosen_flat])
                        rack_bef = obs.my_rack[0].copy()
                        lv_c = csr.leave_counts[chosen_flat].copy()
                        ex_c = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
                        if mt_c == 1:
                            ex_c = (rack_bef.astype(np.int16) - lv_c.astype(np.int16)).clip(0).astype(np.uint8)
                        elif mt_c == 2:
                            lv_c = rack_bef.copy()
                        last_true_leave[opp] = lv_c
                        last_true_exch[opp] = ex_c

                        # Public move info for opponent's belief & CGP `lm`
                        last_siu_for[opp] = csr_move_to_siu(
                            board_bef, blank_bef, csr, chosen_flat, is_opponent_last_move=True
                        )
                        last_sc_for[opp] = int(csr.score[chosen_flat])
                        prev_vecs[opp].copy_slot_from(game_vec, 0, 0)
                        last_board[opp] = board_bef.copy()
                        last_pub[opp] = extract_public_opp_move(board_bef, bag_sz, csr, chosen_flat)
                        last_sc[opp] = int(csr.score[chosen_flat])
                        last_sp_bef[opp] = spread_now
                        has_prev[opp] = True
                        has_prev[mover] = False
                        last_pub[mover] = None

                        obs, csr = game_vec.step_obs_gen_csr(
                            np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                            sort_by_equity=False, sort_moves=False,
                        )
                        mt_o = int(last_pub[opp].move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        kk_o = (
                            max(0, opp_rs_o - min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played)))
                            if mt_o == 0 else (max(0, 7 - int(last_pub[opp].tiles_played)) if mt_o == 1 else opp_rs_o)
                        )
                        hists[opp].push(last_pub[opp], last_sc[opp], last_sp_bef[opp], kk_o)
                        ply += 1

                    s0_f, s1_f = game_vec.get_scores()
                    sp_zb = int(s0_f[0] - s1_f[0])
                    w_zb = 1.0 if sp_zb > 0 else (0.0 if sp_zb < 0 else 0.5)
                    game_outcomes.append({
                        "pair_idx": int(p_idx), "start_seat": int(start_seat),
                        "zb_win": w_zb, "zb_spread": sp_zb, "plies": int(ply),
                    })

                if (pi_loc + 1) % max(1, len(pair_indices) // 2) == 0 or (pi_loc + 1) == len(pair_indices):
                    el = time.perf_counter() - t_w0
                    n_dis = sum(r["disagree"] for r in turn_recs)
                    print(f"[W{worker_id:2d} GPU{gpu_id}] {pi_loc+1}/{len(pair_indices)}p | turns={len(turn_recs)} dis={n_dis} | infer={mac_play.diag['infer_ran']} | {el/60.0:.1f}m", flush=True)
            mac_diag = dict(mac_play.diag)
    finally:
        for ep in extra_pols.values():
            ep.close()
        sim_as4.close()
        sim_hasty.close()
        sim_b0.close()
        game_vec.close()
        for pv in prev_vecs:
            pv.close()
        eng.close()
    out_q.put((worker_id, turn_recs, game_outcomes, mac_diag))


def _pair_ci_bps(by_pair: dict[int, float], pair_ids: list[int], denom_per_pair: float = 2.0) -> dict[str, float]:
    arr = np.array([by_pair.get(p, 0.0) / denom_per_pair * 1e4 for p in pair_ids], dtype=np.float64)
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(m, 2), "ci95": round(1.96 * se, 2), "z": round(m / se, 2) if se > 1e-12 else 0.0}


def summarize_r27_gate1(
    turn_recs: list[dict[str, Any]],
    game_outcomes: list[dict[str, Any]],
    pair_ids: list[int],
) -> dict[str, Any]:
    # 1. Realized full-game H2H anchor
    pw = {p: 0.0 for p in pair_ids}
    ps = {p: 0.0 for p in pair_ids}
    for g in game_outcomes:
        pw[int(g["pair_idx"])] += float(g["zb_win"])
        ps[int(g["pair_idx"])] += float(g["zb_spread"])
    wr_arr = np.array([pw[p] / 2.0 for p in pair_ids], dtype=np.float64)
    sp_arr = np.array([ps[p] / 2.0 for p in pair_ids], dtype=np.float64)
    wr_m = float(wr_arr.mean()); wr_se = float(wr_arr.std(ddof=1) / math.sqrt(len(wr_arr))) if len(wr_arr) > 1 else 0.0
    sp_m = float(sp_arr.mean()); sp_se = float(sp_arr.std(ddof=1) / math.sqrt(len(sp_arr))) if len(sp_arr) > 1 else 0.0
    realized = {
        "n_pairs": len(pair_ids), "n_games": len(game_outcomes),
        "wr": round(wr_m, 4), "wr_ci95": round(1.96 * wr_se, 4),
        "wr_edge_bps": round((wr_m - 0.5) * 1e4, 1), "wr_edge_ci95_bps": round(1.96 * wr_se * 1e4, 1),
        "spread": round(sp_m, 2), "spread_ci95": round(1.96 * sp_se, 2),
    }

    # 2. Per-phase disagreement attribution (ALL turns, ZB turns, Macondo turns)
    phase_attr: dict[str, Any] = {}
    for pname, ppred in PHASES:
        sub = [r for r in turn_recs if ppred(int(r["bag"]))]
        dis = [r for r in sub if r["disagree"] == 1]
        out_p: dict[str, Any] = {
            "n_turns": len(sub),
            "n_disagree": len(dis),
            "disagree_pct": round(100.0 * len(dis) / max(1, len(sub)), 2),
        }
        for judge_k, dfield, af, bf in (
            ("as4_blood", "dwp_as4", "dwp_as4_a", "dwp_as4_b"),
            ("hasty", "dwp_hasty", "dwp_hasty_a", "dwp_hasty_b"),
        ):
            # Debiased cross-half ZB-right & Macondo-right (exact 0.0 on ties, ZB_r - MAC_r == net identically!)
            zb_r = {p: 0.0 for p in pair_ids}
            mac_r = {p: 0.0 for p in pair_ids}
            net_all = {p: 0.0 for p in pair_ids}
            net_zb_seat = {p: 0.0 for p in pair_ids}
            net_mac_seat = {p: 0.0 for p in pair_ids}
            mac_r_zb_seat = {p: 0.0 for p in pair_ids}
            mr_miss_q24 = {p: 0.0 for p in pair_ids}
            mr_in_q24_out_s0 = {p: 0.0 for p in pair_ids}
            mr_in_s0_18 = {p: 0.0 for p in pair_ids}
            zb_w = mac_w = 0
            da_list = []; db_list = []
            for r in dis:
                p = int(r["pair_idx"])
                da = float(r[af]); db = float(r[bf])
                d = 0.5 * (da + db)
                da_list.append(da); db_list.append(db)
                net_all[p] += d
                # Cross-half debiased positive & negative mass!
                z_pos = 0.5 * ((db if da > 0 else 0.0) + (da if db > 0 else 0.0))
                m_pos = 0.5 * ((-db if da < 0 else 0.0) + (-da if db < 0 else 0.0))
                zb_r[p] += z_pos
                mac_r[p] += m_pos
                if int(r["mover"]) == 0:
                    net_zb_seat[p] += d
                    mac_r_zb_seat[p] += m_pos
                else:
                    net_mac_seat[p] += d
                if d > 0:
                    zb_w += 1
                elif d < 0:
                    mac_w += 1
                if not r["mac_in_q24"]:
                    mr_miss_q24[p] += m_pos
                elif not r["mac_in_s0_18"]:
                    mr_in_q24_out_s0[p] += m_pos
                else:
                    mr_in_s0_18[p] += m_pos
            # Split-half target reliability (Spearman-Brown for full K = 2*half)
            rel_full = 0.0
            if len(da_list) >= 3:
                arr_a = np.asarray(da_list); arr_b = np.asarray(db_list)
                if np.std(arr_a) > 1e-9 and np.std(arr_b) > 1e-9:
                    r_half = float(np.corrcoef(arr_a, arr_b)[0, 1])
                    rel_full = (2.0 * r_half / (1.0 + r_half)) if (1.0 + r_half) > 1e-9 else 0.0
            out_p[judge_k] = {
                "wl_zb_mac": f"{zb_w}/{mac_w}",
                "target_reliability_full": round(rel_full, 4),
                "zb_right_bps_pg": _pair_ci_bps(zb_r, pair_ids),
                "mac_right_bps_pg": _pair_ci_bps(mac_r, pair_ids),
                "net_bps_pg": _pair_ci_bps(net_all, pair_ids),
                "net_zb_turns_bps_pg": _pair_ci_bps(net_zb_seat, pair_ids),
                "net_mac_turns_bps_pg": _pair_ci_bps(net_mac_seat, pair_ids),
                "mac_right_zb_turns_bps_pg": _pair_ci_bps(mac_r_zb_seat, pair_ids),
                "funnel_mac_right_miss_q24_bps_pg": _pair_ci_bps(mr_miss_q24, pair_ids),
                "funnel_mac_right_q24_not_s0_18_bps_pg": _pair_ci_bps(mr_in_q24_out_s0, pair_ids),
                "funnel_mac_right_in_s0_18_bps_pg": _pair_ci_bps(mr_in_s0_18, pair_ids),
            }
        # Funnel recall counts on all disagreements
        if dis:
            out_p["recall_mac_in_q24_pct"] = round(100.0 * sum(r["mac_in_q24"] for r in dis) / len(dis), 2)
            out_p["recall_mac_in_s0_18_pct"] = round(100.0 * sum(r["mac_in_s0_18"] for r in dis) / len(dis), 2)
        phase_attr[pname] = out_p

    # 3. Existing-checkpoint neural value scaling curve on disagreement pairs `(a_zb, a_mac)`
    dis_all = [r for r in turn_recs if r["disagree"] == 1 and "model_diffs" in r]
    model_names = sorted(dis_all[0]["model_diffs"].keys()) if dis_all else []
    model_scaling: dict[str, Any] = {}
    for pname, ppred in PHASES:
        sub_d = [r for r in dis_all if ppred(int(r["bag"]))]
        if not sub_d:
            continue
        ya = np.array([r["dwp_as4"] for r in sub_d], dtype=np.float64)
        yh = np.array([r["dwp_hasty"] for r in sub_d], dtype=np.float64)
        p_entry: dict[str, Any] = {"n_disagree": len(sub_d), "models": {}}
        for mn in model_names:
            xm = np.array([r["model_diffs"][mn] for r in sub_d], dtype=np.float64)
            # Value of picking between {a_zb, a_mac} using model `mn` vs always picking a_zb (bps/pg!)
            # If xm < 0, model picks a_mac instead of a_zb -> delta vs a_zb is -ya / -yh!
            pick_mac = xm < 0.0
            gain_a_p = {p: 0.0 for p in pair_ids}
            gain_h_p = {p: 0.0 for p in pair_ids}
            for i_r, r in enumerate(sub_d):
                if pick_mac[i_r]:
                    gain_a_p[int(r["pair_idx"])] += (-float(ya[i_r]))
                    gain_h_p[int(r["pair_idx"])] += (-float(yh[i_r]))
            ca = float(np.corrcoef(xm, ya)[0, 1]) if (np.std(xm) > 1e-9 and np.std(ya) > 1e-9) else 0.0
            ch = float(np.corrcoef(xm, yh)[0, 1]) if (np.std(xm) > 1e-9 and np.std(yh) > 1e-9) else 0.0
            p_entry["models"][mn] = {
                "rmse_vs_as4_bps": round(float(math.sqrt(np.mean((xm - ya) ** 2)) * 1e4), 1),
                "rmse_vs_hasty_bps": round(float(math.sqrt(np.mean((xm - yh) ** 2)) * 1e4), 1),
                "corr_as4": round(ca, 4),
                "corr_hasty": round(ch, 4),
                "sign_acc_as4_pct": round(100.0 * float(np.mean((xm > 0) == (ya > 0))), 2),
                "sign_acc_hasty_pct": round(100.0 * float(np.mean((xm > 0) == (yh > 0))), 2),
                "pick_vs_zb_as4_bps_pg": _pair_ci_bps(gain_a_p, pair_ids),
                "pick_vs_zb_hasty_bps_pg": _pair_ci_bps(gain_h_p, pair_ids),
            }
        model_scaling[pname] = p_entry

    return {
        "realized_h2h": realized,
        "phase_attribution": phase_attr,
        "model_scaling": model_scaling,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-offset", type=int, default=520000)
    ap.add_argument("--k-as4", type=int, default=256)
    ap.add_argument("--k-hasty", type=int, default=512)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--macondo-threads", type=int, default=4)
    ap.add_argument("--out", type=str, default="runs/r27-gate1-macondo-loss-attribution/r27_gate1_report.json")
    ap.add_argument("--records-out", type=str, default="artifacts/tmp/r27_gate1_turns.jsonl")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = min(args.workers, args.pairs)
    all_pairs = list(range(args.pairs))
    buckets = [all_pairs[i::n_w] for i in range(n_w)]

    print(f"=== R27 Gate 1 (R27.1): {args.pairs} pairs ({2*args.pairs} full games v1.6 vs bestbot-infer), {n_w}w / {n_gpus} GPUs ===", flush=True)
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wid, wid % n_gpus, buckets[wid], args.seed_offset, args.k_as4, args.k_hasty, args.search_threads, args.macondo_threads, out_q),
        )
        for wid in range(n_w)
    ]
    for p in procs:
        p.start()

    all_turns: list[dict[str, Any]] = []
    all_games: list[dict[str, Any]] = []
    mac_diag_agg: dict[str, Any] = {"infer_ran": 0, "infer_skipped_noinfo": 0, "infer_skipped_other": 0, "infer_movetime_trunc": 0, "infer_sims_sum": 0, "modes": {}}
    done = 0
    while done < n_w:
        try:
            _, tr, go, md = out_q.get(timeout=5.0)
            all_turns.extend(tr)
            all_games.extend(go)
            for k in ("infer_ran", "infer_skipped_noinfo", "infer_skipped_other", "infer_movetime_trunc", "infer_sims_sum"):
                mac_diag_agg[k] += int(md.get(k, 0))
            for mk, mv in md.get("modes", {}).items():
                mac_diag_agg["modes"][mk] = mac_diag_agg["modes"].get(mk, 0) + int(mv)
            done += 1
        except queue.Empty:
            for p in procs:
                if p.exitcode is not None and p.exitcode != 0:
                    for pp in procs:
                        if pp.is_alive():
                            pp.terminate()
                    raise RuntimeError(f"Worker exited with code {p.exitcode}")
    for p in procs:
        p.join()

    all_turns.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))
    all_games.sort(key=lambda r: (r["pair_idx"], r["start_seat"]))

    if args.records_out:
        rp = Path(args.records_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        with rp.open("w") as f:
            for r in all_turns:
                f.write(json.dumps(r) + "\n")

    summary = summarize_r27_gate1(all_turns, all_games, all_pairs)
    report = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "macondo_diag": mac_diag_agg,
        "summary": summary,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    rl = summary["realized_h2h"]
    print(f"\n=== DONE in {report['wall_sec']:.1f}s ({len(all_turns)} turns, {rl['n_games']}g) -> {out_p} ===", flush=True)
    print(f"Realized H2H v1.6 vs bestbot-infer: WR={100*rl['wr']:.2f}% ± {100*rl['wr_ci95']:.2f}% (edge {rl['wr_edge_bps']:+.1f} ± {rl['wr_edge_ci95_bps']:.1f} bps), Spread={rl['spread']:+.2f} ± {rl['spread_ci95']:.2f}", flush=True)
    print("\n--- PER-PHASE LOSS ATTRIBUTION (bps/pg, ALL TURNS = ZB + Macondo) ---", flush=True)
    for pn, _ in PHASES:
        pa = summary["phase_attribution"][pn]
        ja = pa["as4_blood"]; jh = pa["hasty"]
        print(
            f"  {pn:12s} (n={pa['n_turns']:4d}, dis={pa['n_disagree']:4d} {pa['disagree_pct']:4.1f}%): "
            f"AS4+B net={ja['net_bps_pg']['mean']:+6.1f}±{ja['net_bps_pg']['ci95']:5.1f} (ZB+={ja['zb_right_bps_pg']['mean']:5.1f} MAC+={ja['mac_right_bps_pg']['mean']:5.1f} {ja['wl_zb_mac']}) | "
            f"HASTY net={jh['net_bps_pg']['mean']:+6.1f}±{jh['net_bps_pg']['ci95']:5.1f} (ZB+={jh['zb_right_bps_pg']['mean']:5.1f} MAC+={jh['mac_right_bps_pg']['mean']:5.1f}) | "
            f"MAC_in_Q24={pa.get('recall_mac_in_q24_pct', 0):.1f}% S0_18={pa.get('recall_mac_in_s0_18_pct', 0):.1f}%",
            flush=True,
        )
    print("\n--- FUNNEL BREAKDOWN OF MACONDO-RIGHT MASS (AS4+B bps/pg) ---", flush=True)
    for pn, _ in PHASES:
        ja = summary["phase_attribution"][pn]["as4_blood"]
        print(
            f"  {pn:12s}: total_MAC+={ja['mac_right_bps_pg']['mean']:6.1f} | "
            f"miss_Q24={ja['funnel_mac_right_miss_q24_bps_pg']['mean']:5.1f} | "
            f"Q24_not_S0_18={ja['funnel_mac_right_q24_not_s0_18_bps_pg']['mean']:5.1f} | "
            f"in_S0_18={ja['funnel_mac_right_in_s0_18_bps_pg']['mean']:5.1f}",
            flush=True,
        )
    print("\n--- NEURAL VALUE SCALING ON DISAGREEMENTS (RMSE bps & corr vs AS4+B / HASTY) ---", flush=True)
    for pn in ("all", "bag_15_28", "bag_8_14", "bag_3_7"):
        ms = summary["model_scaling"].get(pn)
        if not ms:
            continue
        print(f"  [{pn}, n_dis={ms['n_disagree']}]", flush=True)
        for mn, mv in ms["models"].items():
            print(
                f"    {mn:16s}: RMSE_a={mv['rmse_vs_as4_bps']:5.1f} r_a={mv['corr_as4']:+.3f} acc_a={mv['sign_acc_as4_pct']:5.1f}% | "
                f"RMSE_h={mv['rmse_vs_hasty_bps']:5.1f} r_h={mv['corr_hasty']:+.3f} acc_h={mv['sign_acc_hasty_pct']:5.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
