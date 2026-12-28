#!/usr/bin/env python3
"""Rung 26 Track B — B0+B1 Real-Opponent (MacondoZig bestbot-infer) Midgame Belief Scoping.

Strictly firewalled to frozen v1.6 dense leaves (`artifacts/weights/v1.6/nwl23`, zero Static-All-KV).
Plays paired games (default 128 pairs = 256 games, 64p TUNE / 64p CONFIRM, untouched VAL_SEED + 495_000) of
ZeroBerry v1.6 vs uncapped MacondoZig `bestbot-infer (inferbudget=200)`.
At every ZeroBerry midgame turn (`bag >= 15`, `n_legal >= 2`) after a Macondo move:
  - Part B0 (Macondo Bits): computes exact normalized N=2048 JK bits for `v15_nml2`,
    `bma_unclip_qsp`, `bma_unclip_qwp`, and `v13_def_qwp` against Macondo's true kept leave.
  - Part B1 (Macondo Decision Ceiling): compares 4 belief arms inside frozen v1.6 (`M2_2x`, dense L=9):
      * Baseline: `B1_v15_nml2` (deployed Shtarkov NML2)
      * `B0_uniform`: `opp_posterior = None` (physical-tile hypergeometric uniform)
      * `B2_bma_unclip_qsp`: unclipped `P_BMA_spread(lag_v5(eps=0))` (same 128 particles, agg_mode="bma")
      * `B3_exact_leave`: exact Macondo pre-draw kept leave `(L_true, E_true)` (still resampling new draws uniformly)
    Adjudicates every disagreement vs `B1_v15_nml2` on Astra's exact pre-draw-leave redraw judge
    under TWO distinct terminal lineages (`AS4+Blood K=256`, `HASTY K=512`), strictly disjoint
    judge seeds from search seeds, clustered by seed pair.
"""

from __future__ import annotations

import argparse
import copy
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
from scripts.r26_track_b0_human_dev import eval_turn_b0_bits, summarize_bits  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.macondo_bridge import (  # noqa: E402
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    siu_move_to_csr_idx,
)
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    RackPosterior,
    ZeroPriorLaggedBMAPolicy,
    build_bma_inferrer_from_cfg,
    extract_public_opp_move,
)
from zeroberry.web_server import LocalZeroberryEngine  # noqa: E402

V16_DIR = str(ROOT / "artifacts/weights/v1.6/nwl23")
ARMS = ["B0_uniform", "B2_bma_unclip_qsp", "B3_exact_leave"]


def _dseed(tag: str, base: int, p_idx: int, seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{base}:{p_idx}:{seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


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
    as4_pol = eng.rollout_as
    blood = search_pol._blood_solver
    q_pol = eng.as_ens3.proposal_policy
    v5_pol = eng.belief_pol.belief_pol
    assert as4_pol is not None and blood is not None

    # Build unclipped BMA belief policy (identical 128 particles, spread utility, lag_v5(eps=0), agg_mode="bma")
    spec_unclip = copy.deepcopy(eng.spec)
    spec_unclip["belief_bma_agg_mode"] = "bma"
    spec_unclip["belief_bma_eps"] = 0.0
    bma_unclip_inf = build_bma_inferrer_from_cfg(
        ctx, q_pol, spec_unclip, default_particles=128, num_threads=max(2, search_threads)
    )
    bel_nml2 = ZeroPriorLaggedBMAPolicy(v5_pol, eng.belief_pol.bma_inferrer)
    bel_unclip = ZeroPriorLaggedBMAPolicy(v5_pol, bma_unclip_inf)

    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_lgt_t = torch.tensor(DEFAULT_LOGIT_Q_BETA_GRID, device="cuda:0", dtype=torch.float64)
    b_sp_t = torch.tensor(DEFAULT_SPREAD_Q_BETA_GRID, device="cuda:0", dtype=torch.float64)
    eps_v13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
    eps_v5_14 = 0.1102

    sim_as4 = VecGameEnv(ctx, batch_size=max(2 * k_as4, 64), num_threads=search_threads)
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)
    work_vec = VecGameEnv(ctx, batch_size=512, num_threads=search_threads)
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
        lexicon="NWL23",
    )

    recs: list[dict[str, Any]] = []
    bits_games: list[dict[str, Any]] = []
    mac_diag: dict[str, Any] = {}
    t_w0 = time.perf_counter()

    try:
        with MacondoSIUClient(mac_spec) as mac:
            mac.warmup()
            for pi_loc, p_idx in enumerate(pair_indices):
                game_seed = VAL_SEED + seed_offset + p_idx
                for start_seat in (0, 1):
                    # Seat 0 = ZeroBerry v1.6, Seat 1 = Macondo bestbot-infer (reset_paired flips who starts)
                    game_vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    mac.new_game()
                    obs, csr = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    bel_nml2.reset()
                    bel_unclip.reset()
                    hist_zb = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                    has_prev = False
                    last_pub_mv = None
                    last_board_bef = None
                    last_sc = 0
                    last_sp_bef = 0
                    last_zb_siu: str | None = None
                    last_zb_score: int | None = None
                    last_true_leave: np.ndarray | None = None
                    last_true_exch: np.ndarray | None = None
                    prev_v5_clean: dict | None = None
                    prev_v5_def: dict | None = None
                    game_bits_turns: list[dict[str, Any]] = []
                    ply = 0

                    while not bool(obs.game_over[0]):
                        mover = int(obs.player_on_turn[0])
                        bag_sz = int(obs.bag_size[0])
                        if bag_sz < 15:
                            break
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_legal = hi - lo
                        board_bef = obs.board_tiles[0].copy()
                        blank_bef = obs.board_is_blank[0].copy()
                        spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                        if mover == 0:
                            # ZeroBerry v1.6 turn
                            opp_post_nml2 = None
                            opp_post_unclip = None
                            if has_prev and last_pub_mv is not None and last_board_bef is not None and 1 <= bag_sz <= 86:
                                inf_s = _dseed("r26b_bel", VAL_SEED, p_idx, start_seat, ply)
                                opp_post_nml2 = bel_nml2.infer(
                                    obs, prev_opp_vec, last_board_bef, last_pub_mv,
                                    last_sc, hist_zb.copy_array(), np.random.default_rng(inf_s),
                                )
                                opp_post_unclip = bel_unclip.infer(
                                    obs, prev_opp_vec, last_board_bef, last_pub_mv,
                                    last_sc, hist_zb.copy_array(), np.random.default_rng(inf_s),
                                )
                                # B0 Macondo bits on placements (using Macondo's exact true kept leave!)
                                if int(last_pub_mv.move_type) == 0 and last_true_leave is not None:
                                    b_rec = eval_turn_b0_bits(
                                        work_vec, prev_opp_vec, obs, last_pub_mv, last_true_leave, q_pol,
                                        prev_v5_clean, prev_v5_def, log_comb_cpu,
                                        2048, np.random.default_rng(_dseed("r26b_jk", VAL_SEED, p_idx, start_seat, ply)),
                                        b_lgt_t, b_sp_t, eps_v13,
                                    )
                                    if b_rec is not None:
                                        b_rec["ply"] = int(ply)
                                        game_bits_turns.append(b_rec)
                                # Advance lagged v5 state for B0 bits
                                v5_p: dict = {}
                                v5_pol.infer(
                                    obs, prev_opp_vec, last_board_bef, last_pub_mv, last_sc, hist_zb.copy_array(),
                                    np.random.default_rng(inf_s + 7), out_params=v5_p, skip_sampling=True,
                                )
                                if int(last_pub_mv.move_type) == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                                    eff_sc = float(v5_p.get("eff_scale", 1.0))
                                    base_st = {
                                        "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                        "f_logits": (v5_p["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                                        "k_keep": int(v5_p["k_keep"]),
                                        "u_after": obs.unseen_counts[0].copy(),
                                    }
                                    prev_v5_clean = dict(base_st, eps=0.0)
                                    prev_v5_def = dict(base_st, eps=eps_v5_14)
                                else:
                                    prev_v5_clean = None
                                    prev_v5_def = None

                            if n_legal >= 2 and has_prev and last_true_leave is not None:
                                rseed = _dseed("r26b_arm", VAL_SEED, p_idx, start_seat, ply)
                                judge_lv = last_true_leave
                                judge_ex = last_true_exch if (last_true_exch is not None and int(last_true_exch.sum()) > 0) else None
                                oracle_post = RackPosterior(
                                    opp_leaves=judge_lv[None, :].copy(),
                                    opp_exchanged=(judge_ex[None, :].copy() if judge_ex is not None else None),
                                    weights=np.array([1.0], dtype=np.float64),
                                    prior_weights=np.array([1.0], dtype=np.float64),
                                    regrets=np.array([0.0], dtype=np.float64),
                                    ess=1.0,
                                )

                                # Baseline: B1_v15_nml2
                                a_nml2 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post_nml2, det_seed=rseed))
                                # B0_uniform
                                a_unif = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=None, det_seed=rseed))
                                # B2_bma_unclip_qsp
                                a_bma = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post_unclip, det_seed=rseed))
                                # B3_exact_leave
                                a_ex = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=oracle_post, det_seed=rseed))

                                picks = {"B0_uniform": a_unif, "B2_bma_unclip_qsp": a_bma, "B3_exact_leave": a_ex}
                                uniq_diffs = sorted({mv for mv in picks.values() if mv != a_nml2})
                                ev_map: dict[int, dict[str, float]] = {}

                                if uniq_diffs:
                                    # Strictly disjoint judge seeds from search seed `rseed`!
                                    es_a = _dseed("r26b_judge_as4", VAL_SEED, p_idx, start_seat, ply)
                                    es_h = _dseed("r26b_judge_hasty", VAL_SEED, p_idx, start_seat, ply)
                                    for mv in uniq_diffs:
                                        na = 2 * k_as4
                                        Ba = sim_as4.batch_size
                                        sa_i = np.full(Ba, -1, dtype=np.int32); sa_i[:na] = 0
                                        ca = np.zeros(Ba, dtype=np.int32); ca[0:na:2] = mv; ca[1:na:2] = a_nml2
                                        wsa = np.ones(Ba, dtype=np.uint64)
                                        for k in range(k_as4):
                                            ws = np.uint64(es_a + k); wsa[2*k] = ws; wsa[2*k+1] = ws
                                        ola = np.zeros((Ba, 27), dtype=np.uint8); ola[:na] = judge_lv[None, :]
                                        oxa = None
                                        if judge_ex is not None:
                                            oxa = np.zeros((Ba, 27), dtype=np.uint8); oxa[:na] = judge_ex[None, :]
                                        rma = np.full(Ba, mover, dtype=np.int32)
                                        oa, ca_csr = sim_as4.fork_crn_opp_leave_csr(
                                            game_vec, sa_i, ca, wsa, ola, opp_exchanged=oxa,
                                            sort_by_equity=False, sort_moves=False,
                                        )
                                        wpa, spa, _ = _run_as4_blood_to_end(sim_as4, oa, ca_csr, as4_pol, rma, na, blood, nt=search_threads, top_k=4)
                                        d_wp_a = float(np.mean(wpa[0:na:2] - wpa[1:na:2]))

                                        nh = 2 * k_hasty
                                        Bh = sim_hasty.batch_size
                                        sh_i = np.full(Bh, -1, dtype=np.int32); sh_i[:nh] = 0
                                        ch = np.zeros(Bh, dtype=np.int32); ch[0:nh:2] = mv; ch[1:nh:2] = a_nml2
                                        wsh = np.ones(Bh, dtype=np.uint64)
                                        for k in range(k_hasty):
                                            ws = np.uint64(es_h + k); wsh[2*k] = ws; wsh[2*k+1] = ws
                                        olh = np.zeros((Bh, 27), dtype=np.uint8); olh[:nh] = judge_lv[None, :]
                                        oxh = None
                                        if judge_ex is not None:
                                            oxh = np.zeros((Bh, 27), dtype=np.uint8); oxh[:nh] = judge_ex[None, :]
                                        rmh = np.full(Bh, mover, dtype=np.int32)
                                        sim_hasty.fork_crn_opp_leave_csr(
                                            game_vec, sh_i, ch, wsh, olh, opp_exchanged=oxh,
                                            sort_by_equity=False, sort_moves=False,
                                        )
                                        wph, _ = _run_hasty_to_end(sim_hasty, rmh, nh)
                                        d_wp_h = float(np.mean(wph[0:nh:2] - wph[1:nh:2]))
                                        ev_map[mv] = {"as4_dwp": d_wp_a, "hasty_dwp": d_wp_h}

                                arm_out: dict[str, Any] = {}
                                for an in ARMS:
                                    mv = picks[an]
                                    arm_out[an] = (
                                        {"flip": 0, "as4_dwp": 0.0, "hasty_dwp": 0.0}
                                        if mv == a_nml2 else {"flip": 1, **ev_map[mv]}
                                    )
                                recs.append({
                                    "pair_idx": int(p_idx), "start_seat": int(start_seat),
                                    "ply": int(ply), "bag": int(bag_sz), "lead": int(spread_now),
                                    "arms": arm_out,
                                })
                                chosen_loc = a_nml2
                            else:
                                chosen_loc = (
                                    int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post_nml2, det_seed=_dseed("r26b_zb0", VAL_SEED, p_idx, start_seat, ply)))
                                    if n_legal >= 2 else 0
                                )
                            chosen_flat_zb = lo + chosen_loc
                            last_zb_siu = csr_move_to_siu(
                                board_bef, blank_bef, csr, chosen_flat_zb, is_opponent_last_move=True
                            )
                            last_zb_score = int(csr.score[chosen_flat_zb])
                            has_prev = False
                            last_pub_mv = None
                            obs, csr = game_vec.step_obs_gen_csr(
                                np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                                sort_by_equity=False, sort_moves=False,
                            )
                        else:
                            # Opponent seat = authentic uncapped MacondoZig bestbot-infer (inferbudget=200)!
                            cgp_bef = obs_to_cgp(
                                obs, env_idx=0, lexicon=mac_spec.lexicon,
                                last_move_siu=last_zb_siu, last_move_score=last_zb_score,
                            )
                            mac_seed = _dseed("r26b_mac", VAL_SEED, p_idx, start_seat, ply)
                            mac_siu, _ = mac.choose_move(cgp_bef, spread_now=spread_now, bag_size=bag_sz, sim_seed=mac_seed)
                            chosen_loc = siu_move_to_csr_idx(mac_siu, board_bef, blank_bef, csr, env_idx=0) - lo
                            chosen_flat = lo + chosen_loc

                            # Capture Macondo's exact pre-draw kept leave & exchanged tiles (ONLY for B0/B1 evaluation!)
                            mt_m = int(csr.move_type[chosen_flat])
                            mac_rack_bef = obs.my_rack[0].copy()
                            lv_m = csr.leave_counts[chosen_flat].copy()
                            ex_m = np.zeros(27, dtype=np.uint8)
                            if mt_m == 1:
                                ex_m = (mac_rack_bef.astype(np.int16) - lv_m.astype(np.int16)).clip(0).astype(np.uint8)
                            elif mt_m == 2:
                                lv_m = mac_rack_bef.copy()
                            last_true_leave = lv_m
                            last_true_exch = ex_m

                            prev_opp_vec.copy_slot_from(game_vec, 0, 0)
                            last_board_bef = board_bef.copy()
                            last_pub_mv = extract_public_opp_move(board_bef, bag_sz, csr, chosen_flat)
                            last_sc = int(csr.score[chosen_flat])
                            last_sp_bef = spread_now
                            has_prev = True

                            obs, csr = game_vec.step_obs_gen_csr(
                                np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                                sort_by_equity=False, sort_moves=False,
                            )
                            mt_o = int(last_pub_mv.move_type)
                            opp_rs_o = int(obs.opp_rack_size[0])
                            kk_o = (
                                max(0, opp_rs_o - min(int(last_pub_mv.bag_before), int(last_pub_mv.tiles_played)))
                                if mt_o == 0 else (max(0, 7 - int(last_pub_mv.tiles_played)) if mt_o == 1 else opp_rs_o)
                            )
                            hist_zb.push(last_pub_mv, last_sc, last_sp_bef, kk_o)
                        ply += 1

                    if game_bits_turns:
                        bits_games.append({"game_id": f"p{p_idx}_s{start_seat}", "turns": game_bits_turns})

                if (pi_loc + 1) % max(1, len(pair_indices) // 4) == 0 or (pi_loc + 1) == len(pair_indices):
                    el = time.perf_counter() - t_w0
                    print(f"[W{worker_id:2d} GPU{gpu_id}] {pi_loc+1}/{len(pair_indices)} pairs | zb_roots={len(recs)} | infer_ran={mac.diag['infer_ran']} | elapsed={el/60.0:.1f}m", flush=True)
            mac_diag = dict(mac.diag)
    finally:
        bma_unclip_inf.close()
        sim_as4.close()
        sim_hasty.close()
        work_vec.close()
        game_vec.close()
        prev_opp_vec.close()
        eng.close()
    out_q.put((worker_id, recs, bits_games, mac_diag))


def _summarize_b1(recs: list[dict[str, Any]], pair_ids: list[int], bag_filter: str) -> dict[str, Any]:
    if bag_filter == "bag_15_28":
        sub = [r for r in recs if 15 <= r["bag"] <= 28]
    elif bag_filter == "bag_29_plus":
        sub = [r for r in recs if r["bag"] >= 29]
    else:
        sub = recs
    # 2 games per pair, 1 ZeroBerry player-game per game = 2 ZB player-games per pair!
    n_zb_g = 2 * len(pair_ids)
    out: dict[str, Any] = {"n_pairs": len(pair_ids), "n_zb_games": n_zb_g, "n_roots": len(sub), "arms": {}}
    if not sub:
        return out
    for an in ARMS:
        flips = sum(int(r["arms"][an]["flip"]) for r in sub)
        pa = {p: 0.0 for p in pair_ids}; ph = {p: 0.0 for p in pair_ids}
        aw = al = hw = hl = bw = bl = 0
        for r in sub:
            d = r["arms"][an]; p = int(r["pair_idx"])
            pa[p] += float(d["as4_dwp"]); ph[p] += float(d["hasty_dwp"])
            if d["flip"]:
                if d["as4_dwp"] > 0: aw += 1
                elif d["as4_dwp"] < 0: al += 1
                if d["hasty_dwp"] > 0: hw += 1
                elif d["hasty_dwp"] < 0: hl += 1
                if d["as4_dwp"] > 0 and d["hasty_dwp"] > 0: bw += 1
                elif d["as4_dwp"] < 0 and d["hasty_dwp"] < 0: bl += 1

        def _c(pm: dict[int, float]) -> tuple[float, float, float]:
            arr = np.array([pm[p] / 2.0 for p in pair_ids], dtype=np.float64)
            m = float(arr.mean())
            se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return m, 1.96 * se, (m / se if se > 1e-12 else 0.0)

        am, aci, az = _c(pa); hm, hci, hz = _c(ph)
        out["arms"][an] = {
            "flips": flips, "flip_pct": round(100.0 * flips / len(sub), 2),
            "as4_bps_pg": round(am * 1e4, 2), "as4_ci95": round(aci * 1e4, 2), "as4_z": round(az, 2), "as4_wl": f"{aw}/{al}",
            "hasty_bps_pg": round(hm * 1e4, 2), "hasty_ci95": round(hci * 1e4, 2), "hasty_z": round(hz, 2), "hasty_wl": f"{hw}/{hl}",
            "both_wl": f"{bw}/{bl}",
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-offset", type=int, default=495000)
    ap.add_argument("--k-as4", type=int, default=256)
    ap.add_argument("--k-hasty", type=int, default=512)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--macondo-threads", type=int, default=4)
    ap.add_argument("--out", type=str, default="runs/r26-static-kv-and-belief/track_b1_macondo_scoping.json")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = min(args.workers, args.pairs)
    all_pairs = list(range(args.pairs))
    buckets = [all_pairs[i::n_w] for i in range(n_w)]

    print(f"=== R26 Track B0+B1 Macondo Scoping: {args.pairs} pairs ({2*args.pairs} ZB games vs bestbot-infer), {n_w}w / {n_gpus} GPUs ===", flush=True)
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
    all_recs: list[dict[str, Any]] = []
    all_bg: list[dict[str, Any]] = []
    mac_diag_agg: dict[str, Any] = {
        "infer_ran": 0,
        "infer_skipped_noinfo": 0,
        "infer_skipped_other": 0,
        "infer_movetime_trunc": 0,
        "infer_sims_sum": 0,
        "modes": {},
    }
    done = 0
    while done < n_w:
        try:
            _, r, bg, md = out_q.get(timeout=5.0)
            all_recs.extend(r)
            all_bg.extend(bg)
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

    all_recs.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))
    half = args.pairs // 2
    tune_ids, conf_ids = list(range(half)), list(range(half, args.pairs))
    tune_recs = [r for r in all_recs if r["pair_idx"] < half]
    conf_recs = [r for r in all_recs if r["pair_idx"] >= half]

    bits_strata = {
        "mid_ge15": summarize_bits(all_bg, lambda b: b >= 15),
        "bag_15_28": summarize_bits(all_bg, lambda b: 15 <= b <= 28),
        "bag_29_49": summarize_bits(all_bg, lambda b: 29 <= b <= 49),
        "bag_50_plus": summarize_bits(all_bg, lambda b: b >= 50),
    }

    report: dict[str, Any] = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "macondo_diag": mac_diag_agg,
        "b0_macondo_bits": bits_strata,
    }
    for bkey in ("all_mid", "bag_15_28", "bag_29_plus"):
        report[f"b1_{bkey}"] = {
            "all": _summarize_b1(all_recs, all_pairs, bkey),
            "tune": _summarize_b1(tune_recs, tune_ids, bkey),
            "confirm": _summarize_b1(conf_recs, conf_ids, bkey),
        }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== DONE in {report['wall_sec']:.1f}s ({len(all_recs)} ZB midgame roots) -> {out_p} ===", flush=True)
    print("\n--- B0 MACONDO BITS (bag >= 15) ---")
    for sk, sv in bits_strata.items():
        if sv.get("n_turns", 0) == 0:
            continue
        print(
            f"  {sk:12s} (n={sv['n_turns']:4d}/{sv['n_games']:3d}g): "
            f"NML2={sv['v15_nml2']['jk_bits']:+.4f} (CVaR5={sv['v15_nml2']['cvar5_bits']:+.3f}) | "
            f"unclip_qsp={sv['bma_unclip_qsp']['jk_bits']:+.4f} (CVaR5={sv['bma_unclip_qsp']['cvar5_bits']:+.3f}, d={sv['delta_unclip_qsp_minus_nml2_jk']:+.4f} {sv['delta_unclip_qsp_minus_nml2_ci95']}) | "
            f"unclip_qwp={sv['bma_unclip_qwp']['jk_bits']:+.4f} | v13_def={sv['v13_def_qwp']['jk_bits']:+.4f}"
        )
    for bkey in ("all_mid", "bag_15_28", "bag_29_plus"):
        for sk in ("all", "tune", "confirm"):
            s = report[f"b1_{bkey}"][sk]
            print(f"\n--- B1 {bkey.upper()} [{sk.upper()}] (n_roots={s['n_roots']}, n_zb_g={s['n_zb_games']}) ---")
            for an, st in s["arms"].items():
                print(
                    f"  {an:18s} | fl={st['flips']:4d} ({st['flip_pct']:4.1f}%) | "
                    f"AS4+B={st['as4_bps_pg']:+6.1f}±{st['as4_ci95']:5.1f} (z={st['as4_z']:+5.2f}, {st['as4_wl']}) | "
                    f"HASTY={st['hasty_bps_pg']:+6.1f}±{st['hasty_ci95']:5.1f} (z={st['hasty_z']:+5.2f}, {st['hasty_wl']}) | BOTH={st['both_wl']}"
                )


if __name__ == "__main__":
    main()
