#!/usr/bin/env python3
"""Rung 25 Phase 3 — Final Midgame Smooth-4-Ply & Dual-Ceiling (Search + Belief) Bank.

Joint Fable + Astra 6.3 final decisive midgame experiment on strictly untouched VAL_SEED + 450_000:
  - FULL midgame coverage (p_sample_ge29 = 1.0 — zero Horvitz-Thompson weight inflation!).
  - Exact Conditional Opponent-Redraw Rao-Blackwellized Judge (Astra Sec 7.1):
      Conditions on opponent's exact pre-draw leave L (+ excluded exchanged tiles E if exchange)
      via C `fork_crn_opp_leave_csr`, integrating out the exchangeable newly drawn replacement
      tiles D with ZERO belief model bias! Falls back to exact rack on ply 0 (no prior opp move).
  - Two distinct terminal judge lineages:
      Primary: AS4(k=4) + Blood(1000) terminal (K=256 paired worlds/flip)
      Lineage 2: Pure C Policy.HASTY terminal (K=512 paired worlds/flip)
  - Four arms vs S0_m2 (M2_2x: 512/768/768, eoc=1e-4, as_sym_de_ply2, opp_as_k=2, NML2):
      1. P3_m3_4x:          M3_4x (1024/1536/1536, eoc=5e-5, as_sym_de_ply2) [replication + budget control]
      2. P3_ply4:           M2_2x + smooth 4-ply Stage 3 (as_sym_de_ply4, R3=512, opp_as_k=2) [Astra #1 depth test]
      3. P3_search_ceiling: Bundled high-compute arm: M3_4x + smooth 4-ply Stage 3 (as_sym_de_ply4, R3=1024)
                            + AS12 inner replies (k=4, disjoint AS12-c leaf)
      4. P3_belief_ceiling: M2_2x + exact opponent pre-draw leave oracle (L, E) [residual VoPI over NML2;
                            still resamples newly drawn replacement tiles D uniformly from pre-draw bag]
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
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.r23a_prod_census_and_replay import build_v15_search  # noqa: E402
from scripts.r25_gate0_midgame_autopsy import _run_as4_blood_to_end, _run_hasty_to_end  # noqa: E402
from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move  # noqa: E402

WDIR = str(ROOT / "artifacts/weights/v1.5/nwl23")
KWG_PATH = str(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")
ARMS = ["P3_m3_4x", "P3_ply4", "P3_search_ceiling", "P3_belief_ceiling"]


def _dseed(tag: str, base: int, p_idx: int, seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{base}:{p_idx}:{seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _ov(base_cfg: Any, d: dict[str, Any]) -> Any:
    c = copy.deepcopy(base_cfg)
    for k, v in d.items():
        setattr(c, k, v)
    return c


def _worker(
    worker_id: int,
    gpu_id: int,
    pair_indices: list[int],
    seed_offset: int,
    k_as4: int,
    k_hasty: int,
    search_threads: int,
    out_q: mp.Queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(max(1, min(4, search_threads)))
    device = "cuda:0"
    ctx = GameContext()

    search_pol, belief_pols, prev_vecs, _ = build_v15_search(
        ctx, WDIR, device=device, search_threads=search_threads, compile_models=True, seed=2503 + worker_id
    )
    blood = BloodEndgameSolver(KWG_PATH)
    search_pol._blood_solver = blood
    base_cfg = copy.deepcopy(search_pol.cfg)
    base_cfg.eg_backend = "blood_late"
    base_cfg.blood_late_s1_budget = 250
    base_cfg.blood_late_budget = 1000
    base_cfg.blood_late_line_cache = True
    search_pol.cfg = base_cfg

    as4_pol = search_pol.rollout_as_policy
    as12_pol = search_pol.as_policy
    assert as4_pol is not None

    cfg_m2 = _ov(base_cfg, {"worlds_r1": 512, "worlds_r2": 768, "worlds_r3": 768, "eoc_stop_eps": 0.0001})
    cfg_m3 = _ov(base_cfg, {"worlds_r1": 1024, "worlds_r2": 1536, "worlds_r3": 1536, "eoc_stop_eps": 0.00005})
    cfg_ply4 = _ov(
        base_cfg,
        {
            "worlds_r1": 512,
            "worlds_r2": 768,
            "worlds_r3": 512,
            "eoc_stop_eps": 0.0001,
            "stage3_leaf_mode": "as_sym_de_ply4",
        },
    )
    cfg_ceil = _ov(
        base_cfg,
        {
            "worlds_r1": 1024,
            "worlds_r2": 1536,
            "worlds_r3": 1024,
            "eoc_stop_eps": 0.00005,
            "stage3_leaf_mode": "as_sym_de_ply4",
            "opp_as_k": 4,
        },
    )

    sim_as4 = VecGameEnv(ctx, batch_size=max(2 * k_as4, 64), num_threads=search_threads)
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)
    game_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)

    recs: list[dict[str, Any]] = []
    t_w0 = time.perf_counter()

    for pi_loc, p_idx in enumerate(pair_indices):
        game_seed = VAL_SEED + seed_offset + p_idx
        for start_seat in (0, 1):
            game_vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
            obs, csr = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            for bp in belief_pols:
                if hasattr(bp, "reset"):
                    bp.reset()
            hists = [PublicHistoryTracker(hist_len=int(bp.model.config.hist_len)) for bp in belief_pols]
            has_prev = [False, False]
            last_pub_mv = [None, None]
            last_board_bef = [None, None]
            last_sc = [0, 0]
            last_sp_bef = [0, 0]
            last_true_leave: list[np.ndarray | None] = [None, None]
            last_true_exch: list[np.ndarray | None] = [None, None]
            ply = 0

            while not bool(obs.game_over[0]):
                mover = int(obs.player_on_turn[0])
                opp = 1 - mover
                bag_sz = int(obs.bag_size[0])
                if bag_sz < 15:
                    break
                lo = int(csr.move_offsets[0])
                hi = int(csr.move_offsets[1])
                n_legal = hi - lo

                board_bef = obs.board_tiles[0].copy()
                spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                opp_post = None
                if (
                    has_prev[mover]
                    and last_pub_mv[mover] is not None
                    and last_board_bef[mover] is not None
                    and 1 <= bag_sz <= 86
                ):
                    inf_s = _dseed("r25p3_bel", VAL_SEED, p_idx, start_seat, ply)
                    opp_post = belief_pols[mover].infer(
                        obs,
                        prev_vecs[mover],
                        last_board_bef[mover],
                        last_pub_mv[mover],
                        last_sc[mover],
                        hists[mover].copy_array(),
                        np.random.default_rng(inf_s),
                    )
                has_prev[mover] = False
                last_pub_mv[mover] = None

                if n_legal >= 2:
                    rseed = _dseed("r25p3_arm", VAL_SEED, p_idx, start_seat, ply)
                    lv_true = last_true_leave[mover]
                    ex_true = last_true_exch[mover]
                    # On ply 0 (opening turn, no prior opp move), opponent's 7 tiles are uniformly drawn from unseen!
                    # So exact pre-draw leave is empty (0 tiles) -> Bayes-optimal belief IS uniform unseen (opp_post=None).
                    if lv_true is None:
                        judge_lv = np.zeros(27, dtype=np.uint8)
                        judge_ex = None
                        oracle_post = None
                    else:
                        judge_lv = lv_true
                        judge_ex = ex_true if (ex_true is not None and int(ex_true.sum()) > 0) else None
                        oracle_post = RackPosterior(
                            opp_leaves=judge_lv[None, :].copy(),
                            opp_exchanged=(judge_ex[None, :].copy() if judge_ex is not None else None),
                            weights=np.array([1.0], dtype=np.float64),
                            prior_weights=np.array([1.0], dtype=np.float64),
                            regrets=np.array([0.0], dtype=np.float64),
                            ess=1.0,
                        )

                    # S0_m2 (baseline)
                    search_pol.cfg = cfg_m2
                    search_pol.leaf_as_policy = None
                    search_pol.rollout_as_policy = as4_pol
                    ts0 = time.perf_counter()
                    a_s0 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms_s0 = (time.perf_counter() - ts0) * 1000.0

                    # P3_m3_4x
                    search_pol.cfg = cfg_m3
                    ts1 = time.perf_counter()
                    a_m3 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms_m3 = (time.perf_counter() - ts1) * 1000.0

                    # P3_ply4 (smooth 4-ply Stage 3 with AS4 k=4 + disjoint AS12-a leaf)
                    search_pol.cfg = cfg_ply4
                    ts2 = time.perf_counter()
                    a_p4 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms_p4 = (time.perf_counter() - ts2) * 1000.0

                    # P3_search_ceiling (M3_4x + smooth 4-ply R3=1024 + AS12 inner replies!)
                    search_pol.cfg = cfg_ceil
                    search_pol.rollout_as_policy = as12_pol
                    ts3 = time.perf_counter()
                    a_sc = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms_sc = (time.perf_counter() - ts3) * 1000.0
                    search_pol.rollout_as_policy = as4_pol

                    # P3_belief_ceiling (M2_2x + exact Bayes-optimal opponent pre-draw leave oracle!)
                    if oracle_post is not None:
                        search_pol.cfg = cfg_m2
                        ts4 = time.perf_counter()
                        a_bc = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=oracle_post, det_seed=rseed))
                        ms_bc = (time.perf_counter() - ts4) * 1000.0
                    else:
                        a_bc = a_s0
                        ms_bc = ms_s0

                    picks = {
                        "P3_m3_4x": (a_m3, ms_m3),
                        "P3_ply4": (a_p4, ms_p4),
                        "P3_search_ceiling": (a_sc, ms_sc),
                        "P3_belief_ceiling": (a_bc, ms_bc),
                    }
                    uniq_diffs = sorted({mv for mv, _ in picks.values() if mv != a_s0})
                    ev_map: dict[int, dict[str, float]] = {}

                    if uniq_diffs:
                        es_a = _dseed("r25p3_eva", VAL_SEED, p_idx, start_seat, ply)
                        es_h = _dseed("r25p3_evh", VAL_SEED, p_idx, start_seat, ply)
                        for mv in uniq_diffs:
                            # Primary Judge: Rao-Blackwellized Exact Pre-Draw Leave Redraw + AS4(k=4)+Blood(1000)
                            na = 2 * k_as4
                            Ba = sim_as4.batch_size
                            sa_i = np.full(Ba, -1, dtype=np.int32)
                            sa_i[:na] = 0
                            ca = np.zeros(Ba, dtype=np.int32)
                            ca[0:na:2] = mv
                            ca[1:na:2] = a_s0
                            wsa = np.ones(Ba, dtype=np.uint64)
                            for k in range(k_as4):
                                ws = np.uint64(es_a + k)
                                wsa[2 * k] = ws
                                wsa[2 * k + 1] = ws
                            ola = np.zeros((Ba, 27), dtype=np.uint8)
                            ola[:na] = judge_lv[None, :]
                            oxa = None
                            if judge_ex is not None:
                                oxa = np.zeros((Ba, 27), dtype=np.uint8)
                                oxa[:na] = judge_ex[None, :]
                            rma = np.full(Ba, mover, dtype=np.int32)
                            oa, ca_csr = sim_as4.fork_crn_opp_leave_csr(
                                game_vec, sa_i, ca, wsa, ola, opp_exchanged=oxa,
                                sort_by_equity=False, sort_moves=False,
                            )
                            wpa, spa, _ = _run_as4_blood_to_end(
                                sim_as4, oa, ca_csr, as4_pol, rma, na, blood, nt=search_threads, top_k=4
                            )
                            d_wp_a = float(np.mean(wpa[0:na:2] - wpa[1:na:2]))
                            d_sp_a = float(np.mean(spa[0:na:2] - spa[1:na:2]))

                            # Lineage 2: Rao-Blackwellized Exact Pre-Draw Leave Redraw + Pure C HASTY
                            nh = 2 * k_hasty
                            Bh = sim_hasty.batch_size
                            sh_i = np.full(Bh, -1, dtype=np.int32)
                            sh_i[:nh] = 0
                            ch = np.zeros(Bh, dtype=np.int32)
                            ch[0:nh:2] = mv
                            ch[1:nh:2] = a_s0
                            wsh = np.ones(Bh, dtype=np.uint64)
                            for k in range(k_hasty):
                                ws = np.uint64(es_h + k)
                                wsh[2 * k] = ws
                                wsh[2 * k + 1] = ws
                            olh = np.zeros((Bh, 27), dtype=np.uint8)
                            olh[:nh] = judge_lv[None, :]
                            oxh = None
                            if judge_ex is not None:
                                oxh = np.zeros((Bh, 27), dtype=np.uint8)
                                oxh[:nh] = judge_ex[None, :]
                            rmh = np.full(Bh, mover, dtype=np.int32)
                            sim_hasty.fork_crn_opp_leave_csr(
                                game_vec, sh_i, ch, wsh, olh, opp_exchanged=oxh,
                                sort_by_equity=False, sort_moves=False,
                            )
                            wph, sph = _run_hasty_to_end(sim_hasty, rmh, nh)
                            d_wp_h = float(np.mean(wph[0:nh:2] - wph[1:nh:2]))
                            d_sp_h = float(np.mean(sph[0:nh:2] - sph[1:nh:2]))
                            ev_map[mv] = {
                                "as4_dwp": d_wp_a,
                                "as4_dsp": d_sp_a,
                                "hasty_dwp": d_wp_h,
                                "hasty_dsp": d_sp_h,
                            }

                    arm_out: dict[str, Any] = {}
                    for an in ARMS:
                        mv, ms = picks[an]
                        if mv == a_s0:
                            arm_out[an] = {
                                "flip": 0, "ms": round(ms, 1),
                                "as4_dwp": 0.0, "as4_dsp": 0.0, "hasty_dwp": 0.0, "hasty_dsp": 0.0,
                            }
                        else:
                            arm_out[an] = {"flip": 1, "ms": round(ms, 1), **ev_map[mv]}

                    recs.append({
                        "pair_idx": int(p_idx),
                        "start_seat": int(start_seat),
                        "mover": int(mover),
                        "ply": int(ply),
                        "bag": int(bag_sz),
                        "lead": int(spread_now),
                        "s0_ms": round(ms_s0, 1),
                        "arms": arm_out,
                    })
                    chosen_loc = a_s0
                else:
                    chosen_loc = 0

                # Capture mover's EXACT pre-draw leave & exchanged tiles for opp's next turn
                chosen_flat = lo + chosen_loc
                mt_m = int(csr.move_type[chosen_flat])
                my_rack_bef = obs.my_rack[0].copy()
                lv_m = csr.leave_counts[chosen_flat].copy()
                ex_m = np.zeros(27, dtype=np.uint8)
                if mt_m == 1:
                    ex_m = (my_rack_bef.astype(np.int16) - lv_m.astype(np.int16)).clip(0).astype(np.uint8)
                elif mt_m == 2:
                    lv_m = my_rack_bef.copy()
                last_true_leave[opp] = lv_m
                last_true_exch[opp] = ex_m

                prev_vecs[opp].copy_slot_from(game_vec, 0, 0)
                last_board_bef[opp] = board_bef.copy()
                last_pub_mv[opp] = extract_public_opp_move(board_bef, bag_sz, csr, chosen_flat)
                last_sc[opp] = int(csr.score[chosen_flat])
                last_sp_bef[opp] = spread_now
                has_prev[opp] = True

                obs, csr = game_vec.step_obs_gen_csr(
                    np.array([chosen_loc], dtype=np.int32),
                    auto_reply_policy=Policy.NONE,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                mt_o = int(last_pub_mv[opp].move_type)
                opp_rs_o = int(obs.opp_rack_size[0])
                if mt_o == 0:
                    dr_o = min(int(last_pub_mv[opp].bag_before), int(last_pub_mv[opp].tiles_played))
                    kk_o = max(0, opp_rs_o - dr_o)
                elif mt_o == 1:
                    kk_o = max(0, 7 - int(last_pub_mv[opp].tiles_played))
                else:
                    kk_o = opp_rs_o
                hists[opp].push(last_pub_mv[opp], last_sc[opp], last_sp_bef[opp], kk_o)
                ply += 1

        if (pi_loc + 1) % max(1, len(pair_indices) // 4) == 0 or (pi_loc + 1) == len(pair_indices):
            el = time.perf_counter() - t_w0
            n15 = sum(1 for r in recs if r["bag"] <= 28)
            print(
                f"[W{worker_id:2d} GPU{gpu_id}] {pi_loc+1}/{len(pair_indices)} pairs | "
                f"roots={len(recs)} (b15_28={n15}) | elapsed={el/60.0:.1f}m",
                flush=True,
            )

    out_q.put((worker_id, recs))


def _summarize(recs: list[dict[str, Any]], pair_ids: list[int], bag_filter: str) -> dict[str, Any]:
    if bag_filter == "bag_15_28":
        sub = [r for r in recs if 15 <= r["bag"] <= 28]
    elif bag_filter == "bag_21_28":
        sub = [r for r in recs if 21 <= r["bag"] <= 28]
    elif bag_filter == "bag_29_plus":
        sub = [r for r in recs if r["bag"] >= 29]
    else:
        sub = recs
    n_pg = 4 * len(pair_ids)
    n_roots = len(sub)
    s0_ms = float(np.mean([r["s0_ms"] for r in sub])) if sub else 0.0
    s0_s_pg = sum(float(r["s0_ms"]) for r in sub) / max(n_pg, 1) / 1000.0
    turns_pg = n_roots / max(n_pg, 1)
    out: dict[str, Any] = {
        "n_pairs": len(pair_ids),
        "n_pg": n_pg,
        "n_roots": n_roots,
        "turns_pg": round(turns_pg, 3),
        "s0_mean_ms": round(s0_ms, 1),
        "s0_s_pg": round(s0_s_pg, 3),
        "arms": {},
    }
    if not sub:
        return out
    for an in ARMS:
        flips = sum(int(r["arms"][an]["flip"]) for r in sub)
        ms_mean = float(np.mean([r["arms"][an]["ms"] for r in sub]))
        extra_s_pg = sum(float(r["arms"][an]["ms"]) - float(r["s0_ms"]) for r in sub) / max(n_pg, 1) / 1000.0
        pa = {p: 0.0 for p in pair_ids}
        ph = {p: 0.0 for p in pair_ids}
        pas = {p: 0.0 for p in pair_ids}
        phs = {p: 0.0 for p in pair_ids}
        aw = al = hw = hl = bw = bl = 0
        for r in sub:
            d = r["arms"][an]
            p = int(r["pair_idx"])
            pa[p] += float(d["as4_dwp"])
            ph[p] += float(d["hasty_dwp"])
            pas[p] += float(d["as4_dsp"])
            phs[p] += float(d["hasty_dsp"])
            if d["flip"]:
                if d["as4_dwp"] > 0: aw += 1
                elif d["as4_dwp"] < 0: al += 1
                if d["hasty_dwp"] > 0: hw += 1
                elif d["hasty_dwp"] < 0: hl += 1
                if d["as4_dwp"] > 0 and d["hasty_dwp"] > 0: bw += 1
                elif d["as4_dwp"] < 0 and d["hasty_dwp"] < 0: bl += 1

        def _c(pm: dict[int, float]) -> tuple[float, float, float]:
            arr = np.array([pm[p] / 4.0 for p in pair_ids], dtype=np.float64)
            m = float(arr.mean())
            se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return m, 1.96 * se, (m / se if se > 1e-12 else 0.0)

        am, aci, az = _c(pa)
        hm, hci, hz = _c(ph)
        asm, asci, _ = _c(pas)
        hsm, hsci, _ = _c(phs)
        out["arms"][an] = {
            "flips": flips,
            "flip_pct": round(100.0 * flips / n_roots, 2),
            "mean_ms": round(ms_mean, 1),
            "extra_s_pg": round(extra_s_pg, 3),
            "as4_bps_pg": round(am * 1e4, 2),
            "as4_ci95": round(aci * 1e4, 2),
            "as4_z": round(az, 2),
            "as4_wl": f"{aw}/{al}",
            "as4_dsp_pg": round(asm, 3),
            "as4_dsp_ci95": round(asci, 3),
            "hasty_bps_pg": round(hm * 1e4, 2),
            "hasty_ci95": round(hci * 1e4, 2),
            "hasty_z": round(hz, 2),
            "hasty_wl": f"{hw}/{hl}",
            "hasty_dsp_pg": round(hsm, 3),
            "hasty_dsp_ci95": round(hsci, 3),
            "both_wl": f"{bw}/{bl}",
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-offset", type=int, default=450000)
    ap.add_argument("--k-as4", type=int, default=256)
    ap.add_argument("--k-hasty", type=int, default=512)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--out", type=str, default="runs/r25-midgame-autopsy/phase3_ceiling_and_ply4.json")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = min(args.workers, args.pairs)
    all_pairs = list(range(args.pairs))
    buckets = [all_pairs[i::n_w] for i in range(n_w)]

    print(
        f"=== R25 Phase 3 Ceiling + Smooth 4-Ply Bank (p=1.0, Exact RB Pre-Draw Leave Judge): "
        f"{args.pairs} pairs ({4*args.pairs} player-games), {n_w} workers across {n_gpus} GPUs, offset={args.seed_offset} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(
                wid, wid % n_gpus, buckets[wid], args.seed_offset,
                args.k_as4, args.k_hasty, args.search_threads, out_q,
            ),
        )
        for wid in range(n_w)
    ]
    for p in procs:
        p.start()
    all_recs: list[dict[str, Any]] = []
    done = 0
    while done < n_w:
        try:
            _, r = out_q.get(timeout=5.0)
            all_recs.extend(r)
            done += 1
        except Exception:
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
    tune_ids = list(range(half))
    conf_ids = list(range(half, args.pairs))
    tune_recs = [r for r in all_recs if r["pair_idx"] < half]
    conf_recs = [r for r in all_recs if r["pair_idx"] >= half]

    report = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    for bkey in ("bag_15_28", "bag_21_28", "bag_29_plus", "all_mid"):
        report[bkey] = {
            "all": _summarize(all_recs, all_pairs, bkey),
            "tune": _summarize(tune_recs, tune_ids, bkey),
            "confirm": _summarize(conf_recs, conf_ids, bkey),
        }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    with out_p.with_suffix(".roots.jsonl").open("w") as fh:
        for r in all_recs:
            fh.write(json.dumps(r) + "\n")

    print(f"\n=== DONE in {report['wall_sec']:.1f}s ({len(all_recs)} roots) -> {out_p} ===", flush=True)
    for bkey in ("all_mid", "bag_15_28", "bag_21_28", "bag_29_plus"):
        for sk in ("all", "tune", "confirm"):
            s = report[bkey][sk]
            print(f"\n--- {bkey.upper()} [{sk.upper()}] (n_roots={s['n_roots']}, turns/pg={s['turns_pg']}, s0={s['s0_mean_ms']}ms / {s['s0_s_pg']}s/pg) ---")
            for an, st in s["arms"].items():
                print(
                    f"  {an:18s} | fl={st['flips']:4d} ({st['flip_pct']:4.1f}%) | {st['extra_s_pg']:+6.2f}s/pg | "
                    f"AS4+B={st['as4_bps_pg']:+6.1f}±{st['as4_ci95']:5.1f} (z={st['as4_z']:+5.2f}, {st['as4_wl']}) | "
                    f"HASTY={st['hasty_bps_pg']:+6.1f}±{st['hasty_ci95']:5.1f} (z={st['hasty_z']:+5.2f}, {st['hasty_wl']}) | "
                    f"BOTH={st['both_wl']}"
                )


if __name__ == "__main__":
    main()
