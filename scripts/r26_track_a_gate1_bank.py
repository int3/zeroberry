#!/usr/bin/env python3
"""Rung 26 Track A — Gate 1 Decision Bank + In-Search Shadow Log for Scoped Static-All-KV.

Evaluates scoped `Static-All-KV` (applied ONLY to midgame `bag >= 15` Stage 2/3 `as_a` fast_single leaves,
keeping Stage 0 ENS3+TTA and all `bag <= 14` turns 100% dense!) under frozen `v1.6` (`R24-Full`):
  - Fresh untouched VAL split (`VAL_SEED + 470_000`, `128` pairs = `512` player-games, `64p TUNE / 64p CONFIRM`, `p = 1.0`).
  - Arms vs `V0_v16_dense` (`v1.6` `R24-Full` exact `sparse_L9`):
      1. `A0_reseed_ctrl`: exact `v1.6` dense `sparse_L9` with independent search seed (`rseed + 997`) [noise-floor control]
      2. `A1_skv_L6_str`:  `leaf_static_kv_cutoff=6, mode="streamed", min_bag=15` [Primary]
      3. `A2_skv_L7_str`:  `leaf_static_kv_cutoff=7, mode="streamed", min_bag=15` [Single pre-declared fallback]
  - Adjudicates every disagreement on Astra's exact conditional pre-draw-leave redraw judge
    under TWO distinct terminal lineages (`AS4+Blood K=256`, `HASTY K=512`), clustered by seed pair.
  - Also logs real in-search Stage 2/3 leaf shadow discrepancies (`L=6` vs dense `L=9`) on a 5% sample of roots.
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

from scripts.r25_gate0_midgame_autopsy import _run_as4_blood_to_end, _run_hasty_to_end  # noqa: E402
from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, extract_public_opp_move  # noqa: E402
from zeroberry.web_server import LocalZeroberryEngine  # noqa: E402

V16_DIR = str(ROOT / "artifacts/weights/v1.6/nwl23")
KWG_PATH = str(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")
ARMS = ["A0_reseed_ctrl", "A1_skv_L6_str", "A2_skv_L7_str", "A3_s0_and_leaf_L6"]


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
    eng = LocalZeroberryEngine(V16_DIR, device="cuda:0", num_threads=search_threads)
    ctx = eng.ctx
    search_pol = eng.search_full
    as4_pol = eng.rollout_as
    blood = search_pol._blood_solver
    assert as4_pol is not None and blood is not None

    # Independent per-seat lagged belief trackers sharing the exact frozen v1.6 models
    belief_pols = [
        ZeroPriorLaggedBMAPolicy(eng.belief_pol.belief_pol, eng.belief_pol.bma_inferrer),
        ZeroPriorLaggedBMAPolicy(eng.belief_pol.belief_pol, eng.belief_pol.bma_inferrer),
    ]
    prev_vecs = [VecGameEnv(ctx, batch_size=1, num_threads=1), VecGameEnv(ctx, batch_size=1, num_threads=1)]

    cfg_dense = copy.deepcopy(search_pol.cfg)
    cfg_l6 = _ov(cfg_dense, {"leaf_static_kv_cutoff": 6, "leaf_static_kv_mode": "streamed", "leaf_static_kv_min_bag": 15})
    cfg_l7 = _ov(cfg_dense, {"leaf_static_kv_cutoff": 7, "leaf_static_kv_mode": "streamed", "leaf_static_kv_min_bag": 15})
    cfg_all_l6 = _ov(cfg_dense, {"s0_static_kv_cutoff": 6, "leaf_static_kv_cutoff": 6, "leaf_static_kv_mode": "streamed", "leaf_static_kv_min_bag": 15})

    sim_as4 = VecGameEnv(ctx, batch_size=max(2 * k_as4, 64), num_threads=search_threads)
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)
    game_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)

    recs: list[dict[str, Any]] = []
    shadow_errs: list[float] = []
    shadow_max = 0.0
    t_w0 = time.perf_counter()

    # Warm up compiled graphs (dense + L6 + L7) on dummy root before timing!
    game_vec.reset_paired(np.array([999999], dtype=np.uint64), np.array([0], dtype=np.int32))
    o_w, c_w = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    for cfg_w in (cfg_dense, cfg_l6, cfg_l7, cfg_all_l6):
        search_pol.cfg = cfg_w
        search_pol.choose_move(game_vec, o_w, c_w, det_seed=1)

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
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                n_legal = hi - lo
                board_bef = obs.board_tiles[0].copy()
                spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                opp_post = None
                if has_prev[mover] and last_pub_mv[mover] is not None and 1 <= bag_sz <= 86:
                    opp_post = belief_pols[mover].infer(
                        obs, prev_vecs[mover], last_board_bef[mover], last_pub_mv[mover],
                        last_sc[mover], hists[mover].copy_array(),
                        np.random.default_rng(_dseed("r26a_bel", VAL_SEED, p_idx, start_seat, ply)),
                    )
                has_prev[mover] = False
                last_pub_mv[mover] = None

                if n_legal >= 2:
                    rseed = _dseed("r26a_arm", VAL_SEED, p_idx, start_seat, ply)
                    lv_true = last_true_leave[mover]
                    ex_true = last_true_exch[mover]
                    judge_lv = np.zeros(27, dtype=np.uint8) if lv_true is None else lv_true
                    judge_ex = ex_true if (ex_true is not None and int(ex_true.sum()) > 0) else None

                    # Baseline: exact v1.6 dense sparse_L9
                    search_pol.cfg = cfg_dense
                    ts0 = time.perf_counter()
                    a0 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms0 = (time.perf_counter() - ts0) * 1000.0

                    # A0_reseed_ctrl: exact v1.6 dense with independent seed (noise floor!)
                    ts_r = time.perf_counter()
                    a_re = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed + 997))
                    ms_re = (time.perf_counter() - ts_r) * 1000.0

                    # A1_skv_L6_str: scoped Static-All-KV L=6 streamed (same rseed!)
                    search_pol.cfg = cfg_l6
                    ts6 = time.perf_counter()
                    a6 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms6 = (time.perf_counter() - ts6) * 1000.0

                    # A2_skv_L7_str: scoped Static-All-KV L=7 streamed (same rseed!)
                    search_pol.cfg = cfg_l7
                    ts7 = time.perf_counter()
                    a7 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms7 = (time.perf_counter() - ts7) * 1000.0

                    # A3_s0_and_leaf_L6: Stage-0 ENS3+TTA + Stage 2/3 as_a leaves all @ L=6 for bag>=15 (bag<=14 dense!)
                    search_pol.cfg = cfg_all_l6
                    ts3 = time.perf_counter()
                    a3 = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=rseed))
                    ms3 = (time.perf_counter() - ts3) * 1000.0

                    # Shadow leaf discrepancy check on 5% of midgame roots (real in-search ply-2 leaf batch!)
                    if (p_idx * 31 + ply) % 20 == 0 and worker_id < 4:
                        q_acts = eng.as_ens3.proposal_policy(obs, csr, np.array([True]), use_coarse_filter=True)
                        _, w_d, _ = eng.as_ens3.score_selected_moves(obs, csr, np.array([True]), q_acts, fast_single=True)
                        _, w_6, _ = eng.as_ens3.score_selected_moves(
                            obs, csr, np.array([True]), q_acts, fast_single=True,
                            static_kv_cutoff=6, static_kv_mode="streamed",
                        )
                        err_pp = float(abs((w_6[0, 2] + 0.5 * w_6[0, 1]) - (w_d[0, 2] + 0.5 * w_d[0, 1])) * 100.0)
                        shadow_errs.append(err_pp)
                        if err_pp > shadow_max:
                            shadow_max = err_pp

                    picks = {
                        "A0_reseed_ctrl": (a_re, ms_re),
                        "A1_skv_L6_str": (a6, ms6),
                        "A2_skv_L7_str": (a7, ms7),
                        "A3_s0_and_leaf_L6": (a3, ms3),
                    }
                    uniq_diffs = sorted({mv for mv, _ in picks.values() if mv != a0})
                    ev_map: dict[int, dict[str, float]] = {}

                    if uniq_diffs:
                        es_a = _dseed("r26a_eva", VAL_SEED, p_idx, start_seat, ply)
                        es_h = _dseed("r26a_evh", VAL_SEED, p_idx, start_seat, ply)
                        for mv in uniq_diffs:
                            na = 2 * k_as4
                            Ba = sim_as4.batch_size
                            sa_i = np.full(Ba, -1, dtype=np.int32); sa_i[:na] = 0
                            ca = np.zeros(Ba, dtype=np.int32); ca[0:na:2] = mv; ca[1:na:2] = a0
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
                            d_sp_a = float(np.mean(spa[0:na:2] - spa[1:na:2]))

                            nh = 2 * k_hasty
                            Bh = sim_hasty.batch_size
                            sh_i = np.full(Bh, -1, dtype=np.int32); sh_i[:nh] = 0
                            ch = np.zeros(Bh, dtype=np.int32); ch[0:nh:2] = mv; ch[1:nh:2] = a0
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
                            wph, sph = _run_hasty_to_end(sim_hasty, rmh, nh)
                            d_wp_h = float(np.mean(wph[0:nh:2] - wph[1:nh:2]))
                            d_sp_h = float(np.mean(sph[0:nh:2] - sph[1:nh:2]))
                            ev_map[mv] = {"as4_dwp": d_wp_a, "as4_dsp": d_sp_a, "hasty_dwp": d_wp_h, "hasty_dsp": d_sp_h}

                    arm_out: dict[str, Any] = {}
                    for an in ARMS:
                        mv, ms = picks[an]
                        if mv == a0:
                            arm_out[an] = {"flip": 0, "ms": round(ms, 1), "as4_dwp": 0.0, "as4_dsp": 0.0, "hasty_dwp": 0.0, "hasty_dsp": 0.0}
                        else:
                            arm_out[an] = {"flip": 1, "ms": round(ms, 1), **ev_map[mv]}

                    recs.append({
                        "pair_idx": int(p_idx), "start_seat": int(start_seat), "mover": int(mover),
                        "ply": int(ply), "bag": int(bag_sz), "lead": int(spread_now),
                        "s0_ms": round(ms0, 1), "arms": arm_out,
                    })
                    chosen_loc = a0
                else:
                    chosen_loc = 0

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
                    np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                    sort_by_equity=False, sort_moves=False,
                )
                mt_o = int(last_pub_mv[opp].move_type)
                opp_rs_o = int(obs.opp_rack_size[0])
                kk_o = (
                    max(0, opp_rs_o - min(int(last_pub_mv[opp].bag_before), int(last_pub_mv[opp].tiles_played)))
                    if mt_o == 0 else (max(0, 7 - int(last_pub_mv[opp].tiles_played)) if mt_o == 1 else opp_rs_o)
                )
                hists[opp].push(last_pub_mv[opp], last_sc[opp], last_sp_bef[opp], kk_o)
                ply += 1

        if (pi_loc + 1) % max(1, len(pair_indices) // 4) == 0 or (pi_loc + 1) == len(pair_indices):
            el = time.perf_counter() - t_w0
            print(f"[W{worker_id:2d} GPU{gpu_id}] {pi_loc+1}/{len(pair_indices)} pairs | roots={len(recs)} | elapsed={el/60.0:.1f}m", flush=True)

    out_q.put((worker_id, recs, shadow_errs, shadow_max))


def _summarize(recs: list[dict[str, Any]], pair_ids: list[int]) -> dict[str, Any]:
    n_pg = 4 * len(pair_ids)
    n_roots = len(recs)
    s0_ms = float(np.mean([r["s0_ms"] for r in recs])) if recs else 0.0
    s0_s_pg = sum(float(r["s0_ms"]) for r in recs) / max(n_pg, 1) / 1000.0
    out: dict[str, Any] = {
        "n_pairs": len(pair_ids), "n_pg": n_pg, "n_roots": n_roots,
        "s0_mean_ms": round(s0_ms, 1), "s0_s_pg": round(s0_s_pg, 3), "arms": {},
    }
    if not recs:
        return out
    for an in ARMS:
        flips = sum(int(r["arms"][an]["flip"]) for r in recs)
        ms_mean = float(np.mean([r["arms"][an]["ms"] for r in recs]))
        arm_s_pg = sum(float(r["arms"][an]["ms"]) for r in recs) / max(n_pg, 1) / 1000.0
        pa = {p: 0.0 for p in pair_ids}; ph = {p: 0.0 for p in pair_ids}
        aw = al = hw = hl = bw = bl = 0
        for r in recs:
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
            arr = np.array([pm[p] / 4.0 for p in pair_ids], dtype=np.float64)
            m = float(arr.mean())
            se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            return m, 1.96 * se, (m / se if se > 1e-12 else 0.0)

        am, aci, az = _c(pa); hm, hci, hz = _c(ph)
        out["arms"][an] = {
            "flips": flips, "flip_pct": round(100.0 * flips / n_roots, 2),
            "mean_ms": round(ms_mean, 1), "arm_s_pg": round(arm_s_pg, 3),
            "delta_s_pg": round(arm_s_pg - s0_s_pg, 3),
            "mid_speedup": round(s0_s_pg / max(arm_s_pg, 1e-6), 3),
            "as4_bps_pg": round(am * 1e4, 2), "as4_ci95": round(aci * 1e4, 2), "as4_z": round(az, 2), "as4_wl": f"{aw}/{al}",
            "hasty_bps_pg": round(hm * 1e4, 2), "hasty_ci95": round(hci * 1e4, 2), "hasty_z": round(hz, 2), "hasty_wl": f"{hw}/{hl}",
            "both_wl": f"{bw}/{bl}",
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-offset", type=int, default=470000)
    ap.add_argument("--k-as4", type=int, default=256)
    ap.add_argument("--k-hasty", type=int, default=512)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--out", type=str, default="runs/r26-static-kv-and-belief/track_a_gate1_bank.json")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = min(args.workers, args.pairs)
    all_pairs = list(range(args.pairs))
    buckets = [all_pairs[i::n_w] for i in range(n_w)]

    print(f"=== R26 Track A Gate 1 Bank: {args.pairs} pairs ({4*args.pairs} pg), {n_w} workers across {n_gpus} GPUs, offset={args.seed_offset} ===", flush=True)
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wid, wid % n_gpus, buckets[wid], args.seed_offset, args.k_as4, args.k_hasty, args.search_threads, out_q),
        )
        for wid in range(n_w)
    ]
    for p in procs:
        p.start()
    all_recs: list[dict[str, Any]] = []
    all_sh: list[float] = []
    sh_max = 0.0
    done = 0
    while done < n_w:
        try:
            _, r, sh, sm = out_q.get(timeout=5.0)
            all_recs.extend(r)
            all_sh.extend(sh)
            sh_max = max(sh_max, sm)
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
    tune_ids, conf_ids = list(range(half)), list(range(half, args.pairs))
    tune_recs = [r for r in all_recs if r["pair_idx"] < half]
    conf_recs = [r for r in all_recs if r["pair_idx"] >= half]

    sh_arr = np.array(all_sh, dtype=np.float64) if all_sh else np.zeros(1)
    report = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "shadow_log_l6_pp": {
            "n_samples": len(all_sh),
            "rmse_pp": round(float(np.sqrt(np.mean(sh_arr**2))), 4),
            "p99_pp": round(float(np.percentile(sh_arr, 99)), 4),
            "max_pp": round(float(sh_max), 4),
        },
        "all": _summarize(all_recs, all_pairs),
        "tune": _summarize(tune_recs, tune_ids),
        "confirm": _summarize(conf_recs, conf_ids),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== DONE in {report['wall_sec']:.1f}s ({len(all_recs)} roots) | Shadow L6: {report['shadow_log_l6_pp']} ===", flush=True)
    for sk in ("all", "tune", "confirm"):
        s = report[sk]
        print(f"\n--- [{sk.upper()}] (n_roots={s['n_roots']}, s0={s['s0_mean_ms']}ms / {s['s0_s_pg']}s/pg) ---")
        for an, st in s["arms"].items():
            print(
                f"  {an:15s} | fl={st['flips']:4d} ({st['flip_pct']:4.2f}%) | {st['delta_s_pg']:+6.2f}s/pg ({st['mid_speedup']:.3f}x) | "
                f"AS4+B={st['as4_bps_pg']:+6.2f}±{st['as4_ci95']:5.2f} (z={st['as4_z']:+5.2f}, {st['as4_wl']}) | "
                f"HASTY={st['hasty_bps_pg']:+6.2f}±{st['hasty_ci95']:5.2f} (z={st['hasty_z']:+5.2f}, {st['hasty_wl']}) | BOTH={st['both_wl']}"
            )


if __name__ == "__main__":
    main()
