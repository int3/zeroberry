#!/usr/bin/env python3
"""Rung 24 Gate 1 — Fresh bag 3..14 Root-Level Paired Decision Bank + Live ALLETEN Canary.

Evaluates 5 arms on fresh disjoint VAL games (VAL_SEED + 390,000.., 512 games = 1,024 pg,
split 50/50 by game seed into TUNE [first 256g] and CONFIRM [last 256g]):
  - B0_blood_late           : R23 blood_late (s1=250, s23=1000)
  - B1_reseed_null          : R23 blood_late with independent RNG seed (null control)
  - B2_eg0_0ply_q8          : blood_late + EG0 0-ply (4L160, proposer='q', K=8, s23_only)
  - B3_blood_eg0_b16_q8     : blood_late + batched blood_eg0 (bud=16, proposer='q', K=8, s23_only)
  - B4_blood_eg0_b16_qas4_12: blood_late + batched blood_eg0 (bud=16, proposer='q_as4', K=12, s23_only)

Every flip vs B0_blood_late is judged by an INDEPENDENT fresh-seed R_eval=256 CRN judge using
MAGPIE 32k + EG10 1-ply (proposer='q_as4', K=12, refine_top_r=3) so the judge shares neither
the RNG stream, the EG0 checkpoint (10L256 vs 4L160), nor the inner Blood cache!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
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
from zeroberry.eg0_inner import BatchedEG0InnerEvaluator  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

EG4_CKPT = str(ROOT / "artifacts/checkpoints/r21_eg0_4l160_480k.pt")
EG10_CKPT = str(ROOT / "artifacts/checkpoints/r21_eg0_10l256_480k.pt")
WDIR = "artifacts/weights/v1.5/nwl23"
ARMS = ["B0_blood_late", "B1_reseed_null", "B2_eg0_0ply_q8", "B3_blood_eg0_b16_q8", "B4_blood_eg0_b16_qas4_12"]


def _apply_ov(base_cfg, ov: dict[str, Any]):
    c = copy.deepcopy(base_cfg)
    for k, v in ov.items():
        setattr(c, k, v)
    return c


def _worker(gpu_id: int, seeds: list[int], r_eval: int, out_q: mp.Queue) -> None:
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        dev = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        blood = BloodEndgameSolver(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")

        with GameContext() as ctx:
            srch, bpols, pvecs, _ = build_v15_search(
                ctx, WDIR, dev, search_threads=8, compile_models=True
            )
            srch._blood_solver = blood
            base_cfg = _apply_ov(srch.cfg, {
                "eg_backend": "blood_late",
                "blood_late_s1_budget": 250,
                "blood_late_budget": 1000,
                "blood_late_line_cache": True,
                "inner_eg0_s23_only": True,
            })
            judge_cfg = _apply_ov(srch.cfg, {
                "eg_backend": "blood_late",
                "blood_late_s1_budget": 4000,
                "blood_late_budget": 4000,
                "blood_late_line_cache": True,
                "late_eg_retry": True,
                "late_eg_no_trunc_fw": True,
                "inner_eg0_s23_only": False,
            })

            eg_0ply_q8 = BatchedEG0InnerEvaluator(
                ctx, EG4_CKPT, device=dev, mode="0ply", k_short=8, proposer="q", num_threads=8
            )
            eg_bl_q8 = BatchedEG0InnerEvaluator(
                ctx, EG4_CKPT, device=dev, mode="blood_eg0", k_short=8, c_budget=16, proposer="q",
                num_threads=8, blood_solver=blood,
            )
            eg_bl_qas4 = BatchedEG0InnerEvaluator(
                ctx, EG4_CKPT, device=dev, mode="blood_eg0", k_short=12, c_budget=16, proposer="q_as4",
                num_threads=8, blood_solver=blood,
            )
            eg_judge = BatchedEG0InnerEvaluator(
                ctx, EG10_CKPT, device=dev, mode="blood_eg0", k_short=12, c_budget=32,
                proposer="q_as4", num_threads=8, blood_solver=blood,
            )

            arm_eg = {
                "B0_blood_late": None,
                "B1_reseed_null": None,
                "B2_eg0_0ply_q8": eg_0ply_q8,
                "B3_blood_eg0_b16_q8": eg_bl_q8,
                "B4_blood_eg0_b16_qas4_12": eg_bl_qas4,
            }

            # Warmup compiled CUDA once
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as wv:
                wv.reset_paired(seeds[0] + 777_777, 0)
                wo, wc = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                srch.cfg = base_cfg
                srch.eg0_inner = None
                srch.choose_move(wv, wo, wc, det_seed=123)

            rng_ord = random.Random(24100 + gpu_id * 37)
            recs: list[dict[str, Any]] = []
            n_games = 0

            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for sd in seeds:
                    vec.reset_paired(sd, sd % 2)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = [PublicHistoryTracker(hist_len=int(bpols[i].model.config.hist_len)) for i in range(2)]
                    hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                    bpols[0].reset(); bpols[1].reset()
                    n_games += 1

                    for ply in range(60):
                        if int(obs.game_over[0]) == 1:
                            break
                        mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                        if bag < 3:
                            break  # Gate 1 only needs bag >= 3!
                        opp_post = None
                        if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                            opp_post = bpols[mover].infer(
                                obs, pvecs[mover], lb[mover], lp[mover], ls[mover],
                                ht[mover].copy_array(), np.random.default_rng(sd * 100 + ply),
                            )

                        if 3 <= bag <= 14:
                            srch.cfg = base_cfg
                            srch.eg0_inner = None
                            det0: dict[str, Any] = {}
                            act0 = int(srch.choose_move(
                                vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply, out_details=det0
                            ))
                            if str(det0.get("mode", "")) == "late_peg":
                                order = list(ARMS)
                                rng_ord.shuffle(order)
                                acts: dict[str, int] = {}
                                times: dict[str, float] = {}
                                for an in order:
                                    srch.cfg = base_cfg
                                    srch.eg0_inner = arm_eg[an]
                                    ds = (sd * 1000 + ply + 555_555) if an == "B1_reseed_null" else (sd * 1000 + ply)
                                    torch.cuda.synchronize(dev)
                                    t0 = time.perf_counter()
                                    av = int(srch.choose_move(
                                        vec, obs, csr, opp_posterior=opp_post, det_seed=ds
                                    ))
                                    torch.cuda.synchronize(dev)
                                    times[an] = (time.perf_counter() - t0) * 1000.0
                                    acts[an] = av

                                uniq = sorted(set(acts.values()))
                                eval_wp: dict[str, float] = {}
                                if len(uniq) > 1:
                                    srch.cfg = judge_cfg
                                    srch.eg0_inner = eg_judge
                                    srch._inner_b12_cache = {}
                                    erng = np.random.default_rng((sd * 99991 + ply * 313 + 2424) & 0x7FFFFFFF)
                                    e_seeds = erng.integers(1, (1 << 63) - 1, size=r_eval, dtype=np.uint64)
                                    lv_e, ex_e = None, None
                                    if opp_post is not None and opp_post.weights.size > 0:
                                        w_p = opp_post.weights / float(opp_post.weights.sum())
                                        idx_e = erng.choice(w_p.size, size=r_eval, replace=True, p=w_p)
                                        lv_e = opp_post.opp_leaves[idx_e]
                                        ex_e = opp_post.opp_exchanged[idx_e] if opp_post.opp_exchanged is not None else None
                                    c_arr = np.asarray(uniq, dtype=np.int32)
                                    wp_e = srch._eval_worlds_for_cands(
                                        vec, mover, bag, c_arr, e_seeds,
                                        leaf_mode_override=base_cfg.leaf_mode, use_spread=False,
                                        world_opp_leaves=lv_e, world_opp_exch=ex_e,
                                        parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                    )
                                    for ci, a_id in enumerate(uniq):
                                        eval_wp[str(a_id)] = float(wp_e[ci].mean())
                                    srch._inner_b12_cache = None

                                recs.append({
                                    "seed": int(sd), "ply": int(ply), "bag": int(bag),
                                    "acts": acts, "times_ms": times, "eval_wp": eval_wp,
                                })
                            act = act0
                        else:
                            # Fast midgame prefix via AS-10L top-1 (keeps games realistic & fast)
                            _, cloc, _, _, cnc = srch.as_policy.score_top_k(
                                obs, csr, np.array([True]), top_k=16, fast_single=True
                            )
                            act = int(cloc[0, 0]) if int(cnc[0]) > 0 else 0

                        bb = obs.board_tiles[0].copy()
                        spb = int(obs.my_score[0]) - int(obs.opp_score[0])
                        midx = int(csr.move_offsets[0]) + act
                        pvecs[opp].copy_slot_from(vec, 0, 0)
                        lb[opp] = bb; lp[opp] = extract_public_opp_move(bb, bag, csr, midx)
                        ls[opp] = int(csr.score[midx]); lsp[opp] = spb; hp[opp] = True; hp[mover] = False
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        mt_o = int(lp[opp].move_type); opp_rs_o = int(obs.opp_rack_size[0])
                        kk_o = max(0, opp_rs_o - min(int(lp[opp].bag_before), int(lp[opp].tiles_played))) if mt_o == 0 else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else opp_rs_o)
                        ht[opp].push(lp[opp], ls[opp], lsp[opp], kk_o)

                    if gpu_id == 0 and (n_games % 4 == 0 or n_games == len(seeds)):
                        print(f"  [GPU 0] {n_games}/{len(seeds)} games done ({len(recs)} late_peg roots)", flush=True)

            srch.eg0_inner = None
            for eg_o in (eg_0ply_q8, eg_bl_q8, eg_bl_qas4, eg_judge):
                eg_o.close()
            for pv in pvecs:
                pv.close()
            srch.close()
        out_q.put(("ok", gpu_id, recs))
    except BaseException as exc:
        import traceback
        out_q.put(("err", gpu_id, f"{exc}\n{traceback.format_exc()}"))


def summarize(records: list[dict[str, Any]], total_games: int, label: str) -> dict[str, Any]:
    n = len(records)
    total_pg = 2 * total_games
    print(f"\n=== {label} (N={n} searched bag 3..14 roots across {total_games} games = {total_pg} pg) ===", flush=True)
    if n == 0:
        return {"n_roots": 0}
    b0_ms = np.array([r["times_ms"]["B0_blood_late"] for r in records], dtype=np.float64)
    print(f"  {'B0_blood_late':26s}: mean={b0_ms.mean():6.1f}ms ({b0_ms.sum()/1000.0/total_pg:5.2f}s/pg)", flush=True)
    out: dict[str, Any] = {
        "n_roots": n, "n_games": total_games, "n_pg": total_pg,
        "b0_mean_ms": round(float(b0_ms.mean()), 1),
        "b0_s_pg": round(float(b0_ms.sum() / 1000.0 / total_pg), 3),
        "arms": {},
    }
    for an in ARMS[1:]:
        ams = np.array([r["times_ms"][an] for r in records], dtype=np.float64)
        by_seed: dict[int, float] = {}
        flips = 0; wins = 0; losses = 0
        rdiffs = []
        worst = 0.0
        for r in records:
            a0 = r["acts"]["B0_blood_late"]; av = r["acts"][an]
            d = 0.0
            if av != a0:
                flips += 1
                d = (r["eval_wp"][str(av)] - r["eval_wp"][str(a0)]) * 10_000.0
                if d > 1e-6: wins += 1
                elif d < -1e-6: losses += 1
                if d < worst: worst = d
            rdiffs.append(d)
            by_seed[r["seed"]] = by_seed.get(r["seed"], 0.0) + d
        # Include 0-root games in per-player-game denominator!
        pg_arr = np.zeros((total_games,), dtype=np.float64)
        for idx_s, val_s in enumerate(by_seed.values()):
            pg_arr[idx_s] = 0.5 * val_s
        rd_arr = np.asarray(rdiffs, dtype=np.float64)
        m_r = float(rd_arr.mean()); ci_r = 1.96 * float(rd_arr.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
        m_pg = float(pg_arr.mean()); ci_pg = 1.96 * float(pg_arr.std(ddof=1)) / math.sqrt(total_games) if total_games > 1 else 0.0
        z_pg = m_pg / (ci_pg / 1.96) if ci_pg > 0 else 0.0
        ex_s = float(ams.sum() - b0_ms.sum()) / 1000.0 / max(1, total_pg)
        out["arms"][an] = {
            "mean_ms": round(float(ams.mean()), 1),
            "p95_ms": round(float(np.percentile(ams, 95)), 1),
            "s_pg": round(float(ams.sum() / 1000.0 / total_pg), 3),
            "extra_s_pg": round(ex_s, 3),
            "flips": flips, "wins": wins, "losses": losses,
            "delta_bps_root": round(m_r, 2), "ci95_bps_root": round(ci_r, 2),
            "delta_bps_pg": round(m_pg, 2), "ci95_bps_pg": round(ci_pg, 2),
            "z_pg": round(z_pg, 2),
            "worst_bps": round(worst, 1),
        }
        print(
            f"  {an:26s}: mean={ams.mean():6.1f}ms p95={np.percentile(ams,95):6.1f}ms ({ex_s:+5.2f}s/pg) "
            f"| flips={flips:3d} ({wins:3d}W/{losses:3d}L) Δ/root={m_r:+6.2f}±{ci_r:5.2f} | Δ/pg={m_pg:+6.2f}±{ci_pg:5.2f} (z={z_pg:+.2f}) worst={worst:+6.1f}",
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--seed-offset", type=int, default=390_000)
    ap.add_argument("--r-eval", type=int, default=256)
    ap.add_argument("--out", default="runs/r24-strength-integration/gate1_bag314_bank.json")
    args = ap.parse_args()

    mp.set_start_method("spawn")
    t0 = time.perf_counter()
    all_seeds = [VAL_SEED + int(args.seed_offset) + i for i in range(int(args.games))]
    q: mp.Queue = mp.Queue()
    procs = []
    for g in range(8):
        p = mp.Process(target=_worker, args=(g, all_seeds[g::8], int(args.r_eval), q))
        p.start()
        procs.append(p)

    all_recs: list[dict[str, Any]] = []
    for _ in range(8):
        kind, gid, payload = q.get()
        if kind == "err":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"GPU {gid} crashed:\n{payload}")
        all_recs.extend(payload)
    for pr in procs:
        pr.join()

    all_recs.sort(key=lambda r: (r["seed"], r["ply"]))
    mid_sd = VAL_SEED + int(args.seed_offset) + int(args.games) // 2
    tune_recs = [r for r in all_recs if r["seed"] < mid_sd]
    conf_recs = [r for r in all_recs if r["seed"] >= mid_sd]

    summary = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "all": summarize(all_recs, int(args.games), "ALL bag 3..14"),
        "tune": summarize(tune_recs, int(args.games) // 2, "TUNE (first half)"),
        "confirm": summarize(conf_recs, int(args.games) - int(args.games) // 2, "CONFIRM (second half)"),
        "bag_3_7": summarize([r for r in all_recs if r["bag"] <= 7], int(args.games), "ALL bag 3..7"),
        "bag_8_14": summarize([r for r in all_recs if r["bag"] >= 8], int(args.games), "ALL bag 8..14"),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_p} in {summary['wall_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
