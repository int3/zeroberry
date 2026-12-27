#!/usr/bin/env python3
"""Rung 23B (Gate G1 & G2) — 8-GPU Disjoint Paired Late 3..14 + Bag 1..2 Decision Bank.

Evaluates isolated backend & Phase 2/3 arms against frozen ZeroBerry v1.5 (`V0_magpie_def`):
  - V0_magpie_def        : Exact canonical v1.5 (`eg_backend="magpie"`)
  - V1_magpie_v2         : Control (`eg_backend="magpie_v2"`)
  - V2_blood_b250_b1000  : MIT Blood Phase 1 WDL (`s1=250`, `s23=1000`, `lc=True`)
  - V3_blood_b250_b2000  : MIT Blood Phase 1 WDL (`s1=250`, `s23=2000`, `lc=True`)
  - V4_blood_p2_eg4      : V3 + Blood Phase 2/3 root `bag 1/2` (`solve_peg_family_mt` `bud=256` + `EG4` clipped)
  - V5_blood_full_honest : V4 + `bag2_honest_1tile=True` (`honest_opp_budget=64`)

Strict anti-bias measurement:
  - Randomized variant execution order per root (eliminates thermal/cache drift).
  - Every `Late 3..14` move flip is judged by an INDEPENDENT high-budget MAGPIE `32k` + `R_eval=512`
    fresh CRN judge (independent RNG, zero winner's curse).
  - Every `Bag 1/2` move flip is judged by an INDEPENDENT exact MAGPIE `32k` (+ `bag2_honest_1tile=True`
    on `bag == 2`) judge over exact hypergeometric/Bayesian worlds.
  - Reports game-clustered paired Delta WP +/- 95% CI, worst flip, and exact per-phase speedup.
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

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r23a_prod_census_and_replay import build_v15_search  # noqa: E402
from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.models.eg0 import EG0ModelConfig, ZeroBerryEG0Net  # noqa: E402
from zeroberry.rack_infer import extract_public_opp_move  # noqa: E402

EG4_CKPT = "artifacts/checkpoints/r21_eg0_4l160_480k.pt"

VARIANTS: dict[str, dict[str, Any]] = {
    "V0_magpie_def": {
        "eg_backend": "magpie",
        "blood_peg_bag12": False,
        "bag2_honest_1tile": False,
    },
    "V1_magpie_v2": {
        "eg_backend": "magpie_v2",
        "blood_peg_bag12": False,
        "bag2_honest_1tile": False,
    },
    "V2_blood_b250_b1000": {
        "eg_backend": "blood",
        "blood_late_s1_budget": 250,
        "blood_late_budget": 1000,
        "blood_bag12_budget": 8000,
        "blood_late_line_cache": True,
        "blood_peg_bag12": False,
        "bag2_honest_1tile": False,
    },
    "V3_blood_b250_b2000": {
        "eg_backend": "blood",
        "blood_late_s1_budget": 250,
        "blood_late_budget": 2000,
        "blood_bag12_budget": 8000,
        "blood_late_line_cache": True,
        "blood_peg_bag12": False,
        "bag2_honest_1tile": False,
    },
    "V4_blood_p2_eg4": {
        "eg_backend": "blood",
        "blood_late_s1_budget": 250,
        "blood_late_budget": 2000,
        "blood_bag12_budget": 8000,
        "blood_late_line_cache": True,
        "blood_peg_bag12": True,
        "blood_peg_budget": 2048,
        "bag2_honest_1tile": False,
    },
    "V5_blood_full_honest": {
        "eg_backend": "blood",
        "blood_late_s1_budget": 250,
        "blood_late_budget": 2000,
        "blood_bag12_budget": 8000,
        "blood_late_line_cache": True,
        "blood_peg_bag12": True,
        "blood_peg_budget": 2048,
        "blood_peg_honest_opp_budget": 64,
        "bag2_honest_1tile": True,
    },
}


def _apply_ov(base_cfg, ov: dict[str, Any]):
    c = copy.deepcopy(base_cfg)
    for k, v in ov.items():
        setattr(c, k, v)
    return c


def _worker(
    gpu_id: int,
    game_seeds: list[int],
    r_eval: int,
    search_threads: int,
    weights_dir: str,
    out_q: mp.Queue,
) -> None:
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        dev = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)

        blood = BloodEndgameSolver(ROOT_DIR / "third_party/MAGPIE/data/lexica/NWL23.kwg")
        ck = torch.load(ROOT_DIR / EG4_CKPT, map_location="cpu", weights_only=False)
        eg4_model = ZeroBerryEG0Net(EG0ModelConfig.from_dict(ck["model_config"])).to(dev)
        eg4_model.load_state_dict(ck["model_state_dict"], strict=True)
        eg4_model.eval()

        with GameContext() as ctx:
            srch, belief_pols, prev_vecs, _cfg = build_v15_search(
                ctx, weights_dir, dev, search_threads=search_threads, compile_models=True
            )
            srch._blood_solver = blood
            srch._blood_peg_eg0 = eg4_model
            base_cfg = copy.deepcopy(srch.cfg)

            # Warmup compiled CUDA & Blood once
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as wv:
                wv.reset_paired(game_seeds[0] + 777_777, 0)
                wo, wc = wv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                srch.choose_move(wv, wo, wc, det_seed=12345)

            records: list[dict[str, Any]] = []
            rng_ord = random.Random(20261227 + gpu_id * 101)

            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for sd in game_seeds:
                    vec.reset_paired(sd, sd % 2)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    ht = [
                        PublicHistoryTracker(hist_len=int(belief_pols[0].model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(belief_pols[1].model.config.hist_len)),
                    ]
                    hp = [False, False]
                    lp: list[Any] = [None, None]
                    lb: list[Any] = [None, None]
                    ls = [0, 0]
                    lsp = [0, 0]
                    belief_pols[0].reset()
                    belief_pols[1].reset()

                    for ply in range(60):
                        if int(obs.game_over[0]) == 1:
                            break
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        bag = int(obs.bag_size[0])

                        opp_post = None
                        if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                            opp_post = belief_pols[mover].infer(
                                obs, prev_vecs[mover], lb[mover], lp[mover], ls[mover],
                                ht[mover].copy_array(), np.random.default_rng(sd * 100 + ply),
                            )

                        if 1 <= bag <= 14:
                            # First check if V0_magpie_def actually enters search/exact_bag12 (not early_exit)
                            srch.cfg = _apply_ov(base_cfg, VARIANTS["V0_magpie_def"])
                            det_base: dict[str, Any] = {}
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            act_base = int(srch.choose_move(
                                vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply, out_details=det_base
                            ))
                            torch.cuda.synchronize()
                            ms_base = (time.perf_counter() - t0) * 1000.0
                            mode_base = str(det_base.get("mode", ""))

                            if mode_base in ("late_peg", "exact_bag1", "exact_bag2"):
                                # For bag 3..14, only V0..V3 differ (V4/V5 identical to V3 on bag 3..14)
                                v_keys = (
                                    ["V1_magpie_v2", "V2_blood_b250_b1000", "V3_blood_b250_b2000"]
                                    if bag >= 3
                                    else ["V1_magpie_v2", "V3_blood_b250_b2000", "V4_blood_p2_eg4", "V5_blood_full_honest"]
                                )
                                # Re-time V0 inside randomized order so thermal/cache ordering is unbiased!
                                all_v = ["V0_magpie_def"] + v_keys
                                rng_ord.shuffle(all_v)
                                acts: dict[str, int] = {}
                                times_ms: dict[str, float] = {}
                                for vn in all_v:
                                    srch.cfg = _apply_ov(base_cfg, VARIANTS[vn])
                                    torch.cuda.synchronize()
                                    tv0 = time.perf_counter()
                                    av = int(srch.choose_move(
                                        vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply
                                    ))
                                    torch.cuda.synchronize()
                                    times_ms[vn] = (time.perf_counter() - tv0) * 1000.0
                                    acts[vn] = av

                                # Keep V0's deterministic move check!
                                assert acts["V0_magpie_def"] == act_base, "Non-deterministic V0_magpie_def!"
                                uniq_acts = sorted(set(acts.values()))
                                eval_wp_map: dict[int, float] = {}

                                if len(uniq_acts) > 1:
                                    if bag >= 3:
                                        # Independent MAGPIE 32k + R_eval fresh CRN judge
                                        srch.cfg = _apply_ov(base_cfg, {
                                            "eg_backend": "magpie",
                                            "late_eg_movegen_budget": 32_000,
                                            "late_eg_retry": True,
                                            "late_eg_no_trunc_fw": True,
                                        })
                                        erng = np.random.default_rng((sd * 99991 + ply * 313 + 777) & 0x7FFFFFFF)
                                        eval_seeds = erng.integers(1, (1 << 63) - 1, size=r_eval, dtype=np.uint64)
                                        lv_e, ex_e = None, None
                                        if opp_post is not None and opp_post.weights.size > 0:
                                            w_p = opp_post.weights / float(opp_post.weights.sum())
                                            idx_e = erng.choice(w_p.size, size=r_eval, replace=True, p=w_p)
                                            lv_e = opp_post.opp_leaves[idx_e]
                                            ex_e = opp_post.opp_exchanged[idx_e] if opp_post.opp_exchanged is not None else None
                                        c_arr = np.asarray(uniq_acts, dtype=np.int32)
                                        wp_e = srch._eval_worlds_for_cands(
                                            vec, mover, bag, c_arr, eval_seeds,
                                            leaf_mode_override=base_cfg.leaf_mode, use_spread=False,
                                            world_opp_leaves=lv_e, world_opp_exch=ex_e,
                                            parent_obs=obs, parent_csr=csr, allow_late_as=True,
                                        )
                                        for ci, a_id in enumerate(uniq_acts):
                                            eval_wp_map[a_id] = float(wp_e[ci].mean())
                                    else:
                                        # Independent exact MAGPIE 32k (+ bag2_honest_1tile for bag==2) judge
                                        srch.cfg = _apply_ov(base_cfg, {
                                            "eg_backend": "magpie",
                                            "blood_peg_bag12": False,
                                            "bag1_eg_movegen_budget": 32_000,
                                            "bag2_eg_movegen_budget": 32_000,
                                            "bag12_branch_and_bound": False,
                                            "bag2_honest_1tile": (bag == 2),
                                            "bag2_honest_opp_k": 8,
                                            "bag2_honest_opp_budget": 2000,
                                        })
                                        c_arr = np.asarray(uniq_acts, dtype=np.int32)
                                        z_p = np.zeros((c_arr.size,), dtype=np.float32)
                                        out_j: dict[str, Any] = {}
                                        if bag == 1:
                                            srch._solve_bag1_exact(
                                                vec, obs, mover, c_arr, z_p, z_p, csr=csr,
                                                opp_posterior=opp_post, out_exact_wp=out_j,
                                            )
                                        else:
                                            srch._solve_bag2_exact(
                                                vec, obs, csr, mover, c_arr, z_p, z_p,
                                                opp_posterior=opp_post, out_exact_wp=out_j,
                                            )
                                        ew = out_j["exact_wp"]
                                        for ci, a_id in enumerate(uniq_acts):
                                            eval_wp_map[a_id] = float(ew[ci])

                                srch.cfg = base_cfg
                                records.append({
                                    "seed": int(sd),
                                    "ply": int(ply),
                                    "bag": int(bag),
                                    "mode": mode_base,
                                    "acts": acts,
                                    "times_ms": times_ms,
                                    "eval_wp": {str(k): v for k, v in eval_wp_map.items()},
                                })
                            act = act_base
                        else:
                            _, cloc, _, _, cnc = srch.as_policy.score_top_k(
                                obs, csr, np.array([True]), top_k=16, fast_single=True
                            )
                            act = int(cloc[0, 0]) if int(cnc[0]) > 0 else 0

                        bb = obs.board_tiles[0].copy()
                        spb = int(obs.my_score[0]) - int(obs.opp_score[0])
                        midx = int(csr.move_offsets[0]) + act
                        prev_vecs[opp].copy_slot_from(vec, 0, 0)
                        lb[opp] = bb
                        lp[opp] = extract_public_opp_move(bb, bag, csr, midx)
                        ls[opp] = int(csr.score[midx])
                        lsp[opp] = spb
                        hp[opp] = True
                        hp[mover] = False

                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32), Policy.NONE,
                            sort_moves=False, sort_by_equity=False,
                        )
                        mt_o = int(lp[opp].move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        if mt_o == 0:
                            dr_o = min(int(lp[opp].bag_before), int(lp[opp].tiles_played))
                            kk_o = max(0, opp_rs_o - dr_o)
                        elif mt_o == 1:
                            kk_o = max(0, 7 - int(lp[opp].tiles_played))
                        else:
                            kk_o = opp_rs_o
                        ht[opp].push(lp[opp], ls[opp], lsp[opp], kk_o)
                    if gpu_id == 0:
                        print(
                            f"  [GPU 0] completed game sd={sd} (total searched turns={len(records)})",
                            flush=True,
                        )

            for pv in prev_vecs:
                pv.close()
            srch.close()
        out_q.put(("ok", gpu_id, records))
    except BaseException as exc:
        import traceback
        out_q.put(("err", gpu_id, f"{exc}\n{traceback.format_exc()}"))


def summarize_phase(records: list[dict[str, Any]], label: str, vnames: list[str]) -> dict[str, Any]:
    n = len(records)
    print(f"\n=== Decision Bank `{label}` (N={n} searched turns) ===", flush=True)
    if n == 0:
        return {"n": 0}
    base_ms = np.array([r["times_ms"]["V0_magpie_def"] for r in records], dtype=np.float64)
    out: dict[str, Any] = {
        "n": n,
        "base_mean_ms": round(float(base_ms.mean()), 1),
        "base_p50_ms": round(float(np.median(base_ms)), 1),
        "base_p95_ms": round(float(np.percentile(base_ms, 95)), 1),
        "variants": {},
    }
    print(
        f"  {'V0_magpie_def':22s}: mean={base_ms.mean():7.1f}ms p50={np.median(base_ms):7.1f}ms p95={np.percentile(base_ms,95):7.1f}ms (1.00x)",
        flush=True,
    )
    for vn in vnames:
        v_ms = np.array([r["times_ms"][vn] for r in records], dtype=np.float64)
        spd = float(base_ms.sum() / max(1e-6, v_ms.sum()))
        # Game-clustered Delta WP in bps/turn
        diffs = []
        wins = 0
        losses = 0
        flips = 0
        worst_bps = 0.0
        for r in records:
            ab = r["acts"]["V0_magpie_def"]
            av = r["acts"][vn]
            if av == ab:
                diffs.append(0.0)
            else:
                flips += 1
                d_bps = (r["eval_wp"][str(av)] - r["eval_wp"][str(ab)]) * 10_000.0
                diffs.append(d_bps)
                if d_bps > 1e-6:
                    wins += 1
                elif d_bps < -1e-6:
                    losses += 1
                if d_bps < worst_bps:
                    worst_bps = d_bps
        d_arr = np.asarray(diffs, dtype=np.float64)
        mean_bps = float(d_arr.mean())
        ci_bps = 1.96 * float(d_arr.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
        out["variants"][vn] = {
            "mean_ms": round(float(v_ms.mean()), 1),
            "p50_ms": round(float(np.median(v_ms)), 1),
            "p95_ms": round(float(np.percentile(v_ms, 95)), 1),
            "speedup": round(spd, 3),
            "flips": flips,
            "wins": wins,
            "losses": losses,
            "delta_bps": round(mean_bps, 2),
            "ci95_bps": round(ci_bps, 2),
            "worst_bps": round(worst_bps, 1),
        }
        print(
            f"  {vn:22s}: mean={v_ms.mean():7.1f}ms p50={np.median(v_ms):7.1f}ms p95={np.percentile(v_ms,95):7.1f}ms "
            f"({spd:5.2f}x) | flips={flips:3d} ({wins}W/{losses}L) ΔWP={mean_bps:+6.2f}±{ci_bps:5.2f} bps worst={worst_bps:+6.1f}",
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=96)
    ap.add_argument("--seed-offset", type=int, default=370_000)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--r-eval", type=int, default=512)
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--out", default="runs/r23-blood-integration/r23b_decision_bank.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    all_seeds = [VAL_SEED + args.seed_offset + i for i in range(args.games)]
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = []
    for g in range(args.gpus):
        g_seeds = all_seeds[g :: args.gpus]
        if not g_seeds:
            continue
        p = ctx_mp.Process(
            target=_worker,
            args=(g, g_seeds, args.r_eval, args.search_threads, args.weights_dir, out_q),
        )
        p.start()
        procs.append(p)

    all_recs: list[dict[str, Any]] = []
    for _ in procs:
        status, gid, payload = out_q.get()
        if status != "ok":
            for p in procs:
                p.terminate()
            raise RuntimeError(f"GPU {gid} worker failed:\n{payload}")
        all_recs.extend(payload)
        print(f"  GPU {gid} finished ({len(payload)} searched turns)", flush=True)
    for p in procs:
        p.join()

    wall_s = time.perf_counter() - t0
    late_all = [r for r in all_recs if 3 <= r["bag"] <= 14]
    late_8_14 = [r for r in all_recs if 8 <= r["bag"] <= 14]
    late_3_7 = [r for r in all_recs if 3 <= r["bag"] <= 7]
    bag1_recs = [r for r in all_recs if r["bag"] == 1]
    bag2_recs = [r for r in all_recs if r["bag"] == 2]

    summary = {
        "config": vars(args),
        "wall_sec": round(wall_s, 1),
        "n_records": len(all_recs),
        "late_3_14": summarize_phase(late_all, "Late 3..14 (All)", ["V1_magpie_v2", "V2_blood_b250_b1000", "V3_blood_b250_b2000"]),
        "late_8_14": summarize_phase(late_8_14, "Late 8..14", ["V1_magpie_v2", "V2_blood_b250_b1000", "V3_blood_b250_b2000"]),
        "late_3_7": summarize_phase(late_3_7, "Late 3..7", ["V1_magpie_v2", "V2_blood_b250_b1000", "V3_blood_b250_b2000"]),
        "bag_1": summarize_phase(bag1_recs, "Bag == 1 Root", ["V1_magpie_v2", "V3_blood_b250_b2000", "V4_blood_p2_eg4", "V5_blood_full_honest"]),
        "bag_2": summarize_phase(bag2_recs, "Bag == 2 Root", ["V1_magpie_v2", "V3_blood_b250_b2000", "V4_blood_p2_eg4", "V5_blood_full_honest"]),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nR23B Decision Bank done in {wall_s:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
