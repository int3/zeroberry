"""Rung 17 Paired Late-Game (Bag 3..14) CRN Decision Bank — isolated ablations of Tier-2 speed levers vs Tier-1 exact v1.4.

Zero winner's curse: every decision flip vs T1_exact is scored on R_eval=512 fresh independent CRN
worlds using AS-4L rollouts + high-budget exact endgame solving (movegen_budget=32000, retry=True).
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.belief import PublicHistoryTracker
from zeroberry.rack_infer import extract_public_opp_move

from artifacts.tmp.r17_subprofile import _build_v14


VARIANTS: dict[str, dict[str, Any]] = {
    "T1_exact": {},
    "B1_eoc_prune": {
        "late_eoc": True,
        "eoc_prune_cands": True,
        "late_s1_eoc": True,
        "late_eoc_chunk_worlds": 48,
        "late_s1_eoc_chunk_worlds": 16,
    },
    "B2_s1_noretry": {
        "late_s1_eg_retry": False,
    },
    "B3_all_noretry": {
        "late_eg_retry": False,
        "bag12_eg_retry": True,
    },
    "B4_s1_bud4k": {
        "late_s1_eg_movegen_budget": 4000,
    },
    "B5_bud4k": {
        "late_eg_movegen_budget": 4000,
    },
    "B6_combo_safe": {
        "late_eoc": True,
        "eoc_prune_cands": True,
        "late_s1_eoc": True,
        "late_eoc_chunk_worlds": 48,
        "late_s1_eoc_chunk_worlds": 16,
        "late_s1_eg_retry": False,
    },
    "B7_combo_fast": {
        "late_eoc": True,
        "eoc_prune_cands": True,
        "late_s1_eoc": True,
        "late_eoc_chunk_worlds": 48,
        "late_s1_eoc_chunk_worlds": 16,
        "late_eg_retry": False,
        "bag12_eg_retry": True,
        "late_eg_movegen_budget": 4000,
    },
}


def _apply_overrides(base_cfg, overrides: dict[str, Any]):
    c = copy.deepcopy(base_cfg)
    for k, v in overrides.items():
        setattr(c, k, v)
    return c


def _worker(gpu_id: int, game_seeds: list[int], r_eval: int, out_q) -> None:
    try:
        os.environ["OMP_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
        device = f"cuda:{gpu_id}"
        num_threads = 8
        ctx, as_pol, ro_pol, cv_pol, neural_b, bma_inf, belief_pol, srch = _build_v14(
            device=device, num_threads=num_threads, compile_models=True
        )
        base_cfg = copy.deepcopy(srch.cfg)

        # Warmup compiled buckets once on a dummy game (2 plies)
        with VecGameEnv(ctx, batch_size=1, num_threads=num_threads, include_diagnostics=False) as wvec:
            wvec.reset_paired(np.array([game_seeds[0] + 777_777], dtype=np.uint64), np.array([0], dtype=np.int32))
            wo, wc = wvec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            srch.choose_move(wvec, wo, wc, det_seed=12345)

        records: list[dict[str, Any]] = []
        with VecGameEnv(ctx, batch_size=1, num_threads=num_threads, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
            pvs = [pv0, pv1]
            for sd in game_seeds:
                vec.reset_paired(np.array([sd], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = [PublicHistoryTracker(hist_len=int(neural_b.model.config.hist_len)) for _ in range(2)]
                hp = [False, False]
                lp: list[Any] = [None, None]
                lb: list[Any] = [None, None]
                ls = [0, 0]
                lsp = [0, 0]
                belief_pol.reset()

                for ply in range(60):
                    if int(obs.game_over[0]) == 1:
                        break
                    mover = int(obs.player_on_turn[0])
                    opp = 1 - mover
                    bag = int(obs.bag_size[0])

                    opp_post = None
                    if hp[mover] and lp[mover] is not None and lb[mover] is not None and 1 <= bag <= 86:
                        opp_post = belief_pol.infer(
                            obs, pvs[mover], lb[mover], lp[mover], ls[mover],
                            ht[mover].copy_array(), np.random.default_rng(sd * 100 + ply)
                        )

                    if 3 <= bag <= 14:
                        # Check if T1_exact actually searches (not early_exit)
                        srch.cfg = base_cfg
                        det_base: dict[str, Any] = {}
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        act_base = int(srch.choose_move(
                            vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply, out_details=det_base
                        ))
                        torch.cuda.synchronize()
                        ms_base = (time.perf_counter() - t0) * 1000.0

                        if det_base.get("mode") == "late_peg":
                            acts = {"T1_exact": act_base}
                            times_ms = {"T1_exact": ms_base}
                            for vname, ov in VARIANTS.items():
                                if vname == "T1_exact":
                                    continue
                                srch.cfg = _apply_overrides(base_cfg, ov)
                                torch.cuda.synchronize()
                                tv0 = time.perf_counter()
                                av = int(srch.choose_move(
                                    vec, obs, csr, opp_posterior=opp_post, det_seed=sd * 1000 + ply
                                ))
                                torch.cuda.synchronize()
                                times_ms[vname] = (time.perf_counter() - tv0) * 1000.0
                                acts[vname] = av

                            # Score ANY flipped moves on R_eval independent CRN worlds with 4x EG budget (32k + retry)
                            uniq_acts = sorted(set(acts.values()))
                            eval_wp_map: dict[int, float] = {}
                            eval_diff_se: dict[str, float] = {}
                            if len(uniq_acts) > 1:
                                eval_cfg = _apply_overrides(base_cfg, {
                                    "late_eg_movegen_budget": 32_000,
                                    "late_eg_retry": True,
                                    "late_eg_no_trunc_fw": True,
                                })
                                srch.cfg = eval_cfg
                                erng = np.random.default_rng((sd * 99991 + ply * 313 + 777) & 0x7FFFFFFF)
                                eval_seeds = erng.integers(1, (1 << 63) - 1, size=r_eval, dtype=np.uint64)
                                lv_e, ex_e = None, None
                                if opp_post is not None and opp_post.weights.size > 0:
                                    w_p = opp_post.weights
                                    w_p = w_p / float(w_p.sum())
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
                                base_ci = uniq_acts.index(act_base)
                                for vname, av in acts.items():
                                    if av != act_base:
                                        v_ci = uniq_acts.index(av)
                                        d_arr = wp_e[v_ci] - wp_e[base_ci]
                                        eval_diff_se[vname] = float(d_arr.std(ddof=1) / np.sqrt(r_eval))

                            srch.cfg = base_cfg
                            records.append({
                                "seed": int(sd),
                                "ply": int(ply),
                                "bag": int(bag),
                                "acts": acts,
                                "times_ms": times_ms,
                                "eval_wp": {str(k): v for k, v in eval_wp_map.items()},
                                "eval_diff_se": eval_diff_se,
                            })
                        act = act_base
                    else:
                        # Advance quickly with fast 1-ply AS-a (`fast_single=True`) outside Late 3..14
                        _, cloc, _, _, cnc = as_pol.score_top_k(
                            obs, csr, np.array([True]), top_k=16, fast_single=True
                        )
                        act = int(cloc[0, 0]) if int(cnc[0]) > 0 else 0

                    bb = obs.board_tiles[0].copy()
                    spb = int(obs.my_score[0]) - int(obs.opp_score[0])
                    midx = int(csr.move_offsets[0]) + act
                    pvs[opp].copy_slot_from(vec, 0, 0)
                    lb[opp] = bb
                    lp[opp] = extract_public_opp_move(bb, bag, csr, midx)
                    ls[opp] = int(csr.score[midx])
                    lsp[opp] = spb
                    hp[opp] = True
                    obs, csr = vec.step_obs_gen_csr(
                        np.array([act], dtype=np.int32),
                        auto_reply_policy=Policy.NONE,
                        sort_moves=False,
                        sort_by_equity=False,
                    )
                    if lp[opp] is not None:
                        mt_o = int(lp[opp].move_type)
                        ors = int(obs.opp_rack_size[0])
                        kk = (
                            max(0, ors - min(int(lp[opp].bag_before), int(lp[opp].tiles_played)))
                            if mt_o == 0
                            else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else ors)
                        )
                        ht[opp].push(lp[opp], ls[opp], lsp[opp], kk)

        srch.close(); as_pol.close(); ro_pol.close(); cv_pol.close(); belief_pol.close()
        out_q.put({"ok": True, "gpu": gpu_id, "records": records})
    except BaseException:
        import traceback
        out_q.put({"ok": False, "gpu": gpu_id, "error": traceback.format_exc()})


def _summarize_subset(label: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    base_t = np.array([r["times_ms"]["T1_exact"] for r in recs], dtype=np.float64)
    print(f"\n================ {label} (n={n} searched Late moves) ================")
    print(f"  T1_exact baseline: mean={base_t.mean()/1e3:.2f}s  p50={np.median(base_t)/1e3:.2f}s  p95={np.percentile(base_t,95)/1e3:.2f}s  max={base_t.max()/1e3:.2f}s")
    out: dict[str, Any] = {"n": n, "T1_exact_mean_s": round(float(base_t.mean()/1e3), 3)}
    for vname in VARIANTS:
        if vname == "T1_exact":
            continue
        vt = np.array([r["times_ms"][vname] for r in recs], dtype=np.float64)
        speedup = float(base_t.sum() / max(vt.sum(), 1e-6))
        flips = 0
        deltas = np.zeros((n,), dtype=np.float64)
        wins, losses = 0, 0
        for i, r in enumerate(recs):
            ab = r["acts"]["T1_exact"]
            av = r["acts"][vname]
            if av != ab:
                flips += 1
                d = float(r["eval_wp"][str(av)]) - float(r["eval_wp"][str(ab)])
                deltas[i] = d
                if d > 1e-6:
                    wins += 1
                elif d < -1e-6:
                    losses += 1
        mean_bps = float(deltas.mean()) * 1e4
        se_bps = float(deltas.std(ddof=1) / np.sqrt(max(n, 1))) * 1e4 if n > 1 else 0.0
        ci95 = 1.96 * se_bps
        worst_bps = float(deltas.min()) * 1e4 if n > 0 else 0.0
        print(
            f"  {vname:15s}: {speedup:5.2f}x (mean={vt.mean()/1e3:5.2f}s p95={np.percentile(vt,95)/1e3:5.2f}s) | "
            f"flips={flips:3d}/{n} ({100*flips/max(n,1):4.1f}%) W/L={wins}/{losses} | "
            f"ΔWP={mean_bps:+6.2f} ± {ci95:5.2f} bps/turn (worst={worst_bps:+6.0f} bps)"
        )
        out[vname] = {
            "speedup": round(speedup, 3),
            "mean_s": round(float(vt.mean() / 1e3), 3),
            "p50_s": round(float(np.median(vt) / 1e3), 3),
            "p95_s": round(float(np.percentile(vt, 95) / 1e3), 3),
            "flips": flips,
            "flip_pct": round(100.0 * flips / max(n, 1), 2),
            "wins": wins,
            "losses": losses,
            "delta_bps_per_turn": round(mean_bps, 2),
            "ci95_bps": round(ci95, 2),
            "worst_bps": round(worst_bps, 1),
        }
    return out


def main() -> None:
    t_start = time.perf_counter()
    n_games = 128
    r_eval = 512
    seeds = [VAL_SEED + 120_000 + i for i in range(n_games)]
    ctx_mp = mp.get_context("spawn")
    q = ctx_mp.Queue()
    procs = []
    per_gpu = n_games // 8
    for g in range(8):
        p = ctx_mp.Process(target=_worker, args=(g, seeds[g * per_gpu : (g + 1) * per_gpu], r_eval, q))
        p.start()
        procs.append(p)
    all_recs: list[dict[str, Any]] = []
    for _ in range(8):
        res = q.get()
        if not res["ok"]:
            raise RuntimeError(f"GPU {res['gpu']} failed:\n{res['error']}")
        all_recs.extend(res["records"])
    for p in procs:
        p.join()

    all_recs.sort(key=lambda r: (r["seed"], r["ply"]))
    b37 = [r for r in all_recs if 3 <= r["bag"] <= 7]
    b814 = [r for r in all_recs if 8 <= r["bag"] <= 14]
    report = {
        "n_games": n_games,
        "r_eval": r_eval,
        "wall_sec": round(time.perf_counter() - t_start, 1),
        "all_late_3_14": _summarize_subset("ALL LATE 3..14", all_recs),
        "bag_3_7": _summarize_subset("BAG 3..7", b37),
        "bag_8_14": _summarize_subset("BAG 8..14", b814),
    }
    out_dir = Path("runs/r17-speed-decision-bank")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "records.jsonl").write_text("\n".join(json.dumps(r) for r in all_recs) + "\n")
    print(f"\nDone in {report['wall_sec']:.1f}s -> runs/r17-speed-decision-bank/report.json", flush=True)


if __name__ == "__main__":
    main()
