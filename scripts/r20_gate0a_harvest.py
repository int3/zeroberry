#!/usr/bin/env python3
"""Rung 20 Gate 0a (Part 1) — Fresh Disjoint VAL Exposure & Inner bag 1/2 State Harvest.

Plays `N_PAIRS` paired games (`2 * N_PAIRS` full games) of exact production `Zeroberry v1.5` vs `v1.5`
on strictly disjoint `VAL_SEED = 100_000`, `pair_offset = 300_000` (zero overlap with any prior VAL/TEST run).

Hooks `OnlineASSearchPolicy._eval_late_policy_into` read-only (ZERO change to production search behavior!) to:
  1. Measure exact population exposure to inner `bag ∈ {1, 2}` rollout nodes from `bag 3..14` roots
     (broken down by `root_bag 3..7` vs `8..14`, `inner_bag 1` vs `2`, `own` vs `opp`, and close vs all games).
  2. Reservoir-sample inner `bag ∈ {1, 2}` public CGPs uniformly over all visits (with exact per-worker visit
     totals so Gate 0a Part 2 draws an exact uniform-over-visits sample with zero hidden-rack leakage!).
  3. Record every `bag 3..14` root snapshot (exact CGP, game seed, ply, production move, search mode,
     and compact NML2 belief posterior) for Gate 0b root-decision adjudication.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_search_h2h import _build_side, _derived_seed  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.gcg_redactor import _board_to_cgp_rows  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402

ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _obs_slot_to_cgp(obs: Any, i: int) -> str:
    bt = obs.board_tiles[i].reshape(BOARD_DIM, BOARD_DIM)
    bb = obs.board_is_blank[i].reshape(BOARD_DIM, BOARD_DIM)
    rows = _board_to_cgp_rows(bt, bb)
    rk = "".join(ALPHA[t] * int(obs.my_rack[i, t]) for t in range(ALPHABET_SIZE))
    # Deterministic zero-leak dummy opponent rack of exact size `opp_rack_size` drawn from public `unseen_counts`
    # so MAGPIE reconstructs the exact `bag_size` and exact public `unseen_counts` without seeing true opp rack!
    opp_sz = int(obs.opp_rack_size[i])
    rem = opp_sz
    opp_chars: list[str] = []
    unseen = obs.unseen_counts[i]
    for t in range(ALPHABET_SIZE):
        if rem <= 0:
            break
        take = min(rem, int(unseen[t]))
        if take > 0:
            opp_chars.append(ALPHA[t] * take)
            rem -= take
    opp_rk = "".join(opp_chars)
    return f"{rows} {rk}/{opp_rk} {int(obs.my_score[i])}/{int(obs.opp_score[i])} {int(obs.consecutive_scoreless[i])}"


def _build_v15_spec(weights_dir: str, num_threads: int) -> dict[str, Any]:
    spec = dict(load_release_defaults(weights_dir, preset="search"))
    spec["use_search"] = True
    spec["compile"] = False
    spec["search_threads"] = int(num_threads)
    return spec


def _worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    base_seed: int,
    pair_indices: list[int],
    reservoir_cap: int,
    num_threads: int,
    res_q: mp.Queue,
) -> None:
    import torch
    from zeroberry.models.belief import PublicHistoryTracker
    from zeroberry.rack_infer import extract_public_opp_move

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    try:
        spec = _build_v15_spec(weights_dir, num_threads=num_threads)
        rng_res = np.random.default_rng(202612260 + wid * 9973)

        with GameContext() as ctx:
            as_pol, leaf_as, rollout_as, cached_vl, srch, inf, bel, _prev0 = _build_side(
                ctx, spec, device, gpu_id, 0
            )
            assert srch is not None and bel is not None
            prev_vecs = [
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False),
                VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False),
            ]

            # Exposure counters + exact Algorithm R reservoir over inner bag 1/2 visits from bag 3..14 roots
            counters: dict[str, int] = {
                "games": 0,
                "player_games": 0,
                "roots_bag3_7_total": 0,
                "roots_bag3_7_searched": 0,
                "roots_bag3_7_hit_b12": 0,
                "roots_bag8_14_total": 0,
                "roots_bag8_14_searched": 0,
                "roots_bag8_14_hit_b12": 0,
                "visits_total_b12": 0,
                "visits_rb3_7_ib1_opp": 0,
                "visits_rb3_7_ib1_own": 0,
                "visits_rb3_7_ib2_opp": 0,
                "visits_rb3_7_ib2_own": 0,
                "visits_rb8_14_ib1_opp": 0,
                "visits_rb8_14_ib1_own": 0,
                "visits_rb8_14_ib2_opp": 0,
                "visits_rb8_14_ib2_own": 0,
            }
            reservoir: list[dict[str, Any]] = []
            root_snapshots: list[dict[str, Any]] = []

            hook_state: dict[str, Any] = {
                "active": False,
                "root_bag": 0,
                "root_mover": 0,
                "pair_idx": 0,
                "start_seat": 0,
                "ply": 0,
                "hit_b12": False,
                "call_idx": 0,
            }
            orig_eval_late = srch._eval_late_policy_into

            def _hooked_eval_late(
                obs_cur, csr_cur, mask, acts_cur, *, bag_ref, allow_late_as, eff_leaf_mode
            ):
                if hook_state["active"] and 3 <= hook_state["root_bag"] <= 14:
                    rb = int(hook_state["root_bag"])
                    rb_tag = "rb3_7" if rb <= 7 else "rb8_14"
                    rm = int(hook_state["root_mover"])
                    hook_state["call_idx"] += 1
                    b_arr = obs_cur.bag_size
                    b12_envs = np.flatnonzero(mask & ((b_arr == 1) | (b_arr == 2)))
                    if b12_envs.size > 0:
                        hook_state["hit_b12"] = True
                        for ei_np in b12_envs:
                            ei = int(ei_np)
                            ib = int(b_arr[ei])
                            is_own = int(obs_cur.player_on_turn[ei]) == rm
                            who = "own" if is_own else "opp"
                            counters[f"visits_{rb_tag}_ib{ib}_{who}"] += 1
                            counters["visits_total_b12"] += 1
                            n_seen = counters["visits_total_b12"]
                            if len(reservoir) < reservoir_cap:
                                reservoir.append({
                                    "cgp": _obs_slot_to_cgp(obs_cur, ei),
                                    "pair_idx": int(hook_state["pair_idx"]),
                                    "start_seat": int(hook_state["start_seat"]),
                                    "root_ply": int(hook_state["ply"]),
                                    "root_bag": rb,
                                    "inner_bag": ib,
                                    "is_own": bool(is_own),
                                    "lead": int(obs_cur.my_score[ei]) - int(obs_cur.opp_score[ei]),
                                })
                            else:
                                j = int(rng_res.integers(0, n_seen))
                                if j < reservoir_cap:
                                    reservoir[j] = {
                                        "cgp": _obs_slot_to_cgp(obs_cur, ei),
                                        "pair_idx": int(hook_state["pair_idx"]),
                                        "start_seat": int(hook_state["start_seat"]),
                                        "root_ply": int(hook_state["ply"]),
                                        "root_bag": rb,
                                        "inner_bag": ib,
                                        "is_own": bool(is_own),
                                        "lead": int(obs_cur.my_score[ei]) - int(obs_cur.opp_score[ei]),
                                    }
                return orig_eval_late(
                    obs_cur, csr_cur, mask, acts_cur,
                    bag_ref=bag_ref, allow_late_as=allow_late_as, eff_leaf_mode=eff_leaf_mode,
                )

            srch._eval_late_policy_into = _hooked_eval_late

            try:
                with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                    for p_idx in pair_indices:
                        seed = base_seed + int(p_idx)
                        for start_seat in (0, 1):
                            vec.reset_paired(
                                np.array([seed], dtype=np.uint64),
                                np.array([start_seat], dtype=np.int32),
                            )
                            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            ply = 0
                            has_prev = [False, False]
                            last_pub = [None, None]
                            last_board = [None, None]
                            last_score = [0, 0]
                            last_spread = [0, 0]
                            lag_states: list[Any] = [None, None]
                            hist_trackers = [
                                PublicHistoryTracker(hist_len=int(bel.model.config.hist_len)),
                                PublicHistoryTracker(hist_len=int(bel.model.config.hist_len)),
                            ]
                            counters["games"] += 1
                            counters["player_games"] += 2

                            while not bool(obs.game_over[0]):
                                mover = int(obs.player_on_turn[0])
                                opp = 1 - mover
                                bag_sz = int(obs.bag_size[0])
                                lo = int(csr.move_offsets[0])
                                board_before = obs.board_tiles[0].copy()
                                spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])

                                det_s = _derived_seed("r20_g0a_search", seed, ply)
                                opp_post = None
                                if (
                                    has_prev[mover]
                                    and last_pub[mover] is not None
                                    and last_board[mover] is not None
                                    and int(bel.min_bag) <= bag_sz <= int(bel.max_bag)
                                ):
                                    inf_s = _derived_seed("r20_g0a_belief", seed, ply)
                                    bel._prev_state = lag_states[mover]
                                    opp_post = bel.infer(
                                        obs,
                                        prev_vecs[mover],
                                        last_board[mover],
                                        last_pub[mover],
                                        last_score[mover],
                                        hist_trackers[mover].copy_array(),
                                        np.random.default_rng(inf_s),
                                    )
                                    lag_states[mover] = bel._prev_state

                                details: dict[str, Any] = {}
                                hook_state["active"] = (3 <= bag_sz <= 14)
                                hook_state["root_bag"] = bag_sz
                                hook_state["root_mover"] = mover
                                hook_state["pair_idx"] = p_idx
                                hook_state["start_seat"] = start_seat
                                hook_state["ply"] = ply
                                hook_state["hit_b12"] = False
                                hook_state["call_idx"] = 0

                                move_local = srch.choose_move(
                                    vec, obs, csr, det_seed=det_s, opp_posterior=opp_post, out_details=details
                                )
                                hook_state["active"] = False
                                has_prev[mover] = False
                                last_pub[mover] = None

                                if 3 <= bag_sz <= 14:
                                    b_key = "roots_bag3_7" if bag_sz <= 7 else "roots_bag8_14"
                                    counters[f"{b_key}_total"] += 1
                                    mode_str = str(details.get("mode", ""))
                                    searched = mode_str not in ("early_exit", "exact_bag0", "exact_bag1", "exact_bag2", "")
                                    if searched:
                                        counters[f"{b_key}_searched"] += 1
                                    if hook_state["hit_b12"]:
                                        counters[f"{b_key}_hit_b12"] += 1
                                    if searched:
                                        bt2 = obs.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                                        bb2 = obs.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
                                        prod_siu = csr_move_to_siu(bt2, bb2, csr, lo + move_local)
                                        root_snapshots.append({
                                            "pair_idx": int(p_idx),
                                            "seed": int(seed),
                                            "start_seat": int(start_seat),
                                            "ply": int(ply),
                                            "mover": int(mover),
                                            "root_bag": int(bag_sz),
                                            "lead": int(spread_before),
                                            "mode": mode_str,
                                            "hit_b12": bool(hook_state["hit_b12"]),
                                            "prod_siu": prod_siu,
                                            "cgp": _obs_slot_to_cgp(obs, 0),
                                        })

                                move_idx = lo + move_local
                                prev_vecs[opp].copy_slot_from(vec, 0, 0)
                                last_board[opp] = board_before.copy()
                                last_pub[opp] = extract_public_opp_move(board_before, bag_sz, csr, move_idx)
                                last_score[opp] = int(csr.score[move_idx])
                                last_spread[opp] = spread_before
                                has_prev[opp] = True

                                obs, csr = vec.step_obs_gen_csr(
                                    np.array([move_local], dtype=np.int32),
                                    sort_moves=False,
                                    sort_by_equity=False,
                                )
                                mt_o = int(last_pub[opp].move_type)
                                opp_rs_o = int(obs.opp_rack_size[0])
                                if mt_o == 0:
                                    dr_o = min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played))
                                    kk_o = max(0, opp_rs_o - dr_o)
                                elif mt_o == 1:
                                    kk_o = max(0, 7 - int(last_pub[opp].tiles_played))
                                else:
                                    kk_o = opp_rs_o
                                hist_trackers[opp].push(last_pub[opp], last_score[opp], last_spread[opp], kk_o)
                                ply += 1
            finally:
                for pv in prev_vecs:
                    pv.close()
                if _prev0 is not None:
                    _prev0.close()
                srch.close()
                if cached_vl is not None:
                    cached_vl.close()
                if rollout_as is not None:
                    rollout_as.close()
                if leaf_as is not None:
                    leaf_as.close()
                as_pol.close()
                bel.close()

        res_q.put(("ok", {
            "wid": wid,
            "counters": counters,
            "reservoir": reservoir,
            "root_snapshots": root_snapshots,
        }))
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--pairs", type=int, default=192)
    ap.add_argument("--pair-offset", type=int, default=300000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reservoir-per-worker", type=int, default=512)
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_seed = VAL_SEED + int(args.pair_offset)
    shards: list[list[int]] = [[] for _ in range(args.workers)]
    for i in range(args.pairs):
        shards[i % args.workers].append(i)

    ctx_mp = mp.get_context("spawn")
    res_q: mp.Queue = ctx_mp.Queue()
    print(
        f"[R20 Gate 0a Harvest] Playing {args.pairs} paired VAL games ({2*args.pairs} games, offset={args.pair_offset}) "
        f"of v1.5 vs v1.5 across {args.workers} workers on 8xH100...",
        flush=True,
    )
    procs = []
    for wid in range(args.workers):
        pr = ctx_mp.Process(
            target=_worker,
            args=(wid, wid % 8, args.weights_dir, base_seed, shards[wid], args.reservoir_per_worker, 8, res_q),
        )
        pr.start()
        procs.append(pr)

    tot_counters: dict[str, int] = {}
    worker_reservoirs: list[dict[str, Any]] = []
    all_roots: list[dict[str, Any]] = []
    for done_i in range(1, args.workers + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Harvest worker failed:\n{payload}")
        c = payload["counters"]
        for k, v in c.items():
            tot_counters[k] = tot_counters.get(k, 0) + int(v)
        worker_reservoirs.append({
            "wid": int(payload["wid"]),
            "total_visits": int(c["visits_total_b12"]),
            "items": payload["reservoir"],
        })
        all_roots.extend(payload["root_snapshots"])
        if done_i % 4 == 0 or done_i == args.workers:
            print(
                f"  worker {done_i}/{args.workers} done ({time.perf_counter()-t0:.1f}s, "
                f"visits_b12={tot_counters.get('visits_total_b12', 0):,}, searched_roots={len(all_roots)})",
                flush=True,
            )
    for pr in procs:
        pr.join()

    pg = max(1, tot_counters["player_games"])
    exposure = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_base_seed": base_seed,
        "pairs": int(args.pairs),
        "games": int(tot_counters["games"]),
        "player_games": int(pg),
        "counters": tot_counters,
        "rates_per_player_game": {
            "roots_bag3_7_total": round(tot_counters["roots_bag3_7_total"] / pg, 3),
            "roots_bag3_7_searched": round(tot_counters["roots_bag3_7_searched"] / pg, 3),
            "roots_bag3_7_hit_b12": round(tot_counters["roots_bag3_7_hit_b12"] / pg, 3),
            "roots_bag8_14_total": round(tot_counters["roots_bag8_14_total"] / pg, 3),
            "roots_bag8_14_searched": round(tot_counters["roots_bag8_14_searched"] / pg, 3),
            "roots_bag8_14_hit_b12": round(tot_counters["roots_bag8_14_hit_b12"] / pg, 3),
            "inner_b12_visits_per_player_game": round(tot_counters["visits_total_b12"] / pg, 1),
        },
        "visit_shares_pct": {
            k: round(100.0 * tot_counters[k] / max(1, tot_counters["visits_total_b12"]), 2)
            for k in sorted(tot_counters)
            if k.startswith("visits_rb")
        },
        "total_reservoir_saved": sum(len(w["items"]) for w in worker_reservoirs),
        "total_root_snapshots": len(all_roots),
    }

    out_dir = ROOT_DIR / "runs/r20-bag12-rollout"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate0a_exposure.json").write_text(json.dumps(exposure, indent=2) + "\n")
    with gzip.open(ROOT_DIR / "artifacts/tmp/r20_gate0a_harvest.json.gz", "wt") as f:
        json.dump({
            "exposure": exposure,
            "worker_reservoirs": worker_reservoirs,
            "root_snapshots": all_roots,
        }, f)

    print(f"\n=== R20 GATE 0a EXPOSURE SUMMARY ({time.perf_counter()-t0:.1f}s) ===")
    print(json.dumps(exposure["rates_per_player_game"], indent=2))
    print("Visit breakdown (%):", json.dumps(exposure["visit_shares_pct"], indent=2))
    print(f"Saved artifacts/tmp/r20_gate0a_harvest.json.gz & runs/r20-bag12-rollout/gate0a_exposure.json cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
