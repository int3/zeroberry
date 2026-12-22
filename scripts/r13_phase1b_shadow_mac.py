#!/usr/bin/env python3
"""Rung 13 Phase 1B (Stage 1 — CPU-only): Shadow `bestbot-infer` moves + 512-pair first-divergence extraction.

Given `artifacts/r13/phase1a_traces.jsonl` (512 fresh VAL pairs of Zeroberry v1.2 vs bestbot-infer):
  1. Extracts the zero-cost **first-divergence natural experiment** across ALL 512 pairs:
     the first ply where Game 0 (ZB=seat0) and Game 1 (Macondo=seat0) choose different moves on the
     exact same deal/board/rack/history!
  2. Performs exact pre-registered **three-arm case-control sampling**:
       - ALL `0-2` pairs
       - ALL `2-0` pairs
       - `split_n` (default 64) deterministic random `split` pairs (seeded RNG)
     computing exact inverse-probability population weights `w_arm = N_arm_pop / N_arm_sampled`.
  3. Queries uncapped `MacondoZig bestbot-infer` (`inferbudget=200`, stateless `position cgp ... lm ...`)
     on EVERY ZeroBerry turn (`mover == 0`) across the sampled arms to obtain the exact shadow move
     `a_MAC` on the identical public state (0 GPU-h!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from zeroberry.macondo_bridge import MacondoBotSpec, MacondoSIUClient


def _derived_seed(tag: str, seed: int, start_seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{start_seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _extract_first_divergence(pair: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first ply where Game 0 and Game 1 diverge on identical full state."""
    g0, g1 = pair["games"][0], pair["games"][1]
    t0, t1 = g0["turns"], g1["turns"]
    n = min(len(t0), len(t1))
    for ply in range(n):
        a0, a1 = t0[ply], t1[ply]
        # Sanity check: identical public state before divergence
        if a0["bag_before"] != a1["bag_before"] or a0["rack_before"] != a1["rack_before"]:
            break
        if a0["siu_move"] != a1["siu_move"]:
            # Even ply: start_seat=0 -> ZB moved in g0, Macondo moved in g1
            # Odd ply:  start_seat=0 -> Macondo moved in g0, ZB moved in g1
            if a0["mover"] == 0 and a1["mover"] == 1:
                zb_t, mac_t, zb_g = a0, a1, 0
            elif a0["mover"] == 1 and a1["mover"] == 0:
                zb_t, mac_t, zb_g = a1, a0, 1
            else:
                return None
            return {
                "pair_idx": int(pair["pair_idx"]),
                "seed": int(pair["seed"]),
                "arm": str(pair["arm"]),
                "pair_win": float(pair["pair_win"]),
                "pair_spread": float(pair["pair_spread"]),
                "ply": int(ply),
                "zb_game_idx": int(zb_g),
                "zb_start_seat": int(pair["games"][zb_g]["start_seat"]),
                "bag_before": int(zb_t["bag_before"]),
                "my_score": int(zb_t["my_score"]),
                "opp_score": int(zb_t["opp_score"]),
                "zb_siu": str(zb_t["siu_move"]),
                "mac_siu": str(mac_t["siu_move"]),
                "zb_score": int(zb_t["score"]),
                "mac_score": int(mac_t["score"]),
                "zb_mode": str(zb_t.get("zb_mode", "")),
                "zb_stage1_cands": zb_t.get("zb_stage1_cands"),
                "zb_searched_cands": zb_t.get("zb_searched_cands"),
            }
    return None


def _worker_shadow(
    wid: int,
    spec_dict: dict[str, Any],
    macondo_dir: str,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    spec = MacondoBotSpec(**spec_dict)
    try:
        with MacondoSIUClient(spec, macondo_dir=macondo_dir) as mac:
            mac.warmup()
            while True:
                item = task_q.get()
                if item is None:
                    break
                pair_idx = int(item["pair_idx"])
                seed = int(item["seed"])
                out_turns: dict[str, dict[str, Any]] = {}
                for g_idx, g in enumerate(item["games"]):
                    start_seat = int(g["start_seat"])
                    for t in g["turns"]:
                        if int(t["mover"]) != 0:
                            continue
                        ply = int(t["ply"])
                        # Stateless query on exact public CGP ZeroBerry saw
                        mac.new_game()
                        spread_now = int(t["my_score"]) - int(t["opp_score"])
                        bag_sz = int(t["bag_before"])
                        # Opponent of mover=0 is seat 1 -> turns_since_bingo[1]
                        opp_tsb = int(t["turns_since_bingo_before"][1])
                        sim_seed = _derived_seed("r13_mac_shadow", seed, start_seat, ply)
                        siu_mv, dt_ms = mac.choose_move(
                            str(t["cgp_before"]),
                            spread_now=spread_now,
                            bag_size=bag_sz,
                            opp_turns_since_bingo=opp_tsb,
                            sim_seed=sim_seed,
                        )
                        key = f"{g_idx}:{ply}"
                        out_turns[key] = {
                            "mac_shadow_siu": str(siu_mv),
                            "mac_shadow_ms": round(float(dt_ms), 2),
                            "mac_shadow_diag": dict(mac.last_turn_diag),
                            "agrees_exact_str": (str(siu_mv) == str(t["siu_move"])),
                        }
                res_q.put(
                    {
                        "kind": "pair",
                        "pair_idx": pair_idx,
                        "seed": seed,
                        "arm": item["arm"],
                        "shadow_zb_turns": out_turns,
                    }
                )
            res_q.put({"kind": "done", "wid": wid, "diag": dict(mac.diag)})
    except BaseException:
        import traceback

        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Rung 13 Phase 1B Stage 1: Shadow bestbot-infer on sampled arms.")
    p.add_argument("--traces", required=True, help="Path to Phase 1A traces JSONL.")
    p.add_argument("--out-shadow", required=True, help="Output JSONL for sampled pairs with Macondo shadow moves.")
    p.add_argument("--out-meta", required=True, help="Output JSON with arm counts, weights, and 512-pair first-divergence table.")
    p.add_argument("--split-n", type=int, default=64, help="Number of random split pairs to sample (default: 64).")
    p.add_argument("--sample-seed", type=int, default=13013)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--macondo-threads", type=int, default=3)
    p.add_argument("--macondo-infer-budget", type=int, default=200)
    p.add_argument("--macondo-dir", default="artifacts/external/macondo")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.perf_counter()
    pairs: list[dict[str, Any]] = []
    with open(args.traces, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                pairs.append(json.loads(ln))
    pairs.sort(key=lambda r: int(r["pair_idx"]))
    n_total = len(pairs)

    by_arm: dict[str, list[dict[str, Any]]] = {"0-2": [], "2-0": [], "split": []}
    first_divs: list[dict[str, Any]] = []
    for p in pairs:
        by_arm[str(p["arm"])].append(p)
        fd = _extract_first_divergence(p)
        if fd is not None:
            first_divs.append(fd)

    rng = np.random.default_rng(int(args.sample_seed))
    split_pop = by_arm["split"]
    n_split_take = min(int(args.split_n), len(split_pop))
    split_idxs = sorted(rng.choice(len(split_pop), size=n_split_take, replace=False).tolist()) if n_split_take > 0 else []
    sampled_split = [split_pop[i] for i in split_idxs]

    sampled_pairs = by_arm["0-2"] + by_arm["2-0"] + sampled_split
    sampled_pairs.sort(key=lambda r: int(r["pair_idx"]))

    arm_weights = {
        "0-2": 1.0 if len(by_arm["0-2"]) > 0 else 0.0,
        "2-0": 1.0 if len(by_arm["2-0"]) > 0 else 0.0,
        "split": (float(len(split_pop)) / float(n_split_take)) if n_split_take > 0 else 0.0,
    }
    print(
        f"[Phase 1B-S1] Loaded {n_total} pairs: 0-2={len(by_arm['0-2'])}, 2-0={len(by_arm['2-0'])}, "
        f"split={len(split_pop)} -> sampling {len(sampled_pairs)} pairs (split_n={n_split_take}, w_split={arm_weights['split']:.3f}); "
        f"first_divergences={len(first_divs)}",
        flush=True,
    )

    spec = MacondoBotSpec(
        kind="auto",
        sim_candidates=100,
        sim_cap=1000,
        sim_bestcap=10000,
        movetime_ms=0,
        infer_budget=int(args.macondo_infer_budget),
        infer_time_ms=0,
        threads=int(args.macondo_threads),
    )

    n_workers = min(int(args.workers), max(1, len(sampled_pairs)))
    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for p in sampled_pairs:
        task_q.put(p)
    for _ in range(n_workers):
        task_q.put(None)

    procs = [
        ctx_mp.Process(target=_worker_shadow, args=(w, spec.__dict__, args.macondo_dir, task_q, res_q))
        for w in range(n_workers)
    ]
    for pr in procs:
        pr.start()

    out_shadow_p = Path(args.out_shadow)
    out_shadow_p.parent.mkdir(parents=True, exist_ok=True)
    done_w = 0
    done_pairs = 0
    total_zb_turns = 0
    exact_agree = 0
    infer_trunc = 0
    with out_shadow_p.open("w", encoding="utf-8") as fout:
        while done_w < n_workers:
            msg = res_q.get()
            if msg["kind"] == "error":
                for pr in procs:
                    if pr.is_alive():
                        pr.terminate()
                raise RuntimeError(f"Worker {msg['wid']} failed:\n{msg['error']}")
            if msg["kind"] == "done":
                done_w += 1
                infer_trunc += int(msg["diag"].get("infer_movetime_trunc", 0))
            else:
                done_pairs += 1
                sh = msg["shadow_zb_turns"]
                total_zb_turns += len(sh)
                exact_agree += sum(1 for v in sh.values() if v["agrees_exact_str"])
                fout.write(json.dumps(msg) + "\n")
                fout.flush()
                if done_pairs % 16 == 0 or done_pairs == len(sampled_pairs):
                    el = time.perf_counter() - t0
                    print(
                        f"  [{done_pairs}/{len(sampled_pairs)} pairs | {el:.1f}s] "
                        f"zb_turns={total_zb_turns}, raw_str_agree={exact_agree}/{max(total_zb_turns,1)} "
                        f"({100.0*exact_agree/max(total_zb_turns,1):.1f}%)",
                        flush=True,
                    )

    for pr in procs:
        pr.join()

    meta = {
        "traces_path": str(args.traces),
        "n_total_pairs": n_total,
        "arm_counts_pop": {k: len(v) for k, v in by_arm.items()},
        "arm_counts_sampled": {
            "0-2": len(by_arm["0-2"]),
            "2-0": len(by_arm["2-0"]),
            "split": n_split_take,
        },
        "arm_weights": arm_weights,
        "sampled_pair_indices": [int(p["pair_idx"]) for p in sampled_pairs],
        "shadow_zb_turns": total_zb_turns,
        "shadow_raw_str_agree": exact_agree,
        "shadow_infer_movetime_trunc": infer_trunc,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "first_divergences": first_divs,
    }
    out_meta_p = Path(args.out_meta)
    out_meta_p.parent.mkdir(parents=True, exist_ok=True)
    out_meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[Phase 1B-S1] DONE in {meta['elapsed_sec']:.1f}s -> {out_shadow_p} & {out_meta_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
