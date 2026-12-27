#!/usr/bin/env python3
"""Phase 0 — Frozen ZeroBerry Workload Trace & Baseline Telemetry.

Produces:
  1. `artifacts/tmp/r22_zb_trace.json.gz`:
       - `bag0_roots`: 256 real, UNFILTERED bag == 0 positions harvested from
         ZeroBerry Q11 self-play (seed >= 50_000_000): 128 immediate bag == 0
         entry turns + 128 mid/late endgame turns (1v1..6v6), with real
         `cur_lead = my_score - opp_score` and MAGPIE bud=256k reference truth.
       - `b1_families`: 100 real bag == 1 CandidateFamilies (K=8 AS10 cands, <=8 worlds).
       - `b2_families`: 100 real bag == 2 CandidateFamilies (K=8 AS10 cands, <=36 worlds).
  2. `artifacts/tmp/r22_bag0_roots.bin`:
       Compact binary dump of the 256 bag0_roots for Blood Phase 0 timing &
       line-state recurrence profiling.
  3. `runs/r22-blood-solver/phase0_profile.json`:
       - Stock MAGPIE (`mrl_vec_solve_endgame_v2`, fast WDL mode) baseline on all
         256 bag0_roots across bud in {500, 2000, 8000, 32000} (1T and 16T).
       - Sibling-world reply & refutation overlap on b1_families and b2_families
         (gates Phase 2 u64-masked superset movegen & refutation sharing!).
"""

from __future__ import annotations

import gzip
import json
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.policy import NeuralQPolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_BANK_PATH = REPO_ROOT / "artifacts/tmp/r21_val_confirm_bank.jsonl.gz"
Q_CKPT = REPO_ROOT / "artifacts/checkpoints/q_full/ckpt_best.pt"
TRACE_OUT = REPO_ROOT / "artifacts/tmp/r22_zb_trace.json.gz"
BIN_OUT = REPO_ROOT / "artifacts/tmp/r22_bag0_roots.bin"
PROFILE_OUT = REPO_ROOT / "runs/r22-blood-solver/phase0_profile.json"

HARVEST_SEED_BASE = 50_000_000


def obs_slot_to_cgp(obs, slot: int, opp_rack: np.ndarray) -> str:
    """Serialize a bag == 0 slot to standard CGP string."""
    bt = obs.board_tiles[slot]
    bb = obs.board_is_blank[slot]
    rows = []
    for r in range(15):
        s = []
        empty = 0
        for c in range(15):
            t = int(bt[r, c])
            if t == 0:
                empty += 1
            else:
                if empty > 0:
                    s.append(str(empty))
                    empty = 0
                ch = chr(ord("A") + t - 1)
                if int(bb[r, c]) != 0:
                    ch = ch.lower()
                s.append(ch)
        if empty > 0:
            s.append(str(empty))
        rows.append("".join(s))

    def fmt_rack(rk: np.ndarray) -> str:
        out = []
        if int(rk[0]) > 0:
            out.append("?" * int(rk[0]))
        for t in range(1, 27):
            cnt = int(rk[t])
            if cnt > 0:
                out.append(chr(ord("A") + t - 1) * cnt)
        return "".join(out)

    r1 = fmt_rack(obs.my_rack[slot])
    r2 = fmt_rack(opp_rack)
    my_s = int(obs.my_score[slot])
    opp_s = int(obs.opp_score[slot])
    cz = int(obs.consecutive_scoreless[slot])
    return f"{'/'.join(rows)} {r1}/{r2} {my_s}/{opp_s} {cz}"


def harvest_bag0_roots(ctx: GameContext, n_entry: int = 128, n_later: int = 128) -> list[dict]:
    """Play fresh disjoint Q11 self-play games (seed >= 50_000_000) to harvest
    unfiltered bag == 0 roots with real score margins."""
    print(f"Harvesting {n_entry} bag==0 entry roots + {n_later} later endgame roots via Q11 self-play...")
    q_pol = NeuralQPolicy.from_checkpoint(Q_CKPT, device="cuda:0", use_bf16=True, compile_model=False)

    B = 128
    vec = VecGameEnv(ctx, batch_size=B, num_threads=16, include_diagnostics=False)
    entry_roots: list[dict] = []
    later_roots: list[dict] = []
    seen_cgps: set[str] = set()

    batch_idx = 0
    while len(entry_roots) < n_entry or len(later_roots) < n_later:
        seeds = np.arange(HARVEST_SEED_BASE + batch_idx * B, HARVEST_SEED_BASE + (batch_idx + 1) * B, dtype=np.uint64)
        starts = np.zeros(B, dtype=np.int32)
        vec.reset_paired(seeds, starts)
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        captured_entry = np.zeros(B, dtype=np.bool_)
        captured_later = np.zeros(B, dtype=np.bool_)
        later_target_ply = np.array([2 + ((int(s) * 2654435761) % 6) for s in seeds], dtype=np.int32)
        b0_ply = np.zeros(B, dtype=np.int32)

        for _step in range(80):
            active = obs.game_over == 0
            if not np.any(active):
                break
            b0_active = active & (obs.bag_size == 0)
            if np.any(b0_active):
                for ei in np.flatnonzero(b0_active):
                    ei_i = int(ei)
                    b0_ply[ei_i] += 1
                    r1_cnt = int(obs.my_rack[ei_i].sum())
                    r2_cnt = int(obs.unseen_counts[ei_i].sum())
                    if r1_cnt == 0 or r2_cnt == 0:
                        continue
                    if (not captured_entry[ei_i]) and len(entry_roots) < n_entry:
                        cgp = obs_slot_to_cgp(obs, ei_i, obs.unseen_counts[ei_i])
                        if cgp not in seen_cgps:
                            seen_cgps.add(cgp)
                            entry_roots.append({
                                "seed": int(seeds[ei_i]),
                                "kind": "entry",
                                "b0_ply": int(b0_ply[ei_i]),
                                "turn": int(obs.turn_number[ei_i]),
                                "my_score": int(obs.my_score[ei_i]),
                                "opp_score": int(obs.opp_score[ei_i]),
                                "cur_lead": int(obs.my_score[ei_i]) - int(obs.opp_score[ei_i]),
                                "my_rack_cnt": r1_cnt,
                                "opp_rack_cnt": r2_cnt,
                                "has_blank": bool(obs.my_rack[ei_i, 0] > 0 or obs.unseen_counts[ei_i, 0] > 0),
                                "consec_zeros": int(obs.consecutive_scoreless[ei_i]),
                                "cgp": cgp,
                            })
                            captured_entry[ei_i] = True
                    elif (
                        (not captured_later[ei_i])
                        and b0_ply[ei_i] >= later_target_ply[ei_i]
                        and len(later_roots) < n_later
                    ):
                        cgp = obs_slot_to_cgp(obs, ei_i, obs.unseen_counts[ei_i])
                        if cgp not in seen_cgps:
                            seen_cgps.add(cgp)
                            later_roots.append({
                                "seed": int(seeds[ei_i]),
                                "kind": "later",
                                "b0_ply": int(b0_ply[ei_i]),
                                "turn": int(obs.turn_number[ei_i]),
                                "my_score": int(obs.my_score[ei_i]),
                                "opp_score": int(obs.opp_score[ei_i]),
                                "cur_lead": int(obs.my_score[ei_i]) - int(obs.opp_score[ei_i]),
                                "my_rack_cnt": r1_cnt,
                                "opp_rack_cnt": r2_cnt,
                                "has_blank": bool(obs.my_rack[ei_i, 0] > 0 or obs.unseen_counts[ei_i, 0] > 0),
                                "consec_zeros": int(obs.consecutive_scoreless[ei_i]),
                                "cgp": cgp,
                            })
                            captured_later[ei_i] = True

            # Step active slots with Q11 greedy
            acts = np.zeros(B, dtype=np.int32)
            active_idx = np.flatnonzero(active).astype(np.int32)
            q_acts = q_pol(obs, csr, active)
            acts[active_idx] = q_acts[active_idx]
            obs, csr = vec.step_obs_gen_csr(acts, sort_by_equity=False, sort_moves=False)
        batch_idx += 1
        print(f"  batch {batch_idx}: entry={len(entry_roots)}/{n_entry}, later={len(later_roots)}/{n_later}")

    vec.close()
    roots = entry_roots[:n_entry] + later_roots[:n_later]
    return roots


def wdl_sign(final_spread: int) -> int:
    if final_spread > 0:
        return 2  # WIN
    if final_spread == 0:
        return 1  # DRAW
    return 0      # LOSS


def eval_magpie_bag0(ctx: GameContext, roots: list[dict]) -> dict:
    """Compute MAGPIE reference truth (bud=256k) and benchmark fast WDL mode
    (mrl_vec_solve_endgame_v2) at bud in {500, 2000, 8000, 32000} for 1T and 16T."""
    n = len(roots)
    print(f"\nComputing MAGPIE bud=256k WDL reference on {n} bag0_roots (16T)...")
    vec = VecGameEnv(ctx, batch_size=n, num_threads=16, include_diagnostics=False)
    for i, r in enumerate(roots):
        vec.load_cgp(r["cgp"], slot=i)
    obs, _ = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    # Reference WDL at high budget (first_win=True, full word pruning, large TT)
    t0 = time.perf_counter()
    _, ref_delta, ref_depth, ref_stats = vec.solve_endgame(
        first_win=True,
        movegen_budget=256_000,
        soft_time_limit=0.0,
        hard_time_limit=0.0,
        return_stats=True,
    )
    dt_ref = time.perf_counter() - t0
    ref_exact = ref_stats["is_exact"].astype(bool)
    ref_mg = ref_stats["movegens_spent"].astype(np.int64)
    print(f"  MAGPIE bud=256k WDL ref: exact={int(ref_exact.sum())}/{n}, wall={dt_ref:.2f}s, mean_mg={ref_mg.mean():.1f}")

    for i, r in enumerate(roots):
        lead = int(r["cur_lead"])
        d = int(ref_delta[i])
        r["ref_magpie_256k_delta"] = d
        r["ref_magpie_256k_wdl"] = wdl_sign(lead + d)
        r["ref_magpie_256k_exact"] = bool(ref_exact[i])
        r["ref_magpie_256k_mg"] = int(ref_mg[i])

    # Write compact binary dump for Blood Phase 0 profiler:
    # Header: u64 n_pos
    # Per pos: board_tiles[225], board_is_blank[225], my_rack[27], opp_rack[27], consec_zeros(u8), pad[3], cur_lead(i32)
    BIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(BIN_OUT, "wb") as f:
        f.write(struct.pack("<Q", n))
        for i, r in enumerate(roots):
            f.write(obs.board_tiles[i].astype(np.uint8).tobytes())
            f.write(obs.board_is_blank[i].astype(np.uint8).tobytes())
            f.write(obs.my_rack[i].astype(np.uint8).tobytes())
            f.write(obs.unseen_counts[i].astype(np.uint8).tobytes())
            f.write(struct.pack("<B3xi", int(obs.consecutive_scoreless[i]), int(r["cur_lead"])))
    print(f"Wrote binary trace dump: {BIN_OUT} ({BIN_OUT.stat().st_size} bytes)")
    vec.close()

    # Benchmark Stock MAGPIE fast WDL mode (v2) at bud in {500, 2000, 8000, 32000}
    budgets = [500, 2000, 8000, 32000]
    magpie_bench: dict[str, dict] = {}
    for n_threads in (1, 16):
        vec_t = VecGameEnv(ctx, batch_size=n, num_threads=n_threads, include_diagnostics=False)
        for i, r in enumerate(roots):
            vec_t.load_cgp(r["cgp"], slot=i)
        vec_t.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

        for bud in budgets:
            # Measure per-position timings on 1T to get exact p50/p95/p99 latency distribution!
            if n_threads == 1:
                per_ms = np.zeros(n, dtype=np.float64)
                deltas = np.zeros(n, dtype=np.int32)
                exacts = np.zeros(n, dtype=np.bool_)
                mgs = np.zeros(n, dtype=np.int64)
                nodes = np.zeros(n, dtype=np.int64)
                mask = np.zeros(n, dtype=np.bool_)
                t_all0 = time.perf_counter()
                for i in range(n):
                    mask[:] = False
                    mask[i] = True
                    ts0 = time.perf_counter()
                    _, d_arr, _, st = vec_t.solve_endgame(
                        env_mask=mask,
                        first_win=True,
                        movegen_budget=bud,
                        soft_time_limit=0.0,
                        hard_time_limit=0.0,
                        first_win_fallback_moves=-1,
                        skip_word_pruning=True,
                        small_tt=True,
                        return_stats=True,
                    )
                    per_ms[i] = (time.perf_counter() - ts0) * 1000.0
                    deltas[i] = int(d_arr[i])
                    exacts[i] = bool(st["is_exact"][i])
                    mgs[i] = int(st["movegens_spent"][i])
                    nodes[i] = int(st["nodes_searched"][i])
                wall_ms = (time.perf_counter() - t_all0) * 1000.0
            else:
                t_all0 = time.perf_counter()
                _, deltas, _, st = vec_t.solve_endgame(
                    first_win=True,
                    movegen_budget=bud,
                    soft_time_limit=0.0,
                    hard_time_limit=0.0,
                    first_win_fallback_moves=-1,
                    skip_word_pruning=True,
                    small_tt=True,
                    return_stats=True,
                )
                wall_ms = (time.perf_counter() - t_all0) * 1000.0
                exacts = st["is_exact"].astype(bool)
                mgs = st["movegens_spent"].astype(np.int64)
                nodes = st["nodes_searched"].astype(np.int64)
                per_ms = None

            # WDL agreement against ref where ref is exact
            ref_mask = np.array([r["ref_magpie_256k_exact"] for r in roots], dtype=bool)
            wdl_pred = np.array([wdl_sign(int(roots[i]["cur_lead"]) + int(deltas[i])) for i in range(n)])
            wdl_ref = np.array([int(r["ref_magpie_256k_wdl"]) for r in roots])
            exact_both = exacts & ref_mask
            wdl_match_on_exact = int((wdl_pred[exact_both] == wdl_ref[exact_both]).sum())
            wdl_match_all_ref = int((wdl_pred[ref_mask] == wdl_ref[ref_mask]).sum())

            entry = {
                "threads": n_threads,
                "budget": bud,
                "wall_ms": round(wall_ms, 2),
                "mean_ms_per_pos": round(wall_ms / n, 4),
                "exact_count": int(exacts.sum()),
                "exact_pct": round(100.0 * exacts.mean(), 2),
                "entry_exact_pct": round(100.0 * exacts[:128].mean(), 2),
                "later_exact_pct": round(100.0 * exacts[128:].mean(), 2),
                "wdl_match_on_exact": f"{wdl_match_on_exact}/{int(exact_both.sum())}",
                "wdl_acc_all_ref_pct": round(100.0 * wdl_match_all_ref / max(1, int(ref_mask.sum())), 2),
                "total_movegens": int(mgs.sum()),
                "mean_movegens": round(float(mgs.mean()), 1),
                "p50_movegens": round(float(np.median(mgs)), 1),
                "p95_movegens": round(float(np.percentile(mgs, 95)), 1),
                "total_nodes": int(nodes.sum()),
                "mg_per_sec": round(float(mgs.sum()) / (wall_ms / 1000.0), 1),
            }
            if per_ms is not None:
                entry["p50_ms"] = round(float(np.median(per_ms)), 4)
                entry["p95_ms"] = round(float(np.percentile(per_ms, 95)), 4)
                entry["p99_ms"] = round(float(np.percentile(per_ms, 99)), 4)
                entry["max_ms"] = round(float(per_ms.max()), 4)
            key = f"magpie_v2_{n_threads}t_bud{bud}"
            magpie_bench[key] = entry
            print(
                f"  {key:24s}: exact={entry['exact_pct']:5.1f}% (entry={entry['entry_exact_pct']:5.1f}%, later={entry['later_exact_pct']:5.1f}%) "
                f"wall={wall_ms:7.1f}ms ({entry['mean_ms_per_pos']:.3f}ms/pos) "
                f"mg={entry['mean_movegens']:6.1f} (p50={entry['p50_movegens']:.0f}, p95={entry['p95_movegens']:.0f}) "
                f"mg/s={entry['mg_per_sec']:,.0f}"
            )
        vec_t.close()
    return magpie_bench


def extract_families_and_measure_overlap(ctx: GameContext, n_b1: int = 100, n_b2: int = 100, top_k: int = 8):
    """Load 100 bag==1 + 100 bag==2 families from r21_val_confirm_bank.jsonl.gz,
    keep top-K AS10 candidates per family, and measure exact sibling-world
    reply overlap & refutation overlap."""
    with gzip.open(VAL_BANK_PATH, "rt") as f:
        rows = [json.loads(line) for line in f]
    b1_raw = [r for r in rows if not r.get("skip", False) and r["bag"] == 1][:n_b1]
    b2_raw = [r for r in rows if not r.get("skip", False) and r["bag"] == 2][:n_b2]

    def trim_family(r: dict) -> dict:
        as10 = np.asarray(r["as10_wp"], dtype=np.float64)
        ord_idx = np.argsort(-as10, kind="stable")[:top_k]
        return {
            "sid": int(r["sid"]),
            "seed": int(r["seed"]),
            "bag": int(r["bag"]),
            "turn": int(r["turn"]),
            "cgp": r["cgp"],
            "cands": [int(r["cands"][i]) for i in ord_idx],
            "after_lead_us": [int(r["after_lead_us"][i]) for i in ord_idx],
            "as10_wp": [float(r["as10_wp"][i]) for i in ord_idx],
            "w_t0": [int(x) for x in r["w_t0"]],
            "w_t1": [int(x) for x in r["w_t1"]],
            "w_probs": [float(x) for x in r["w_probs"]],
            "exact_delta_opp": [[int(v) for v in r["exact_delta_opp"][i]] for i in ord_idx],
        }

    b1_fams = [trim_family(r) for r in b1_raw]
    b2_fams = [trim_family(r) for r in b2_raw]

    # Measure sibling-world reply overlap on 25 b1 + 25 b2 families (all K=8 cands x all W worlds!)
    print("\nMeasuring sibling-world reply & refutation overlap on b1/b2 families...")
    overlap_stats = {}
    vec1 = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    for label, fams in (("b1", b1_fams[:30]), ("b2", b2_fams[:30])):
        tot_worlds_sum = 0
        tot_per_world_moves = 0
        tot_unique_moves = 0
        # For refutation overlap: check in how many worlds the best scoring reply (or high-scoring reply)
        # exists across sibling worlds, AND check WDL loss-correlation across sibling worlds!
        cand_loss_world_fracs = []
        cand_win_world_fracs = []
        top_reply_world_cov = []
        top3_reply_world_cov = []

        for fam in fams:
            vec1.load_cgp(fam["cgp"], slot=0)
            obs0, csr0 = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            unseen_root = obs0.unseen_counts[0].copy()
            bt_root = obs0.board_tiles[0].copy()
            bb_root = obs0.board_is_blank[0].copy()
            bag = fam["bag"]
            W = len(fam["w_probs"])

            for ci, move_idx in enumerate(fam["cands"]):
                # Record ground-truth WDL distribution across worlds for this candidate
                lead_us = fam["after_lead_us"][ci]
                deltas_opp = fam["exact_delta_opp"][ci]
                n_loss = sum(1 for d in deltas_opp if lead_us - d < 0)
                n_win = sum(1 for d in deltas_opp if lead_us - d > 0)
                cand_loss_world_fracs.append(n_loss / W)
                cand_win_world_fracs.append(n_win / W)

                # Step root to post-move board (only need first 2 cands per fam for fast exact movegen overlap)
                if ci >= 2:
                    continue
                vec1.load_cgp(fam["cgp"], slot=0)
                obs_pre, csr_pre = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                my_leave = csr_pre.leave_counts[move_idx].copy()
                obs_a, _ = vec1.step_obs_gen_csr(np.array([move_idx], dtype=np.int32), sort_by_equity=False, sort_moves=False)
                post_bt = obs_a.board_tiles[0].copy()
                post_bb = obs_a.board_is_blank[0].copy()
                # Serialize post board
                b_rows = []
                for rr in range(15):
                    s = []
                    empty = 0
                    for cc in range(15):
                        t = int(post_bt[rr, cc])
                        if t == 0:
                            empty += 1
                        else:
                            if empty > 0:
                                s.append(str(empty))
                                empty = 0
                            ch = chr(ord("A") + t - 1)
                            if int(post_bb[rr, cc]) != 0:
                                ch = ch.lower()
                            s.append(ch)
                    if empty > 0:
                        s.append(str(empty))
                    b_rows.append("".join(s))
                board_str = "/".join(b_rows)

                move_to_worlds: dict[tuple, int] = defaultdict(int)
                move_to_score: dict[tuple, int] = {}
                per_world_cnt = 0
                for w in range(W):
                    opp_rk = unseen_root.copy()
                    our_rk = my_leave.copy()
                    t0 = fam["w_t0"][w]
                    opp_rk[t0] -= 1
                    our_rk[t0] += 1
                    if bag == 2:
                        t1 = fam["w_t1"][w]
                        opp_rk[t1] -= 1
                        our_rk[t1] += 1
                    rk_opp_s = ("?" * int(opp_rk[0])) + "".join(
                        chr(ord("A") + t - 1) * int(opp_rk[t]) for t in range(1, 27) if int(opp_rk[t]) > 0
                    )
                    rk_our_s = ("?" * int(our_rk[0])) + "".join(
                        chr(ord("A") + t - 1) * int(our_rk[t]) for t in range(1, 27) if int(our_rk[t]) > 0
                    )
                    cgp_w = f"{board_str} {rk_opp_s}/{rk_our_s} 0/0 0"
                    vec1.load_cgp(cgp_w, slot=0)
                    _, csr_w = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    n_m = int(csr_w.total_moves)
                    per_world_cnt += n_m
                    for mi in range(n_m):
                        sig = (
                            int(csr_w.move_type[mi]),
                            int(csr_w.row[mi]),
                            int(csr_w.col[mi]),
                            int(csr_w.dir[mi]),
                            int(csr_w.tiles_length[mi]),
                            bytes(csr_w.tiles[mi, : int(csr_w.tiles_length[mi])]),
                            bytes(csr_w.tile_is_blank[mi, : int(csr_w.tiles_length[mi])]),
                        )
                        move_to_worlds[sig] += 1
                        move_to_score[sig] = int(csr_w.score[mi])

                tot_worlds_sum += W
                tot_per_world_moves += per_world_cnt
                tot_unique_moves += len(move_to_worlds)
                # Top-scoring move world coverage
                by_score = sorted(move_to_score.items(), key=lambda kv: -kv[1])
                if by_score:
                    top_reply_world_cov.append(move_to_worlds[by_score[0][0]] / W)
                    top3_reply_world_cov.append(
                        float(np.mean([move_to_worlds[k] / W for k, _ in by_score[:3]]))
                    )

        avg_W = tot_worlds_sum / max(1, len(fams) * 2)
        sharing_factor = tot_per_world_moves / max(1, tot_unique_moves)
        # Fraction of candidates that are unanimous loss (all worlds loss) or unanimous win
        unanimous_loss = sum(1 for x in cand_loss_world_fracs if x == 1.0) / max(1, len(cand_loss_world_fracs))
        unanimous_win = sum(1 for x in cand_win_world_fracs if x == 1.0) / max(1, len(cand_win_world_fracs))
        mixed_cand = 1.0 - unanimous_loss - unanimous_win
        overlap_stats[label] = {
            "families_sampled": len(fams),
            "avg_worlds": round(avg_W, 2),
            "total_per_world_moves": tot_per_world_moves,
            "total_unique_moves": tot_unique_moves,
            "move_sharing_factor": round(sharing_factor, 2),
            "top1_reply_world_coverage_pct": round(100.0 * float(np.mean(top_reply_world_cov)), 2),
            "top3_reply_world_coverage_pct": round(100.0 * float(np.mean(top3_reply_world_cov)), 2),
            "cand_unanimous_loss_pct": round(100.0 * unanimous_loss, 2),
            "cand_unanimous_win_pct": round(100.0 * unanimous_win, 2),
            "cand_mixed_wdl_pct": round(100.0 * mixed_cand, 2),
        }
        print(
            f"  {label}: avg_W={avg_W:.1f}, per_world_moves={tot_per_world_moves:,}, unique_moves={tot_unique_moves:,} "
            f"-> sharing_factor={sharing_factor:.2f}x! "
            f"top1_reply_cov={overlap_stats[label]['top1_reply_world_coverage_pct']:.1f}%, "
            f"unanimous_loss={overlap_stats[label]['cand_unanimous_loss_pct']:.1f}%, "
            f"unanimous_win={overlap_stats[label]['cand_unanimous_win_pct']:.1f}%, "
            f"mixed={overlap_stats[label]['cand_mixed_wdl_pct']:.1f}%"
        )
    vec1.close()
    return b1_fams, b2_fams, overlap_stats


def main() -> int:
    ctx = GameContext()
    roots = harvest_bag0_roots(ctx, n_entry=128, n_later=128)
    magpie_bench = eval_magpie_bag0(ctx, roots)
    b1_fams, b2_fams, overlap_stats = extract_families_and_measure_overlap(ctx, n_b1=100, n_b2=100, top_k=8)
    ctx.close()

    trace = {
        "harvest_seed_base": HARVEST_SEED_BASE,
        "bag0_roots": roots,
        "b1_families": b1_fams,
        "b2_families": b2_fams,
    }
    TRACE_OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(TRACE_OUT, "wt") as f:
        json.dump(trace, f)
    print(f"\nSaved frozen ZeroBerry workload trace to {TRACE_OUT} ({TRACE_OUT.stat().st_size / 1024:.1f} KiB)")

    summary = {
        "bag0_summary": {
            "n_total": len(roots),
            "n_entry": sum(1 for r in roots if r["kind"] == "entry"),
            "n_later": sum(1 for r in roots if r["kind"] == "later"),
            "lead_abs_p50": float(np.median([abs(r["cur_lead"]) for r in roots])),
            "lead_abs_p95": float(np.percentile([abs(r["cur_lead"]) for r in roots], 95)),
            "has_blank_count": sum(1 for r in roots if r["has_blank"]),
            "ref_256k_exact_count": sum(1 for r in roots if r["ref_magpie_256k_exact"]),
            "ref_256k_wins": sum(1 for r in roots if r["ref_magpie_256k_exact"] and r["ref_magpie_256k_wdl"] == 2),
            "ref_256k_draws": sum(1 for r in roots if r["ref_magpie_256k_exact"] and r["ref_magpie_256k_wdl"] == 1),
            "ref_256k_losses": sum(1 for r in roots if r["ref_magpie_256k_exact"] and r["ref_magpie_256k_wdl"] == 0),
        },
        "magpie_v2_baseline": magpie_bench,
        "sibling_world_overlap": overlap_stats,
    }
    PROFILE_OUT.parent.mkdir(parents=True, exist_ok=True)
    PROFILE_OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved Phase 0 profile summary to {PROFILE_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
