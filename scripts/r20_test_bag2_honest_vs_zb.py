#!/usr/bin/env python3
"""Fast Zeroberry-vs-Zeroberry paired validation of `bag2_honest_1tile=True` vs `False`.

Plays `N` fresh disjoint live `bag == 2` roots (`seed >= 27_000_000`) with exact production `v1.5`
(`M=28, eg_budget=32k, nt=6`). On EVERY root where `bag2_honest_1tile=True` picks a different move
than `bag2_honest_1tile=False`, adjudicates BOTH moves by playing out EVERY exact ordered bag pair
`(t0, t1)` to terminal with **real live Zeroberry `v1.5` playing BOTH sides** (specifically:
exact `_solve_bag1_exact` with `M=48, bud=32k` on any `bag == 1` reply, and exact `bag == 0`
alpha-beta `bud=64k` to terminal!). Zero Monte-Carlo sampling noise, zero Macondo overhead!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue as _queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import (  # noqa: E402
    OnlineASSearchPolicy,
    SearchConfig,
    _compute_bag2_ordered_probs,
    _obs_slot_to_public_cgp,
)


def _harvest_worker(wid: int, gpu_id: int, weights_dir: str, seed_start: int, n_games: int, out_q: mp.Queue) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = f"cuda:{gpu_id}"
        rel = load_release_defaults(weights_dir, preset="search")
        with GameContext() as ctx:
            q11 = NeuralQPolicy.from_checkpoint(rel["agent"], device=dev, use_bf16=True, compile_model=False)
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=rel["rollout_as_checkpoint"],
                top_k=4, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            B = 16
            found = []
            with VecGameEnv(ctx, batch_size=B, num_threads=2, include_diagnostics=False) as vec:
                for blk in range(0, n_games, B):
                    nb = min(B, n_games - blk)
                    seeds = np.array([seed_start + blk + i for i in range(nb)] + [seed_start] * (B - nb), dtype=np.uint64)
                    vec.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                    active = np.zeros((B,), dtype=bool); active[:nb] = True
                    seen = np.zeros((B,), dtype=bool)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False, env_mask=active)
                    for _ in range(70):
                        live = active & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        for sl in np.flatnonzero(live & (~seen) & (obs.bag_size == 2)):
                            sli = int(sl)
                            if int(csr.move_offsets[sli + 1] - csr.move_offsets[sli]) >= 2:
                                found.append({"seed": int(seeds[sli]), "turn": int(obs.turn_number[sli]), "cgp": _obs_slot_to_public_cgp(obs, sli)})
                                seen[sli] = True
                        e_as, l_as, _, _, nc_as = as4.score_top_k(obs, csr, live, top_k=4, fast_single=True, proposal_policy=q11, use_coarse_filter=False)
                        acts = np.zeros((B,), dtype=np.int32)
                        for ri, ei in enumerate(e_as):
                            acts[int(ei)] = int(l_as[ri, 0]) if int(nc_as[ri]) > 0 else 0
                        obs, csr = vec.step_obs_gen_csr(acts, Policy.NONE, env_mask=live, sort_by_equity=False, sort_moves=False)
            as4.close()
        out_q.put(("ok", found))
    except Exception:
        import traceback
        out_q.put(("err", traceback.format_exc()))


def _adjudicate_vs_live_v15(
    ctx: GameContext,
    srch_adj: OnlineASSearchPolicy,
    fork_vec: VecGameEnv,
    parent_vec: VecGameEnv,
    obs0: Any,
    csr0: Any,
    mv_idx: int,
) -> float:
    """Exact expected WP of move `mv_idx` at bag==2 against REAL LIVE Zeroberry v1.5 (exact bag==1 M=48 + exact bag==0)."""
    root_mover = int(obs0.player_on_turn[0])
    lo0 = int(csr0.move_offsets[0])
    is_emp = (int(csr0.move_type[lo0 + mv_idx]) == 0) and (int(csr0.tiles_played[lo0 + mv_idx]) >= 2)
    u_letters, p_ord = _compute_bag2_ordered_probs(obs0.unseen_counts[0], opp_posterior=None)
    U = int(u_letters.size)
    t0_l, t1_l, pw_l = [], [], []
    if is_emp:
        for a in range(U):
            for b in range(a, U):
                pu = float(p_ord[a, b]) if a == b else float(p_ord[a, b] + p_ord[b, a])
                if pu > 0.0:
                    t0_l.append(int(u_letters[a])); t1_l.append(int(u_letters[b])); pw_l.append(pu)
    else:
        for a in range(U):
            for b in range(U):
                pab = float(p_ord[a, b])
                if pab > 0.0:
                    t0_l.append(int(u_letters[a])); t1_l.append(int(u_letters[b])); pw_l.append(pab)
    nw = len(pw_l)
    if is_emp:
        S = srch_adj.sim_batch_size
        src = np.full((S,), -1, dtype=np.int32); src[:nw] = 0
        cnd = np.zeros((S,), dtype=np.int32); cnd[:nw] = int(mv_idx)
        t0a = np.zeros((S,), dtype=np.uint8); t0a[:nw] = np.asarray(t0_l, dtype=np.uint8)
        t1a = np.zeros((S,), dtype=np.uint8); t1a[:nw] = np.asarray(t1_l, dtype=np.uint8)
        obs_c, csr_c = srch_adj._sim_vec.fork_bag2_exact_csr(
            parent_vec, src, cnd, t0a, t1a, sort_by_equity=False, sort_moves=False
        )

        def _term_wp_fn(tm, oa):
            s0, s1 = srch_adj._sim_vec.get_scores()
            ti = np.flatnonzero(tm)
            ms = s0[ti] if root_mover == 0 else s1[ti]
            os_ = s1[ti] if root_mover == 0 else s0[ti]
            oa[ti] = ((ms - os_) > 0).astype(np.float64) + 0.5 * ((ms - os_) == 0).astype(np.float64)

        wp_arr = np.zeros((nw,), dtype=np.float64)
        act = np.zeros((S,), dtype=bool); act[:nw] = True
        term = act & (obs_c.game_over == 1)
        _term_wp_fn(term, wp_arr)
        live = act & (obs_c.game_over == 0)
        if np.any(live):
            srch_adj._run_late_playout_loop(
                obs_cur=obs_c, csr_cur=csr_c, live_cur=live, wp_chunk=wp_arr,
                root_mover=root_mover, bag_ref=2, run_eg=True,
                eg_soft_sec=0.0, eg_hard_sec=0.0, eg_movegen_budget=64000,
                allow_late_as=True, eff_leaf_mode="", term_wp_fn=_term_wp_fn, stats_bag=0,
                no_trunc_fw_override=False, retry_eg_override=True,
            )
        return float(np.dot(np.asarray(pw_l, dtype=np.float64), wp_arr))

    # Non-emptying move: use isolated `fork_vec` so `srch_adj.choose_move` NEVER clobbers forked worlds!
    Sf = fork_vec.batch_size
    assert nw <= Sf, f"nw={nw} > fork_vec batch_size={Sf}"
    src = np.full((Sf,), -1, dtype=np.int32); src[:nw] = 0
    cnd = np.zeros((Sf,), dtype=np.int32); cnd[:nw] = int(mv_idx)
    t0a = np.zeros((Sf,), dtype=np.uint8); t0a[:nw] = np.asarray(t0_l, dtype=np.uint8)
    t1a = np.zeros((Sf,), dtype=np.uint8); t1a[:nw] = np.asarray(t1_l, dtype=np.uint8)
    obs_c, _ = fork_vec.fork_bag2_exact_csr(
        parent_vec, src, cnd, t0a, t1a, sort_by_equity=False, sort_moves=False
    )
    wp_arr = np.zeros((nw,), dtype=np.float64)
    s0_f, s1_f = fork_vec.get_scores()
    for wi in range(nw):
        if int(obs_c.game_over[wi]) != 0:
            ms = int(s0_f[wi] if root_mover == 0 else s1_f[wi])
            os_ = int(s1_f[wi] if root_mover == 0 else s0_f[wi])
            wp_arr[wi] = 1.0 if ms > os_ else (0.5 if ms == os_ else 0.0)
    live_idx = [wi for wi in range(nw) if int(obs_c.game_over[wi]) == 0]
    if live_idx:
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v_one:
            pub_cache: dict[tuple[str, int], int] = {}
            for wii in live_idx:
                v_one.copy_slot_from(fork_vec, 0, wii)
                obs_w, csr_w = v_one.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                for _ply in range(24):
                    if int(obs_w.game_over[0]) != 0:
                        break
                    if int(obs_w.bag_size[0]) == 0:
                        bi, sp, _, st = v_one.solve_endgame(
                            env_mask=np.array([1], dtype=np.uint8), plies=0, movegen_budget=64000, first_win=True, return_stats=True
                        )
                        if int(bi[0]) >= 0 and bool(st["is_exact"][0]):
                            mover = int(obs_w.player_on_turn[0])
                            lead_m = int(obs_w.my_score[0]) - int(obs_w.opp_score[0])
                            fin_m = lead_m + int(sp[0])
                            rsp = fin_m if mover == root_mover else -fin_m
                            wp_arr[wii] = 1.0 if rsp > 0 else (0.5 if rsp == 0 else 0.0)
                            break
                        mv_w = int(bi[0]) if int(bi[0]) >= 0 else 0
                    else:
                        ckey = (_obs_slot_to_public_cgp(obs_w, 0), int(obs_w.turn_number[0]))
                        if ckey in pub_cache:
                            mv_w = pub_cache[ckey]
                        else:
                            mv_w = int(srch_adj.choose_move(v_one, obs_w, csr_w, det_seed=50000 + wii))
                            pub_cache[ckey] = mv_w
                    obs_w, csr_w = v_one.step_obs_gen_csr(
                        np.array([mv_w], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False
                    )
                if int(obs_w.game_over[0]) != 0:
                    s0, s1 = v_one.get_scores()
                    ms = int(s0[0] if root_mover == 0 else s1[0])
                    os_ = int(s1[0] if root_mover == 0 else s0[0])
                    wp_arr[wii] = 1.0 if ms > os_ else (0.5 if ms == os_ else 0.0)
    return float(np.dot(np.asarray(pw_l, dtype=np.float64), wp_arr))


def _eval_worker(gpu_id: int, weights_dir: str, task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    dev = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    try:
        rel = load_release_defaults(weights_dir, preset="search")
        with GameContext() as ctx:
            q_pol = NeuralQPolicy.from_checkpoint(
                rel["agent"], device=dev, use_bf16=True, compile_model=False,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as10 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=int(rel["as_top_k"]), device=dev, use_bf16=True,
                rank_mode=str(rel["rank_mode"]), hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=2,
            )
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
                device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            base_kw = dict(
                prop_k=int(rel["as_top_k"]), search_m=int(rel["search_m"]),
                worlds_r1=int(rel["search_r1"]), halve_m2=int(rel["search_halve_m2"]), worlds_r2=int(rel["search_r2"]),
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1",
                leaf_fast_single=True, rollout_as_min_bag=int(rel["search_rollout_as_min_bag"]),
                opp_as_k=int(rel["search_opp_as_k"]), late_bag_thresh=int(rel["search_late_bag"]),
                late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
                late_peg_v2=bool(rel["search_late_peg_v2"]), late_peg_all_legal=bool(rel["search_late_peg_all_legal"]),
                late_peg_prop_k=int(rel["search_late_peg_prop_k"]),
                late_search_m=int(rel["search_late_search_m"]), late_halve_m2=int(rel["search_late_halve_m2"]),
                late_worlds_cap=int(rel["search_late_worlds_cap"]), late_worlds_r2=int(rel["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]), late_prior_tau_wp=float(rel["search_late_tau_wp"]),
                prior_tau_wp=float(rel["search_tau_wp"]), calibrated_tau=tuple(rel["search_calibrated_tau"]),
                use_endgame_solver=True, eg_plies=int(rel["eg_plies"]), eg_movegen_budget=int(rel["eg_movegen_budget"]),
                eg_close_fw_margin=int(rel["eg_close_fw_margin"]), eg_close_fw_exact_only=bool(rel["eg_close_fw_exact_only"]),
                late_eg_solve=True, late_eg_max_bag=int(rel["search_late_eg_max_bag"]),
                late_eg_movegen_budget=int(rel["search_late_eg_movegen_budget"]),
                late_s1_eg_movegen_budget=int(rel["search_late_s1_eg_movegen_budget"]),
                late_s1_eg_retry=bool(rel["search_late_s1_eg_retry"]),
                late_eg_retry=bool(rel["search_late_eg_retry"]), late_eg_no_trunc_fw=bool(rel["search_late_eg_no_trunc_fw"]),
                bag12_eg_no_trunc_fw=bool(rel["search_bag12_eg_no_trunc_fw"]),
                use_exact_bag1=True, bag1_m=int(rel["search_bag1_m"]), bag1_eg_movegen_budget=int(rel["search_bag1_eg_movegen_budget"]),
                use_exact_bag2=True, bag2_m=int(rel["search_bag2_m"]), bag2_eg_movegen_budget=int(rel["search_bag2_eg_movegen_budget"]),
                bag12_branch_and_bound=True, bag12_interval_bnb=False, bag12_no_decided_skip=True,
                num_threads=6, seed=20261227 + gpu_id * 101,
            )
            s_off = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**base_kw, bag2_honest_1tile=False))
            s_on = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**base_kw, bag2_honest_1tile=True, bag2_honest_opp_k=8, bag2_honest_opp_budget=2000))
            s_adj = OnlineASSearchPolicy(ctx=ctx, as_policy=as10, rollout_as_policy=as4, cfg=SearchConfig(**base_kw, bag2_honest_1tile=False))

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v1, \
                 VecGameEnv(ctx, batch_size=72, num_threads=2, include_diagnostics=False) as fork_vec:
                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    rid = int(task["rid"])
                    v1.load_cgp(task["cgp"], slot=0, turn_number=int(task["turn"]))
                    obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    lo = int(csr.move_offsets[0])
                    bt = obs.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                    bb = obs.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)

                    t_a = time.perf_counter()
                    m_off = int(s_off.choose_move(v1, obs, csr, det_seed=27000 + rid))
                    ms_off = (time.perf_counter() - t_a) * 1000.0

                    rc_before = s_on.bag2_honest_rechecks
                    t_b = time.perf_counter()
                    m_on = int(s_on.choose_move(v1, obs, csr, det_seed=27000 + rid))
                    ms_on = (time.perf_counter() - t_b) * 1000.0
                    n_rc = s_on.bag2_honest_rechecks - rc_before

                    flipped = (m_off != m_on)
                    diff_wp = 0.0
                    detail = None
                    if flipped:
                        wp_off = _adjudicate_vs_live_v15(ctx, s_adj, fork_vec, v1, obs, csr, m_off)
                        wp_on = _adjudicate_vs_live_v15(ctx, s_adj, fork_vec, v1, obs, csr, m_on)
                        diff_wp = wp_on - wp_off
                        detail = {
                            "rid": rid,
                            "off_siu": csr_move_to_siu(bt, bb, csr, lo + m_off),
                            "off_tp": int(csr.tiles_played[lo + m_off]),
                            "on_siu": csr_move_to_siu(bt, bb, csr, lo + m_on),
                            "on_tp": int(csr.tiles_played[lo + m_on]),
                            "wp_off": round(wp_off, 4),
                            "wp_on": round(wp_on, 4),
                            "diff_wp": round(diff_wp, 4),
                        }
                    res_q.put(("ok", {
                        "rid": rid, "ms_off": ms_off, "ms_on": ms_on, "rechecks": n_rc,
                        "flipped": flipped, "diff_wp": diff_wp, "detail": detail,
                    }))
            s_adj.close(); s_on.close(); s_off.close(); as10.close(); as4.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--n-roots", type=int, default=256)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    print(f"[R20 bag2_honest vs ZB] Harvesting >= {args.n_roots} fresh live bag==2 roots (seed >= 27M)...", flush=True)
    hq: mp.Queue = ctx_mp.Queue()
    n_hw = 16
    gpw = 96  # 1,536 games = 3,072 pg -> ~490 live bag==2 roots!
    h_procs = [ctx_mp.Process(target=_harvest_worker, args=(wi, wi % 8, args.weights_dir, 27_000_000 + wi * gpw, gpw, hq)) for wi in range(n_hw)]
    for pr in h_procs: pr.start()
    pool = []
    for _ in range(n_hw):
        k, pl = hq.get()
        if k != "ok":
            for pr in h_procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(pl)
        pool.extend(pl)
    for pr in h_procs: pr.join()

    # Deduplicate by seed for strict independence
    seen_s = set()
    roots = []
    for it in pool:
        if it["seed"] not in seen_s:
            seen_s.add(it["seed"])
            roots.append(it)
            if len(roots) >= args.n_roots:
                break
    print(f"  Harvested {len(roots)} independent bag==2 roots in {time.perf_counter()-t0:.1f}s.", flush=True)

    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for rid, it in enumerate(roots):
        tq.put({"rid": rid, **it})
    for _ in range(args.workers):
        tq.put(None)

    procs = [ctx_mp.Process(target=_eval_worker, args=(wi % 8, args.weights_dir, tq, rq)) for wi in range(args.workers)]
    for pr in procs: pr.start()
    rows: list[Any] = [None] * len(roots)
    done = 0
    while done < len(roots):
        try:
            k, pl = rq.get(timeout=15.0)
        except _queue.Empty:
            bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            if bad or all(not pr.is_alive() for pr in procs):
                raise RuntimeError(f"Workers died: done={done}/{len(roots)} bad={bad}")
            continue
        if k != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(pl)
        rows[int(pl["rid"])] = pl
        done += 1
        if done % 32 == 0 or done == len(roots):
            print(f"  done {done}/{len(roots)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    diffs = np.array([r["diff_wp"] for r in rows], dtype=np.float64)
    mu = float(diffs.mean())
    se = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
    z = mu / se if se > 0 else 0.0
    flips = [r["detail"] for r in rows if r["flipped"]]
    wins_on = sum(1 for d in flips if d["diff_wp"] > 1e-6)
    losses_on = sum(1 for d in flips if d["diff_wp"] < -1e-6)
    ties_on = len(flips) - wins_on - losses_on
    ms_off = float(np.mean([r["ms_off"] for r in rows]))
    ms_on = float(np.mean([r["ms_on"] for r in rows]))
    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_roots": len(roots),
        "rechecks": int(sum(r["rechecks"] for r in rows)),
        "n_flips": len(flips),
        "flip_rate_pct": round(100.0 * len(flips) / len(roots), 2),
        "flips_won_by_honest": wins_on,
        "flips_lost_by_honest": losses_on,
        "flips_tied": ties_on,
        "wp_gain_per_bag2_turn_pct": round(100.0 * mu, 3),
        "wp_gain_ci95_pct": round(100.0 * 1.96 * se, 3),
        "z_score": round(z, 2),
        "bps_per_pg_at_0159": round(10000.0 * mu * 0.159, 2),
        "bps_per_pg_ci95": round(10000.0 * 1.96 * se * 0.159, 2),
        "ms_off": round(ms_off, 1),
        "ms_on": round(ms_on, 1),
        "delta_ms_per_turn": round(ms_on - ms_off, 1),
        "amortized_delta_ms_per_pg": round((ms_on - ms_off) * 0.159, 1),
        "flips": flips,
    }
    print("\n=== ZEROBERRY-VS-ZEROBERRY PAIRED VALIDATION OF `bag2_honest_1tile=True` ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "flips"}, indent=2))
    print(f"Flips ({len(flips)}):")
    for f in flips:
        print(f"  {f}")
    out_p = ROOT_DIR / "runs/r20-bag12-rollout/bag2_honest_vs_zb_256.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
