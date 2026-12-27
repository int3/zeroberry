#!/usr/bin/env python3
"""Rung 21 Gate 0 (Step 1B) — Generate Fresh Untouched Held-Out `VAL_R21` Marginalized `bag ∈ {1, 2}` Bank.

Strictly disjoint from ALL prior datasets (`seed >= 35_000_000`; never touches 400k harvest, VAL 100k, or TEST 42!).
For `N_b1` fresh independent `bag == 1` states + `N_b2` fresh independent `bag == 2` states (1 state per unique game seed):
  - Takes the union of bag-emptying candidates from `Q11 top-16 ∪ AS10 top-16 ∪ AS4 top-8` (~20–28 unique moves).
  - Solves EVERY `(candidate, world)` cell to **100% exact terminal** via retry-to-exact (`first_win=False, bud=32k`),
    storing the full `[M, W]` matrices of `exact_delta`, `solved_ply`, and `movegens_ply0` PLUS exact hypergeometric
    world weights `world_probs`, exact `after_lead` per candidate, and exact baseline `Q11`/`AS4`/`AS10` rankings!
  - Enables instant (<15s) zero-re-solve evaluation of ANY Gate 0 model (blind, open-hands WDL, open-hands Δ-dist,
    1-ply lookahead) with exact paired CIs, candidate-difference error `ε_{a,c}`, and `movegens_spent` stratification!
"""

from __future__ import annotations

import argparse
import gzip
import json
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

from scripts.r21_gate0_gen_eg0_data import _retry_solve_exact_delta_batch  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import _compute_bag1_probs, _compute_bag2_ordered_probs, _obs_slot_to_public_cgp  # noqa: E402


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
            b1_l, b2_l = [], []
            with VecGameEnv(ctx, batch_size=B, num_threads=2, include_diagnostics=False) as vec:
                for blk in range(0, n_games, B):
                    nb = min(B, n_games - blk)
                    seeds = np.array([seed_start + blk + i for i in range(nb)] + [seed_start] * (B - nb), dtype=np.uint64)
                    vec.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                    active = np.zeros((B,), dtype=bool); active[:nb] = True
                    got1 = np.zeros((B,), dtype=bool); got2 = np.zeros((B,), dtype=bool)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False, env_mask=active)
                    for _ in range(70):
                        live = active & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        for sl in np.flatnonzero(live):
                            sli = int(sl)
                            bg = int(obs.bag_size[sli])
                            lo, hi = int(csr.move_offsets[sli]), int(csr.move_offsets[sli + 1])
                            if bg == 1 and not got1[sli] and (hi - lo) >= 4:
                                b1_l.append({"seed": int(seeds[sli]), "bag": 1, "turn": int(obs.turn_number[sli]), "cgp": _obs_slot_to_public_cgp(obs, sli)})
                                got1[sli] = True
                            elif bg == 2 and not got2[sli] and (hi - lo) >= 4:
                                b2_l.append({"seed": int(seeds[sli]), "bag": 2, "turn": int(obs.turn_number[sli]), "cgp": _obs_slot_to_public_cgp(obs, sli)})
                                got2[sli] = True
                        e_as, l_as, _, _, nc_as = as4.score_top_k(obs, csr, live, top_k=4, fast_single=True, proposal_policy=q11, use_coarse_filter=False)
                        acts = np.zeros((B,), dtype=np.int32)
                        for ri, ei in enumerate(e_as):
                            acts[int(ei)] = int(l_as[ri, 0]) if int(nc_as[ri]) > 0 else 0
                        obs, csr = vec.step_obs_gen_csr(acts, Policy.NONE, env_mask=live, sort_by_equity=False, sort_moves=False)
            as4.close()
        out_q.put(("ok", {"b1": b1_l, "b2": b2_l}))
    except Exception:
        import traceback
        out_q.put(("err", traceback.format_exc()))


def _solve_worker(gpu_id: int, weights_dir: str, eg_budget: int, task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    torch.cuda.set_device(gpu_id)
    dev = f"cuda:{gpu_id}"
    try:
        rel = load_release_defaults(weights_dir, preset="search")
        live1 = np.array([True], dtype=np.bool_)
        S = 64
        with GameContext() as ctx:
            q11 = NeuralQPolicy.from_checkpoint(rel["agent"], device=dev, use_bf16=True, compile_model=False)
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=rel["rollout_as_checkpoint"],
                top_k=512, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as10 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=512, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v1, \
                 VecGameEnv(ctx, batch_size=S, num_threads=6, include_diagnostics=False) as sv:
                while True:
                    t = task_q.get()
                    if t is None:
                        break
                    sid = int(t["sid"])
                    bg = int(t["bag"])
                    v1.load_cgp(t["cgp"], slot=0, turn_number=int(t["turn"]))
                    obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_leg = hi - lo
                    if n_leg < 2 or int(obs.bag_size[0]) != bg or int(obs.game_over[0]) != 0:
                        res_q.put(("ok", {"sid": sid, "skip": True}))
                        continue

                    # Full rankings from Q11, AS4, AS10 (restricted to bag-emptying moves for exact open-hands factoring!)
                    mt = csr.move_type[lo:hi]; tp = csr.tiles_played[lo:hi]
                    is_emp = (mt == 0) & (tp >= bg)
                    if int(is_emp.sum()) < 2:
                        res_q.put(("ok", {"sid": sid, "skip": True}))
                        continue

                    with torch.inference_mode():
                        _, wq, _, _, _, _ = q11._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False)
                    wq_np = wq[:n_leg].cpu().numpy()
                    ord_q = [int(x) for x in np.argsort(-wq_np, kind="stable") if is_emp[int(x)]]

                    _, cl4, wp4, _, nc4 = as4.score_top_k(obs, csr, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                    ord_a4 = [int(x) for x in cl4[0, :int(nc4[0])] if is_emp[int(x)]]
                    wp4_map = {int(cl4[0, j]): float(wp4[0, j]) for j in range(int(nc4[0]))}

                    _, cl10, wp10, _, nc10 = as10.score_top_k(obs, csr, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                    ord_a10 = [int(x) for x in cl10[0, :int(nc10[0])] if is_emp[int(x)]]
                    wp10_map = {int(cl10[0, j]): float(wp10[0, j]) for j in range(int(nc10[0]))}

                    # Union of top-16 Q11 ∪ top-16 AS10 ∪ top-8 AS4 bag-emptying moves
                    u_cands: list[int] = []
                    u_seen: set[int] = set()
                    for lst, kcap in ((ord_q, 16), (ord_a10, 16), (ord_a4, 8)):
                        for x in lst[:kcap]:
                            if x not in u_seen:
                                u_seen.add(x); u_cands.append(x)
                    M = len(u_cands)
                    if M < 2:
                        res_q.put(("ok", {"sid": sid, "skip": True}))
                        continue

                    # Enumerate exact unordered worlds & hypergeometric probabilities
                    unseen = obs.unseen_counts[0]
                    if bg == 1:
                        u_let, w_probs = _compute_bag1_probs(unseen, opp_posterior=None)
                        wo = np.argsort(-w_probs, kind="stable")
                        w_t0 = u_let[wo].astype(np.uint8)
                        w_t1 = np.zeros_like(w_t0)
                        w_probs = w_probs[wo]
                    else:
                        u_let, p_ord = _compute_bag2_ordered_probs(unseen, opp_posterior=None)
                        U = int(u_let.size)
                        t0_l, t1_l, p_l = [], [], []
                        for a in range(U):
                            for b in range(a, U):
                                pu = float(p_ord[a, b]) if a == b else float(p_ord[a, b] + p_ord[b, a])
                                if pu > 0.0:
                                    t0_l.append(int(u_let[a])); t1_l.append(int(u_let[b])); p_l.append(pu)
                        w_probs = np.asarray(p_l, dtype=np.float64)
                        wo = np.argsort(-w_probs, kind="stable")
                        w_t0 = np.asarray(t0_l, dtype=np.uint8)[wo]
                        w_t1 = np.asarray(t1_l, dtype=np.uint8)[wo]
                        w_probs = w_probs[wo]
                        w_probs = w_probs / max(1e-12, float(w_probs.sum()))
                    W = int(w_probs.size)

                    # Solve ALL M × W cells to 100% exact terminal via retry-to-exact (`first_win=False`)!
                    exact_delta = np.zeros((M, W), dtype=np.int16)
                    solved_ply = np.zeros((M, W), dtype=np.int8)
                    mg_ply0 = np.zeros((M, W), dtype=np.int32)
                    after_lead_us = np.zeros((M,), dtype=np.int16)
                    cur_lead_us = int(obs.my_score[0]) - int(obs.opp_score[0])
                    for mi, c_loc in enumerate(u_cands):
                        after_lead_us[mi] = cur_lead_us + int(csr.score[lo + c_loc])

                    pairs_mw = [(mi, wi) for mi in range(M) for wi in range(W)]
                    src_b = np.full((S,), -1, dtype=np.int32)
                    cnd_b = np.zeros((S,), dtype=np.int32)
                    t0_b = np.zeros((S,), dtype=np.uint8)
                    t1_b = np.zeros((S,), dtype=np.uint8)
                    for off in range(0, len(pairs_mw), S):
                        ch = pairs_mw[off : off + S]
                        nu = len(ch)
                        src_b[:nu] = 0
                        if nu < S:
                            src_b[nu:] = -1
                        for k_i, (mi, wi) in enumerate(ch):
                            cnd_b[k_i] = u_cands[mi]
                            t0_b[k_i] = w_t0[wi]
                            t1_b[k_i] = w_t1[wi]
                        if bg == 1:
                            obs_f, _ = sv.fork_bag1_exact_csr(v1, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False)
                        else:
                            obs_f, _ = sv.fork_bag2_exact_csr(v1, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False)
                        lm = np.zeros((S,), dtype=bool); lm[:nu] = True
                        ok, ed, sply, mg0, _ = _retry_solve_exact_delta_batch(sv, obs_f, lm, eg_budget=eg_budget)
                        for k_i, (mi, wi) in enumerate(ch):
                            # `ed` is from OPPONENT-to-move's perspective after our move `c_loc`!
                            # If our move ended the game immediately (went out with bag==0), `obs_f.game_over==1`
                            # and `ed == 0`, while true final lead includes unplayed opp rack bonus already in `obs_f`!
                            if int(obs_f.game_over[k_i]) != 0:
                                s0f, s1f = sv.get_scores()
                                rm = int(obs.player_on_turn[0])
                                fin_us = int(s0f[k_i] - s1f[k_i]) if rm == 0 else int(s1f[k_i] - s0f[k_i])
                                # Store delta from opponent's perspective relative to `after_lead_us[mi]`
                                exact_delta[mi, wi] = int(after_lead_us[mi]) - fin_us
                            else:
                                exact_delta[mi, wi] = int(ed[k_i])
                            solved_ply[mi, wi] = int(sply[k_i])
                            mg_ply0[mi, wi] = int(min(2_000_000_000, int(mg0[k_i])))

                    res_q.put(("ok", {
                        "sid": sid, "skip": False, "seed": int(t["seed"]), "bag": bg, "turn": int(t["turn"]),
                        "cgp": t["cgp"],
                        "cands": u_cands,
                        "after_lead_us": after_lead_us.tolist(),
                        "w_t0": w_t0.tolist(),
                        "w_t1": w_t1.tolist(),
                        "w_probs": [round(float(x), 8) for x in w_probs],
                        "exact_delta_opp": exact_delta.tolist(),
                        "solved_ply": solved_ply.tolist(),
                        "mg_ply0": mg_ply0.tolist(),
                        "q11_wp": [round(float(wq_np[c]), 6) for c in u_cands],
                        "as4_wp": [round(float(wp4_map.get(c, 0.0)), 6) for c in u_cands],
                        "as10_wp": [round(float(wp10_map.get(c, 0.0)), 6) for c in u_cands],
                    }))
            as10.close(); as4.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--n-b1", type=int, default=200)
    ap.add_argument("--n-b2", type=int, default=200)
    ap.add_argument("--eg-budget", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed-base", type=int, default=35_000_000)
    ap.add_argument("--out", default="artifacts/tmp/r21_val_bank.jsonl.gz")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    print(f"[R21 VAL Bank] Step 1: Harvesting fresh disjoint games (seed >= {args.seed_base:,})...", flush=True)
    hq: mp.Queue = ctx_mp.Queue()
    n_hw = 16
    gpw = 160  # 2,560 games -> ~1,200 b1 + ~800 b2
    h_procs = [ctx_mp.Process(target=_harvest_worker, args=(wi, wi % 8, args.weights_dir, args.seed_base + wi * gpw, gpw, hq)) for wi in range(n_hw)]
    for pr in h_procs: pr.start()
    b1_p, b2_p = [], []
    for _ in range(n_hw):
        k, pl = hq.get()
        if k != "ok":
            for pr in h_procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(pl)
        b1_p.extend(pl["b1"]); b2_p.extend(pl["b2"])
    for pr in h_procs: pr.join()

    rng = np.random.default_rng(35_000_000)
    def _indep(pool, n_want, forbid: set[int]):
        rng.shuffle(pool)
        out = []
        for it in pool:
            if it["seed"] not in forbid:
                forbid.add(it["seed"])
                out.append(it)
                if len(out) >= n_want:
                    break
        return out

    used_seeds: set[int] = set()
    sel1 = _indep(b1_p, args.n_b1, used_seeds)
    sel2 = _indep(b2_p, args.n_b2, used_seeds)
    tasks = sel1 + sel2
    print(f"  Selected {len(sel1)} bag==1 + {len(sel2)} bag==2 strictly independent states (1 per game) in {time.perf_counter()-t0:.1f}s.", flush=True)

    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for sid, it in enumerate(tasks):
        tq.put({"sid": sid, **it})
    for _ in range(args.workers):
        tq.put(None)

    procs = [ctx_mp.Process(target=_solve_worker, args=(wi % 8, args.weights_dir, args.eg_budget, tq, rq)) for wi in range(args.workers)]
    for pr in procs: pr.start()

    rows: list[Any] = [None] * len(tasks)
    done = 0
    while done < len(tasks):
        try:
            k, pl = rq.get(timeout=15.0)
        except _queue.Empty:
            bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            if bad or all(not pr.is_alive() for pr in procs):
                raise RuntimeError(f"Workers died! done={done}/{len(tasks)} bad={bad}")
            continue
        if k != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(pl)
        rows[int(pl["sid"])] = pl
        done += 1
        if done % 25 == 0 or done == len(tasks):
            print(f"  done {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    valid = [r for r in rows if r and not r.get("skip")]
    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_p, "wt") as f:
        for r in valid:
            f.write(json.dumps(r) + "\n")
    n1 = sum(1 for r in valid if r["bag"] == 1)
    n2 = sum(1 for r in valid if r["bag"] == 2)
    p0_frac = float(np.mean([np.mean(np.array(r["solved_ply"]) == 0) for r in valid]))
    print(f"[R21 VAL Bank] Saved {len(valid)} states ({n1} b1 + {n2} b2, ply0_exact={100*p0_frac:.1f}%) to {out_p} in {time.perf_counter()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
