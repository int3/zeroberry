#!/usr/bin/env python3
"""Rung 12 Gate 2B — Midgame Information Ladder (`bag 15..75`, 256 fresh VAL roots).

Closes Fable's last open belief cell (`bag 15..75` partial-leave `half_leave` vs `Belief v2` vs `true_leave`):
  - 256 fresh independent VAL games (`VAL_SEED + 50000..50255`), reservoir-sampling 1 qualifying
    (`k_keep >= 1`, `bag 15..75`) root per game and counting exact natural qualifying decisions/player-game.
  - Four arms (exact R11-Fast midgame search, identical `det_seed`, randomized order):
      1. `no_belief`:  Uniform prior (`opp_posterior = None`)
      2. `base`:       Production `Belief v2` (`defensive_eps = 0.15`)
      3. `half_leave`: Each kept tile in `L_true` revealed independently w.p. 1/2, conditioning
                       8,192 `Belief v2` particles on `L >= L_rev` (uniform fallback if <32 survive).
      4. `true_leave`: Exact True Retained Leave Oracle (`L_true` exact, replenishment marginalized).
  - Rao-Blackwellized adjudication (disagreements only): `R_adj = 512` independent CRN worlds
    conditioned on `L_true` using `as_sym_de_ply2` (`leaf_fast_single=True`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

# Reuse exact helper from gate2
from scripts.r12_gate2_late_info_ladder import _build_half_leave_posterior, _dseed, _make_cfg


def _worker(
    gpu_id: int,
    game_seeds: list[int],
    base_spec: dict[str, Any],
    adj_r: int,
    out_q: mp.Queue,
) -> None:
    try:
        torch.set_num_threads(2)
        device = f"cuda:{gpu_id}"
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=base_spec["agent"],
            as_ckpt=base_spec["as_checkpoint"],
            extra_as_ckpts=base_spec["as_extra_checkpoints"],
            top_k=24, device=device, use_bf16=True, rank_mode="wp",
            hybrid_bag_threshold=21, tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=base_spec.get("coarse_q_checkpoint"),
            coarse_filter_k=int(base_spec.get("coarse_q_k", 64)),
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=base_spec["agent"], proposal_policy=as_pol.proposal_policy,
            as_ckpt=base_spec["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", hybrid_bag_threshold=21, tta_transpose=False, compile_models=False, num_threads=2,
        )
        cv_pol = CachedVLeafEvaluator.from_checkpoint(
            base_spec["cached_vleaf_checkpoint"], ctx=ctx,
            base_as_ckpt=base_spec["cached_vleaf_base_as_checkpoint"],
            device=device, use_bf16=True, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            base_spec["belief_checkpoint"], ctx=ctx, device=device,
            observer_q_ckpt=base_spec["belief_observer_q"], use_bf16=True,
            num_samples=1024, defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2, q_policy=as_pol.proposal_policy,
        )
        belief_pol_big = NeuralRackBeliefPolicy.from_checkpoint(
            base_spec["belief_checkpoint"], ctx=ctx, device=device,
            observer_q_ckpt=base_spec["belief_observer_q"], use_bf16=True,
            num_samples=8192, defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2, q_policy=as_pol.proposal_policy,
        )
        srch = OnlineASSearchPolicy(
            ctx, as_pol, _make_cfg(base_spec, {}), cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )

        records: list[dict[str, Any]] = []
        occ = {"mid_qual": 0, "games": 0}
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
            pvs = [pv0, pv1]
            for gseed in game_seeds:
                occ["games"] += 1
                rng_pick = np.random.default_rng(_dseed("g2b_pick", gseed, 0))
                vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in range(2)]
                hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                last_true_leave: list[np.ndarray | None] = [None, None]
                last_true_exch: list[np.ndarray | None] = [None, None]

                saved_snap: dict[str, Any] | None = None
                n_qual = 0
                snap_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
                snap_pv = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
                try:
                    for ply in range(45):
                        if int(obs.game_over[0]) == 1:
                            break
                        mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                        tl = last_true_leave[mover]; te = last_true_exch[mover]
                        qual = (
                            (15 <= bag <= 75)
                            and hp[mover] and (lp[mover] is not None) and (lb[mover] is not None)
                            and (tl is not None) and (int(tl.sum()) >= 1) and (int(csr.num_moves[0]) >= 3)
                        )
                        if qual:
                            occ["mid_qual"] += 1
                            n_qual += 1
                            if rng_pick.random() < (1.0 / float(n_qual)):
                                snap_vec.copy_slot_from(vec, 0, 0)
                                snap_pv.copy_slot_from(pvs[mover], 0, 0)
                                saved_snap = {
                                    "ply": int(ply), "mover": int(mover), "bag": int(bag),
                                    "lb": lb[mover].copy(), "lp": lp[mover], "ls": int(ls[mover]),
                                    "ht_arr": ht[mover].copy_array(),
                                    "tl": tl.copy(), "te": (te.copy() if te is not None else None),
                                }

                        board_before = obs.board_tiles[0].copy()
                        spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                        rack_before = obs.my_rack[0].copy()
                        _, loc_a, _, _, nc_a = as_pol.score_top_k(obs, csr, np.array([True]), top_k=24, fast_single=True)
                        act = int(loc_a[0, 0]) if int(nc_a[0]) > 0 else 0
                        midx = int(csr.move_offsets[0]) + act
                        pvs[opp].copy_slot_from(vec, 0, 0); lb[opp] = board_before
                        lp[opp] = extract_public_opp_move(board_before, bag, csr, midx)
                        ls[opp] = int(csr.score[midx]); lsp[opp] = spread_before; hp[opp] = True
                        lv_now = csr.leave_counts[midx].copy()
                        last_true_leave[opp] = lv_now
                        if int(csr.move_type[midx]) == 1:
                            last_true_exch[opp] = np.clip(rack_before.astype(np.int16) - lv_now.astype(np.int16), 0, 255).astype(np.uint8)
                        else:
                            last_true_exch[opp] = None
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32), auto_reply_policy=Policy.NONE,
                            sort_moves=False, sort_by_equity=False,
                        )
                        if lp[opp] is not None:
                            mt_o = int(lp[opp].move_type); ors = int(obs.opp_rack_size[0])
                            kk = max(0, ors - min(int(lp[opp].bag_before), int(lp[opp].tiles_played))) if mt_o == 0 else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else ors)
                            ht[opp].push(lp[opp], ls[opp], lsp[opp], kk)

                    if saved_snap is not None:
                        s_obs, s_csr = snap_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ply = saved_snap["ply"]; mover = saved_snap["mover"]; bag = saved_snap["bag"]
                        tl = saved_snap["tl"]; te = saved_snap["te"]
                        opp_post = belief_pol.infer(
                            s_obs, snap_pv, saved_snap["lb"], saved_snap["lp"], saved_snap["ls"],
                            saved_snap["ht_arr"], np.random.default_rng(_dseed("g2b_bel", gseed, ply)),
                        )
                        opp_post_big = belief_pol_big.infer(
                            s_obs, snap_pv, saved_snap["lb"], saved_snap["lp"], saved_snap["ls"],
                            saved_snap["ht_arr"], np.random.default_rng(_dseed("g2b_bel_big", gseed, ply)),
                        )
                        half_post, n_rev, n_surv = _build_half_leave_posterior(
                            tl, te, s_obs.unseen_counts[0], opp_post_big,
                            np.random.default_rng(_dseed("g2b_half", gseed, ply)),
                        )
                        tl_post = RackPosterior(
                            opp_leaves=tl[None, :].astype(np.uint8),
                            opp_exchanged=(te[None, :].astype(np.uint8) if te is not None else None),
                            weights=np.array([1.0], dtype=np.float64),
                            prior_weights=np.array([1.0], dtype=np.float64),
                            regrets=np.array([0.0], dtype=np.float64),
                            ess=1.0,
                        )
                        posts = {"no_belief": None, "base": opp_post, "half_leave": half_post, "true_leave": tl_post}
                        v_order = ["no_belief", "base", "half_leave", "true_leave"]
                        rng_pick.shuffle(v_order)
                        det_s = _dseed("g2b_srch", gseed, ply)
                        choices = {vn: int(srch.choose_move(snap_vec, s_obs, s_csr, opp_posterior=posts[vn], det_seed=det_s)) for vn in v_order}

                        uniq_mvs = sorted(set(choices.values()))
                        rb_wp_map: dict[int, float] = {}
                        if len(uniq_mvs) > 1:
                            cand_arr = np.asarray(uniq_mvs, dtype=np.int32)
                            rng_a = np.random.default_rng(_dseed("g2b_adj", gseed, ply))
                            seeds_a = rng_a.integers(1, (1 << 63) - 1, size=adj_r, dtype=np.uint64)
                            lv_a = np.repeat(tl[None, :], adj_r, axis=0)
                            ex_a = np.repeat(te[None, :], adj_r, axis=0) if te is not None else None
                            wp_a = srch._eval_worlds_for_cands(
                                snap_vec, mover, bag, cand_arr, seeds_a,
                                leaf_mode_override="as_sym_de_ply2", use_spread=False,
                                world_opp_leaves=lv_a, world_opp_exch=ex_a, parent_obs=s_obs, parent_csr=s_csr,
                            ).mean(axis=1)
                            for mi, wi in zip(uniq_mvs, wp_a.tolist()):
                                rb_wp_map[int(mi)] = float(wi)

                        records.append({
                            "seed": int(gseed), "ply": ply, "bag": bag,
                            "k_keep": int(tl.sum()), "n_rev": n_rev, "n_surv": n_surv,
                            "n_qual_in_game": int(n_qual),
                            "choices": choices, "rb_wp": rb_wp_map,
                        })
                finally:
                    snap_vec.close(); snap_pv.close()

        srch.close(); as_pol.close(); ro_pol.close(); cv_pol.close(); belief_pol.close(); belief_pol_big.close()
        out_q.put({"ok": True, "records": records, "occ": occ})
    except BaseException:
        import traceback
        out_q.put({"ok": False, "error": traceback.format_exc()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-spec", default="artifacts/tmp/r11_specs/r11_fast_final.json")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--seed-offset", type=int, default=50000)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--adj-r", type=int, default=512)
    ap.add_argument("--out", default="runs/r12-gates/gate2b_mid_info_ladder.json")
    args = ap.parse_args()

    base_spec = json.load(open(args.base_spec))
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    seeds = [int(VAL_SEED + args.seed_offset + i) for i in range(args.games)]
    shards = [seeds[i :: args.workers] for i in range(args.workers)]
    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    t0 = time.perf_counter()
    print(f"[R12-Gate2B] Midgame Info Ladder ({args.games} fresh VAL games bag 15..75, {args.workers} workers)...", flush=True)
    procs = [
        ctx_mp.Process(target=_worker, args=(gpu_ids[w % len(gpu_ids)], shards[w], base_spec, args.adj_r, out_q))
        for w in range(args.workers)
    ]
    for p in procs: p.start()
    records = []; occ = {"mid_qual": 0, "games": 0}
    for _ in range(args.workers):
        res = out_q.get()
        if not res["ok"]:
            for p in procs:
                if p.is_alive(): p.terminate()
            raise RuntimeError(res["error"])
        records.extend(res["records"])
        for k in occ: occ[k] += res["occ"][k]
    for p in procs: p.join()
    elapsed = time.perf_counter() - t0

    dec_pg = occ["mid_qual"] / max(1.0, 2.0 * occ["games"])
    w_ht = np.array([float(r["n_qual_in_game"]) for r in records], dtype=np.float64)
    w_ht_norm = w_ht / max(float(w_ht.sum()), 1e-12)
    summary: dict[str, Any] = {
        "elapsed_sec": round(elapsed, 1), "n_roots": len(records),
        "decisions_per_player_game": round(dec_pg, 3), "arms_vs_base": {},
    }
    print(f"\n=== Rung 12 Gate 2B: Midgame Information Ladder (n={len(records)} fresh VAL roots in {elapsed:.1f}s, {dec_pg:.3f} dec/player-game) ===", flush=True)
    for vn in ("no_belief", "half_leave", "true_leave"):
        flips = np.array([int(r["choices"][vn] != r["choices"]["base"]) for r in records])
        dt = np.array([
            (r["rb_wp"][r["choices"][vn]] - r["rb_wp"][r["choices"]["base"]]) if r["choices"][vn] != r["choices"]["base"] else 0.0
            for r in records
        ], dtype=np.float64)
        m_bps = float(np.sum(w_ht_norm * dt) * 1e4)
        rng_b = np.random.default_rng(12345)
        boots = []
        for _ in range(2000):
            bi = rng_b.integers(0, len(records), size=len(records))
            wb = w_ht[bi]; wb = wb / max(float(wb.sum()), 1e-12)
            boots.append(float(np.sum(wb * dt[bi]) * 1e4))
        se_bps = float(np.std(boots, ddof=1))
        ci_bps = 1.96 * se_bps
        z = m_bps / se_bps if se_bps > 0 else 0.0
        game_pp = (m_bps / 100.0) * dec_pg
        game_ci = (ci_bps / 100.0) * dec_pg
        summary["arms_vs_base"][vn] = {
            "flip_pct": round(100.0 * float(flips.mean()), 2), "n_flips": int(flips.sum()),
            "ht_dWP_bps": round(m_bps, 2), "ci95_bps": round(ci_bps, 2), "z": round(z, 2),
            "est_game_pp": round(game_pp, 3), "est_game_ci_pp": round(game_ci, 3),
        }
        print(
            f"  {vn:11s} vs base: flip={100*flips.mean():5.1f}% ({int(flips.sum()):3d})  "
            f"dWP={m_bps:+6.2f} ± {ci_bps:5.2f} bps (z={z:+5.2f})  -> game={game_pp:+.3f} ± {game_ci:.3f} pp",
            flush=True,
        )

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "records": records}, out_p.open("w"), indent=2)
    print(f"[R12-Gate2B] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
