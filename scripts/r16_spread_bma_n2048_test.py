#!/usr/bin/env python3
"""Rung 16 — 0-Extra-Parameter Spread Action-Evidence BMA (`spread_bma`) vs `v1.3` (`logit_wp_bma`) vs `C1_proper` at N=2048 + Split-Half Jackknife.

Tests the purest Bitter-Lesson synthesis of Rung 16's two discoveries:
  1. From Gate B: `ZeroBerry-Q` spread head (`q_sp`, points) eliminates the 3.2x bag-dependent
     `d(logit_WP)/d(spread)` distortion in `bag <= 14` (0 extra GPU calls).
  2. From N=2048 Jackknife audit: `v1.3`'s action-evidence BMA (`w_k(a_t) proportional to Z_k(a_t)`)
     automatically adapts `beta` per turn to Macondo vs human vs missed-word plays, whereas static
     bag-only stacking (`C1_linear_sp`) lost `-0.135b` on humans by throwing away `Z_k(a_t)`.

Compares at `N = 2048` + exact split-half jackknife (0 MC bias!) on:
  - 256 Macondo games (`phase1a_traces.jsonl[768:1024]`)
  - Repaired `human_dev` (58g/531t, using exact `gbc._replay_human_repaired` loader; 69 sealed UNTOUCHED!)
  - `ALLETEN` Ply 22 exact marginals (`U = 1,201`) + exact `bag == 0` (`R = 2,048`).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_confirm as gbc  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
import r16_gate_c_proper_n2048_val as pn  # noqa: E402
from r16_crab2_prior_lik_diag import _lse, _update_v5_state  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)

BETA_SP8 = np.asarray(DEFAULT_SPREAD_Q_BETA_GRID, dtype=np.float64)
EPS_V13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)


def _eval_turn_both_bma(
    work_vec, prev_vec, obs_after, public_move, true_leave, q_pol, prev_v5, log_comb_cpu, n_prop, rng, b_lgt_t, b_sp8_t
) -> dict[str, Any] | None:
    bag_a = int(obs_after.bag_size[0]); bag_bef = int(public_move.bag_before)
    if bag_a < 1 or bag_bef <= 0 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(bag_bef, int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=n_prop)
    is_exact = 0 < n_dist <= n_prop
    if is_exact:
        uniq_lvs = enumerate_multiset_leaves(unseen, k_keep)
        log_q_full = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
        log_q_a = log_q_b = None
    else:
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        if int(pool.size) < k_keep:
            return None
        half = n_prop // 2
        raw = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool[rng.choice(pool.size, size=k_keep, replace=False)]
            raw[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, inv = np.unique(raw, axis=0, return_inverse=True)
        U = int(uniq_lvs.shape[0])
        c_full = np.bincount(inv, minlength=U).astype(np.float64)
        c_a = np.bincount(inv[:half], minlength=U).astype(np.float64)
        c_b = np.bincount(inv[half:], minlength=U).astype(np.float64)
        log_q_full = np.log(c_full) - math.log(float(n_prop))
        log_q_a = np.where(c_a > 0, np.log(np.maximum(c_a, 1e-300)) - math.log(float(half)), -1e9)
        log_q_b = np.where(c_b > 0, np.log(np.maximum(c_b, 1e-300)) - math.log(float(half)), -1e9)

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    B_w = int(work_vec.batch_size); dev = b_lgt_t.device
    lp_lgt = np.full((len(DEFAULT_LOGIT_Q_BETA_GRID), M_tot), -1e9, dtype=np.float64)
    lp_sp = np.full((len(BETA_SP8), M_tot), -1e9, dtype=np.float64)
    valid_all = np.zeros((M_tot,), dtype=bool)
    for s0 in range(0, M_tot, B_w):
        s1 = min(s0 + B_w, M_tot); nu = s1 - s0
        src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = all_racks[s0:s1]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(prev_vec, src, rp, sort_by_equity=False, sort_moves=False)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
            )
        offsets = csr_inf.move_offsets; total_m = int(offsets[nu])
        if total_m <= 0:
            continue
        act_idx = np.zeros((nu,), dtype=np.int64); valid = np.zeros((nu,), dtype=bool)
        for i in range(nu):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                continue
            ml = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if ml >= 0:
                act_idx[i] = lo + ml; valid[i] = True
        valid_all[s0:s1] = valid
        env_ids = np.repeat(np.arange(nu, dtype=np.int64), np.diff(offsets[: nu + 1]))
        ei_t = torch.from_numpy(env_ids).to(dev)
        act_t = torch.from_numpy(act_idx).to(dev); val_t = torch.from_numpy(valid).to(dev)
        wp_f = q_wp_t[:total_m].double().clamp(1e-4, 1.0 - 1e-4)
        lgt_f = torch.log(wp_f / (1.0 - wp_f))
        sp_f = q_sp_t[:total_m].double()
        lp_lgt[:, s0:s1] = gb._gpu_batch_lse(lgt_f, ei_t, nu, b_lgt_t, act_t, val_t)
        lp_sp[:, s0:s1] = gb._gpu_batch_lse(sp_f, ei_t, nu, b_sp8_t, act_t, val_t)

    if not bool(valid_all[U]):
        return None
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    if prev_v5 is not None:
        u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
        log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5, u_bef, all_racks, log_comb_cpu)
    else:
        log_v5 = np.zeros((M_tot,), dtype=np.float64)

    def _compute(lq: np.ndarray) -> dict[str, Any]:
        r_l, ev_l = gb._posterior_ratios_from_lp(lq, log_jac, log_v5, lp_lgt)
        r_s, ev_s = gb._posterior_ratios_from_lp(lq, log_jac, log_v5, lp_sp)
        # v1.3 logit_wp action-evidence BMA (uniform prior over 8 tiers)
        lw_l = ev_l - _lse(ev_l, axis=0); w_l = np.exp(np.clip(lw_l, -700.0, 0.0)); w_l /= w_l.sum()
        rb_lgt = float(np.dot(w_l, r_l))
        # NEW: 0-parameter spread action-evidence BMA (uniform prior over 8 spread tiers!)
        lw_s = ev_s - _lse(ev_s, axis=0); w_s = np.exp(np.clip(lw_s, -700.0, 0.0)); w_s /= w_s.sum()
        rb_sp = float(np.dot(w_s, r_s))
        # ALSO: exact joint 16-tier BMA (8 logit + 8 spread, uniform prior — 0 extra params!)
        ev_16 = np.concatenate([ev_l, ev_s]); r_16 = np.concatenate([r_l, r_s])
        lw_16 = ev_16 - _lse(ev_16, axis=0); w_16 = np.exp(np.clip(lw_16, -700.0, 0.0)); w_16 /= w_16.sum()
        rb_16 = float(np.dot(w_16, r_16))
        return {"rb_lgt": rb_lgt, "rb_sp": rb_sp, "rb_16": rb_16, "rs": r_s.tolist()}

    cf = _compute(log_q_full)
    if is_exact or log_q_a is None or log_q_b is None:
        ca = cb = cf
    else:
        ca = _compute(log_q_a); cb = _compute(log_q_b)

    return {"bag_before": bag_bef, "bag_after": bag_a, "f": cf, "a": ca, "b": cb}


def _worker(args: tuple) -> list[tuple[str, list[dict[str, Any]]]]:
    gpu_id, weights_dir, n_prop, jobs = args
    os.environ["OMP_NUM_THREADS"] = "2"; os.environ["MKL_NUM_THREADS"] = "2"; os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_lgt_t = torch.tensor(DEFAULT_LOGIT_Q_BETA_GRID, device=device, dtype=torch.float64)
    b_sp8_t = torch.tensor(BETA_SP8, device=device, dtype=torch.float64)

    out_bundle = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as pvec, VecGameEnv(ctx, batch_size=512, num_threads=4) as wvec:
            for pop, items in jobs:
                games_out = []
                for it in items:
                    turns_out = []
                    ht = PublicHistoryTracker(hist_len=12); prev_v5 = None
                    if pop.startswith("macondo"):
                        seed = int(it["seed"]); g = it["game"]; ss = int(g["start_seat"])
                        rng = np.random.default_rng(seed * 131 + ss * 7 + 99)
                        vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([ss], dtype=np.int32))
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        for t in g["turns"]:
                            if bool(obs.game_over[0]): break
                            lo = int(csr.move_offsets[0]); bt_b = obs.board_tiles[0].copy(); bb_b = obs.board_is_blank[0].copy(); rk_b = obs.my_rack[0].copy()
                            mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                            if mi < lo: break
                            ml = mi - lo
                            if int(t["mover"]) == 1:
                                pvec.copy_slot_from(vec, 0, 0); bag_bef = int(obs.bag_size[0])
                                pub = extract_public_opp_move(bt_b, bag_bef, csr, mi)
                                lsc = int(csr.score[mi]); lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                                lv_t = (rk_b.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                                if not bool(obs.game_over[0]) and int(obs.bag_size[0]) >= 1:
                                    if int(pub.move_type) == 0:
                                        rec = _eval_turn_both_bma(wvec, pvec, obs, pub, lv_t, q_pol, prev_v5, log_comb_cpu, n_prop, rng, b_lgt_t, b_sp8_t)
                                        if rec is not None: turns_out.append(rec)
                                    prev_v5 = _update_v5_state(v5_pol, obs, pvec, bt_b, pub, lsc, ht, rng)
                                    kk = max(0, int(obs.opp_rack_size[0]) - min(bag_bef, int(pub.tiles_played))) if int(pub.move_type) == 0 else max(0, 7 - int(pub.tiles_played))
                                    ht.push(pub, lsc, lsp, kk)
                            else:
                                obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if turns_out: games_out.append({"gid": it["gid"], "turns": turns_out})
                    else:
                        # Exact repaired human GCG replay matching `gbc._collect_human_repaired_in_worker` (58g/531t)!
                        p_gcg = Path(str(it))
                        rng = np.random.default_rng(gbc._det_seed(p_gcg.name, 23))
                        lines = p_gcg.read_text(encoding="utf-8", errors="replace").splitlines()
                        turn_lines = [i for i, l in enumerate(lines) if l.startswith(">")]
                        prev_v5_by_seat: dict[int, dict | None] = {0: None, 1: None}
                        for ti in range(1, len(turn_lines)):
                            cur_idx = turn_lines[ti]
                            parts = lines[cur_idx].split()
                            if len(parts) < 3:
                                continue
                            my_rack_str = parts[1]
                            prefix = "\n".join(lines[:cur_idx])
                            try:
                                payload = redact_gcg_to_public_payload(prefix, my_rack_str)
                                pub_st = reconstruct_public_state(payload, hist_len=int(v5_pol.model.config.hist_len))
                            except Exception:
                                continue
                            if pub_st.last_public_opp_move is None or pub_st.prev_opp_cgp is None:
                                continue
                            p_parts = lines[turn_lines[ti - 1]].split()
                            if len(p_parts) < 3:
                                continue
                            opp_rack_before = rack_str_to_counts(p_parts[1])
                            pm = pub_st.last_public_opp_move
                            seat_opp = (ti - 1) & 1
                            vec.load_cgp(pub_st.current_cgp, slot=0, turn_number=pub_st.turn_number)
                            obs_a, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            pvec.load_cgp(pub_st.prev_opp_cgp, slot=0, turn_number=pub_st.prev_opp_turn_number)
                            pvec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            if int(obs_a.bag_size[0]) >= 1 and int(pm.move_type) == 0 and pm.placed_counts is not None:
                                lv_true = opp_rack_before.astype(np.int64) - pm.placed_counts.astype(np.int64)
                                if np.all(lv_true >= 0):
                                    rec = _eval_turn_both_bma(
                                        wvec, pvec, obs_a, pm, lv_true.astype(np.uint8), q_pol,
                                        prev_v5_by_seat[seat_opp], log_comb_cpu, n_prop, rng, b_lgt_t, b_sp8_t,
                                    )
                                    if rec is not None:
                                        turns_out.append(rec)
                            v5_p: dict = {}
                            v5_pol.infer(obs_a, pvec, pub_st.prev_opp_board_tiles, pm, int(pub_st.last_opp_score), pub_st.opp_hist_array, rng, out_params=v5_p)
                            if int(pm.move_type) == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                                eff_sc = float(v5_p.get("eff_scale", 1.0))
                                prev_v5_by_seat[seat_opp] = {
                                    "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                    "f_logits": (v5_p["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                                    "k_keep": int(v5_p["k_keep"]),
                                    "eps": float(v5_p.get("eps", v5_pol.defensive_eps)),
                                    "u_after": obs_a.unseen_counts[0].copy(),
                                }
                            else:
                                prev_v5_by_seat[seat_opp] = None
                        if turns_out:
                            games_out.append({"gid": p_gcg.name, "turns": turns_out})
                out_bundle.append((pop, games_out))
    finally:
        v5_pol.close(); ctx.close()
    return out_bundle


def main() -> int:
    t0 = time.time()
    w0_prop, w1_prop = pn._fit_c1_proper_from_cache()

    all_tr = []
    with open("artifacts/r13/phase1a_traces.jsonl") as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                all_tr.append({"gid": f"mac_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
    mac_new = all_tr[768:1024]
    hum_sealed = set(json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())["human_sealed_test_files"])
    hum_dev = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]

    print(f"[N=2048 Jackknife: Spread-BMA vs v1.3 vs C1_proper] 256 Macondo + repaired human_dev (69 sealed UNTOUCHED)...", flush=True)
    ctx_mp = mp.get_context("spawn")
    w_args = [(g, "artifacts/weights/v1.3/nwl23", 2048, [("macondo_256g", mac_new[g::8]), ("human_dev", hum_dev[g::8])]) for g in range(8)]
    with ctx_mp.Pool(8) as pool:
        res = pool.map(_worker, w_args)
    mac_gs, hum_gs = [], []
    for r in res:
        for pop, gs in r:
            (mac_gs if pop == "macondo_256g" else hum_gs).extend(gs)

    def _eval_turn_m(t: dict, blk: str, m: str) -> float:
        d = t[blk]; x = min(1.0, float(t["bag_before"]) / 86.0)
        if m == "v13_lgt_bma":
            r = (1.0 - EPS_V13) * d["rb_lgt"] + EPS_V13
        elif m == "sp_bma_0param":
            r = (1.0 - EPS_V13) * d["rb_sp"] + EPS_V13
        elif m == "joint16_bma":
            r = (1.0 - EPS_V13) * d["rb_16"] + EPS_V13
        elif m == "C1_proper":
            w = (1.0 - x) * w0_prop + x * w1_prop
            r = float(w[0]) + float(np.dot(w[1:], d["rs"]))
        else:
            raise ValueError(m)
        return math.log2(max(1e-12, r))

    mnames = ("v13_lgt_bma", "sp_bma_0param", "joint16_bma", "C1_proper")
    rep: dict[str, Any] = {}
    for pname, gs in [("macondo_256g_n2048", mac_gs), ("human_dev_repaired_n2048", hum_gs)]:
        print(f"\n=== {pname} ({len(gs)} games, {sum(len(g['turns']) for g in gs)} turns) ===", flush=True)
        rep[pname] = {}
        for filt, pred in [("all", lambda b: True), ("le14", lambda b: b <= 14), ("ge15", lambda b: b >= 15)]:
            rep[pname][filt] = {}
            pg_f = {m: [] for m in mnames}; pg_jk = {m: [] for m in mnames}
            for g in gs:
                ts = [t for t in g["turns"] if pred(t["bag_after"])]
                if not ts: continue
                for m in mnames:
                    sf = np.asarray([_eval_turn_m(t, "f", m) for t in ts])
                    sa = np.asarray([_eval_turn_m(t, "a", m) for t in ts])
                    sb = np.asarray([_eval_turn_m(t, "b", m) for t in ts])
                    pg_f[m].append(sf); pg_jk[m].append(2.0 * sf - 0.5 * (sa + sb))
            G = len(pg_f["v13_lgt_bma"]); rng = np.random.default_rng(42)
            ref_jk = np.concatenate(pg_jk["v13_lgt_bma"])
            print(f"  [{filt}]", flush=True)
            for m in mnames:
                ff = np.concatenate(pg_f[m]); fjk = np.concatenate(pg_jk[m])
                k5 = max(1, int(math.ceil(0.05 * ff.size)))
                db = np.empty(2000)
                for bi in range(2000):
                    idx = rng.integers(0, G, size=G)
                    db[bi] = float((np.concatenate([pg_jk[m][i] for i in idx]) - np.concatenate([pg_jk["v13_lgt_bma"][i] for i in idx])).mean())
                st = {
                    "n_turns": int(ff.size), "n_games": G,
                    "jk": round(float(fjk.mean()), 4), "n2048": round(float(ff.mean()), 4),
                    "djk": round(float((fjk - ref_jk).mean()), 4), "se": round(float(db.std(ddof=1)), 4),
                    "ci95": [round(float(np.percentile(db, 2.5)), 4), round(float(np.percentile(db, 97.5)), 4)],
                    "cvar5": round(float(np.sort(ff)[:k5].mean()), 4),
                    "miss_lt_m2": round(100.0 * float(np.mean(ff < -2.0)), 2),
                }
                rep[pname][filt][m] = st
                print(f"    {m:14s}: JK={st['jk']:+.4f} (N2048={st['n2048']:+.4f}) | dJK={st['djk']:+.4f}±{st['se']:.4f} {st['ci95']} | CVaR5={st['cvar5']:+.3f} miss<-2={st['miss_lt_m2']:.2f}%", flush=True)

    # ALLETEN Ply 22 exact marginals for sp_bma_0param & joint16_bma!
    rel = load_release_defaults("artifacts/weights/v1.3/nwl23", preset="search")
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)
    device = "cuda:0"; ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb = v5_pol.model.log_comb_table.detach().cpu().float(); rng = np.random.default_rng(42)
    with VecGameEnv(ctx, batch_size=1, num_threads=1) as va, VecGameEnv(ctx, batch_size=1, num_threads=1) as vp, VecGameEnv(ctx, batch_size=512, num_threads=2) as wv:
        va.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number); obs_20, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vp.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number); vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        v5_p20 = {}; v5_pol.infer(obs_20, vp, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
        prev_v5 = {"pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0), "f_logits": (v5_p20["f_keep"].detach().cpu().float() * float(v5_p20["eff_scale"])).unsqueeze(0), "k_keep": int(v5_p20["k_keep"]), "u_after": obs_20.unseen_counts[0].copy(), "eps": float(v5_pol.defensive_eps)}
        va.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number); obs_22, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vp.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number); vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        unseen = obs_22.unseen_counts[0].copy()
        uniq_lvs = enumerate_multiset_leaves(unseen, 6); log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, 6); p0 = np.exp(log_p0); p0 /= p0.sum()
        U = uniq_lvs.shape[0]; placed = pub_22.last_public_opp_move.placed_counts.astype(np.uint8); racks = uniq_lvs + placed[None, :]
        log_jac = g2b._log_rack_leave_jacobian(uniq_lvs, placed)
        log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb)
        lp_l = np.full((8, U), -1e9); lp_s = np.full((8, U), -1e9)
        for s0 in range(0, U, 512):
            s1 = min(s0 + 512, U); nu = s1 - s0
            src = np.full((512,), -1, dtype=np.int32); src[:nu] = 0; rp = np.zeros((512, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
            oi, ci = wv.fork_set_mover_rack_csr(vp, src, rp, sort_by_equity=False, sort_moves=False)
            with torch.inference_mode():
                _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(512, dtype=np.int32), use_coarse_filter=False)
            wp_np = np.clip(q_wp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4); lgt_np = np.log(wp_np / (1.0 - wp_np))
            sp_np = q_sp_t.cpu().numpy().astype(np.float64)
            for i in range(nu):
                lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
                ml = _match_placement_in_csr(ci, lo_i, hi_i, pub_22.last_public_opp_move)
                if ml < 0: continue
                sl = lgt_np[lo_i:hi_i]; ml_v = float(sl.max()); dl = sl - ml_v; al = float(sl[ml]) - ml_v
                for bi, b in enumerate(DEFAULT_LOGIT_Q_BETA_GRID):
                    lp_l[bi, s0 + i] = b * al - float(np.log(np.sum(np.exp(np.clip(b * dl, -700.0, 0.0)))))
                ss = sp_np[lo_i:hi_i]; ms_v = float(ss.max()); ds = ss - ms_v; as_ = float(ss[ml]) - ms_v
                for bi, b in enumerate(BETA_SP8):
                    lp_s[bi, s0 + i] = b * as_ - float(np.log(np.sum(np.exp(np.clip(b * ds, -700.0, 0.0)))))
        log_pr = log_p0 + log_jac + log_v5_lag; log_zp = _lse(log_pr, axis=0)
        print("\n=== ALLETEN Ply 22 Exact Marginals (U=1201) ===", flush=True)
        true_lv = rack_str_to_counts("EIRSTU")
        idx_t = int(np.flatnonzero(np.all(uniq_lvs == true_lv[None, :], axis=1))[0])
        for nm, lp_m in [("v13_lgt_bma", lp_l), ("sp_bma_0param", lp_s), ("joint16_bma", np.vstack([lp_l, lp_s]))]:
            K = lp_m.shape[0]; ev = np.empty(K); wt = np.empty((K, U))
            for bi in range(K):
                lj = log_pr + lp_m[bi]; lz = _lse(lj, axis=0); ev[bi] = lz - log_zp
                wt[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt[bi] /= wt[bi].sum()
            lw = ev - _lse(ev, axis=0); wm = np.exp(np.clip(lw, -700.0, 0.0)); wm /= wm.sum()
            w_post = (1.0 - EPS_V13) * (wm[:, None] * wt).sum(axis=0) + EPS_V13 * p0; w_post /= w_post.sum()
            p_s = float(w_post[uniq_lvs[:, 19] > 0].sum()); p_e = float(w_post[uniq_lvs[:, 5] > 0].sum())
            p_ers = float(w_post[(uniq_lvs[:, 5] > 0) & (uniq_lvs[:, 18] > 0) & (uniq_lvs[:, 19] > 0)].sum())
            bits_t = math.log2(float(w_post[idx_t]) / float(p0[idx_t]))
            print(f"  {nm:14s}: P(S)={100*p_s:.1f}% P(E)={100*p_e:.1f}% P(ERS)={100*p_ers:.1f}% EIRSTU={100*w_post[idx_t]:.2f}% ({bits_t:+.3f}b)", flush=True)
    v5_pol.close(); ctx.close()

    out_p = Path("runs/r16-spread-bma-n2048/report.json"); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
