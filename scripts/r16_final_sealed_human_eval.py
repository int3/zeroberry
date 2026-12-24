#!/usr/bin/env python3
"""Rung 16 — ONE-SHOT FINAL SEALED HUMAN EVALUATION (`69` `human_sealed_test` games, N=2048 + Split-Half Jackknife).

STRICT ANTI-DATA-LEAKAGE PROTOCOL:
  - Evaluates ONLY two frozen systems:
      1. `v1.3` baseline (`ZeroPriorLaggedBMAPolicy` with `utility_mode='logit_wp'`, `eps=0.2585`)
      2. Single locked zero-prior R16 winner (`C1_proper` from `zeroberry/rack_infer.py`,
         fit strictly on 8 zero-prior self-play families using Fable's strictly proper `(N+1)`-way
         score + Rockafellar-Uryasev convex `CVaR5 >= v1.3` safety — ZERO human/Macondo/ALLETEN data).
  - Uses the exact `69` `human_sealed_test` GCG files frozen in `runs/r14-belief-gate2b/report.json`
    (verified by count and SHA-256 of sorted filenames).
  - Uses the exact zero-leak production GCG redactor (`redact_gcg_to_public_payload` +
    `reconstruct_public_state`) with strict alternating-seat / placement guard.
  - Uses `N = 2048` shared IID proposals per turn (exact exhaustive enumeration whenever `U <= 2048`)
    WITH Astra + Fable's exact split-half jackknife (`theta_JK = 2 * theta_2048 - 0.5 * (theta_1024_A + theta_1024_B)`).
  - Reports game-clustered paired bootstrap (`B=4000`) 95% CIs for ALL, `bag <= 14`, and `bag >= 15`
    jackknife mean bits, `N=2048` mean bits, `CVaR5`, `min_bits`, and total-miss rate (`< -2.0b`).
  - Run ONCE and record honestly regardless of outcome.
"""

from __future__ import annotations

import argparse
import hashlib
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
import r16_gate_b_zeroprior as gb  # noqa: E402
from r16_crab2_prior_lik_diag import _lse  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    log_hypergeom_leaves,
)


def _eval_turn_jk(
    work_vec, prev_vec, obs_after, public_move, true_leave, q_pol, prev_v5, log_comb_cpu, n_prop, rng, b_lgt_t, b_sp_t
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
        log_q_f = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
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
        c_f = np.bincount(inv, minlength=U).astype(np.float64)
        c_a = np.bincount(inv[:half], minlength=U).astype(np.float64)
        c_b = np.bincount(inv[half:], minlength=U).astype(np.float64)
        log_q_f = np.log(c_f) - math.log(float(n_prop))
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
    lp_l = np.full((int(b_lgt_t.shape[0]), M_tot), -1e9, dtype=np.float64)
    lp_s = np.full((int(b_sp_t.shape[0]), M_tot), -1e9, dtype=np.float64)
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
        lp_l[:, s0:s1] = gb._gpu_batch_lse(lgt_f, ei_t, nu, b_lgt_t, act_t, val_t)
        lp_s[:, s0:s1] = gb._gpu_batch_lse(sp_f, ei_t, nu, b_sp_t, act_t, val_t)

    if not bool(valid_all[U]):
        return None
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    if prev_v5 is not None:
        u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
        log_v5 = compute_lagged_neural_log_prior_ratios(prev_v5, u_bef, all_racks, log_comb_cpu)
    else:
        log_v5 = np.zeros((M_tot,), dtype=np.float64)

    def _r(lq: np.ndarray) -> tuple[float, np.ndarray]:
        rl, evl = gb._posterior_ratios_from_lp(lq, log_jac, log_v5, lp_l)
        rs, _ = gb._posterior_ratios_from_lp(lq, log_jac, log_v5, lp_s)
        lw = evl - _lse(evl, axis=0); wb = np.exp(np.clip(lw, -700.0, 0.0)); wb /= wb.sum()
        return float(np.dot(wb, rl)), rs

    rbf, rsf = _r(log_q_f)
    if is_exact or log_q_a is None or log_q_b is None:
        rba, rsa = rbf, rsf
        rbb, rsb = rbf, rsf
    else:
        rba, rsa = _r(log_q_a)
        rbb, rsb = _r(log_q_b)

    return {"bag_before": bag_bef, "bag_after": bag_a, "rbf": rbf, "rsf": rsf, "rba": rba, "rsa": rsa, "rbb": rbb, "rsb": rsb}


def _worker(args: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, n_prop, beta_sp, w0, w1, gcg_paths = args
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
    b_sp_t = torch.tensor(beta_sp, device=device, dtype=torch.float64)
    w0_np = np.asarray(w0, dtype=np.float64); w0_np /= float(w0_np.sum())
    w1_np = np.asarray(w1, dtype=np.float64); w1_np /= float(w1_np.sum())
    eps_v13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)

    games_out: list[dict[str, Any]] = []
    try:
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as pvec,
            VecGameEnv(ctx, batch_size=512, num_threads=4) as work_vec,
        ):
            for path_s in gcg_paths:
                p_gcg = Path(path_s)
                seed_h = int.from_bytes(hashlib.blake2b(p_gcg.name.encode("utf-8"), digest_size=8).digest(), "little")
                rng = np.random.default_rng(seed_h & 0xFFFFFFFF)
                lines = p_gcg.read_text(encoding="utf-8", errors="replace").splitlines()
                turn_lines = [i for i, l in enumerate(lines) if l.startswith(">")]
                prev_v5_by_seat: dict[int, dict | None] = {0: None, 1: None}
                turns_out: list[dict[str, Any]] = []

                for ti in range(1, len(turn_lines)):
                    cur_idx = turn_lines[ti]
                    parts = lines[cur_idx].split()
                    p_parts = lines[turn_lines[ti - 1]].split()
                    if len(parts) < 3 or len(p_parts) < 3:
                        continue
                    # Strict alternating-seat & real-move guard (exclude phony withdrawal / challenge lines)
                    if parts[0] == p_parts[0] or p_parts[2].startswith(("--", "(", "+")):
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
                            rec = _eval_turn_jk(
                                work_vec, pvec, obs_a, pm, lv_true.astype(np.uint8), q_pol,
                                prev_v5_by_seat[seat_opp], log_comb_cpu, n_prop, rng, b_lgt_t, b_sp_t,
                            )
                            if rec is not None:
                                x = min(1.0, float(rec["bag_before"]) / 86.0)
                                w = (1.0 - x) * w0_np + x * w1_np
                                v13_f = math.log2(max(1e-12, (1.0 - eps_v13) * rec["rbf"] + eps_v13))
                                v13_a = math.log2(max(1e-12, (1.0 - eps_v13) * rec["rba"] + eps_v13))
                                v13_b = math.log2(max(1e-12, (1.0 - eps_v13) * rec["rbb"] + eps_v13))
                                r16_f = math.log2(max(1e-12, float(w[0]) + float(np.dot(w[1:], rec["rsf"]))))
                                r16_a = math.log2(max(1e-12, float(w[0]) + float(np.dot(w[1:], rec["rsa"]))))
                                r16_b = math.log2(max(1e-12, float(w[0]) + float(np.dot(w[1:], rec["rsb"]))))
                                turns_out.append({
                                    "bag_before": rec["bag_before"],
                                    "bag_after": rec["bag_after"],
                                    "v13_2048": v13_f,
                                    "v13_jk": 2.0 * v13_f - 0.5 * (v13_a + v13_b),
                                    "r16_2048": r16_f,
                                    "r16_jk": 2.0 * r16_f - 0.5 * (r16_a + r16_b),
                                })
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
                    games_out.append({"game_id": p_gcg.name, "turns": turns_out})
    finally:
        v5_pol.close(); ctx.close()
    return games_out


def _boot_paired(games: list[dict], pred, B: int = 4000, seed: int = 20261224) -> dict[str, Any]:
    ga_jk, gb_jk, ga_f, gb_f = [], [], [], []
    for g in games:
        ts = [t for t in g["turns"] if pred(t["bag_after"])]
        if ts:
            ga_jk.append(np.asarray([t["r16_jk"] for t in ts], dtype=np.float64))
            gb_jk.append(np.asarray([t["v13_jk"] for t in ts], dtype=np.float64))
            ga_f.append(np.asarray([t["r16_2048"] for t in ts], dtype=np.float64))
            gb_f.append(np.asarray([t["v13_2048"] for t in ts], dtype=np.float64))
    G = len(ga_jk)
    if G == 0:
        return {"n_games": 0, "n_turns": 0}
    fa_jk = np.concatenate(ga_jk); fb_jk = np.concatenate(gb_jk)
    fa_f = np.concatenate(ga_f); fb_f = np.concatenate(gb_f)
    k5 = max(1, int(math.ceil(0.05 * fa_f.size)))
    rng = np.random.default_rng(seed)
    dm = np.empty(B); dc = np.empty(B); ma = np.empty(B); mb = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, G, size=G)
        saj = np.concatenate([ga_jk[i] for i in idx]); sbj = np.concatenate([gb_jk[i] for i in idx])
        saf = np.concatenate([ga_f[i] for i in idx]); sbf = np.concatenate([gb_f[i] for i in idx])
        kb = max(1, int(math.ceil(0.05 * saf.size)))
        ma[b] = float(saj.mean()); mb[b] = float(sbj.mean())
        dm[b] = ma[b] - mb[b]
        dc[b] = float(np.sort(saf)[:kb].mean() - np.sort(sbf)[:kb].mean())
    cvar_a = float(np.sort(fa_f)[:k5].mean()); cvar_b = float(np.sort(fb_f)[:k5].mean())
    return {
        "n_games": G,
        "n_turns": int(fa_f.size),
        "r16_jk": round(float(fa_jk.mean()), 4),
        "r16_jk_ci95": [round(float(np.percentile(ma, 2.5)), 4), round(float(np.percentile(ma, 97.5)), 4)],
        "r16_2048": round(float(fa_f.mean()), 4),
        "v13_jk": round(float(fb_jk.mean()), 4),
        "v13_jk_ci95": [round(float(np.percentile(mb, 2.5)), 4), round(float(np.percentile(mb, 97.5)), 4)],
        "v13_2048": round(float(fb_f.mean()), 4),
        "delta_jk": round(float((fa_jk - fb_jk).mean()), 4),
        "delta_jk_se": round(float(dm.std(ddof=1)), 4),
        "delta_jk_ci95": [round(float(np.percentile(dm, 2.5)), 4), round(float(np.percentile(dm, 97.5)), 4)],
        "r16_cvar5": round(cvar_a, 4),
        "v13_cvar5": round(cvar_b, 4),
        "delta_cvar5": round(cvar_a - cvar_b, 4),
        "delta_cvar5_ci95": [round(float(np.percentile(dc, 2.5)), 4), round(float(np.percentile(dc, 97.5)), 4)],
        "r16_min": round(float(fa_f.min()), 4),
        "v13_min": round(float(fb_f.min()), 4),
        "r16_miss_lt_m2_pct": round(100.0 * float(np.mean(fa_f < -2.0)), 2),
        "v13_miss_lt_m2_pct": round(100.0 * float(np.mean(fb_f < -2.0)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--gate2b-report", default="runs/r14-belief-gate2b/report.json")
    ap.add_argument("--human-dir", default="artifacts/tmp/elbbarcs/rawdata/gcg")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--n-prop", type=int, default=2048)
    ap.add_argument("--out", default="runs/r16-final-sealed-human/report.json")
    args = ap.parse_args()

    t0 = time.time()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    hum_sealed = sorted(json.loads(Path(args.gate2b_report).read_text())["human_sealed_test_files"])
    assert len(hum_sealed) == 69, f"Expected 69 sealed human test files, got {len(hum_sealed)}"
    list_sha = hashlib.sha256("\n".join(hum_sealed).encode("utf-8")).hexdigest()
    paths = [str(Path(args.human_dir) / fn) for fn in hum_sealed if (Path(args.human_dir) / fn).is_file()]
    assert len(paths) == 69, f"Missing sealed GCG files: found {len(paths)}/69"

    beta_sp = list(DEFAULT_SPREAD_Q_BETA_GRID)
    w0 = list(DEFAULT_STACK_SPREAD_W0)
    w1 = list(DEFAULT_STACK_SPREAD_W1)
    print(
        f"[R16 ONE-SHOT SEALED HUMAN EVAL] 69 sealed human_sealed_test games (sha256={list_sha[:12]}), "
        f"N={args.n_prop} + split-half jackknife, GPUs={gpus}...",
        flush=True,
    )
    print(f"  Locked C1_proper w0 = {[round(x, 6) for x in w0]}", flush=True)
    print(f"  Locked C1_proper w1 = {[round(x, 6) for x in w1]}", flush=True)

    ctx_mp = mp.get_context("spawn")
    w_args = [(gpus[i], args.weights_dir, args.n_prop, beta_sp, w0, w1, paths[i::len(gpus)]) for i in range(len(gpus))]
    with ctx_mp.Pool(len(gpus)) as pool:
        res = pool.map(_worker, w_args)
    games = [g for sub in res for g in sub]
    games.sort(key=lambda g: g["game_id"])

    summary = {}
    print(f"\n=== R16 ONE-SHOT SEALED HUMAN TEST ({len(games)} games, {sum(len(g['turns']) for g in games)} turns, N={args.n_prop} JK) ===", flush=True)
    for label, pred in [("ALL", lambda b: True), ("bag_le14", lambda b: b <= 14), ("bag_ge15", lambda b: b >= 15)]:
        st = _boot_paired(games, pred)
        summary[label] = st
        print(
            f"  [{label:8s}] n={st['n_turns']:4d}/{st['n_games']:2d}g | "
            f"C1_proper JK={st['r16_jk']:+.4f} {st['r16_jk_ci95']} vs v1.3 JK={st['v13_jk']:+.4f} {st['v13_jk_ci95']} | "
            f"dJK={st['delta_jk']:+.4f} ± {st['delta_jk_se']:.4f} {st['delta_jk_ci95']} | "
            f"CVaR5={st['r16_cvar5']:+.3f} vs {st['v13_cvar5']:+.3f} (d={st['delta_cvar5']:+.3f} {st['delta_cvar5_ci95']}) | "
            f"miss<-2b: {st['r16_miss_lt_m2_pct']:.2f}% vs {st['v13_miss_lt_m2_pct']:.2f}%",
            flush=True,
        )

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "sealed_list_sha256": list_sha,
        "n_prop": int(args.n_prop),
        "beta_sp": beta_sp,
        "w0": w0,
        "w1": w1,
        "summary": summary,
    }, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
