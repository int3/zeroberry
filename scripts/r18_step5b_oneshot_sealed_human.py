#!/usr/bin/env python3
"""Rung 18 Step 5b — One-Shot Read-Only External Sealed Human Diagnostic (`69` games, N=2048 JK).

Strictly read-only diagnostic executed AFTER locking the zero-prior Rung 18 winner (`A7_nml2_0p`)
from zero-prior self-play Step 3a + Step 3d + Step 4 VAL H2H (ZERO human tuning/selection!).

Compares 3 frozen systems on the exact 69 `human_sealed_test` games (`N = 2048` + exact split-half JK):
  1. `r18_nml2_0p`: Locked Rung 18 0-new-param Shtarkov `NML(HG, BMA_spread(lag_v5(eps=0)))` (exact `-1.000b` floor)
  2. `v1.4_C1`:     Frozen Rung 16 19-param `C1_proper` (`belief_eps=0.1102`)
  3. `v1.3`:        Frozen Rung 14 `logit_wp` BMA (`eps=0.2585`, `belief_eps=0.1102`)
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


def _nml2_bits_from_bma(lq_u: np.ndarray, lpr_u: np.ndarray, lpr_t: float, lp_u: np.ndarray, lp_t: np.ndarray) -> tuple[float, float]:
    """Exact density-ratio Shtarkov NML2 `(bits, Z)` for `{HG, BMA(lpr, lp)}` on proposal weights `exp(lq_u)`."""
    K = lp_u.shape[0]
    q_u = np.exp(np.clip(lq_u - _lse(lq_u, axis=0), -700.0, 0.0))
    q_u /= float(q_u.sum())
    lw_b = lq_u + lpr_u
    lz_pr = _lse(lw_b, axis=0)
    log_ev = np.empty(K, dtype=np.float64)
    r_k_u = np.empty((K, lpr_u.size), dtype=np.float64)
    r_k_t = np.empty(K, dtype=np.float64)
    for k in range(K):
        lj = lw_b + lp_u[k]
        lz = _lse(lj, axis=0)
        log_ev[k] = lz - lz_pr
        r_k_u[k] = np.exp(np.clip((lpr_u + lp_u[k]) - lz, -700.0, 700.0))
        r_k_t[k] = math.exp(max(-700.0, min(700.0, (lpr_t + float(lp_t[k])) - lz)))
    lw_m = log_ev - _lse(log_ev, axis=0)
    wm = np.exp(np.clip(lw_m, -700.0, 0.0))
    wm /= float(wm.sum())
    r_u = wm @ r_k_u
    r_t = float(wm @ r_k_t)
    u_u = np.maximum(1.0, r_u)
    u_t = max(1.0, r_t)
    Z = float(q_u @ u_u)
    return math.log2(max(1e-300, u_t / max(1e-300, Z))), Z


def _eval_turn_jk(
    work_vec, prev_vec, obs_after, public_move, true_leave, q_pol,
    prev_v5_clean, prev_v5_v14, log_comb_cpu, n_prop, rng, b_lgt_t, b_sp_t,
    w0_np, w1_np, eps_v13,
) -> dict[str, Any] | None:
    bag_a = int(obs_after.bag_size[0])
    bag_bef = int(public_move.bag_before)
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

    B_w = int(work_vec.batch_size)
    dev = b_lgt_t.device
    lp_l = np.full((int(b_lgt_t.shape[0]), M_tot), -1e9, dtype=np.float64)
    lp_s = np.full((int(b_sp_t.shape[0]), M_tot), -1e9, dtype=np.float64)
    valid_all = np.zeros((M_tot,), dtype=bool)
    for s0 in range(0, M_tot, B_w):
        s1 = min(s0 + B_w, M_tot)
        nu = s1 - s0
        src = np.full((B_w,), -1, dtype=np.int32)
        src[:nu] = 0
        rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
        rp[:nu] = all_racks[s0:s1]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(prev_vec, src, rp, sort_by_equity=False, sort_moves=False)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
            )
        offsets = csr_inf.move_offsets
        total_m = int(offsets[nu])
        if total_m <= 0:
            continue
        act_idx = np.zeros((nu,), dtype=np.int64)
        valid = np.zeros((nu,), dtype=bool)
        for i in range(nu):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                continue
            ml = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if ml >= 0:
                act_idx[i] = lo + ml
                valid[i] = True
        valid_all[s0:s1] = valid
        env_ids = np.repeat(np.arange(nu, dtype=np.int64), np.diff(offsets[: nu + 1]))
        ei_t = torch.from_numpy(env_ids).to(dev)
        act_t = torch.from_numpy(act_idx).to(dev)
        val_t = torch.from_numpy(valid).to(dev)
        wp_f = q_wp_t[:total_m].double().clamp(1e-4, 1.0 - 1e-4)
        lgt_f = torch.log(wp_f / (1.0 - wp_f))
        sp_f = q_sp_t[:total_m].double()
        lp_l[:, s0:s1] = gb._gpu_batch_lse(lgt_f, ei_t, nu, b_lgt_t, act_t, val_t)
        lp_s[:, s0:s1] = gb._gpu_batch_lse(sp_f, ei_t, nu, b_sp_t, act_t, val_t)

    if not bool(valid_all[U]):
        return None
    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
    if prev_v5_clean is not None:
        log_v5_c = compute_lagged_neural_log_prior_ratios(prev_v5_clean, u_bef, all_racks, log_comb_cpu)
        log_v5_14 = compute_lagged_neural_log_prior_ratios(prev_v5_v14, u_bef, all_racks, log_comb_cpu)
    else:
        log_v5_c = np.zeros((M_tot,), dtype=np.float64)
        log_v5_14 = np.zeros((M_tot,), dtype=np.float64)

    lpr_c_u, lpr_c_t = log_jac[:U] + log_v5_c[:U], float(log_jac[U] + log_v5_c[U])
    x = min(1.0, float(bag_bef) / 86.0)
    w_s = (1.0 - x) * w0_np + x * w1_np

    def _scores(lq: np.ndarray) -> tuple[float, float, float, float]:
        # NML2 (clean lag_v5(eps=0))
        b_nml2, z_nml2 = _nml2_bits_from_bma(lq, lpr_c_u, lpr_c_t, lp_s[:, :U], lp_s[:, U])
        # v1.3 and v1.4 (lag_v5(eps=0.1102))
        rl, evl = gb._posterior_ratios_from_lp(lq, log_jac, log_v5_14, lp_l)
        rs, _ = gb._posterior_ratios_from_lp(lq, log_jac, log_v5_14, lp_s)
        lw = evl - _lse(evl, axis=0)
        wb = np.exp(np.clip(lw, -700.0, 0.0))
        wb /= wb.sum()
        b_v13 = math.log2(max(1e-12, (1.0 - eps_v13) * float(np.dot(wb, rl)) + eps_v13))
        b_v14 = math.log2(max(1e-12, float(w_s[0]) + float(np.dot(w_s[1:], rs))))
        return b_nml2, b_v14, b_v13, z_nml2

    nml2_f, v14_f, v13_f, z_f = _scores(log_q_f)
    if is_exact or log_q_a is None or log_q_b is None:
        nml2_a, v14_a, v13_a = nml2_f, v14_f, v13_f
        nml2_b, v14_b, v13_b = nml2_f, v14_f, v13_f
    else:
        nml2_a, v14_a, v13_a, _ = _scores(log_q_a)
        nml2_b, v14_b, v13_b, _ = _scores(log_q_b)

    return {
        "bag_before": bag_bef,
        "bag_after": bag_a,
        "nml2_z": z_f,
        "nml2_2048": nml2_f,
        "nml2_jk": 2.0 * nml2_f - 0.5 * (nml2_a + nml2_b),
        "v14_2048": v14_f,
        "v14_jk": 2.0 * v14_f - 0.5 * (v14_a + v14_b),
        "v13_2048": v13_f,
        "v13_jk": 2.0 * v13_f - 0.5 * (v13_a + v13_b),
    }


def _worker(args: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, n_prop, gcg_paths = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=2,
    )
    eps_v5_14 = float(rel.get("belief_eps", 0.1102))
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_lgt_t = torch.tensor(DEFAULT_LOGIT_Q_BETA_GRID, device=device, dtype=torch.float64)
    b_sp_t = torch.tensor(DEFAULT_SPREAD_Q_BETA_GRID, device=device, dtype=torch.float64)
    w0_np = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64)
    w0_np /= float(w0_np.sum())
    w1_np = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64)
    w1_np /= float(w1_np.sum())
    eps_v13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)

    games_out: list[dict[str, Any]] = []
    try:
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as pvec,
            VecGameEnv(ctx, batch_size=512, num_threads=8) as work_vec,
        ):
            for path_s in gcg_paths:
                p_gcg = Path(path_s)
                seed_h = int.from_bytes(hashlib.blake2b(p_gcg.name.encode("utf-8"), digest_size=8).digest(), "little")
                rng = np.random.default_rng(seed_h & 0xFFFFFFFF)
                lines = p_gcg.read_text(encoding="utf-8", errors="replace").splitlines()
                turn_lines = [i for i, l in enumerate(lines) if l.startswith(">")]
                prev_v5_clean: dict[int, dict | None] = {0: None, 1: None}
                prev_v5_v14: dict[int, dict | None] = {0: None, 1: None}
                turns_out: list[dict[str, Any]] = []

                for ti in range(1, len(turn_lines)):
                    cur_idx = turn_lines[ti]
                    parts = lines[cur_idx].split()
                    p_parts = lines[turn_lines[ti - 1]].split()
                    if len(parts) < 3 or len(p_parts) < 3:
                        continue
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
                                prev_v5_clean[seat_opp], prev_v5_v14[seat_opp], log_comb_cpu,
                                n_prop, rng, b_lgt_t, b_sp_t, w0_np, w1_np, eps_v13,
                            )
                            if rec is not None:
                                turns_out.append(rec)
                    v5_p: dict = {}
                    v5_pol.infer(obs_a, pvec, pub_st.prev_opp_board_tiles, pm, int(pub_st.last_opp_score), pub_st.opp_hist_array, rng, out_params=v5_p, skip_sampling=True)
                    if int(pm.move_type) == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                        eff_sc = float(v5_p.get("eff_scale", 1.0))
                        base_st = {
                            "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                            "f_logits": (v5_p["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                            "k_keep": int(v5_p["k_keep"]),
                            "u_after": obs_a.unseen_counts[0].copy(),
                        }
                        prev_v5_clean[seat_opp] = dict(base_st, eps=0.0)
                        prev_v5_v14[seat_opp] = dict(base_st, eps=eps_v5_14)
                    else:
                        prev_v5_clean[seat_opp] = None
                        prev_v5_v14[seat_opp] = None
                if turns_out:
                    games_out.append({"game_id": p_gcg.name, "turns": turns_out})
    finally:
        v5_pol.close()
        ctx.close()
    return games_out


def _summarize(games: list[dict], pred, B: int = 4000, seed: int = 20261225) -> dict[str, Any]:
    names = ("nml2", "v14", "v13")
    by_g_jk: dict[str, list[np.ndarray]] = {k: [] for k in names}
    by_g_f: dict[str, list[np.ndarray]] = {k: [] for k in names}
    zs: list[float] = []
    for g in games:
        ts = [t for t in g["turns"] if pred(t["bag_after"])]
        if ts:
            for k in names:
                by_g_jk[k].append(np.asarray([t[f"{k}_jk"] for t in ts], dtype=np.float64))
                by_g_f[k].append(np.asarray([t[f"{k}_2048"] for t in ts], dtype=np.float64))
            zs.extend(float(t["nml2_z"]) for t in ts)
    G = len(by_g_jk["nml2"])
    if G == 0:
        return {"n_games": 0, "n_turns": 0}
    flat_jk = {k: np.concatenate(by_g_jk[k]) for k in names}
    flat_f = {k: np.concatenate(by_g_f[k]) for k in names}
    n_t = int(flat_f["nml2"].size)
    k5 = max(1, int(math.ceil(0.05 * n_t)))

    rng = np.random.default_rng(seed)
    boot_m = {k: np.empty(B) for k in names}
    boot_d14 = np.empty(B)
    boot_d13 = np.empty(B)
    boot_c14 = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, G, size=G)
        s_jk = {k: np.concatenate([by_g_jk[k][i] for i in idx]) for k in names}
        s_f = {k: np.concatenate([by_g_f[k][i] for i in idx]) for k in names}
        kb = max(1, int(math.ceil(0.05 * s_f["nml2"].size)))
        for k in names:
            boot_m[k][b] = float(s_jk[k].mean())
        boot_d14[b] = boot_m["nml2"][b] - boot_m["v14"][b]
        boot_d13[b] = boot_m["nml2"][b] - boot_m["v13"][b]
        boot_c14[b] = float(np.sort(s_f["nml2"])[:kb].mean() - np.sort(s_f["v14"])[:kb].mean())

    out: dict[str, Any] = {
        "n_games": G,
        "n_turns": n_t,
        "nml2_mean_z": round(float(np.mean(zs)), 4),
    }
    for k in names:
        out[k] = {
            "jk": round(float(flat_jk[k].mean()), 4),
            "jk_ci95": [round(float(np.percentile(boot_m[k], 2.5)), 4), round(float(np.percentile(boot_m[k], 97.5)), 4)],
            "n2048": round(float(flat_f[k].mean()), 4),
            "cvar5": round(float(np.sort(flat_f[k])[:k5].mean()), 4),
            "q01": round(float(np.percentile(flat_f[k], 1.0)), 4),
            "min": round(float(flat_f[k].min()), 4),
            "miss_lt_m2_pct": round(100.0 * float(np.mean(flat_f[k] < -2.0)), 2),
        }
    out["nml2_minus_v14_jk"] = round(float((flat_jk["nml2"] - flat_jk["v14"]).mean()), 4)
    out["nml2_minus_v14_jk_ci95"] = [round(float(np.percentile(boot_d14, 2.5)), 4), round(float(np.percentile(boot_d14, 97.5)), 4)]
    out["nml2_minus_v14_cvar5"] = round(out["nml2"]["cvar5"] - out["v14"]["cvar5"], 4)
    out["nml2_minus_v14_cvar5_ci95"] = [round(float(np.percentile(boot_c14, 2.5)), 4), round(float(np.percentile(boot_c14, 97.5)), 4)]
    out["nml2_minus_v13_jk"] = round(float((flat_jk["nml2"] - flat_jk["v13"]).mean()), 4)
    out["nml2_minus_v13_jk_ci95"] = [round(float(np.percentile(boot_d13, 2.5)), 4), round(float(np.percentile(boot_d13, 97.5)), 4)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.4/nwl23")
    ap.add_argument("--gate2b-report", default="runs/r14-belief-gate2b/report.json")
    ap.add_argument("--human-dir", default="artifacts/tmp/elbbarcs/rawdata/gcg")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--n-prop", type=int, default=2048)
    ap.add_argument("--out", default="runs/r18-step5b-oneshot-sealed-human/report.json")
    args = ap.parse_args()

    t0 = time.time()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    hum_sealed = sorted(json.loads(Path(args.gate2b_report).read_text())["human_sealed_test_files"])
    assert len(hum_sealed) == 69
    list_sha = hashlib.sha256("\n".join(hum_sealed).encode("utf-8")).hexdigest()
    paths = [str(Path(args.human_dir) / fn) for fn in hum_sealed if (Path(args.human_dir) / fn).is_file()]
    assert len(paths) == 69

    print(f"[R18 Step 5b ONE-SHOT SEALED HUMAN] 69 games (sha256={list_sha[:12]}), N={args.n_prop} JK...", flush=True)
    ctx_mp = mp.get_context("spawn")
    w_args = [(gpus[i], args.weights_dir, args.n_prop, paths[i::len(gpus)]) for i in range(len(gpus))]
    with ctx_mp.Pool(len(gpus)) as pool:
        res = pool.map(_worker, w_args)
    games = [g for sub in res for g in sub]
    games.sort(key=lambda g: g["game_id"])

    summary = {}
    print(f"\n=== R18 STEP 5b ONE-SHOT SEALED HUMAN ({len(games)}g, {sum(len(g['turns']) for g in games)} turns, N={args.n_prop} JK) ===", flush=True)
    for label, pred in [("ALL", lambda b: True), ("bag_le14", lambda b: b <= 14), ("bag_ge15", lambda b: b >= 15)]:
        st = _summarize(games, pred)
        summary[label] = st
        print(
            f"  [{label:8s}] n={st['n_turns']:4d}/{st['n_games']:2d}g (Z={st['nml2_mean_z']:.3f}) | "
            f"NML2 JK={st['nml2']['jk']:+.4f} (CVaR5={st['nml2']['cvar5']:+.3f}, min={st['nml2']['min']:+.3f}, <m2={st['nml2']['miss_lt_m2_pct']:.2f}%) | "
            f"v1.4 JK={st['v14']['jk']:+.4f} (CVaR5={st['v14']['cvar5']:+.3f}, min={st['v14']['min']:+.3f}, <m2={st['v14']['miss_lt_m2_pct']:.2f}%) | "
            f"d(NML2-v14)={st['nml2_minus_v14_jk']:+.4f} {st['nml2_minus_v14_jk_ci95']} | dCVaR5={st['nml2_minus_v14_cvar5']:+.3f} {st['nml2_minus_v14_cvar5_ci95']}",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "sealed_list_sha256": list_sha,
        "n_prop": int(args.n_prop),
        "locked_winner": "A7_nml2_0p",
        "summary": summary,
    }, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
