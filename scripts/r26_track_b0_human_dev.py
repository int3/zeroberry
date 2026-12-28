#!/usr/bin/env python3
"""Rung 26 Track B — B0 Midgame Belief Bits on Non-Sealed Human DEV (75 NWL games).

Strictly excludes all 69 R14-18 sealed human test games (`runs/r14-belief-gate2b/report.json`).
Evaluates exact normalized N=2048 split-half jackknife log-loss gain in bits over Uniform (0.000 bits)
for 4 frozen zero-prior arms across pre-declared bag strata (`bag 1..14`, `15..28`, `29..49`, `50+`, `mid>=15`):
  1. `v15_nml2`:        Deployed Shtarkov NML2 (w proportional to max(P_unif, P_BMA_spread(lag_v5(eps=0))))
  2. `bma_unclip_qsp`:  Unclipped P_BMA_spread(lag_v5(eps=0)) [tests NML2 clipping cost directly]
  3. `bma_unclip_qwp`:  Unclipped P_BMA_logit_wp(lag_v5(eps=0))
  4. `v13_def_qwp`:     Defensive v1.3 logit_wp BMA (eps=0.2585, lag_v5(eps=0.1102))
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
from r16_crab2_prior_lik_diag import _lse  # noqa: E402
from r18_step5b_oneshot_sealed_human import _nml2_bits_from_bma  # noqa: E402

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
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    log_hypergeom_leaves,
)

V16_DIR = str(ROOT / "artifacts/weights/v1.6/nwl23")


def eval_turn_b0_bits(
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after: Any,
    public_move: Any,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    prev_v5_clean: dict | None,
    prev_v5_def: dict | None,
    log_comb_cpu: torch.Tensor,
    n_prop: int,
    rng: np.random.Generator,
    b_lgt_t: torch.Tensor,
    b_sp_t: torch.Tensor,
    eps_v13: float,
) -> dict[str, Any] | None:
    bag_a = int(obs_after.bag_size[0])
    bag_bef = int(public_move.bag_before)
    if bag_a < 1 or bag_bef <= 0 or int(public_move.move_type) != 0 or public_move.placed_counts is None:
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
        log_v5_d = compute_lagged_neural_log_prior_ratios(prev_v5_def, u_bef, all_racks, log_comb_cpu)
    else:
        log_v5_c = np.zeros((M_tot,), dtype=np.float64)
        log_v5_d = np.zeros((M_tot,), dtype=np.float64)

    lpr_c_u, lpr_c_t = log_jac[:U] + log_v5_c[:U], float(log_jac[U] + log_v5_c[U])

    def _scores(lq: np.ndarray) -> tuple[float, float, float, float]:
        b_nml2, _ = _nml2_bits_from_bma(lq, lpr_c_u, lpr_c_t, lp_s[:, :U], lp_s[:, U])
        rs_c, evs_c = gb._posterior_ratios_from_lp(lq, log_jac, log_v5_c, lp_s)
        w_sc = np.exp(np.clip(evs_c - _lse(evs_c, axis=0), -700.0, 0.0)); w_sc /= w_sc.sum()
        b_unclip_sp = math.log2(max(1e-12, float(np.dot(w_sc, rs_c))))

        rl_c, evl_c = gb._posterior_ratios_from_lp(lq, log_jac, log_v5_c, lp_l)
        w_lc = np.exp(np.clip(evl_c - _lse(evl_c, axis=0), -700.0, 0.0)); w_lc /= w_lc.sum()
        b_unclip_wp = math.log2(max(1e-12, float(np.dot(w_lc, rl_c))))

        rl_d, evl_d = gb._posterior_ratios_from_lp(lq, log_jac, log_v5_d, lp_l)
        w_ld = np.exp(np.clip(evl_d - _lse(evl_d, axis=0), -700.0, 0.0)); w_ld /= w_ld.sum()
        b_v13 = math.log2(max(1e-12, (1.0 - eps_v13) * float(np.dot(w_ld, rl_d)) + eps_v13))
        return b_nml2, b_unclip_sp, b_unclip_wp, b_v13

    f_vals = _scores(log_q_f)
    if is_exact or log_q_a is None or log_q_b is None:
        a_vals = b_vals = f_vals
    else:
        a_vals = _scores(log_q_a)
        b_vals = _scores(log_q_b)

    names = ("v15_nml2", "bma_unclip_qsp", "bma_unclip_qwp", "v13_def_qwp")
    out: dict[str, Any] = {"bag_before": bag_bef, "bag_after": bag_a, "tiles_played": int(public_move.tiles_played)}
    for idx_n, nm in enumerate(names):
        out[f"{nm}_2048"] = float(f_vals[idx_n])
        out[f"{nm}_jk"] = float(2.0 * f_vals[idx_n] - 0.5 * (a_vals[idx_n] + b_vals[idx_n]))
    return out


def _worker(args: tuple) -> list[dict[str, Any]]:
    gpu_id, n_prop, gcg_paths = args
    os.environ["OMP_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    rel = load_release_defaults(V16_DIR, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_lgt_t = torch.tensor(DEFAULT_LOGIT_Q_BETA_GRID, device=device, dtype=torch.float64)
    b_sp_t = torch.tensor(DEFAULT_SPREAD_Q_BETA_GRID, device=device, dtype=torch.float64)
    eps_v13 = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
    eps_v5_14 = 0.1102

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
                prev_v5_clean: dict[str, dict | None] = {}
                prev_v5_def: dict[str, dict | None] = {}
                turns_out: list[dict[str, Any]] = []

                for ti in range(1, len(turn_lines)):
                    cur_idx = turn_lines[ti]
                    parts = lines[cur_idx].split()
                    p_parts = lines[turn_lines[ti - 1]].split()
                    if len(parts) < 3 or len(p_parts) < 3:
                        if len(p_parts) >= 1:
                            prev_v5_clean[p_parts[0]] = None
                            prev_v5_def[p_parts[0]] = None
                        continue
                    seat_opp = p_parts[0]
                    if parts[0] == seat_opp or p_parts[2].startswith(("--", "(", "+")):
                        prev_v5_clean[seat_opp] = None
                        prev_v5_def[seat_opp] = None
                        continue
                    my_rack_str = parts[1]
                    prefix = "\n".join(lines[:cur_idx])
                    try:
                        payload = redact_gcg_to_public_payload(prefix, my_rack_str)
                        pub_st = reconstruct_public_state(payload, hist_len=int(v5_pol.model.config.hist_len))
                    except Exception:
                        prev_v5_clean[seat_opp] = None
                        prev_v5_def[seat_opp] = None
                        continue
                    if pub_st.last_public_opp_move is None or pub_st.prev_opp_cgp is None:
                        prev_v5_clean[seat_opp] = None
                        prev_v5_def[seat_opp] = None
                        continue
                    opp_rack_before = rack_str_to_counts(p_parts[1])
                    pm = pub_st.last_public_opp_move
                    vec.load_cgp(pub_st.current_cgp, slot=0, turn_number=pub_st.turn_number)
                    obs_a, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    pvec.load_cgp(pub_st.prev_opp_cgp, slot=0, turn_number=pub_st.prev_opp_turn_number)
                    pvec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    if int(obs_a.bag_size[0]) >= 1 and int(pm.move_type) == 0 and pm.placed_counts is not None:
                        lv_true = opp_rack_before.astype(np.int64) - pm.placed_counts.astype(np.int64)
                        if np.all(lv_true >= 0):
                            rec = eval_turn_b0_bits(
                                work_vec, pvec, obs_a, pm, lv_true.astype(np.uint8), q_pol,
                                prev_v5_clean.get(seat_opp), prev_v5_def.get(seat_opp), log_comb_cpu,
                                n_prop, rng, b_lgt_t, b_sp_t, eps_v13,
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
                        prev_v5_def[seat_opp] = dict(base_st, eps=eps_v5_14)
                    else:
                        prev_v5_clean[seat_opp] = None
                        prev_v5_def[seat_opp] = None
                if turns_out:
                    games_out.append({"game_id": p_gcg.name, "turns": turns_out})
    finally:
        v5_pol.close()
        ctx.close()
    return games_out


def summarize_bits(games: list[dict], pred, B: int = 2000, seed: int = 20261228) -> dict[str, Any]:
    names = ("v15_nml2", "bma_unclip_qsp", "bma_unclip_qwp", "v13_def_qwp")
    by_g_jk: dict[str, list[np.ndarray]] = {k: [] for k in names}
    by_g_f: dict[str, list[np.ndarray]] = {k: [] for k in names}
    for g in games:
        ts = [t for t in g["turns"] if pred(t["bag_after"])]
        if ts:
            for k in names:
                by_g_jk[k].append(np.asarray([t[f"{k}_jk"] for t in ts], dtype=np.float64))
                by_g_f[k].append(np.asarray([t[f"{k}_2048"] for t in ts], dtype=np.float64))
    G = len(by_g_jk["v15_nml2"])
    if G == 0:
        return {"n_games": 0, "n_turns": 0}
    flat_jk = {k: np.concatenate(by_g_jk[k]) for k in names}
    flat_f = {k: np.concatenate(by_g_f[k]) for k in names}
    n_t = int(flat_f["v15_nml2"].size)
    k5 = max(1, int(math.ceil(0.05 * n_t)))
    rng = np.random.default_rng(seed)
    boot_m = {k: np.empty(B) for k in names}
    boot_d_sp = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, G, size=G)
        for k in names:
            boot_m[k][b] = float(np.concatenate([by_g_jk[k][i] for i in idx]).mean())
        boot_d_sp[b] = boot_m["bma_unclip_qsp"][b] - boot_m["v15_nml2"][b]
    out: dict[str, Any] = {
        "n_games": G, "n_turns": n_t,
        "delta_unclip_qsp_minus_nml2_jk": round(float(flat_jk["bma_unclip_qsp"].mean() - flat_jk["v15_nml2"].mean()), 4),
        "delta_unclip_qsp_minus_nml2_ci95": [round(float(np.percentile(boot_d_sp, 2.5)), 4), round(float(np.percentile(boot_d_sp, 97.5)), 4)],
    }
    for k in names:
        out[k] = {
            "jk_bits": round(float(flat_jk[k].mean()), 4),
            "jk_ci95": [round(float(np.percentile(boot_m[k], 2.5)), 4), round(float(np.percentile(boot_m[k], 97.5)), 4)],
            "cvar5_bits": round(float(np.sort(flat_f[k])[:k5].mean()), 4),
            "min_bits": round(float(flat_f[k].min()), 4),
        }
    return out


def main() -> None:
    g2b_rep = json.loads((ROOT / "runs/r14-belief-gate2b/report.json").read_text())
    sealed = set(g2b_rep["human_sealed_test_files"])
    hdir = ROOT / "artifacts/tmp/elbbarcs/rawdata/gcg"
    eligible_gcgs = sorted([p for p in hdir.glob("*.gcg") if p.name.startswith(("OTCWL", "TWL", "NWL"))])
    eligible_names = {p.name for p in eligible_gcgs}
    assert sealed.issubset(eligible_names), f"Missing sealed files: {len(sealed - eligible_names)}"
    dev_gcgs = [str(p) for p in eligible_gcgs if p.name not in sealed]
    assert len(eligible_gcgs) - len(dev_gcgs) == len(sealed) and len(dev_gcgs) > 0
    n_gpus = min(8, max(1, torch.cuda.device_count()))
    print(f"=== R26 Track B0 Human DEV Bits ({len(dev_gcgs)} non-sealed NWL games, 0/69 sealed touched, {n_gpus} GPUs) ===", flush=True)
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(n_gpus) as pool:
        parts = pool.map(_worker, [(g, 2048, dev_gcgs[g::n_gpus]) for g in range(n_gpus)])
    games = [g for part in parts for g in part]
    games.sort(key=lambda g: g["game_id"])
    strata = {
        "all": summarize_bits(games, lambda b: b >= 1),
        "bag_1_14": summarize_bits(games, lambda b: 1 <= b <= 14),
        "mid_ge15": summarize_bits(games, lambda b: b >= 15),
        "bag_15_28": summarize_bits(games, lambda b: 15 <= b <= 28),
        "bag_29_49": summarize_bits(games, lambda b: 29 <= b <= 49),
        "bag_50_plus": summarize_bits(games, lambda b: b >= 50),
    }
    report = {
        "wall_sec": round(time.perf_counter() - t0, 1),
        "n_dev_gcgs_input": len(dev_gcgs),
        "n_sealed_excluded": len(sealed),
        "strata": strata,
    }
    out_p = ROOT / "runs/r26-static-kv-and-belief/track_b0_human_dev_bits.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== DONE in {report['wall_sec']:.1f}s -> {out_p} ===", flush=True)
    for sk, sv in strata.items():
        if sv.get("n_turns", 0) == 0:
            continue
        print(
            f"  {sk:12s} (n={sv['n_turns']:4d}/{sv['n_games']:2d}g): "
            f"NML2={sv['v15_nml2']['jk_bits']:+.4f} (CVaR5={sv['v15_nml2']['cvar5_bits']:+.3f}) | "
            f"unclip_qsp={sv['bma_unclip_qsp']['jk_bits']:+.4f} (CVaR5={sv['bma_unclip_qsp']['cvar5_bits']:+.3f}, d={sv['delta_unclip_qsp_minus_nml2_jk']:+.4f} {sv['delta_unclip_qsp_minus_nml2_ci95']}) | "
            f"unclip_qwp={sv['bma_unclip_qwp']['jk_bits']:+.4f} | v13_def={sv['v13_def_qwp']['jk_bits']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
