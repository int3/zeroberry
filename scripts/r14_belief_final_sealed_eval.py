#!/usr/bin/env python3
"""Pre-registered Final Belief Evaluation (`Belief v2`, `Belief v5`, `ZeroPriorLogitBMAInferrer`, `lagged_v5_x_qfull`).

Supports:
  - `--split dev`: `human_dev` (75g) + `macondo` (games 0..127)
  - `--split sealed_test`: **ONE-SHOT FINAL EVALUATION** on strictly sealed `human_sealed_test` (69g)
    + fresh disjoint `macondo` (games 256..511, 256g) + fresh disjoint self-play families!

All metrics are in exact BITS over uniform hypergeometric prior `P_0(L | unseen_after)` with
game-cluster paired bootstrap (`B=2000`) 95% CIs on BOTH mean bits AND CVaR-5%, PLUS paired
difference CIs vs shipped `v2_prod`.
"""

from __future__ import annotations

import argparse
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
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
    dp_multiset_log_prob,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)

INV_LN2 = 1.0 / math.log(2.0)


def _lse(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(np.clip(a - m, -700.0, 0.0)), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


@torch.no_grad()
def _score_neural_turn(
    bel: NeuralRackBeliefPolicy,
    obs_after,
    prev_vec: VecGameEnv,
    prev_board_tiles: np.ndarray,
    public_move,
    last_score: int,
    hist_arr: np.ndarray,
    true_leave: np.ndarray,
    logit_scale: float,
    eps: float,
) -> tuple[float, dict[str, Any] | None]:
    """Compute exact DP bits over P_0 for one turn + return state dict for lagged prior."""
    params: dict[str, Any] = {}
    _ = bel.infer(
        obs_after, prev_vec, prev_board_tiles, public_move, last_score, hist_arr,
        np.random.default_rng(1), out_params=params,
    )
    if not params or "pi_logits" not in params:
        return 0.0, None
    pi_t = params["pi_logits"].unsqueeze(0).float()
    fk_t = params["f_keep"].unsqueeze(0).float() * float(logit_scale)
    u_t = torch.from_numpy(obs_after.unseen_counts[0:1].copy())
    lv_t = torch.from_numpy(true_leave[None, :].copy())
    kk_t = torch.tensor([int(params["k_keep"])], dtype=torch.uint8)
    lp_m, lp_u = dp_multiset_log_prob(pi_t, fk_t, u_t, lv_t, kk_t, bel.model.log_comb_table.cpu())
    lp_m_f = float(lp_m[0].item())
    lp_u_f = float(lp_u[0].item())
    if eps <= 0.0:
        lp_mix = lp_m_f
    elif eps >= 1.0:
        lp_mix = lp_u_f
    else:
        lp_mix = float(np.logaddexp(lp_m_f + math.log(1.0 - eps), lp_u_f + math.log(eps)))
    st = {
        "pi_logits": params["pi_logits"].float(),
        "f_keep": params["f_keep"].float() * float(logit_scale),
        "k_keep": int(params["k_keep"]),
        "eps": float(eps),
        "unseen_after": obs_after.unseen_counts[0].copy(),
    }
    return (lp_mix - lp_u_f) * INV_LN2, st


def _score_qfull_turn(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after,
    public_move,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    n_prop: int,
    rng: np.random.Generator,
    betas: np.ndarray,
    eps: float,
    lagged_state: dict[str, Any] | None,
    log_comb_cpu: torch.Tensor,
) -> tuple[float, float] | None:
    """Return `(q_pure_def_bits, lagged_x_qfull_bits)` on identical proposals."""
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(int(public_move.bag_before), int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=128)
    if 0 < n_dist <= 128:
        prop_leaves = enumerate_multiset_leaves(unseen, k_keep)
        log_q_w = log_hypergeom_leaves(prop_leaves, unseen, k_keep)
    else:
        pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        if int(pool_tiles.size) < k_keep:
            return None
        raw_lvs = np.zeros((n_prop, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_prop):
            pick = pool_tiles[rng.choice(pool_tiles.size, size=k_keep, replace=False)]
            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        prop_leaves, counts = np.unique(raw_lvs, axis=0, return_counts=True)
        log_q_w = np.log(counts.astype(np.float64)) - math.log(float(n_prop))

    U = int(prop_leaves.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([prop_leaves, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    B_w = int(work_vec.batch_size)
    src_idx = np.full((B_w,), -1, dtype=np.int32)
    src_idx[:M_tot] = 0
    racks_pad = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
    racks_pad[:M_tot] = all_racks

    obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
        prev_vec, src_idx, racks_pad, sort_by_equity=False, sort_moves=False
    )
    with torch.inference_mode():
        _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
            obs_inf, csr_inf, np.arange(M_tot, dtype=np.int32)
        )
    q_wp = q_wp_t.cpu().numpy().astype(np.float64)

    offsets = csr_inf.move_offsets
    K_b = len(betas)
    lp = np.full((K_b, M_tot), -1e9, dtype=np.float64)
    for i in range(M_tot):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        if hi <= lo:
            continue
        m_loc = _match_placement_in_csr(csr_inf, lo, hi, public_move)
        if m_loc < 0:
            continue
        seg = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
        lgt = np.log(seg / (1.0 - seg))
        best_l = float(np.max(lgt))
        act_dl = float(lgt[m_loc]) - best_l
        diff_l = lgt - best_l
        for bi in range(K_b):
            b = float(betas[bi])
            lse_b = float(np.log(np.sum(np.exp(np.clip(b * diff_l, -700.0, 0.0)))))
            lp[bi, i] = b * act_dl - lse_b
    if lp[0, U] <= -1e8:
        return None

    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)

    def _bma_bits(extra_log_prior: np.ndarray | None) -> float:
        lp_p = log_jac if extra_log_prior is None else (log_jac + extra_log_prior)
        lp_u = lp_p[:U]
        lp_t = float(lp_p[U])
        log_z_p = float(_lse(log_q_w + lp_u, axis=0))
        lr = np.empty((K_b,), dtype=np.float64)
        ev = np.empty((K_b,), dtype=np.float64)
        for bi in range(K_b):
            l_num = lp_t + lp[bi, U]
            l_den = float(_lse(log_q_w + lp_u + lp[bi, :U], axis=0))
            lr[bi] = l_num - l_den
            ev[bi] = l_den - log_z_p
        lw = ev - float(_lse(ev, axis=0))
        log_r_bma = float(_lse(lw + lr, axis=0))
        log_r = float(np.logaddexp(math.log(1.0 - eps) + log_r_bma, math.log(eps))) if eps > 0.0 else log_r_bma
        return log_r * INV_LN2

    bits_pure = _bma_bits(None)

    # Optional lagged neural prior convolution
    if lagged_state is not None:
        u_bef = (unseen.astype(np.int32) + placed.astype(np.int32)).astype(np.uint8)
        # Re-use exact DP lagged-prior ratio from Gate 2b!
        prev_st_fmt = {
            "pi_logits": lagged_state["pi_logits"].unsqueeze(0),
            "f_logits": lagged_state["f_keep"].unsqueeze(0),
            "k_keep": lagged_state["k_keep"],
            "u_after": lagged_state["unseen_after"],
        }
        _, log_lag = g2b._lagged_v2_log_prior_ratios(prev_st_fmt, u_bef, all_racks, log_comb_cpu)
        bits_lag = _bma_bits(log_lag)
    else:
        bits_lag = bits_pure

    return bits_pure, bits_lag


def _worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    n_prop = int(cfg["n_prop"])
    models_cfg = cfg["models"]  # list of {name, ckpt, scale, eps}
    q_eps = float(cfg["q_eps"])
    lag_model_name = str(cfg.get("lag_model_name", ""))

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    device = "cuda:0"
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint("artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt", device=device, use_bf16=True)
    obs_q = NeuralQPolicy.from_checkpoint("artifacts/weights/v1.2/nwl23/zeroberry-belief-observer-q-1.8m.pt", device=device, use_bf16=False)
    bels = {}
    for mc in models_cfg:
        bels[mc["name"]] = (
            NeuralRackBeliefPolicy.from_checkpoint(
                mc["ckpt"], ctx=ctx, device=device, q_policy=obs_q,
                use_bf16=False, amp_dtype=torch.float32, num_samples=32,
                defensive_eps=float(mc["eps"]), logit_scale=float(mc["scale"]), num_threads=2,
            ),
            float(mc["scale"]),
            float(mc["eps"]),
        )
    log_comb_cpu = g2b._make_log_comb_table_cpu()
    betas = np.asarray(DEFAULT_LOGIT_Q_BETA_GRID, dtype=np.float64)
    games_out: list[dict[str, Any]] = []

    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as pvec, \
             VecGameEnv(ctx, batch_size=n_prop + 1, num_threads=2) as work_vec:

            for it in items:
                turns_out: list[dict[str, Any]] = []
                ht = PublicHistoryTracker(hist_len=12)
                prev_lag_st = None

                def _eval_both(obs_a, pub, lsc, bt_b, lv_t, h_arr, rng_t):
                    nonlocal prev_lag_st
                    bag_a = int(obs_a.bag_size[0])
                    if bag_a < 1 or pub.move_type != 0 or pub.placed_counts is None:
                        prev_lag_st = None
                        return None
                    opp_rs = int(obs_a.opp_rack_size[0])
                    kk = max(0, opp_rs - min(int(pub.bag_before), int(pub.tiles_played)))
                    if kk <= 0 or int(lv_t.sum()) != kk or np.any(lv_t > obs_a.unseen_counts[0]):
                        prev_lag_st = None
                        return None
                    rec_b: dict[str, float] = {}
                    next_lag = None
                    for nm, (bp, sc_v, ep_v) in bels.items():
                        b_val, st_now = _score_neural_turn(bp, obs_a, pvec, bt_b, pub, lsc, h_arr, lv_t, sc_v, ep_v)
                        rec_b[nm] = b_val
                        if nm == lag_model_name:
                            next_lag = st_now
                    q_res = _score_qfull_turn(
                        work_vec=work_vec, prev_vec=pvec, obs_after=obs_a, public_move=pub,
                        true_leave=lv_t, q_pol=q_pol, n_prop=n_prop, rng=rng_t,
                        betas=betas, eps=q_eps, lagged_state=prev_lag_st, log_comb_cpu=log_comb_cpu,
                    )
                    prev_lag_st = next_lag
                    if q_res is None:
                        return None
                    rec_b["q_logit_bma_def"] = q_res[0]
                    rec_b["lagged_x_qfull"] = q_res[1]
                    return {"bag": bag_a, "bits": rec_b}

                if pop.startswith("macondo"):
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(seed * 131 + start_seat * 7 + 99)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    for idx_t, t in enumerate(g["turns"]):
                        if bool(obs.game_over[0]): break
                        lo = int(csr.move_offsets[0])
                        bt_b = obs.board_tiles[0].copy()
                        bb_b = obs.board_is_blank[0].copy()
                        rk_b = obs.my_rack[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), bt_b, bb_b, csr, env_idx=0)
                        if mi < lo: break
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            pvec.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            lsc = int(csr.score[mi])
                            lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                            lv_t = (rk_b.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            if not bool(obs.game_over[0]):
                                r = _eval_both(obs, pub, lsc, bt_b, lv_t, ht.copy_array(), rng)
                                if r is not None:
                                    turns_out.append(r)
                                mt_o = int(pub.move_type)
                                kk_o = max(0, int(obs.opp_rack_size[0]) - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else int(obs.opp_rack_size[0]))
                                ht.push(pub, lsc, lsp, kk_o)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                    games_out.append({"game_id": str(it["gid"]), "lex_era": "NWL", "turns": turns_out})

                elif pop.startswith("human"):
                    gcg_path = Path(str(it))
                    era = "OTCWL" if gcg_path.name.startswith("OTCWL") else ("TWL" if gcg_path.name.startswith("TWL") else "NWL")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_path.read_text(encoding="utf-8", errors="replace"))
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    rng = np.random.default_rng((hash(gcg_path.name) & 0xFFFFFFFF) + 77)
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)
                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        nxt_opp_rack = str(states[idx_s + 1]["my_rack"]) if (idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 1 - seat) else ""
                        if not nxt_opp_rack: break
                        cgp = elb._cgp_from_board_racks(bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp_rack, int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]))
                        try:
                            vec.load_cgp(cgp, slot=0, turn_number=idx_s)
                        except Exception:
                            break
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ml = int(st_tr["played_ml"])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if ml < 0 or ml >= (hi - lo): break
                        mi = lo + ml
                        bt_b = obs.board_tiles[0].copy()
                        rk_b = obs.my_rack[0].copy()
                        if seat == 1:
                            pvec.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, mi)
                            lsc = int(csr.score[mi])
                            lsp = int(st_tr["my_score"]) - int(st_tr["opp_score"])
                            lv_t = (rk_b.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                            if idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                st_us = states[idx_s + 1]
                                opp_r_next = str(states[idx_s + 2]["my_rack"]) if (idx_s + 2 < len(states) and int(states[idx_s + 2]["seat"]) == 1) else ""
                                if not opp_r_next: break
                                cgp_us = elb._cgp_from_board_racks(bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next, int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]))
                                try:
                                    vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                    obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                except Exception:
                                    break
                                r = _eval_both(obs_us, pub, lsc, bt_b, lv_t, ht.copy_array(), rng)
                                if r is not None:
                                    turns_out.append(r)
                                mt_o = int(pub.move_type)
                                kk_o = max(0, int(obs_us.opp_rack_size[0]) - min(int(pub.bag_before), int(pub.tiles_played))) if mt_o == 0 else (max(0, 7 - int(pub.tiles_played)) if mt_o == 1 else int(obs_us.opp_rack_size[0]))
                                ht.push(pub, lsc, lsp, kk_o)
                        else:
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                    if turns_out:
                        games_out.append({"game_id": gcg_path.name, "lex_era": era, "turns": turns_out})
    finally:
        for bp, _, _ in bels.values():
            bp.close()
        ctx.close()
    return games_out


def _boot_stats(games_arr: list[np.ndarray], ref_arr: list[np.ndarray] | None = None, B: int = 2000, seed: int = 42) -> dict[str, Any]:
    pairs = [(g, (ref_arr[i] if ref_arr is not None else None)) for i, g in enumerate(games_arr) if g.size > 0]
    G = len(pairs)
    if G == 0:
        return {"n_turns": 0, "n_games": 0, "mean": 0.0, "mean_ci95": [0.0, 0.0], "cvar5": 0.0, "cvar5_ci95": [0.0, 0.0], "min": 0.0}
    flat = np.concatenate([p[0] for p in pairs])
    k5 = max(1, int(math.ceil(0.05 * flat.size)))
    rng = np.random.default_rng(seed)
    ms, cs, dms = np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        idx = rng.integers(0, G, size=G)
        s = np.concatenate([pairs[i][0] for i in idx])
        ms[b] = float(s.mean())
        cs[b] = float(np.sort(s)[:max(1, int(math.ceil(0.05 * s.size)))].mean())
        if ref_arr is not None:
            r = np.concatenate([pairs[i][1] for i in idx])
            dms[b] = float((s - r).mean())
    out: dict[str, Any] = {
        "n_turns": int(flat.size), "n_games": G,
        "mean": round(float(flat.mean()), 4),
        "mean_ci95": [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)],
        "cvar5": round(float(np.sort(flat)[:k5].mean()), 4),
        "cvar5_ci95": [round(float(np.percentile(cs, 2.5)), 4), round(float(np.percentile(cs, 97.5)), 4)],
        "min": round(float(flat.min()), 4),
    }
    if ref_arr is not None:
        dflat = flat - np.concatenate([p[1] for p in pairs])
        out["delta_vs_v2"] = round(float(dflat.mean()), 4)
        out["delta_vs_v2_ci95"] = [round(float(np.percentile(dms, 2.5)), 4), round(float(np.percentile(dms, 97.5)), 4)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "sealed_test"], required=True)
    ap.add_argument("--models-json", required=True, help="JSON list of {name, ckpt, scale, eps} for neural belief checkpoints.")
    ap.add_argument("--lag-model-name", default="v5_neutral")
    ap.add_argument("--q-eps", type=float, default=DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
    ap.add_argument("--n-prop", type=int, default=512)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--gate2b-report", default="runs/r14-belief-gate2b/report.json")
    ap.add_argument("--human-dir", default="artifacts/tmp/elbbarcs/rawdata/gcg")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    models_cfg = json.loads(Path(args.models_json).read_text())
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    g2b_rep = json.loads(Path(args.gate2b_report).read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])

    all_hum = [
        p for p in sorted(Path(args.human_dir).glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
    ]
    if args.split == "sealed_test":
        hum_paths = [str(p) for p in all_hum if p.name in hum_sealed]
        mac_lo, mac_hi = 256, 512
        hum_pop, mac_pop = "human_sealed_test", "macondo_fresh_256g"
    else:
        hum_paths = [str(p) for p in all_hum if p.name not in hum_sealed]
        mac_lo, mac_hi = 0, 128
        hum_pop, mac_pop = "human_dev", "macondo_dev_128g"

    mac_games = []
    idx_g = 0
    for line in open(args.traces, encoding="utf-8"):
        if not line.strip(): continue
        p = json.loads(line)
        for gi, g in enumerate(p["games"]):
            if mac_lo <= idx_g < mac_hi:
                mac_games.append({"gid": f"mac_{p['pair_idx']}_{gi}", "seed": int(p["seed"]), "game": g})
            idx_g += 1
        if idx_g >= mac_hi: break

    pop_items = {mac_pop: mac_games, hum_pop: hum_paths}
    jobs = []
    ji = 0
    for pop, items in pop_items.items():
        nc = min(len(gpu_ids) * 2, max(1, len(items) // 6))
        for c in range(nc):
            sub = items[c::nc]
            if not sub: continue
            jobs.append({
                "gpu_id": gpu_ids[ji % len(gpu_ids)], "pop": pop, "items": sub,
                "n_prop": args.n_prop, "models": models_cfg, "q_eps": args.q_eps,
                "lag_model_name": args.lag_model_name,
            })
            ji += 1

    print(f"[Final Belief Eval:{args.split}] {mac_pop}={len(mac_games)}g, {hum_pop}={len(hum_paths)}g across {len(jobs)} workers on GPUs {gpu_ids}...", flush=True)
    ctx_mp = mp.get_context("spawn")
    pop_games: dict[str, list[dict[str, Any]]] = {p: [] for p in pop_items}
    with ctx_mp.Pool(processes=min(len(jobs), len(gpu_ids) * 2)) as pool:
        for job, res in zip(jobs, pool.map(_worker, jobs)):
            pop_games[job["pop"]].extend(res)

    arm_names = [mc["name"] for mc in models_cfg] + ["q_logit_bma_def", "lagged_x_qfull"]
    ref_name = "v2_prod" if "v2_prod" in arm_names else arm_names[0]
    summary: dict[str, Any] = {}
    for pop, games in pop_games.items():
        summary[pop] = {}
        print(f"\n=== {pop} (games={len(games)}) ===")
        for phase, pred in [("ALL", lambda b: True), ("MID", lambda b: b >= 15), ("LATE", lambda b: b <= 14)]:
            summary[pop][phase] = {}
            ref_list = [np.array([t["bits"][ref_name] for t in g["turns"] if pred(t["bag"])], dtype=np.float64) for g in games]
            for an in arm_names:
                arr_list = [np.array([t["bits"][an] for t in g["turns"] if pred(t["bag"])], dtype=np.float64) for g in games]
                st = _boot_stats(arr_list, ref_list if an != ref_name else None)
                summary[pop][phase][an] = st
        for an in arm_names:
            s = summary[pop]["ALL"][an]
            sm = summary[pop]["MID"][an]
            sl = summary[pop]["LATE"][an]
            dv = f" Δv2={s['delta_vs_v2']:+.3f} {s['delta_vs_v2_ci95']}" if "delta_vs_v2" in s else ""
            print(
                f"  {an:18s} | ALL={s['mean']:+.3f} {s['mean_ci95']} CVaR5={s['cvar5']:+.2f} min={s['min']:+.2f} | "
                f"MID={sm['mean']:+.3f} LATE={sl['mean']:+.3f}{dv}"
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "split": args.split, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "models_cfg": models_cfg, "q_eps": args.q_eps, "summary": summary,
    }, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
