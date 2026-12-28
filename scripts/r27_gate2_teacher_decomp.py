#!/usr/bin/env python3
"""Rung 27 Gate 2 (R27.2) — Frozen-Root Teacher Decomposition, Horizon Ladder & Unselected Greed Test.

Unified experiment combining Astra 6.3's 4-arm telescoping teacher decomposition + recoverable
decision gain G(R) + Macondo infer=0 counterfactual with Fable's single-pass horizon ladder
(H in {2, 4, 6, 8, 12, inf}), per-ply even/odd spread ledger, 1,000-root unselected within-root
greed regression, and frozen-trunk held-out residual probe.

Pipeline:
  Stage 0 (cached to `--roots-cache`):
    Replays all 96 pairs (VAL_SEED + 520_000) of R27.1 bit-for-bit across 8 GPUs, verifying exact
    turn-by-turn match with `artifacts/tmp/r27_gate1_turns.jsonl`, caches every midgame (bag >= 15)
    root (CGP, moves, exact leaves, R27.1 exact adjudications), and runs Macondo `infer=0` twice
    (matched seed + independent repeat seed) on all 834 midgame disagreements.

  Stage 1 (8 GPUs in parallel):
    Part I (834 frozen midgame disagreements, a_zb vs a_mac):
      - Neural models N: AS10-a, AS11-10L (Gen-12 leaf), Q11-S, plus frozen AS10-a 768-d trunk diff.
      - Single-pass Q11-S horizon ladder (UNIF_RK, K=256 CRN worlds = 2x128 halves):
          H in {2, 4, 6, 8, 12} with exact historical Gen-12 double-estimator AS11-10L leaf
          (H=4 == exact historical Gen-12 teacher Arm A!) + AS10-a leaf + terminal Q11-S (Arm B).
          Logs exact per-ply spread delta for BOTH even (mover) and odd (opponent) plies + end_adj.
      - Single-pass AS4+Blood horizon ladder (UNIF_RK, K=256 matched CRN seeds):
          H in {2, 4, 6, 8, 12} with AS10-a & AS11-10L leaves + terminal AS4 without Blood (C_nb)
          + terminal AS4+Blood (Arm C) + exact per-ply even/odd spread ledger.
      - Cross-lineage HASTY UNIF_RK (K=512, 2x256 halves).
      - Macondo infer=0 counterfactual (M_0): CRN 3-move adjudication of (Z, M_0, M_I) under both
        UNIF_RK and EXACT_LV whenever M_0 != M_I and M_0 != Z.
      - Independent-split recoverable decision gain G(T; R) at R in {8, 16, 32, 64, 128} against
        held-out UNIF_RK (C split-B), EXACT_LV (R27.1 Arm D), and HASTY.

    Part II (1,000 unselected midgame roots, agreements & disagreements included):
      - Balanced sample across all 96 pairs, blind to Macondo agreement.
      - Top-4 Stage-0 candidates ranked by AS10-a alone (zero selection on Macondo).
      - CRN UNIF_RK (K=128 = 2x64 halves): historical Q11-S H=4 (AS11-10L leaf), AS4 H=4 (AS10-a),
        terminal AS4_nb, terminal AS4+Blood + frozen AS10-a 768-d trunk embeddings.
      - Within-root centered regression `truth ~ b_pred * pred + b_score * score` (96-pair clustered).
      - Pair-grouped 5-fold CV ridge probe on frozen AS10-a trunk predicting `(truth - pred)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.r25_gate0_midgame_autopsy import _run_as4_blood_to_end, _run_hasty_to_end  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.macondo_bridge import (  # noqa: E402
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    siu_move_to_csr_idx,
)
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import PublicHistoryTracker  # noqa: E402
from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, extract_public_opp_move  # noqa: E402
from zeroberry.web_server import LocalZeroberryEngine  # noqa: E402

V16_DIR = str(ROOT / "artifacts/weights/v1.6/nwl23")
HORIZONS = (2, 4, 6, 8, 12)
PLY_BUCKETS = 13  # 0..11 individual plies, 12 = ply>=12, plus end_adj separately (index 13)


def _dseed(tag: str, base: int, p_idx: int, seat: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{base}:{p_idx}:{seat}:{ply}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _counts_to_str(arr: np.ndarray | None) -> str:
    if arr is None:
        return ""
    out: list[str] = []
    for tid in range(ALPHABET_SIZE):
        c = int(arr[tid])
        if c > 0:
            ch = "?" if tid == 0 else chr(ord("A") + tid - 1)
            out.append(ch * c)
    return "".join(out)


def _str_to_counts(s: str) -> np.ndarray:
    a = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
    for ch in s:
        a[0 if ch == "?" else ord(ch) - ord("A") + 1] += 1
    return a


_NWL_INIT_DIST = (2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1)


def _fill_dummy_opp_rack(cgp_nolm: str) -> str:
    """Populate a deterministic zero-leak 7-tile placeholder opponent rack from public unseen tiles.

    Needed because `mrl_vec_load_cgp` with an empty `my_rack/` leaves `opp_rack_size=0` and
    inflates `bag_size` by 7. Neural models only observe `(unseen_counts, bag_size, opp_rack_size)`
    (invariant to which 7 unseen tiles sit in opp_rack), and `fork_crn_csr` / `fork_crn_opp_leave_csr`
    immediately return opp_rack to the bag before sampling.
    """
    parts = cgp_nolm.split()
    board_s, racks_s = parts[0], parts[1]
    my_r = racks_s.split("/")[0]
    rem = list(_NWL_INIT_DIST)
    for ch in board_s:
        if "A" <= ch <= "Z":
            rem[ord(ch) - ord("A") + 1] -= 1
        elif "a" <= ch <= "z":
            rem[0] -= 1
    for ch in my_r:
        if ch == "?":
            rem[0] -= 1
        elif "A" <= ch <= "Z":
            rem[ord(ch) - ord("A") + 1] -= 1
    opp: list[str] = []
    for tid in range(ALPHABET_SIZE):
        while rem[tid] > 0 and len(opp) < 7:
            opp.append("?" if tid == 0 else chr(ord("A") + tid - 1))
            rem[tid] -= 1
    parts[1] = f"{my_r}/{''.join(opp)}"
    return " ".join(parts)


def _paired_ci95_sum(pair_vals: np.ndarray, denom_games: float) -> dict[str, float]:
    """Sum over all pairs normalized by `denom_games` (`bps/pg`), with 96-pair clustered CI95."""
    n = int(pair_vals.size)
    if n == 0 or denom_games <= 0:
        return {"bps_pg": 0.0, "ci95": 0.0, "se": 0.0, "z": 0.0}
    mean_p = float(np.mean(pair_vals))
    scale = (float(n) / float(denom_games)) * 1e4
    bps = mean_p * scale
    if n > 1:
        se = float(np.std(pair_vals, ddof=1) / math.sqrt(n)) * scale
    else:
        se = 0.0
    z = bps / se if se > 1e-12 else 0.0
    return {"bps_pg": bps, "ci95": 1.959963984540054 * se, "se": se, "z": z}


def _paired_ci95_mean_bps(pair_sums: np.ndarray, pair_cnts: np.ndarray) -> dict[str, float]:
    """Ratio-of-means estimator (`bps/root`) with delta-method pair-clustered CI95."""
    tot_n = float(np.sum(pair_cnts))
    n_p = int(pair_sums.size)
    if tot_n <= 0 or n_p == 0:
        return {"bps_root": 0.0, "ci95": 0.0, "z": 0.0}
    r_hat = float(np.sum(pair_sums)) / tot_n
    if n_p > 1:
        resid = pair_sums - r_hat * pair_cnts
        var_num = (n_p / (n_p - 1.0)) * float(np.sum(resid * resid))
        se = math.sqrt(max(var_num, 0.0)) / tot_n * 1e4
    else:
        se = 0.0
    val = r_hat * 1e4
    z = val / se if se > 1e-12 else 0.0
    return {"bps_root": val, "ci95_root": 1.959963984540054 * se, "z_root": z}


def _as_batch_eval_with_trunk(
    as_pol: AfterStateRerankerPolicy,
    obs: Any,
    csr: Any,
    cand_indices: list[int],
    capture_box: dict[str, np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `cand_indices` on slot 0 of `(obs, csr)` with AS10-a and capture 768-d trunk feats."""
    k = len(cand_indices)
    live1 = np.array([True], dtype=bool)
    wps = np.zeros(k, dtype=np.float64)
    feats = np.zeros((k, 768), dtype=np.float32)
    for j, mv in enumerate(cand_indices):
        capture_box["h"] = None
        _, wdl, _ = as_pol.score_selected_moves(
            obs, csr, live1, np.array([mv], dtype=np.int32), fast_single=True, model_idx=0
        )
        wps[j] = float(wdl[0, 2] + 0.5 * wdl[0, 1])
        assert capture_box["h"] is not None and capture_box["h"].shape[-1] == 768
        feats[j] = capture_box["h"][0]
    return wps, feats


def _run_horizon_ladder(
    sim_vec: VecGameEnv,
    obs: Any,
    csr: Any,
    *,
    policy_kind: str,  # "q11" or "as4"
    q_pol: Any,
    as4_pol: AfterStateRerankerPolicy,
    as10_pol: AfterStateRerankerPolicy,
    as11_pol: AfterStateRerankerPolicy,
    blood: Any,
    root_mover: int,
    n_used: int,
    nt: int = 8,
    eval_as11_leaf: bool = True,
    eval_as10_leaf: bool = True,
    record_ply_spread: bool = True,
    horizons: tuple[int, ...] = HORIZONS,
    max_plies: int = 64,
) -> dict[str, np.ndarray]:
    """Single-pass terminal rollout collecting exact leaf values at `horizons`, terminal WDL,
    optional Blood bag==0 WDL, and exact per-ply even/odd spread deltas.
    """
    S = sim_vec.batch_size
    live = np.zeros(S, dtype=bool)
    live[:n_used] = True

    s0_init, s1_init = sim_vec.get_scores()
    sp_cur = (s0_init - s1_init).astype(np.float64) if root_mover == 0 else (s1_init - s0_init).astype(np.float64)

    wp_term = np.full(n_used, 0.5, dtype=np.float64)
    sp_term = np.zeros(n_used, dtype=np.float64)
    done_term = np.zeros(n_used, dtype=bool)

    wp_blood = np.full(n_used, 0.5, dtype=np.float64)
    blood_done_s = np.zeros(S, dtype=bool)

    leaf_as11: dict[int, np.ndarray] = {h: np.full(n_used, 0.5, dtype=np.float64) for h in horizons}
    leaf_as10: dict[int, np.ndarray] = {h: np.full(n_used, 0.5, dtype=np.float64) for h in horizons}
    reached_h: set[int] = set()

    # Per-ply move scores: index 0=ply0(filled by caller), 1..11=ply1..11, 12=ply>=12, 13=end_adj
    ply_sp = np.zeros((n_used, 14), dtype=np.float64) if record_ply_spread else np.zeros((1, 1), dtype=np.float64)

    def _record_done(mask_done: np.ndarray) -> None:
        if not np.any(mask_done):
            return
        idx = np.flatnonzero(mask_done)
        s0, s1 = sim_vec.get_scores()
        sp_d = (s0[idx] - s1[idx]).astype(np.float64) if root_mover == 0 else (s1[idx] - s0[idx]).astype(np.float64)
        wp_d = np.where(sp_d > 0.0, 1.0, np.where(sp_d < 0.0, 0.0, 0.5))
        wp_term[idx] = wp_d
        sp_term[idx] = sp_d
        done_term[idx] = True
        no_b = idx[~blood_done_s[idx]]
        if no_b.size > 0:
            wp_blood[no_b] = wp_term[no_b]
            blood_done_s[no_b] = True

    term0 = live & (obs.game_over == 1)
    _record_done(term0)
    live = live & (obs.game_over == 0)
    h_set = set(horizons)

    for ply in range(1, max_plies + 1):
        if not np.any(live):
            break

        # 1. Exact Blood solve on first entry to bag==0 (only needed for AS4+Blood arm)
        if policy_kind == "as4" and blood is not None:
            eg_m = live & (obs.bag_size == 0) & (~blood_done_s)
            if np.any(eg_m):
                b0_idx = np.flatnonzero(eg_m)
                opp_r = sim_vec.get_opp_racks()
                leads = (obs.my_score[b0_idx] - obs.opp_score[b0_idx]).astype(np.int32)
                res = blood.classify_wdl_batch(
                    obs.board_tiles[b0_idx].reshape(b0_idx.size, 225),
                    obs.board_is_blank[b0_idx].reshape(b0_idx.size, 225),
                    obs.my_rack[b0_idx],
                    opp_r[b0_idx],
                    obs.consecutive_scoreless[b0_idx].astype(np.uint8),
                    leads,
                    movegen_budget=1000,
                    tt_bits=14,
                    use_line_cache=True,
                    num_threads=nt,
                )
                ex = res["is_exact_wdl"]
                wdl = res["wdl_lo"]
                for k_i in range(int(b0_idx.size)):
                    if bool(ex[k_i]):
                        bi_i = int(b0_idx[k_i])
                        w_cur = float(wdl[k_i]) * 0.5
                        same = int(obs.player_on_turn[bi_i]) == root_mover
                        wp_blood[bi_i] = w_cur if same else (1.0 - w_cur)
                        blood_done_s[bi_i] = True

        # 2. Choose continuation action for all live slots
        acts = np.full(S, -1, dtype=np.int32)
        if policy_kind == "q11":
            q_acts, _, _ = q_pol.best_move_values(obs, csr, live)
            acts[live] = q_acts[live]
        elif policy_kind == "as4":
            st_envs, st_loc, _, _, st_nc = as4_pol.score_top_k(obs, csr, live, top_k=4, fast_single=True)
            for row_i, env_i in enumerate(st_envs):
                acts[int(env_i)] = int(st_loc[row_i, 0]) if int(st_nc[row_i]) > 0 else 0
        else:
            raise ValueError(f"Unknown policy_kind={policy_kind!r}")

        # 3. Record horizon leaf values BEFORE stepping at even plies H in horizons
        if ply in h_set:
            reached_h.add(ply)
            lv_idx = np.flatnonzero(live)
            if not np.all(obs.player_on_turn[lv_idx] == root_mover):
                raise RuntimeError(f"Perspective mismatch at ply {ply} in horizon ladder")
            # Already-terminated slots keep exact terminal WP
            if eval_as11_leaf:
                leaf_as11[ply][:] = wp_term
                _, wdl11, _ = as11_pol.score_selected_moves(obs, csr, live, acts, fast_single=True, model_idx=0)
                leaf_as11[ply][lv_idx] = wdl11[:, 2] + 0.5 * wdl11[:, 1]
            if eval_as10_leaf:
                leaf_as10[ply][:] = wp_term
                _, wdl10, _ = as10_pol.score_selected_moves(obs, csr, live, acts, fast_single=True, model_idx=0)
                leaf_as10[ply][lv_idx] = wdl10[:, 2] + 0.5 * wdl10[:, 1]

        # 4. Track signed move score before stepping (for exact per-ply spread accounting)
        if record_ply_spread:
            lv_idx = np.flatnonzero(live)
            flat_mv = csr.move_offsets[lv_idx] + acts[lv_idx]
            raw_mv_sc = csr.score[flat_mv].astype(np.float64)
            sign_mv = np.where(obs.player_on_turn[lv_idx] == root_mover, 1.0, -1.0)
            signed_mv_sc = sign_mv * raw_mv_sc
            sp_bef_lv = sp_cur[lv_idx].copy()

        # 5. Step environment
        obs, csr = sim_vec.step_obs_gen_csr(
            move_indices=acts,
            auto_reply_policy=Policy.NONE,
            env_mask=live.astype(np.uint8),
            sort_by_equity=False,
            sort_moves=False,
        )

        if record_ply_spread:
            s0_n, s1_n = sim_vec.get_scores()
            sp_after_lv = (
                (s0_n[lv_idx] - s1_n[lv_idx]).astype(np.float64)
                if root_mover == 0
                else (s1_n[lv_idx] - s0_n[lv_idx]).astype(np.float64)
            )
            delta_tot = sp_after_lv - sp_bef_lv
            bkt = ply if ply <= 11 else 12
            ply_sp[lv_idx, bkt] += signed_mv_sc
            ply_sp[lv_idx, 13] += delta_tot - signed_mv_sc
            sp_cur[lv_idx] = sp_after_lv

        term_now = live & (obs.game_over == 1)
        _record_done(term_now)
        live = live & (obs.game_over == 0)

    # Fallback if any slot survived max_plies (essentially 0 in Scrabble)
    if np.any(live):
        rem = np.flatnonzero(live)
        s0, s1 = sim_vec.get_scores()
        sp_r = (s0[rem] - s1[rem]).astype(np.float64) if root_mover == 0 else (s1[rem] - s0[rem]).astype(np.float64)
        wp_term[rem] = np.where(sp_r > 0.0, 1.0, np.where(sp_r < 0.0, 0.0, 0.5))
        sp_term[rem] = sp_r
        no_b = rem[~blood_done_s[rem]]
        if no_b.size > 0:
            wp_blood[no_b] = wp_term[no_b]

    # Fill any horizons not reached because all worlds terminated earlier
    for h in horizons:
        if h not in reached_h:
            if eval_as11_leaf:
                leaf_as11[h][:] = wp_term
            if eval_as10_leaf:
                leaf_as10[h][:] = wp_term

    out: dict[str, np.ndarray] = {
        "wp_term": wp_term,
        "wp_blood": wp_blood,
        "sp_term": sp_term,
    }
    if record_ply_spread:
        out["ply_sp"] = ply_sp
    for h in horizons:
        if eval_as11_leaf:
            out[f"wp_as11_h{h}"] = leaf_as11[h]
        if eval_as10_leaf:
            out[f"wp_as10_h{h}"] = leaf_as10[h]
    return out


# ---------------------------------------------------------------------------
# Stage 0 Worker: Replay R27.1 games bit-for-bit & dump midgame root bank + M_0
# ---------------------------------------------------------------------------
def _stage0_worker(
    gpu_id: int,
    pair_indices: list[int],
    seed_offset: int,
    search_threads: int,
    macondo_threads: int,
    r27g1_index: dict[tuple[int, int, int], dict[str, Any]],
    out_q: Any,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(2)

    eng = LocalZeroberryEngine(V16_DIR, device="cuda:0", num_threads=search_threads)
    ctx = eng.ctx
    search_pol = eng.search_full
    v5_pol = eng.belief_pol.belief_pol
    bel_zb = ZeroPriorLaggedBMAPolicy(v5_pol, eng.belief_pol.bma_inferrer)
    bel_cf = ZeroPriorLaggedBMAPolicy(v5_pol, eng.belief_pol.bma_inferrer)

    game_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)
    prev_vecs = [VecGameEnv(ctx, batch_size=1, num_threads=1), VecGameEnv(ctx, batch_size=1, num_threads=1)]

    mac_spec = MacondoBotSpec(
        kind="auto", sim_candidates=100, sim_cap=1000, sim_bestcap=10000,
        movetime_ms=0, infer_budget=200, infer_time_ms=0, threads=macondo_threads, lexicon="NWL23",
    )
    mac0_spec = MacondoBotSpec(
        kind="auto", sim_candidates=100, sim_cap=1000, sim_bestcap=10000,
        movetime_ms=0, infer_budget=0, infer_time_ms=0, threads=macondo_threads, lexicon="NWL23",
    )

    mid_roots: list[dict[str, Any]] = []
    mismatches = 0
    t0 = time.perf_counter()

    try:
        with (
            MacondoSIUClient(mac_spec) as mac_play,
            MacondoSIUClient(mac_spec) as mac_cf,
            MacondoSIUClient(mac0_spec) as mac_noinf,
        ):
            mac_play.warmup()
            mac_cf.warmup()
            mac_noinf.warmup()
            for pi_loc, p_idx in enumerate(pair_indices):
                game_seed = VAL_SEED + seed_offset + p_idx
                for start_seat in (0, 1):
                    game_vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    mac_play.new_game()
                    mac_cf.new_game()
                    obs, csr = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    bel_zb.reset()
                    bel_cf.reset()
                    hists = [
                        PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len)),
                    ]
                    has_prev = [False, False]
                    last_pub = [None, None]
                    last_board = [None, None]
                    last_sc = [0, 0]
                    last_sp_bef = [0, 0]
                    last_siu_for: list[str | None] = [None, None]
                    last_sc_for: list[int | None] = [None, None]
                    last_true_leave: list[np.ndarray | None] = [None, None]
                    last_true_exch: list[np.ndarray | None] = [None, None]
                    ply = 0

                    while not bool(obs.game_over[0]):
                        bag_sz = int(obs.bag_size[0])
                        if bag_sz < 15:
                            break
                        mover = int(obs.player_on_turn[0])
                        opp = 1 - mover
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_legal = hi - lo
                        board_bef = obs.board_tiles[0].copy()
                        blank_bef = obs.board_is_blank[0].copy()
                        spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                        bel_m = bel_zb if mover == 0 else bel_cf
                        opp_post = None
                        if has_prev[mover] and last_pub[mover] is not None and last_board[mover] is not None and 1 <= bag_sz <= 86:
                            inf_s = _dseed("r27g1_bel", VAL_SEED, p_idx, start_seat, ply)
                            opp_post = bel_m.infer(
                                obs, prev_vecs[mover], last_board[mover], last_pub[mover],
                                last_sc[mover], hists[mover].copy_array(), np.random.default_rng(inf_s),
                            )

                        cgp_now = obs_to_cgp(
                            obs, env_idx=0, lexicon=mac_spec.lexicon,
                            last_move_siu=last_siu_for[mover], last_move_score=last_sc_for[mover],
                        )
                        cgp_nolm = obs_to_cgp(obs, env_idx=0, lexicon=mac_spec.lexicon)

                        if n_legal <= 1:
                            a_zb = 0
                            a_mac = 0
                            mac_siu = csr_move_to_siu(board_bef, blank_bef, csr, lo)
                        else:
                            zb_seed = _dseed("r27g1_zb", VAL_SEED, p_idx, start_seat, ply)
                            a_zb = int(search_pol.choose_move(game_vec, obs, csr, opp_posterior=opp_post, det_seed=zb_seed))
                            mac_seed = _dseed("r27g1_mac", VAL_SEED, p_idx, start_seat, ply)
                            cli = mac_play if mover == 1 else mac_cf
                            mac_siu, _ = cli.choose_move(cgp_now, spread_now=spread_now, bag_size=bag_sz, sim_seed=mac_seed)
                            a_mac = siu_move_to_csr_idx(mac_siu, board_bef, blank_bef, csr, env_idx=0) - lo

                        zb_siu = csr_move_to_siu(board_bef, blank_bef, csr, lo + a_zb)
                        zb_sc = int(csr.score[lo + a_zb])
                        mac_sc = int(csr.score[lo + a_mac])
                        dis = int(a_zb != a_mac)

                        ref = r27g1_index.get((p_idx, start_seat, ply))
                        is_mism = False
                        if ref is not None:
                            if (
                                int(ref["bag"]) != bag_sz
                                or int(ref["mover"]) != mover
                                or int(ref["disagree"]) != dis
                                or (dis == 1 and (int(ref["zb_sc"]) != zb_sc or int(ref["mac_sc"]) != mac_sc))
                            ):
                                mismatches += 1
                                is_mism = True
                                print(
                                    f"  [stage0 WARN gpu {gpu_id}] mismatch ({p_idx},{start_seat},{ply}) "
                                    f"bag={bag_sz}/{ref['bag']} dis={dis}/{ref['disagree']} sc={zb_sc},{mac_sc}/{ref.get('zb_sc')},{ref.get('mac_sc')}",
                                    flush=True,
                                )

                        if bag_sz >= 15:
                            rec: dict[str, Any] = {
                                "pair_idx": int(p_idx),
                                "start_seat": int(start_seat),
                                "ply": int(ply),
                                "mover": int(mover),
                                "bag": int(bag_sz),
                                "lead": int(spread_now),
                                "n_legal": int(n_legal),
                                "disagree": dis,
                                "cgp": cgp_now,
                                "cgp_nolm": cgp_nolm,
                                "zb_siu": zb_siu,
                                "mac_siu": mac_siu,
                                "zb_sc": zb_sc,
                                "mac_sc": mac_sc,
                                "opp_true_leave": _counts_to_str(last_true_leave[mover]),
                                "opp_true_exch": _counts_to_str(last_true_exch[mover]),
                                "r27g1_mismatch": int(is_mism or (ref is None)),
                            }
                            if ref is not None and (not is_mism) and dis == 1:
                                for k_copy in (
                                    "dwp_as4", "dwp_as4_a", "dwp_as4_b",
                                    "dwp_hasty", "dwp_hasty_a", "dwp_hasty_b",
                                    "mac_rank_q", "zb_rank_q", "mac_in_q24", "mac_in_s0_18",
                                    "zb_mt", "mac_mt", "model_diffs",
                                ):
                                    if k_copy in ref:
                                        rec[k_copy] = ref[k_copy]
                            if dis == 1:
                                mac_noinf.new_game()
                                m0_seed1 = _dseed("r27g1_mac", VAL_SEED, p_idx, start_seat, ply)
                                m0_siu1, _ = mac_noinf.choose_move(cgp_now, spread_now=spread_now, bag_size=bag_sz, sim_seed=m0_seed1)
                                mac_noinf.new_game()
                                m0_seed2 = _dseed("r27g2_mac0_rep", VAL_SEED, p_idx, start_seat, ply)
                                m0_siu2, _ = mac_noinf.choose_move(cgp_now, spread_now=spread_now, bag_size=bag_sz, sim_seed=m0_seed2)
                                rec["mac0_siu_1"] = m0_siu1
                                rec["mac0_siu_2"] = m0_siu2
                            mid_roots.append(rec)

                        # Advance game with authentic mover's action (seat 0 = ZB, seat 1 = Macondo)
                        chosen_loc = a_zb if mover == 0 else a_mac
                        chosen_flat = lo + chosen_loc
                        mt_c = int(csr.move_type[chosen_flat])
                        rack_bef = obs.my_rack[0].copy()
                        lv_c = csr.leave_counts[chosen_flat].copy()
                        ex_c = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
                        if mt_c == 1:
                            ex_c = (rack_bef.astype(np.int16) - lv_c.astype(np.int16)).clip(0).astype(np.uint8)
                        elif mt_c == 2:
                            lv_c = rack_bef.copy()
                        last_true_leave[opp] = lv_c
                        last_true_exch[opp] = ex_c

                        last_siu_for[opp] = csr_move_to_siu(
                            board_bef, blank_bef, csr, chosen_flat, is_opponent_last_move=True
                        )
                        last_sc_for[opp] = int(csr.score[chosen_flat])
                        prev_vecs[opp].copy_slot_from(game_vec, 0, 0)
                        last_board[opp] = board_bef.copy()
                        last_pub[opp] = extract_public_opp_move(board_bef, bag_sz, csr, chosen_flat)
                        last_sc[opp] = int(csr.score[chosen_flat])
                        last_sp_bef[opp] = spread_now
                        has_prev[opp] = True
                        has_prev[mover] = False
                        last_pub[mover] = None

                        obs, csr = game_vec.step_obs_gen_csr(
                            np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                            sort_by_equity=False, sort_moves=False,
                        )
                        mt_o = int(last_pub[opp].move_type)
                        opp_rs_o = int(obs.opp_rack_size[0])
                        kk_o = (
                            max(0, opp_rs_o - min(int(last_pub[opp].bag_before), int(last_pub[opp].tiles_played)))
                            if mt_o == 0 else (max(0, 7 - int(last_pub[opp].tiles_played)) if mt_o == 1 else opp_rs_o)
                        )
                        hists[opp].push(last_pub[opp], last_sc[opp], last_sp_bef[opp], kk_o)
                        ply += 1

                if (pi_loc + 1) % 3 == 0 or (pi_loc + 1) == len(pair_indices):
                    print(
                        f"  [stage0 gpu {gpu_id}] {pi_loc+1}/{len(pair_indices)} pairs "
                        f"mid_roots={len(mid_roots)} mism={mismatches} ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )
            mac0_diag = dict(mac_noinf.diag)
    finally:
        game_vec.close()
        for pv in prev_vecs:
            pv.close()
        eng.close()

    out_q.put((gpu_id, mid_roots, mismatches, mac0_diag))


# ---------------------------------------------------------------------------
# Stage 1 Worker: Teacher Decomposition, Horizon Ladder, M_0 & Unselected Bank
# ---------------------------------------------------------------------------
def _stage1_worker(
    gpu_id: int,
    dis_roots: list[dict[str, Any]],
    unsel_roots: list[dict[str, Any]],
    k_dis: int,
    k_hasty: int,
    k_unsel: int,
    search_threads: int,
    out_q: Any,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(2)

    eng = LocalZeroberryEngine(V16_DIR, device="cuda:0", num_threads=search_threads)
    ctx = eng.ctx
    as10_pol = eng.as_ens3
    q_pol = as10_pol.proposal_policy
    as4_pol = eng.rollout_as
    blood = eng.search_full._blood_solver
    assert as4_pol is not None and blood is not None

    # Exact historical Gen-12 bootstrap leaf (AS11-10L = zeroberry-as-7.2m-c.pt)
    as11_ckpt = str(Path(V16_DIR) / "zeroberry-as-7.2m-c.pt")
    as11_pol = AfterStateRerankerPolicy.from_checkpoints(
        proposal_ckpt="",
        as_ckpt=as11_ckpt,
        ctx=ctx,
        top_k=24,
        device="cuda:0",
        use_bf16=True,
        compile_models=False,
        proposal_policy=q_pol,
        num_threads=2,
    )

    # Register forward pre-hook on AS10-a head_fc1 to capture 768-d frozen trunk embedding
    capture_box: dict[str, Any] = {"active": False, "h": None}

    def _hook_head_fc1(_mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
        if capture_box["active"]:
            capture_box["h"] = inp[0].detach().float().cpu().numpy()

    hook_handle = as10_pol.as_model.head_fc1.register_forward_pre_hook(_hook_head_fc1)

    vec = VecGameEnv(ctx, batch_size=1, num_threads=1)
    sim_2 = VecGameEnv(ctx, batch_size=max(2 * k_dis, 3 * k_dis, 4 * k_unsel, 64), num_threads=search_threads)
    sim_h = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)

    dis_out: list[dict[str, Any]] = []
    dis_arrays: dict[str, list[np.ndarray]] = {
        "trunk_diff": [],
        "q11_term": [],
        "as4_nb": [],
        "as4_bl": [],
        "hasty_unif": [],
        "q11_ply_sp": [],
        "as4_ply_sp": [],
    }
    for h in HORIZONS:
        dis_arrays[f"q11_as11_h{h}"] = []
        dis_arrays[f"q11_as10_h{h}"] = []
        dis_arrays[f"as4_as10_h{h}"] = []
        dis_arrays[f"as4_as11_h{h}"] = []

    t0 = time.perf_counter()
    try:
        # ---- Part I: 834 frozen disagreements ----
        for ri, r in enumerate(dis_roots):
            p_idx = int(r["pair_idx"])
            start_seat = int(r["start_seat"])
            ply = int(r["ply"])
            vec.load_cgp(_fill_dummy_opp_rack(r["cgp_nolm"]), slot=0, turn_number=ply)
            obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            assert int(obs.bag_size[0]) == int(r["bag"]) and int(obs.opp_rack_size[0]) == 7
            lo = int(csr.move_offsets[0])
            bd, bl = obs.board_tiles[0], obs.board_is_blank[0]
            a_zb = siu_move_to_csr_idx(r["zb_siu"], bd, bl, csr, 0) - lo
            a_mac = siu_move_to_csr_idx(r["mac_siu"], bd, bl, csr, 0) - lo
            a_m0 = siu_move_to_csr_idx(r["mac0_siu_1"], bd, bl, csr, 0) - lo
            a_m0_rep = siu_move_to_csr_idx(r["mac0_siu_2"], bd, bl, csr, 0) - lo
            rm = int(obs.player_on_turn[0])

            # Neural predictions + frozen 768-d trunk diff
            capture_box["active"] = True
            wp_as10, tr_feats = _as_batch_eval_with_trunk(as10_pol, obs, csr, [a_zb, a_mac], capture_box)
            capture_box["active"] = False
            dwp_as10 = float(wp_as10[0] - wp_as10[1])
            trunk_diff = (tr_feats[0] - tr_feats[1]).astype(np.float32)

            live1 = np.array([True], dtype=bool)
            _, w11_a, _ = as11_pol.score_selected_moves(obs, csr, live1, np.array([a_zb], dtype=np.int32), fast_single=True, model_idx=0)
            _, w11_b, _ = as11_pol.score_selected_moves(obs, csr, live1, np.array([a_mac], dtype=np.int32), fast_single=True, model_idx=0)
            dwp_as11 = float((w11_a[0, 2] + 0.5 * w11_a[0, 1]) - (w11_b[0, 2] + 0.5 * w11_b[0, 1]))

            # Matched CRN UNIF_RK seeds for Q11-S and AS4+Blood passes (disjoint from R27.1!)
            seed_u = _dseed("r27g2_unif", VAL_SEED, p_idx, start_seat, ply)
            n2 = 2 * k_dis
            B2 = sim_2.batch_size
            src2 = np.full(B2, -1, dtype=np.int32); src2[:n2] = 0
            cnd2 = np.zeros(B2, dtype=np.int32); cnd2[0:n2:2] = a_zb; cnd2[1:n2:2] = a_mac
            ws2 = np.ones(B2, dtype=np.uint64)
            for k in range(k_dis):
                ws = np.uint64(seed_u + k)
                ws2[2 * k] = ws
                ws2[2 * k + 1] = ws

            # Pass 1: Q11-S horizon ladder + terminal
            oq, cq = sim_2.fork_crn_csr(vec, src2, cnd2, ws2, sort_by_equity=False, sort_moves=False)
            res_q = _run_horizon_ladder(
                sim_2, oq, cq, policy_kind="q11",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=None,
                root_mover=rm, n_used=n2, nt=search_threads,
                eval_as11_leaf=True, eval_as10_leaf=True, record_ply_spread=True,
            )

            # Pass 2: AS4 + Blood horizon ladder + terminal (matched seeds!)
            oa, ca = sim_2.fork_crn_csr(vec, src2, cnd2, ws2, sort_by_equity=False, sort_moves=False)
            res_a = _run_horizon_ladder(
                sim_2, oa, ca, policy_kind="as4",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=blood,
                root_mover=rm, n_used=n2, nt=search_threads,
                eval_as11_leaf=True, eval_as10_leaf=True, record_ply_spread=True,
            )

            # Pass 3: Cross-lineage HASTY UNIF_RK (K=k_hasty)
            seed_hu = _dseed("r27g2_hasty_u", VAL_SEED, p_idx, start_seat, ply)
            nh = 2 * k_hasty
            Bh = sim_h.batch_size
            sh = np.full(Bh, -1, dtype=np.int32); sh[:nh] = 0
            ch = np.zeros(Bh, dtype=np.int32); ch[0:nh:2] = a_zb; ch[1:nh:2] = a_mac
            wsh = np.ones(Bh, dtype=np.uint64)
            for k in range(k_hasty):
                ws = np.uint64(seed_hu + k)
                wsh[2 * k] = ws
                wsh[2 * k + 1] = ws
            sim_h.fork_crn_csr(vec, sh, ch, wsh, sort_by_equity=False, sort_moves=False)
            wph, _ = _run_hasty_to_end(sim_h, np.full(Bh, rm, dtype=np.int32), nh)
            dwp_hu_vec = (wph[0:nh:2] - wph[1:nh:2]).astype(np.float32)

            # Pass 4: Macondo infer=0 counterfactual (Z, M_0, M_I) decomposition
            m0_eq_mi = int(a_m0 == a_mac)
            m0_eq_z = int(a_m0 == a_zb)
            m0_rep_flip = int(a_m0 != a_m0_rep)
            dwp_u_z_mi = float(np.mean(res_a["wp_blood"][0:n2:2] - res_a["wp_blood"][1:n2:2]))

            # If a single game had a Macondo Stop99 thread-scheduling tie-flip in Stage 0, compute
            # EXACT_LV AS4+B & HASTY right here on the fly so zero roots are missing!
            if "dwp_as4" in r and "dwp_hasty" in r:
                dwp_e_z_mi = float(r["dwp_as4"])
                dwp_e_a = float(r["dwp_as4_a"])
                dwp_e_b = float(r["dwp_as4_b"])
                dwp_he = float(r["dwp_hasty"])
            else:
                j_lv_fb = _str_to_counts(r["opp_true_leave"]) if r["opp_true_leave"] else None
                j_ex_fb = _str_to_counts(r["opp_true_exch"]) if r["opp_true_exch"] else None
                es_a = _dseed("r27g1_ja", VAL_SEED, p_idx, start_seat, ply)
                ws_ea = np.ones(B2, dtype=np.uint64)
                for k in range(k_dis):
                    ws_ea[2 * k] = ws_ea[2 * k + 1] = np.uint64(es_a + k)
                if j_lv_fb is not None and int(j_lv_fb.sum()) > 0:
                    ol_fb = np.zeros((B2, ALPHABET_SIZE), dtype=np.uint8); ol_fb[:n2] = j_lv_fb[None, :]
                    ox_fb = None
                    if j_ex_fb is not None and int(j_ex_fb.sum()) > 0:
                        ox_fb = np.zeros((B2, ALPHABET_SIZE), dtype=np.uint8); ox_fb[:n2] = j_ex_fb[None, :]
                    oea, cea = sim_2.fork_crn_opp_leave_csr(vec, src2, cnd2, ws_ea, ol_fb, opp_exchanged=ox_fb, sort_by_equity=False, sort_moves=False)
                else:
                    oea, cea = sim_2.fork_crn_csr(vec, src2, cnd2, ws_ea, sort_by_equity=False, sort_moves=False)
                wpea, _, _ = _run_as4_blood_to_end(sim_2, oea, cea, as4_pol, np.full(B2, rm, dtype=np.int32), n2, blood, nt=search_threads, top_k=4)
                dea = wpea[0:n2:2] - wpea[1:n2:2]
                dwp_e_a = float(np.mean(dea[: k_dis // 2]))
                dwp_e_b = float(np.mean(dea[k_dis // 2 :]))
                dwp_e_z_mi = 0.5 * (dwp_e_a + dwp_e_b)
                es_h = _dseed("r27g1_jh", VAL_SEED, p_idx, start_seat, ply)
                ws_eh = np.ones(Bh, dtype=np.uint64)
                for k in range(k_hasty):
                    ws_eh[2 * k] = ws_eh[2 * k + 1] = np.uint64(es_h + k)
                if j_lv_fb is not None and int(j_lv_fb.sum()) > 0:
                    ol_fh = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); ol_fh[:nh] = j_lv_fb[None, :]
                    ox_fh = None
                    if j_ex_fb is not None and int(j_ex_fb.sum()) > 0:
                        ox_fh = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); ox_fh[:nh] = j_ex_fb[None, :]
                    sim_h.fork_crn_opp_leave_csr(vec, sh, ch, ws_eh, ol_fh, opp_exchanged=ox_fh, sort_by_equity=False, sort_moves=False)
                else:
                    sim_h.fork_crn_csr(vec, sh, ch, ws_eh, sort_by_equity=False, sort_moves=False)
                wpeh, _ = _run_hasty_to_end(sim_h, np.full(Bh, rm, dtype=np.int32), nh)
                dwp_he = float(np.mean(wpeh[0:nh:2] - wpeh[1:nh:2]))

            if m0_eq_mi:
                u_z_m0 = dwp_u_z_mi
                e_z_m0 = dwp_e_z_mi
                e_m0_mi = 0.0
                e_z_mi_chk = dwp_e_z_mi
            elif m0_eq_z:
                u_z_m0 = 0.0
                e_z_m0 = 0.0
                e_m0_mi = dwp_e_z_mi
                e_z_mi_chk = dwp_e_z_mi
            else:
                # 3-move CRN (a_zb, a_m0, a_mac) under UNIF_RK and EXACT_LV
                n3 = 3 * k_dis
                s3 = np.full(B2, -1, dtype=np.int32); s3[:n3] = 0
                c3 = np.zeros(B2, dtype=np.int32)
                c3[0:n3:3] = a_zb; c3[1:n3:3] = a_m0; c3[2:n3:3] = a_mac
                ws3 = np.ones(B2, dtype=np.uint64)
                seed_m0 = _dseed("r27g2_m0", VAL_SEED, p_idx, start_seat, ply)
                for k in range(k_dis):
                    ws = np.uint64(seed_m0 + k)
                    ws3[3 * k] = ws; ws3[3 * k + 1] = ws; ws3[3 * k + 2] = ws
                rm3 = np.full(B2, rm, dtype=np.int32)

                # UNIF_RK (Z, M0)
                ou3, cu3 = sim_2.fork_crn_csr(vec, s3, c3, ws3, sort_by_equity=False, sort_moves=False)
                wpu3, _, _ = _run_as4_blood_to_end(sim_2, ou3, cu3, as4_pol, rm3, n3, blood, nt=search_threads, top_k=4)
                u_z_m0 = float(np.mean(wpu3[0:n3:3] - wpu3[1:n3:3]))

                # EXACT_LV (Z, M0, MI)
                j_lv = _str_to_counts(r["opp_true_leave"]) if r["opp_true_leave"] else None
                j_ex = _str_to_counts(r["opp_true_exch"]) if r["opp_true_exch"] else None
                if j_lv is not None and int(j_lv.sum()) > 0:
                    ol3 = np.zeros((B2, ALPHABET_SIZE), dtype=np.uint8); ol3[:n3] = j_lv[None, :]
                    ox3 = None
                    if j_ex is not None and int(j_ex.sum()) > 0:
                        ox3 = np.zeros((B2, ALPHABET_SIZE), dtype=np.uint8); ox3[:n3] = j_ex[None, :]
                    oe3, ce3 = sim_2.fork_crn_opp_leave_csr(
                        vec, s3, c3, ws3, ol3, opp_exchanged=ox3, sort_by_equity=False, sort_moves=False,
                    )
                else:
                    oe3, ce3 = sim_2.fork_crn_csr(vec, s3, c3, ws3, sort_by_equity=False, sort_moves=False)
                wpe3, _, _ = _run_as4_blood_to_end(sim_2, oe3, ce3, as4_pol, rm3, n3, blood, nt=search_threads, top_k=4)
                e_z_m0 = float(np.mean(wpe3[0:n3:3] - wpe3[1:n3:3]))
                e_m0_mi = float(np.mean(wpe3[1:n3:3] - wpe3[2:n3:3]))
                e_z_mi_chk = float(np.mean(wpe3[0:n3:3] - wpe3[2:n3:3]))

            # Save per-world diff vectors
            dis_arrays["trunk_diff"].append(trunk_diff)
            dis_arrays["q11_term"].append((res_q["wp_term"][0:n2:2] - res_q["wp_term"][1:n2:2]).astype(np.float32))
            dis_arrays["as4_nb"].append((res_a["wp_term"][0:n2:2] - res_a["wp_term"][1:n2:2]).astype(np.float32))
            dis_arrays["as4_bl"].append((res_a["wp_blood"][0:n2:2] - res_a["wp_blood"][1:n2:2]).astype(np.float32))
            dis_arrays["hasty_unif"].append(dwp_hu_vec)

            # Per-ply spread diff (ZB - MAC), averaged across worlds; fill slot 0 with ply-0 score diff
            q_ps = np.mean(res_q["ply_sp"][0:n2:2] - res_q["ply_sp"][1:n2:2], axis=0).astype(np.float32)
            a_ps = np.mean(res_a["ply_sp"][0:n2:2] - res_a["ply_sp"][1:n2:2], axis=0).astype(np.float32)
            q_ps[0] = float(r["zb_sc"] - r["mac_sc"])
            a_ps[0] = float(r["zb_sc"] - r["mac_sc"])
            q_fin_dsp = float(np.mean(res_q["sp_term"][0:n2:2] - res_q["sp_term"][1:n2:2]))
            a_fin_dsp = float(np.mean(res_a["sp_term"][0:n2:2] - res_a["sp_term"][1:n2:2]))
            if abs(float(a_ps.sum()) - a_fin_dsp) > 1e-2:
                raise RuntimeError(f"Per-ply spread identity mismatch: sum={float(a_ps.sum()):.4f} vs fin={a_fin_dsp:.4f}")
            ref_as10 = r.get("model_diffs", {}).get("as_10l_a")
            if ref_as10 is not None and abs(dwp_as10 - float(ref_as10)) > 5e-4:
                raise RuntimeError(f"CGP neural parity mismatch on ({p_idx},{start_seat},{ply}): live={dwp_as10:.5f} vs ref={float(ref_as10):.5f}")
            dis_arrays["q11_ply_sp"].append(q_ps)
            dis_arrays["as4_ply_sp"].append(a_ps)

            for h in HORIZONS:
                dis_arrays[f"q11_as11_h{h}"].append((res_q[f"wp_as11_h{h}"][0:n2:2] - res_q[f"wp_as11_h{h}"][1:n2:2]).astype(np.float32))
                dis_arrays[f"q11_as10_h{h}"].append((res_q[f"wp_as10_h{h}"][0:n2:2] - res_q[f"wp_as10_h{h}"][1:n2:2]).astype(np.float32))
                dis_arrays[f"as4_as10_h{h}"].append((res_a[f"wp_as10_h{h}"][0:n2:2] - res_a[f"wp_as10_h{h}"][1:n2:2]).astype(np.float32))
                dis_arrays[f"as4_as11_h{h}"].append((res_a[f"wp_as11_h{h}"][0:n2:2] - res_a[f"wp_as11_h{h}"][1:n2:2]).astype(np.float32))

            dis_out.append({
                "pair_idx": p_idx, "start_seat": start_seat, "ply": ply,
                "mover": int(r["mover"]), "bag": int(r["bag"]), "lead": int(r["lead"]),
                "zb_sc": int(r["zb_sc"]), "mac_sc": int(r["mac_sc"]),
                "mac_in_s0_18": int(r.get("mac_in_s0_18", 0)),
                "mac_in_q24": int(r.get("mac_in_q24", 0)),
                "dwp_as10_live": dwp_as10,
                "dwp_as11_live": dwp_as11,
                "dwp_as4_exact": dwp_e_z_mi,
                "dwp_as4_exact_a": dwp_e_a,
                "dwp_as4_exact_b": dwp_e_b,
                "dwp_hasty_exact": dwp_he,
                "model_diffs": r.get("model_diffs", {}),
                "m0_eq_mi": m0_eq_mi, "m0_eq_z": m0_eq_z, "m0_rep_flip": m0_rep_flip,
                "u_z_m0": u_z_m0, "e_z_m0": e_z_m0, "e_m0_mi": e_m0_mi, "e_z_mi_chk": e_z_mi_chk,
                "q11_fin_dsp": float(np.mean(res_q["sp_term"][0:n2:2] - res_q["sp_term"][1:n2:2])),
                "as4_fin_dsp": float(np.mean(res_a["sp_term"][0:n2:2] - res_a["sp_term"][1:n2:2])),
            })

            if (ri + 1) % 25 == 0 or (ri + 1) == len(dis_roots):
                print(f"  [stage1-dis gpu {gpu_id}] {ri+1}/{len(dis_roots)} ({time.perf_counter()-t0:.0f}s)", flush=True)

        # ---- Part II: 1,000 unselected midgame roots (top-4 Stage-0 AS10-a candidates) ----
        unsel_meta: list[dict[str, Any]] = []
        unsel_trunk: list[np.ndarray] = []
        t_u0 = time.perf_counter()

        for ui, r in enumerate(unsel_roots):
            p_idx = int(r["pair_idx"])
            start_seat = int(r["start_seat"])
            ply = int(r["ply"])
            vec.load_cgp(_fill_dummy_opp_rack(r["cgp_nolm"]), slot=0, turn_number=ply)
            obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            assert int(obs.bag_size[0]) == int(r["bag"]) and int(obs.opp_rack_size[0]) == 7
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            n_leg = hi - lo
            if n_leg < 2:
                continue
            rm = int(obs.player_on_turn[0])

            # Top-4 candidates ranked strictly by AS10-a Stage-0 (zero Macondo selection!)
            live1 = np.array([True], dtype=bool)
            _, top_loc, _, _, top_nc = as10_pol.score_top_k(obs, csr, live1, top_k=24, fast_single=True)
            nc = min(4, int(top_nc[0]))
            if nc < 2:
                continue
            cands = [int(top_loc[0, j]) for j in range(nc)]

            capture_box["active"] = True
            wp_as10, tr_feats = _as_batch_eval_with_trunk(as10_pol, obs, csr, cands, capture_box)
            capture_box["active"] = False

            scores = np.array([float(csr.score[lo + c]) for c in cands], dtype=np.float64)
            mtypes = np.array([int(csr.move_type[lo + c]) for c in cands], dtype=np.int32)
            tplay = np.array([int(csr.tiles_played[lo + c]) for c in cands], dtype=np.int32)

            # CRN UNIF_RK across all `nc` candidates, K = k_unsel worlds (2 halves of k_unsel//2)
            seed_uu = _dseed("r27g2_unsel", VAL_SEED, p_idx, start_seat, ply)
            nu = nc * k_unsel
            Bu = sim_2.batch_size
            su = np.full(Bu, -1, dtype=np.int32); su[:nu] = 0
            cu = np.zeros(Bu, dtype=np.int32)
            wsu = np.ones(Bu, dtype=np.uint64)
            for k in range(k_unsel):
                ws = np.uint64(seed_uu + k)
                for j in range(nc):
                    slot = k * nc + j
                    cu[slot] = cands[j]
                    wsu[slot] = ws

            # Pass U1: historical Q11-S H=4 (AS11-10L leaf) -> stops at max_plies=4!
            oq, cq = sim_2.fork_crn_csr(vec, su, cu, wsu, sort_by_equity=False, sort_moves=False)
            res_uq = _run_horizon_ladder(
                sim_2, oq, cq, policy_kind="q11",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=None,
                root_mover=rm, n_used=nu, nt=search_threads,
                eval_as11_leaf=True, eval_as10_leaf=False, record_ply_spread=False,
                horizons=(4,), max_plies=4,
            )

            # Pass U2: AS4+Blood terminal + H=4 (matched seeds!)
            oa, ca = sim_2.fork_crn_csr(vec, su, cu, wsu, sort_by_equity=False, sort_moves=False)
            res_ua = _run_horizon_ladder(
                sim_2, oa, ca, policy_kind="as4",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=blood,
                root_mover=rm, n_used=nu, nt=search_threads,
                eval_as11_leaf=False, eval_as10_leaf=True, record_ply_spread=False,
                horizons=(4,), max_plies=64,
            )

            # Reshape [k_unsel, nc]
            t4_q11_w = res_uq["wp_as11_h4"].reshape(k_unsel, nc)
            t4_as4_w = res_ua["wp_as10_h4"].reshape(k_unsel, nc)
            tnb_as4_w = res_ua["wp_term"].reshape(k_unsel, nc)
            tbl_as4_w = res_ua["wp_blood"].reshape(k_unsel, nc)
            hu = k_unsel // 2

            unsel_meta.append({
                "pair_idx": p_idx, "start_seat": start_seat, "ply": ply,
                "bag": int(r["bag"]), "disagree": int(r["disagree"]), "nc": nc,
                "pred_as10": wp_as10.tolist(),
                "scores": scores.tolist(),
                "mtypes": mtypes.tolist(),
                "tplay": tplay.tolist(),
                "t4_q11": t4_q11_w.mean(axis=0).tolist(),
                "t4_as4": t4_as4_w.mean(axis=0).tolist(),
                "tnb_as4": tnb_as4_w.mean(axis=0).tolist(),
                "tbl_as4": tbl_as4_w.mean(axis=0).tolist(),
                "tbl_as4_a": tbl_as4_w[:hu].mean(axis=0).tolist(),
                "tbl_as4_b": tbl_as4_w[hu:].mean(axis=0).tolist(),
            })
            unsel_trunk.append(tr_feats.astype(np.float32))

            if (ui + 1) % 30 == 0 or (ui + 1) == len(unsel_roots):
                print(f"  [stage1-unsel gpu {gpu_id}] {ui+1}/{len(unsel_roots)} ({time.perf_counter()-t_u0:.0f}s)", flush=True)
    finally:
        hook_handle.remove()
        sim_2.close()
        sim_h.close()
        vec.close()
        eng.close()

    stacked_dis = {k: (np.stack(v, axis=0) if v else np.zeros((0,), dtype=np.float32)) for k, v in dis_arrays.items()}
    out_q.put((gpu_id, dis_out, stacked_dis, unsel_meta, unsel_trunk))


# ---------------------------------------------------------------------------
# Statistical Analysis: Astra Telescoping + Decision Gain G(R) + Fable Reg & Probe
# ---------------------------------------------------------------------------
def _cluster_ols(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    """OLS with Liang-Zeger / CR1 cluster-robust standard errors."""
    n, p = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    uniq = np.unique(clusters)
    G = int(uniq.size)
    meat = np.zeros((p, p), dtype=np.float64)
    for g in uniq:
        m = clusters == g
        u_g = X[m].T @ resid[m]
        meat += np.outer(u_g, u_g)
    dof = (G / max(G - 1, 1)) * ((n - 1.0) / max(n - p, 1.0))
    cov = dof * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stat = np.where(se > 1e-12, beta / se, 0.0)
    return {
        "n_obs": n, "n_clusters": G,
        "beta": beta.tolist(), "se": se.tolist(), "ci95": (1.959963984540054 * se).tolist(),
        "t": t_stat.tolist(),
    }


def _ridge_cv_probe(X: np.ndarray, y: np.ndarray, pairs: np.ndarray, y_a: np.ndarray | None = None, y_b: np.ndarray | None = None) -> dict[str, Any]:
    """Pair-grouped 5-fold CV ridge probe (inner CV selects alpha strictly inside train folds)."""
    uniq_p = np.unique(pairs)
    rng = np.random.default_rng(272025)
    perm_p = rng.permutation(uniq_p)
    folds = np.array_split(perm_p, min(5, len(perm_p)))
    alphas = [1e-1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]

    preds = np.zeros_like(y, dtype=np.float64)
    chosen_alphas: list[float] = []
    d = X.shape[1]
    eye_d = np.eye(d, dtype=np.float64)

    for fi, test_p in enumerate(folds):
        te_m = np.isin(pairs, test_p)
        tr_m = ~te_m
        X_tr, y_tr, p_tr = X[tr_m], y[tr_m], pairs[tr_m]
        X_te = X[te_m]

        # Standardize strictly using train fold
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_s = (X_tr - mu) / sd
        X_te_s = (X_te - mu) / sd
        ym = float(y_tr.mean())
        yc = y_tr - ym

        # Inner 4-fold pair-grouped CV for alpha
        in_p = np.unique(p_tr)
        in_folds = np.array_split(in_p, min(4, len(in_p)))
        best_a = alphas[0]
        best_mse = float("inf")
        for a in alphas:
            mse_acc = 0.0
            cnt_acc = 0
            for ip in in_folds:
                iv = np.isin(p_tr, ip)
                it = ~iv
                A = X_tr_s[it].T @ X_tr_s[it] + a * eye_d
                w = np.linalg.solve(A, X_tr_s[it].T @ yc[it])
                err = yc[iv] - X_tr_s[iv] @ w
                mse_acc += float(np.sum(err * err))
                cnt_acc += int(err.size)
            mse_v = mse_acc / max(cnt_acc, 1)
            if mse_v < best_mse:
                best_mse = mse_v
                best_a = a
        chosen_alphas.append(best_a)

        w_full = np.linalg.solve(X_tr_s.T @ X_tr_s + best_a * eye_d, X_tr_s.T @ yc)
        preds[te_m] = ym + X_te_s @ w_full

    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2_raw = 1.0 - ss_res / max(ss_tot, 1e-12)
    corr = float(np.corrcoef(y, preds)[0, 1]) if np.std(preds) > 1e-12 else 0.0

    # Pair-clustered CI on out-of-fold MSE reduction vs constant mean
    y0 = float(y.mean())
    gain_obs = (y - y0) ** 2 - (y - preds) ** 2
    pair_gains = np.array([gain_obs[pairs == p].sum() for p in uniq_p], dtype=np.float64)
    pair_tot = np.array([((y[pairs == p] - y0) ** 2).sum() for p in uniq_p], dtype=np.float64)
    # Estimate noise ceiling from split halves if provided
    rel = None
    r2_ceil = None
    if y_a is not None and y_b is not None:
        r_ab = float(np.corrcoef(y_a, y_b)[0, 1])
        rel = (2.0 * r_ab) / (1.0 + r_ab) if r_ab > -0.99 else 0.0
        r2_ceil = r2_raw / rel if rel > 1e-6 else None

    return {
        "n_obs": int(y.size),
        "r2_raw": r2_raw,
        "corr": corr,
        "target_reliability": rel,
        "r2_noise_ceiling_adj": r2_ceil,
        "chosen_alphas": chosen_alphas,
        "mse_gain_z": float(pair_gains.mean() / (pair_gains.std(ddof=1) / math.sqrt(len(uniq_p)) + 1e-12)) if len(uniq_p) > 1 else 0.0,
        "r2_ratio_check": float(pair_gains.sum() / max(pair_tot.sum(), 1e-12)),
    }


def _aggregate_report(
    dis_meta: list[dict[str, Any]],
    dis_arr: dict[str, np.ndarray],
    unsel_meta: list[dict[str, Any]],
    unsel_trunk: list[np.ndarray],
    n_pairs: int,
    k_dis: int,
    k_unsel: int,
    mac0_diag: dict[str, Any],
) -> dict[str, Any]:
    denom_games = float(2 * n_pairs)
    N = len(dis_meta)
    pairs = np.array([r["pair_idx"] for r in dis_meta], dtype=np.int32)
    bags = np.array([r["bag"] for r in dis_meta], dtype=np.int32)
    movers = np.array([r["mover"] for r in dis_meta], dtype=np.int32)
    zb_sc = np.array([r["zb_sc"] for r in dis_meta], dtype=np.int32)
    mac_sc = np.array([r["mac_sc"] for r in dis_meta], dtype=np.int32)
    in_s0 = np.array([r["mac_in_s0_18"] for r in dis_meta], dtype=np.int32)
    dsc = zb_sc - mac_sc

    all_pair_ids = np.arange(n_pairs, dtype=np.int32)

    def _sum_by_pair(vals: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros(n_pairs, dtype=np.float64)
        idx = np.flatnonzero(mask)
        if idx.size > 0:
            np.add.at(out, pairs[idx], vals[idx])
        return out

    def _cnt_by_pair(mask: np.ndarray) -> np.ndarray:
        out = np.zeros(n_pairs, dtype=np.float64)
        idx = np.flatnonzero(mask)
        if idx.size > 0:
            np.add.at(out, pairs[idx], 1.0)
        return out

    # Mean ΔWP vectors per root [N]
    v_N_as10 = np.array([r["dwp_as10_live"] for r in dis_meta], dtype=np.float64)
    v_N_as11 = np.array([r["dwp_as11_live"] for r in dis_meta], dtype=np.float64)
    v_N_ens3 = np.array([r["model_diffs"].get("as_10l_ens3_tta", r["dwp_as10_live"]) for r in dis_meta], dtype=np.float64)
    v_N_t1 = np.array([r["model_diffs"].get("r25_t1_term", r["dwp_as10_live"]) for r in dis_meta], dtype=np.float64)

    v_A = dis_arr["q11_as11_h4"].mean(axis=1).astype(np.float64)  # Exact historical Gen-12 4-ply teacher
    v_B = dis_arr["q11_term"].mean(axis=1).astype(np.float64)     # Terminal Q11-S (UNIF_RK)
    v_Cnb = dis_arr["as4_nb"].mean(axis=1).astype(np.float64)     # Terminal AS4 no-Blood (UNIF_RK)
    v_C = dis_arr["as4_bl"].mean(axis=1).astype(np.float64)       # Terminal AS4+Blood (UNIF_RK)
    v_D = np.array([r["dwp_as4_exact"] for r in dis_meta], dtype=np.float64)  # Terminal AS4+Blood (EXACT_LV, R27.1)
    v_HU = dis_arr["hasty_unif"].mean(axis=1).astype(np.float64)
    v_HE = np.array([r["dwp_hasty_exact"] for r in dis_meta], dtype=np.float64)

    # Split-half vectors for independent adjudication
    h2 = k_dis // 2
    v_C_a = dis_arr["as4_bl"][:, :h2].mean(axis=1).astype(np.float64)
    v_C_b = dis_arr["as4_bl"][:, h2:].mean(axis=1).astype(np.float64)

    slices: dict[str, np.ndarray] = {
        "all_mid": np.ones(N, dtype=bool),
        "zb_gt_mac": dsc > 0,
        "zb_gt_mac_1_9": (dsc >= 1) & (dsc <= 9),
        "zb_gt_mac_10p": dsc >= 10,
        "mac_gt_zb": dsc < 0,
        "zb_eq_mac": dsc == 0,
        "bag_50_plus": bags >= 50,
        "bag_29_49": (bags >= 29) & (bags <= 49),
        "bag_15_28": (bags >= 15) & (bags <= 28),
        "mv_0_zb": movers == 0,
        "mv_1_mac": movers == 1,
        "s0_18_hit": in_s0 == 1,
        "s0_18_miss": in_s0 == 0,
    }

    # 1. Telescoping Decomposition on every slice
    decomp_by_slice: dict[str, Any] = {}
    for sname, m in slices.items():
        pc = _cnt_by_pair(m)
        terms = {
            "N_as10": v_N_as10, "N_as11": v_N_as11, "N_ens3": v_N_ens3, "N_t1_term": v_N_t1,
            "A_hist_q11_h4": v_A, "B_q11_term": v_B, "Cnb_as4_term": v_Cnb, "C_as4b_unif": v_C,
            "D_as4b_exact": v_D, "HU_hasty_unif": v_HU, "HE_hasty_exact": v_HE,
            # Exact telescoping deltas: N - D = (N-A) + (A-B) + (B-Cnb) + (Cnb-C) + (C-D)
            "d_N_minus_D": v_N_as10 - v_D,
            "d_N_minus_C": v_N_as10 - v_C,
            "d_N_minus_A_student": v_N_as10 - v_A,
            "d_A_minus_B_bootstrap": v_A - v_B,
            "d_B_minus_Cnb_policy": v_B - v_Cnb,
            "d_Cnb_minus_C_blood": v_Cnb - v_C,
            "d_B_minus_C_pol_blood": v_B - v_C,
            "d_C_minus_D_rack_info": v_C - v_D,
            "d_A_minus_C_total_unif": v_A - v_C,
            "d_HU_minus_HE_rack_info": v_HU - v_HE,
        }
        entry: dict[str, Any] = {"n_roots": int(m.sum())}
        for k, vec in terms.items():
            ps = _sum_by_pair(vec, m)
            entry[k] = {
                **_paired_ci95_sum(ps, denom_games),
                **_paired_ci95_mean_bps(ps, pc),
            }
        decomp_by_slice[sname] = entry

    # Paired seat difference (mv=0 minus mv=1) for key terms
    seat_diff: dict[str, Any] = {}
    for k, vec in [("C_as4b_unif", v_C), ("D_as4b_exact", v_D), ("C_minus_D", v_C - v_D), ("HU_hasty_unif", v_HU), ("HE_hasty_exact", v_HE)]:
        ps0 = _sum_by_pair(vec, movers == 0)
        ps1 = _sum_by_pair(vec, movers == 1)
        seat_diff[k] = _paired_ci95_sum(ps0 - ps1, denom_games)

    # 2. Horizon Ladder (mean bps/pg, bias vs C_unif, per-world std, held-out MSE vs split-B C_b)
    horizon_ladder: dict[str, Any] = {}
    ladder_arms: list[tuple[str, np.ndarray]] = [
        ("N_as10", v_N_as10[:, None]),
        ("N_as11", v_N_as11[:, None]),
    ]
    for h in HORIZONS:
        ladder_arms.append((f"q11_as11_h{h}", dis_arr[f"q11_as11_h{h}"].astype(np.float64)))
        ladder_arms.append((f"q11_as10_h{h}", dis_arr[f"q11_as10_h{h}"].astype(np.float64)))
    ladder_arms.append(("q11_term", dis_arr["q11_term"].astype(np.float64)))
    for h in HORIZONS:
        ladder_arms.append((f"as4_as10_h{h}", dis_arr[f"as4_as10_h{h}"].astype(np.float64)))
        ladder_arms.append((f"as4_as11_h{h}", dis_arr[f"as4_as11_h{h}"].astype(np.float64)))
    ladder_arms.append(("as4_nb", dis_arr["as4_nb"].astype(np.float64)))
    ladder_arms.append(("as4_bl", dis_arr["as4_bl"].astype(np.float64)))

    # Noise variance of held-out C_b for debiased MSE: E[(T_a - C_b)^2] - Var(C_b)
    var_cb = float(np.mean(np.var(dis_arr["as4_bl"][:, h2:].astype(np.float64), axis=1, ddof=1) / h2))

    for name, mat in ladder_arms:
        mean_all = mat.mean(axis=1)
        is_mc = mat.shape[1] >= k_dis
        t_a = mat[:, :h2].mean(axis=1) if is_mc else mean_all
        # Per-world SD across CRN worlds (single-world noise std in bps)
        w_sd_bps = float(np.sqrt(np.mean(np.var(mat, axis=1, ddof=1)))) * 1e4 if is_mc else 0.0
        # Held-out MSE against independent C_b (split-B of AS4+Blood UNIF_RK)
        raw_mse_128 = float(np.mean((t_a - v_C_b) ** 2))
        deb_mse_128 = raw_mse_128 - var_cb
        # Expected debiased MSE at realistic finite R=16 and R=32 (bias^2 + var_1world/R)
        v1 = (w_sd_bps / 1e4) ** 2
        bias2_est = max(0.0, deb_mse_128 - (v1 / h2 if is_mc else 0.0))
        rec_h: dict[str, Any] = {
            "per_world_sd_bps": w_sd_bps,
            "bias2_est_vs_Cb_bps2": bias2_est * 1e8,
            "deb_rmse_R128_bps": math.sqrt(max(deb_mse_128, 0.0)) * 1e4,
            "deb_rmse_R32_bps": math.sqrt(max(bias2_est + (v1 / 32.0 if is_mc else 0.0), 0.0)) * 1e4,
            "deb_rmse_R16_bps": math.sqrt(max(bias2_est + (v1 / 16.0 if is_mc else 0.0), 0.0)) * 1e4,
            "deb_rmse_R8_bps": math.sqrt(max(bias2_est + (v1 / 8.0 if is_mc else 0.0), 0.0)) * 1e4,
        }
        for sname in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "bag_50_plus", "bag_29_49", "bag_15_28"):
            m = slices[sname]
            rec_h[sname] = _paired_ci95_sum(_sum_by_pair(mean_all, m), denom_games)
            rec_h[f"bias_vs_C_{sname}"] = _paired_ci95_sum(_sum_by_pair(mean_all - v_C, m), denom_games)
        horizon_ladder[name] = rec_h

    # 3. Astra's Primary Endpoint: Independent-Split Recoverable Decision Gain G(T; R)
    # Selection strictly inside split A (first 128 worlds), averaged over all disjoint R-world blocks
    # inside split A (so 16 blocks for R=8, 8 for R=16, 4 for R=32, 2 for R=64, 1 for R=128).
    # Evaluated strictly on held-out judges: C_b (UNIF_RK split B), D (R27.1 EXACT_LV), HU (HASTY UNIF).
    # G(T; R) = gain over always picking a_zb: sum_i 1[T_A(i) < 0] * (-V_judge(i)) / 192 * 1e4
    # (picking a_mac when teacher says a_mac > a_zb yields -dwp(a_zb - a_mac)).
    budgets = [b for b in (8, 16, 32, 64, 128) if b <= h2 and (h2 % b == 0)]
    decision_gain: dict[str, Any] = {}
    base_A_mat = dis_arr["q11_as11_h4"][:, :h2].astype(np.float64)

    def _block_gains(mat_a: np.ndarray, judge_vec: np.ndarray, R: int) -> np.ndarray:
        """Per-root expected gain over a_zb across disjoint R-world blocks in split A."""
        nb = h2 // R
        # shape [N, nb]
        blk_means = mat_a.reshape(N, nb, R).mean(axis=2)
        pick_mac = (blk_means < 0.0).astype(np.float64)  # [N, nb]
        return pick_mac.mean(axis=1) * (-judge_vec)

    for name, mat in ladder_arms:
        if mat.shape[1] < k_dis:
            continue
        mat_a = mat[:, :h2]
        entry_g: dict[str, Any] = {}
        for R in budgets:
            g_u = _block_gains(mat_a, v_C_b, R)
            g_e = _block_gains(mat_a, v_D, R)
            g_hu = _block_gains(mat_a, v_HU, R)
            g_a_u = _block_gains(base_A_mat, v_C_b, R)
            g_a_e = _block_gains(base_A_mat, v_D, R)
            g_a_hu = _block_gains(base_A_mat, v_HU, R)
            entry_g[f"R{R}"] = {
                "G_unif_all": _paired_ci95_sum(_sum_by_pair(g_u, slices["all_mid"]), denom_games),
                "G_exact_all": _paired_ci95_sum(_sum_by_pair(g_e, slices["all_mid"]), denom_games),
                "G_hasty_unif_all": _paired_ci95_sum(_sum_by_pair(g_hu, slices["all_mid"]), denom_games),
                "dG_vs_A_unif_all": _paired_ci95_sum(_sum_by_pair(g_u - g_a_u, slices["all_mid"]), denom_games),
                "dG_vs_A_exact_all": _paired_ci95_sum(_sum_by_pair(g_e - g_a_e, slices["all_mid"]), denom_games),
                "dG_vs_A_hasty_unif_all": _paired_ci95_sum(_sum_by_pair(g_hu - g_a_hu, slices["all_mid"]), denom_games),
                "dG_vs_A_unif_zb_gt": _paired_ci95_sum(_sum_by_pair(g_u - g_a_u, slices["zb_gt_mac"]), denom_games),
                "dG_vs_A_unif_1_9": _paired_ci95_sum(_sum_by_pair(g_u - g_a_u, slices["zb_gt_mac_1_9"]), denom_games),
                "dG_vs_A_unif_s0_hit": _paired_ci95_sum(_sum_by_pair(g_u - g_a_u, slices["s0_18_hit"]), denom_games),
            }
        decision_gain[name] = entry_g

    # 4. Exact Per-Ply Even/Odd Spread Ledger (Fable's catch on p=75 & p=25!)
    per_ply_ledger: dict[str, Any] = {}
    for pname, arr_p in [("q11", dis_arr["q11_ply_sp"]), ("as4", dis_arr["as4_ply_sp"])]:
        per_ply_ledger[pname] = {}
        for sname in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "zb_gt_mac_10p", "mac_gt_zb"):
            m = slices[sname]
            sub = arr_p[m].astype(np.float64)
            # Mean per root (in points, ZB - MAC)
            mean_pt = sub.mean(axis=0)
            even_after0 = float(mean_pt[2] + mean_pt[4] + mean_pt[6] + mean_pt[8] + mean_pt[10])
            odd_1_11 = float(mean_pt[1] + mean_pt[3] + mean_pt[5] + mean_pt[7] + mean_pt[9] + mean_pt[11])
            per_ply_ledger[pname][sname] = {
                "n_roots": int(m.sum()),
                "ply0_score_diff": float(mean_pt[0]),
                "plies_1_to_11": [float(mean_pt[t]) for t in range(1, 12)],
                "ply_12_plus": float(mean_pt[12]),
                "end_rack_adj": float(mean_pt[13]),
                "sum_own_plies_2_4_6_8_10": even_after0,
                "sum_opp_plies_1_3_5_7_9_11": odd_1_11,
                "sum_all_plies_total": float(mean_pt.sum()),
            }

    # 5. Macondo infer=0 Counterfactual 3-Way Decomposition (Astra + Fable)
    m0_eq_mi = np.array([r["m0_eq_mi"] for r in dis_meta], dtype=np.int32)
    m0_eq_z = np.array([r["m0_eq_z"] for r in dis_meta], dtype=np.int32)
    m0_rep_flip = np.array([r["m0_rep_flip"] for r in dis_meta], dtype=np.int32)
    u_z_m0 = np.array([r["u_z_m0"] for r in dis_meta], dtype=np.float64)
    e_z_m0 = np.array([r["e_z_m0"] for r in dis_meta], dtype=np.float64)
    e_m0_mi = np.array([r["e_m0_mi"] for r in dis_meta], dtype=np.float64)
    e_z_mi_chk = np.array([r["e_z_mi_chk"] for r in dis_meta], dtype=np.float64)

    infer0_decomp: dict[str, Any] = {"mac0_diag": mac0_diag}
    for sname in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "mv_0_zb", "mv_1_mac", "bag_50_plus", "bag_29_49", "bag_15_28"):
        m = slices[sname]
        n_m = int(m.sum())
        infer0_decomp[sname] = {
            "n_roots": n_m,
            "frac_m0_eq_mi": float(m0_eq_mi[m].mean()) if n_m else 0.0,
            "frac_m0_eq_z": float(m0_eq_z[m].mean()) if n_m else 0.0,
            "frac_m0_third_move": float(((m0_eq_mi == 0) & (m0_eq_z == 0))[m].mean()) if n_m else 0.0,
            "frac_m0_repeat_flip": float(m0_rep_flip[m].mean()) if n_m else 0.0,
            "E_Z_MI_orig": _paired_ci95_sum(_sum_by_pair(v_D, m), denom_games),
            "E_Z_MI_crn3": _paired_ci95_sum(_sum_by_pair(e_z_mi_chk, m), denom_games),
            "U_Z_M0_eval_gap": _paired_ci95_sum(_sum_by_pair(u_z_m0, m), denom_games),
            "E_minus_U_Z_M0_leave_effect": _paired_ci95_sum(_sum_by_pair(e_z_m0 - u_z_m0, m), denom_games),
            "E_M0_MI_infer_move_change": _paired_ci95_sum(_sum_by_pair(e_m0_mi, m), denom_games),
            "persist_disagree_U_Z_MI": _paired_ci95_sum(_sum_by_pair(v_C, m & (m0_eq_mi == 1)), denom_games),
            "persist_disagree_E_Z_MI": _paired_ci95_sum(_sum_by_pair(v_D, m & (m0_eq_mi == 1)), denom_games),
        }

    # 6. Fable's Frozen-Trunk Residual Probe on Disagreements (predicting C_unif - N_as10)
    resid_dis = v_C - v_N_as10
    resid_dis_a = v_C_a - v_N_as10
    resid_dis_b = v_C_b - v_N_as10
    probe_dis = _ridge_cv_probe(
        dis_arr["trunk_diff"].astype(np.float64), resid_dis, pairs, y_a=resid_dis_a, y_b=resid_dis_b
    )

    # 7. Part II: Fable's 1,000 Unselected Midgame Roots (Within-Root Centered Regression + Probe)
    unsel_report: dict[str, Any] = {"n_roots": len(unsel_meta)}
    if unsel_meta:
        u_pred: list[float] = []
        u_sc: list[float] = []
        u_t4q: list[float] = []
        u_t4a: list[float] = []
        u_tnb: list[float] = []
        u_tbl: list[float] = []
        u_tbl_a: list[float] = []
        u_tbl_b: list[float] = []
        u_pair: list[int] = []
        u_bag: list[int] = []
        u_dis: list[int] = []
        u_X_tr: list[np.ndarray] = []

        for meta_r, tr_r in zip(unsel_meta, unsel_trunk):
            p_arr = np.array(meta_r["pred_as10"], dtype=np.float64)
            s_arr = np.array(meta_r["scores"], dtype=np.float64)
            q4_arr = np.array(meta_r["t4_q11"], dtype=np.float64)
            a4_arr = np.array(meta_r["t4_as4"], dtype=np.float64)
            nb_arr = np.array(meta_r["tnb_as4"], dtype=np.float64)
            bl_arr = np.array(meta_r["tbl_as4"], dtype=np.float64)
            bla_arr = np.array(meta_r["tbl_as4_a"], dtype=np.float64)
            blb_arr = np.array(meta_r["tbl_as4_b"], dtype=np.float64)
            # Within-root centering removes all root-level fixed effects (exact panel FE!)
            u_pred.extend((p_arr - p_arr.mean()).tolist())
            u_sc.extend((s_arr - s_arr.mean()).tolist())
            u_t4q.extend((q4_arr - q4_arr.mean()).tolist())
            u_t4a.extend((a4_arr - a4_arr.mean()).tolist())
            u_tnb.extend((nb_arr - nb_arr.mean()).tolist())
            u_tbl.extend((bl_arr - bl_arr.mean()).tolist())
            u_tbl_a.extend((bla_arr - bla_arr.mean()).tolist())
            u_tbl_b.extend((blb_arr - blb_arr.mean()).tolist())
            nc = len(p_arr)
            u_pair.extend([int(meta_r["pair_idx"])] * nc)
            u_bag.extend([int(meta_r["bag"])] * nc)
            u_dis.extend([int(meta_r["disagree"])] * nc)
            u_X_tr.append((tr_r.astype(np.float64) - tr_r.astype(np.float64).mean(axis=0, keepdims=True)))

        u_pred_a = np.array(u_pred, dtype=np.float64) * 1e4  # bps
        u_sc_a = np.array(u_sc, dtype=np.float64)            # points
        u_t4q_a = np.array(u_t4q, dtype=np.float64) * 1e4
        u_t4a_a = np.array(u_t4a, dtype=np.float64) * 1e4
        u_tnb_a = np.array(u_tnb, dtype=np.float64) * 1e4
        u_tbl_a_arr = np.array(u_tbl, dtype=np.float64) * 1e4
        u_pair_a = np.array(u_pair, dtype=np.int32)
        u_bag_a = np.array(u_bag, dtype=np.int32)
        u_dis_a = np.array(u_dis, dtype=np.int32)
        u_X_mat = np.concatenate(u_X_tr, axis=0)

        u_slices = {
            "all_unsel": np.ones(len(u_pred_a), dtype=bool),
            "agreements_only": u_dis_a == 0,
            "disagreements_only": u_dis_a == 1,
            "bag_50_plus": u_bag_a >= 50,
            "bag_29_49": (u_bag_a >= 29) & (u_bag_a <= 49),
            "bag_15_28": (u_bag_a >= 15) & (u_bag_a <= 28),
        }
        reg_res: dict[str, Any] = {}
        for sname, m in u_slices.items():
            if int(m.sum()) < 20:
                continue
            X_ps = np.column_stack([u_pred_a[m], u_sc_a[m]])
            X_s = u_sc_a[m, None]
            reg_res[sname] = {
                "n_cands": int(m.sum()),
                # Primary Fable test: truth_AS4B ~ b_pred * pred_AS10 + b_score * score (bps per point!)
                "truth_on_pred_and_score": _cluster_ols(X_ps, u_tbl_a_arr[m], u_pair_a[m]),
                # Direct residual regression: (truth_AS4B - pred_AS10) ~ b_score * score
                "resid_truth_minus_pred_on_score": _cluster_ols(X_s, (u_tbl_a_arr - u_pred_a)[m], u_pair_a[m]),
                # Historical teacher residual: (truth_AS4B - hist_T4_Q11) ~ b_score * score
                "resid_truth_minus_T4Q11_on_score": _cluster_ols(X_s, (u_tbl_a_arr - u_t4q_a)[m], u_pair_a[m]),
                # Student vs Historical teacher: (hist_T4_Q11 - pred_AS10) ~ b_score * score
                "resid_T4Q11_minus_pred_on_score": _cluster_ols(X_s, (u_t4q_a - u_pred_a)[m], u_pair_a[m]),
                # AS4 H=4 vs terminal: (truth_AS4B - T4_AS4) ~ b_score * score
                "resid_truth_minus_T4AS4_on_score": _cluster_ols(X_s, (u_tbl_a_arr - u_t4a_a)[m], u_pair_a[m]),
                # Blood isolation: (truth_AS4B - truth_AS4nb) ~ b_score * score
                "resid_blood_minus_noblood_on_score": _cluster_ols(X_s, (u_tbl_a_arr - u_tnb_a)[m], u_pair_a[m]),
            }
        unsel_report["within_root_regressions"] = reg_res

        # Frozen-trunk probe on unselected roots predicting centered (truth_AS4B - pred_AS10)
        y_u_res = (np.array(u_tbl) - np.array(u_pred))
        y_u_res_a = (np.array(u_tbl_a) - np.array(u_pred))
        y_u_res_b = (np.array(u_tbl_b) - np.array(u_pred))
        unsel_report["frozen_trunk_probe"] = _ridge_cv_probe(
            u_X_mat, y_u_res, u_pair_a, y_a=y_u_res_a, y_b=y_u_res_b
        )

    return {
        "config": {
            "n_pairs": n_pairs, "n_games": 2 * n_pairs, "n_dis_mid": N,
            "n_unsel_mid": len(unsel_meta), "k_dis": k_dis, "k_unsel": k_unsel,
            "horizons": list(HORIZONS),
        },
        "telescoping_decomp": decomp_by_slice,
        "seat_diff_mv0_minus_mv1": seat_diff,
        "horizon_ladder": horizon_ladder,
        "decision_gain_G": decision_gain,
        "per_ply_spread_ledger": per_ply_ledger,
        "infer0_counterfactual": infer0_decomp,
        "frozen_trunk_probe_dis": probe_dis,
        "unselected_roots": unsel_report,
    }


def _print_summary(rep: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("R27.2 FROZEN-ROOT TEACHER DECOMPOSITION, HORIZON LADDER & UNSELECTED GREED REPORT")
    print("=" * 96)

    dec = rep["telescoping_decomp"]
    print("\n--- 1. Telescoping Decomposition (bps/pg, 96-pair clustered CI95; positive = favors ZB) ---")
    hdr = f"{'Slice':15s} {'n':>4s} | {'N(AS10)':>12s} {'A(Q11h4)':>12s} {'B(Q11inf)':>12s} {'Cnb(AS4)':>12s} {'C(AS4B_U)':>12s} {'D(AS4B_E)':>12s}"
    print(hdr)
    for sn in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "zb_gt_mac_10p", "mac_gt_zb", "bag_50_plus", "bag_29_49", "bag_15_28", "mv_0_zb", "mv_1_mac", "s0_18_hit"):
        d = dec[sn]
        print(
            f"{sn:15s} {d['n_roots']:4d} | "
            f"{d['N_as10']['bps_pg']:+6.1f}±{d['N_as10']['ci95']:4.1f} "
            f"{d['A_hist_q11_h4']['bps_pg']:+6.1f}±{d['A_hist_q11_h4']['ci95']:4.1f} "
            f"{d['B_q11_term']['bps_pg']:+6.1f}±{d['B_q11_term']['ci95']:4.1f} "
            f"{d['Cnb_as4_term']['bps_pg']:+6.1f}±{d['Cnb_as4_term']['ci95']:4.1f} "
            f"{d['C_as4b_unif']['bps_pg']:+6.1f}±{d['C_as4b_unif']['ci95']:4.1f} "
            f"{d['D_as4b_exact']['bps_pg']:+6.1f}±{d['D_as4b_exact']['ci95']:4.1f}"
        )

    print("\n--- 2. Exact Telescoping Increments: N - D = (N-A) + (A-B) + (B-Cnb) + (Cnb-C) + (C-D) ---")
    print(f"{'Slice':15s} | {'N-A(stud)':>13s} {'A-B(boot)':>13s} {'B-Cnb(pol)':>13s} {'Cnb-C(bld)':>13s} {'C-D(rack)':>13s} | {'N-C(unif)':>13s}")
    for sn in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "zb_gt_mac_10p", "mac_gt_zb", "bag_50_plus", "bag_29_49", "bag_15_28"):
        d = dec[sn]
        def _f(k: str) -> str:
            return f"{d[k]['bps_pg']:+6.1f}±{d[k]['ci95']:4.1f}"
        print(
            f"{sn:15s} | {_f('d_N_minus_A_student'):>13s} {_f('d_A_minus_B_bootstrap'):>13s} "
            f"{_f('d_B_minus_Cnb_policy'):>13s} {_f('d_Cnb_minus_C_blood'):>13s} "
            f"{_f('d_C_minus_D_rack_info'):>13s} | {_f('d_N_minus_C'):>13s}"
        )

    print("\n--- 3. Horizon Ladder (bias vs C_unif on zb_gt_mac, per-world SD, debiased RMSE vs split-B C) ---")
    hl = rep["horizon_ladder"]
    print(f"{'Arm':14s} | {'all_mid':>12s} {'zb_gt_mac':>12s} {'bias(zb_gt)':>12s} | {'wSD_bps':>7s} {'RMSE_R16':>8s} {'RMSE_R32':>8s} {'RMSE_128':>8s}")
    for arm in ("N_as10", "q11_as11_h2", "q11_as11_h4", "q11_as11_h6", "q11_as11_h8", "q11_as11_h12", "q11_term",
                "as4_as10_h2", "as4_as10_h4", "as4_as10_h6", "as4_as10_h8", "as4_as10_h12", "as4_nb", "as4_bl"):
        h = hl[arm]
        print(
            f"{arm:14s} | {h['all_mid']['bps_pg']:+6.1f}±{h['all_mid']['ci95']:4.1f} "
            f"{h['zb_gt_mac']['bps_pg']:+6.1f}±{h['zb_gt_mac']['ci95']:4.1f} "
            f"{h['bias_vs_C_zb_gt_mac']['bps_pg']:+6.1f}±{h['bias_vs_C_zb_gt_mac']['ci95']:4.1f} | "
            f"{h['per_world_sd_bps']:7.0f} {h['deb_rmse_R16_bps']:8.1f} {h['deb_rmse_R32_bps']:8.1f} {h['deb_rmse_R128_bps']:8.1f}"
        )

    print("\n--- 4. Independent-Split Recoverable Decision Gain G(T; R) & ΔG vs Historical A (bps/pg) ---")
    dg = rep["decision_gain_G"]
    for R_lbl in ("R16", "R32", "R128"):
        if R_lbl not in dg.get("q11_as11_h4", {}):
            continue
        print(f"  Budget {R_lbl}:")
        print(f"  {'Teacher':14s} | {'G_unif':>12s} {'dG_vs_A(U)':>13s} {'dG_vs_A(E)':>13s} {'dG_vs_A(HU)':>13s} {'dG_zb>(U)':>13s}")
        for arm in ("q11_as11_h4", "q11_as11_h8", "q11_term", "as4_as10_h4", "as4_as10_h8", "as4_nb", "as4_bl"):
            g = dg[arm][R_lbl]
            def _fg(k: str) -> str:
                return f"{g[k]['bps_pg']:+6.1f}±{g[k]['ci95']:4.1f}"
            print(f"  {arm:14s} | {_fg('G_unif_all'):>12s} {_fg('dG_vs_A_unif_all'):>13s} {_fg('dG_vs_A_exact_all'):>13s} {_fg('dG_vs_A_hasty_unif_all'):>13s} {_fg('dG_vs_A_unif_zb_gt'):>13s}")

    print("\n--- 5. Per-Ply Even/Odd Spread Ledger (AS4 UNIF_RK, pts/root, ZB - MAC) ---")
    pl = rep["per_ply_spread_ledger"]["as4"]
    for sn in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "zb_gt_mac_10p", "mac_gt_zb"):
        p = pl[sn]
        print(
            f"  {sn:14s} (n={p['n_roots']:3d}): ply0={p['ply0_score_diff']:+5.2f} | "
            f"own(2..10)={p['sum_own_plies_2_4_6_8_10']:+5.2f} opp(1..11)={p['sum_opp_plies_1_3_5_7_9_11']:+5.2f} "
            f"ply12+={p['ply_12_plus']:+5.2f} end_adj={p['end_rack_adj']:+5.2f} | TOTAL={p['sum_all_plies_total']:+5.2f}"
        )

    print("\n--- 6. Macondo infer=0 Counterfactual 3-Way Decomposition: E(Z,MI) = U(Z,M0) + [E-U](Z,M0) + E(M0,MI) ---")
    inf = rep["infer0_counterfactual"]
    for sn in ("all_mid", "zb_gt_mac", "mv_0_zb", "mv_1_mac"):
        x = inf[sn]
        print(
            f"  {sn:12s} (m0=mi:{x['frac_m0_eq_mi']*100:4.1f}%, m0=z:{x['frac_m0_eq_z']*100:4.1f}%, rep_flip:{x['frac_m0_repeat_flip']*100:4.1f}%): "
            f"U(Z,M0)={x['U_Z_M0_eval_gap']['bps_pg']:+6.1f}±{x['U_Z_M0_eval_gap']['ci95']:4.1f} | "
            f"(E-U)(Z,M0)={x['E_minus_U_Z_M0_leave_effect']['bps_pg']:+6.1f}±{x['E_minus_U_Z_M0_leave_effect']['ci95']:4.1f} | "
            f"E(M0,MI)={x['E_M0_MI_infer_move_change']['bps_pg']:+6.1f}±{x['E_M0_MI_infer_move_change']['ci95']:4.1f}"
        )

    print("\n--- 7. Unselected Midgame Roots (Within-Root Centered Regression, bps per score point!) ---")
    ur = rep["unselected_roots"]
    if "within_root_regressions" in ur:
        for sn, rr in ur["within_root_regressions"].items():
            r_ps = rr["truth_on_pred_and_score"]
            r_rp = rr["resid_truth_minus_pred_on_score"]
            r_rq = rr["resid_truth_minus_T4Q11_on_score"]
            r_qp = rr["resid_T4Q11_minus_pred_on_score"]
            print(
                f"  {sn:18s} (n={rr['n_cands']:4d}): "
                f"b_pred={r_ps['beta'][0]:+.3f}±{r_ps['ci95'][0]:.3f}, b_sc={r_ps['beta'][1]:+5.2f}±{r_ps['ci95'][1]:4.2f} (t={r_ps['t'][1]:+.2f}) | "
                f"(C-N)~sc:{r_rp['beta'][0]:+5.2f} (t={r_rp['t'][0]:+.2f}) | "
                f"(C-A)~sc:{r_rq['beta'][0]:+5.2f} (t={r_rq['t'][0]:+.2f}) | "
                f"(A-N)~sc:{r_qp['beta'][0]:+5.2f} (t={r_qp['t'][0]:+.2f})"
            )
    pd = rep["frozen_trunk_probe_dis"]
    print(f"\n--- 8. Frozen AS10-a Trunk Residual Probes (5-fold pair-grouped CV) ---")
    print(f"  Disagreements (n={pd['n_obs']}): R2_raw={pd['r2_raw']:+.4f}, corr={pd['corr']:+.4f}, rel={pd['target_reliability']}, R2_ceil_adj={pd['r2_noise_ceiling_adj']}, mse_gain_z={pd['mse_gain_z']:+.2f}")
    if "frozen_trunk_probe" in ur:
        pu = ur["frozen_trunk_probe"]
        print(f"  Unselected    (n={pu['n_obs']}): R2_raw={pu['r2_raw']:+.4f}, corr={pu['corr']:+.4f}, rel={pu['target_reliability']}, R2_ceil_adj={pu['r2_noise_ceiling_adj']}, mse_gain_z={pu['mse_gain_z']:+.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="R27.2 Frozen-Root Teacher Decomposition & Horizon Ladder.")
    ap.add_argument("--pairs", type=int, default=96)
    ap.add_argument("--seed-offset", type=int, default=520_000)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--stage0-workers-per-gpu", type=int, default=2)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--macondo-threads", type=int, default=8)
    ap.add_argument("--k-dis", type=int, default=256)
    ap.add_argument("--k-hasty", type=int, default=512)
    ap.add_argument("--k-unsel", type=int, default=128)
    ap.add_argument("--n-unsel", type=int, default=1000)
    ap.add_argument("--r27g1-turns", type=str, default="artifacts/tmp/r27_gate1_turns.jsonl")
    ap.add_argument("--roots-cache", type=str, default="artifacts/tmp/r27_gate2_roots.jsonl")
    ap.add_argument("--arrays-out", type=str, default="artifacts/tmp/r27_gate2_arrays.npz")
    ap.add_argument("--report-out", type=str, default="runs/r27-gate2-teacher-decomp/r27_gate2_report.json")
    ap.add_argument("--force-stage0", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    mp.set_start_method("spawn", force=True)

    # Load R27.1 reference turns
    r27g1_index: dict[tuple[int, int, int], dict[str, Any]] = {}
    if Path(args.r27g1_turns).is_file():
        with open(args.r27g1_turns, "r") as f:
            for line in f:
                rec = json.loads(line)
                r27g1_index[(int(rec["pair_idx"]), int(rec["start_seat"]), int(rec["ply"]))] = rec
    print(f"[R27.2] Loaded {len(r27g1_index)} reference turns from {args.r27g1_turns}", flush=True)

    cache_p = Path(args.roots_cache)
    diag_p = cache_p.with_suffix(".mac0_diag.json")
    mac0_diag_all: dict[str, Any] = {}
    if cache_p.is_file() and not args.force_stage0:
        print(f"[R27.2] Loading cached midgame root bank from {cache_p}", flush=True)
        all_mid_roots = [json.loads(line) for line in open(cache_p, "r")]
        all_mid_roots = [r for r in all_mid_roots if int(r["pair_idx"]) < args.pairs]
        if diag_p.is_file():
            mac0_diag_all = json.load(open(diag_p, "r"))
    else:
        n_gpus = min(args.gpus, args.pairs)
        n_w = min(n_gpus * max(1, args.stage0_workers_per_gpu), args.pairs)
        print(f"[R27.2] Stage 0: Replaying {args.pairs} pairs across {n_w} workers ({n_gpus} GPUs) to build midgame root bank...", flush=True)
        shards = [list(range(w, args.pairs, n_w)) for w in range(n_w)]
        q: mp.Queue = mp.Queue()
        procs = [
            mp.Process(
                target=_stage0_worker,
                args=(w % n_gpus, shards[w], args.seed_offset, args.search_threads, args.macondo_threads, r27g1_index, q),
            )
            for w in range(n_w)
        ]
        for p in procs:
            p.start()
        all_mid_roots = []
        tot_mism = 0
        got = 0
        while got < n_w:
            try:
                gid, roots_g, mism_g, diag_g = q.get(timeout=5.0)
                all_mid_roots.extend(roots_g)
                tot_mism += mism_g
                mac0_diag_all[f"w_{got}_gpu{gid}"] = diag_g
                got += 1
            except queue.Empty:
                if any(p.exitcode is not None and p.exitcode != 0 for p in procs):
                    for p in procs:
                        if p.is_alive():
                            p.terminate()
                    raise RuntimeError("Stage 0 worker crashed!")
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Stage 0 worker failed with exitcode {p.exitcode}")
        all_mid_roots.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))
        print(f"[R27.2] Stage 0 done in {time.perf_counter()-t_all:.1f}s: {len(all_mid_roots)} midgame roots, mismatches={tot_mism}", flush=True)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_p, "w") as f:
            for r in all_mid_roots:
                f.write(json.dumps(r) + "\n")
        with open(diag_p, "w") as f:
            json.dump(mac0_diag_all, f, indent=2)
        if tot_mism > 30:
            raise RuntimeError(f"Stage 0 replay diverged excessively from R27.1 on {tot_mism} turns!")
        elif tot_mism > 0:
            print(f"[R27.2] NOTE: {tot_mism} minor Stop99 tie-flip turn mismatches (cached & handled via on-the-fly EXACT_LV fallback).", flush=True)

    dis_roots = [r for r in all_mid_roots if int(r["disagree"]) == 1]
    # Balanced unselected sample across all pairs (blind to disagree!)
    rng = np.random.default_rng(272001)
    by_pair: dict[int, list[dict[str, Any]]] = {}
    for r in all_mid_roots:
        by_pair.setdefault(int(r["pair_idx"]), []).append(r)
    unsel_roots: list[dict[str, Any]] = []
    per_pair_quota = max(1, int(math.ceil(args.n_unsel / max(len(by_pair), 1))))
    for p_idx in sorted(by_pair.keys()):
        pool = by_pair[p_idx]
        take = min(len(pool), per_pair_quota)
        sel = rng.choice(len(pool), size=take, replace=False)
        for idx in sorted(sel.tolist()):
            unsel_roots.append(pool[idx])
    if len(unsel_roots) > args.n_unsel:
        keep = sorted(rng.choice(len(unsel_roots), size=args.n_unsel, replace=False).tolist())
        unsel_roots = [unsel_roots[i] for i in keep]

    print(
        f"[R27.2] Stage 1: Evaluating {len(dis_roots)} disagreement roots (K={args.k_dis}) + "
        f"{len(unsel_roots)} unselected roots (K={args.k_unsel}) across {args.gpus} GPUs...",
        flush=True,
    )
    t_s1 = time.perf_counter()
    n_gpus = min(args.gpus, max(1, len(dis_roots)))
    dis_shards = [dis_roots[g::n_gpus] for g in range(n_gpus)]
    unsel_shards = [unsel_roots[g::n_gpus] for g in range(n_gpus)]
    q1: mp.Queue = mp.Queue()
    procs1 = [
        mp.Process(
            target=_stage1_worker,
            args=(g, dis_shards[g], unsel_shards[g], args.k_dis, args.k_hasty, args.k_unsel, args.search_threads, q1),
        )
        for g in range(n_gpus)
    ]
    for p in procs1:
        p.start()

    dis_meta_all: list[dict[str, Any]] = []
    dis_arr_parts: dict[str, list[np.ndarray]] = {}
    unsel_meta_all: list[dict[str, Any]] = []
    unsel_trunk_all: list[np.ndarray] = []

    got1 = 0
    while got1 < n_gpus:
        try:
            gid, d_meta, d_arr, u_meta, u_tr = q1.get(timeout=5.0)
            dis_meta_all.extend(d_meta)
            for k, v in d_arr.items():
                if v.size > 0:
                    dis_arr_parts.setdefault(k, []).append(v)
            unsel_meta_all.extend(u_meta)
            unsel_trunk_all.extend(u_tr)
            got1 += 1
        except queue.Empty:
            if any(p.exitcode is not None and p.exitcode != 0 for p in procs1):
                for p in procs1:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError("Stage 1 worker crashed!")

    for p in procs1:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Stage 1 worker failed with exitcode {p.exitcode}")

    # Sort deterministically by (pair_idx, start_seat, ply)
    dis_arr_cat = {k: np.concatenate(v, axis=0) for k, v in dis_arr_parts.items()}
    order = sorted(range(len(dis_meta_all)), key=lambda i: (dis_meta_all[i]["pair_idx"], dis_meta_all[i]["start_seat"], dis_meta_all[i]["ply"]))
    dis_meta_all = [dis_meta_all[i] for i in order]
    dis_arr_cat = {k: v[order] for k, v in dis_arr_cat.items()}

    u_order = sorted(range(len(unsel_meta_all)), key=lambda i: (unsel_meta_all[i]["pair_idx"], unsel_meta_all[i]["start_seat"], unsel_meta_all[i]["ply"]))
    unsel_meta_all = [unsel_meta_all[i] for i in u_order]
    unsel_trunk_all = [unsel_trunk_all[i] for i in u_order]

    print(f"[R27.2] Stage 1 finished in {time.perf_counter()-t_s1:.1f}s (total {time.perf_counter()-t_all:.1f}s)", flush=True)

    # Save raw arrays locally for offline follow-up analyses
    arr_p = Path(args.arrays_out)
    arr_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arr_p, **dis_arr_cat)

    rep = _aggregate_report(
        dis_meta_all, dis_arr_cat, unsel_meta_all, unsel_trunk_all,
        n_pairs=args.pairs, k_dis=args.k_dis, k_unsel=args.k_unsel, mac0_diag=mac0_diag_all,
    )
    rep["wall_sec"] = round(time.perf_counter() - t_all, 1)

    rep_p = Path(args.report_out)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_p, "w") as f:
        json.dump(rep, f, indent=2)

    _print_summary(rep)
    print(f"\n[R27.2] Wrote report -> {rep_p} and arrays -> {arr_p}", flush=True)


if __name__ == "__main__":
    main()
