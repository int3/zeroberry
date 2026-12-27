#!/usr/bin/env python3
"""Quick 30s Gate 0 follow-up diagnostic:
1. Measure exact latency breakdown of 1-ply (`fork_csr` vs `Q11` vs `AfterstatePool` vs `EG0`),
2. Test `score`-only (0-ms!) vs `Q11` opponent reply selection at 1-ply (`K_opp ∈ {4, 8}`),
3. Test **adaptive 0-ply -> 1-ply escalation** (only run 1-ply on uncertain cells `eps < WP_0ply < 1-eps`),
4. Compare directly against MAGPIE C endgame solver (`bud ∈ {500, 1000, 2000, 4000}`, `first_win=True`)
   on the EXACT SAME `VAL_R21` states (`K=8` top `AS10` candidates) for exact regret-vs-ms Pareto curve!
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r21_gate0_eval import _build_afterstates_from_csr, _load_ckpt_model, _score_eg0_0ply_state  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES  # noqa: E402
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv  # noqa: E402
from zeroberry.models.eg0 import delta_logits_to_expected_delta, delta_logits_to_mover_wp  # noqa: E402


@torch.inference_mode()
def _score_eg0_adaptive_1ply_score_order(
    model: Any,
    v1: VecGameEnv,
    sv: VecGameEnv,
    pool: AfterstatePool,
    as_bt: torch.Tensor,
    as_bb: torch.Tensor,
    as_cs: torch.Tensor,
    as_csc: torch.Tensor,
    as_anc: torch.Tensor,
    leave_m: np.ndarray,
    unseen_u: np.ndarray,
    cands: list[int],
    after_lead_us: np.ndarray,
    w_t0: np.ndarray,
    w_t1: np.ndarray,
    w_probs: np.ndarray,
    bag: int,
    my_sc_after: np.ndarray,
    opp_sc: int,
    turn_next: int,
    k_opp: int,
    uncert_eps: float,
    device: torch.device,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """0-ply EG0 on all M×W cells -> escalate ONLY uncertain cells (`eps < wp < 1-eps`) to 1-ply score-ordered minimax!"""
    t0 = time.perf_counter()
    _, cell_wp_0 = _score_eg0_0ply_state(
        model, "delta", as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u,
        w_t0, w_t1, w_probs, bag, my_sc_after, opp_sc, turn_next, device,
    )
    t_0ply = (time.perf_counter() - t0) * 1000.0
    M, W = cell_wp_0.shape
    cell_wp = cell_wp_0.copy()

    # Select uncertain cells (always escalate if uncert_eps <= 0)
    esc_pairs = [
        (mi, wi) for mi in range(M) for wi in range(W)
        if uncert_eps <= 0.0 or (uncert_eps < cell_wp_0[mi, wi] < 1.0 - uncert_eps)
    ]
    esc_frac = len(esc_pairs) / max(1, M * W)
    if not esc_pairs:
        return cell_wp @ w_probs, esc_frac, {"t_0ply": t_0ply, "t_fork": 0.0, "t_as": 0.0, "t_eg0": 0.0}

    S = sv.batch_size
    tile_pts = model.tile_scores_raw.cpu().numpy()
    src_b = np.full((S,), -1, dtype=np.int32)
    cnd_b = np.zeros((S,), dtype=np.int32)
    t0_b = np.zeros((S,), dtype=np.uint8)
    t1_b = np.zeros((S,), dtype=np.uint8)

    t_fork = t_as = t_eg0 = 0.0
    for off in range(0, len(esc_pairs), S):
        ch = esc_pairs[off : off + S]
        nu = len(ch)
        src_b[:nu] = 0
        if nu < S:
            src_b[nu:] = -1
        for k_i, (mi, wi) in enumerate(ch):
            cnd_b[k_i] = cands[mi]
            t0_b[k_i] = w_t0[wi]
            t1_b[k_i] = w_t1[wi]
        tf0 = time.perf_counter()
        if bag == 1:
            obs_f, csr_f = sv.fork_bag1_exact_csr(v1, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False)
        else:
            obs_f, csr_f = sv.fork_bag2_exact_csr(v1, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False)
        t_fork += (time.perf_counter() - tf0) * 1000.0

        eval_envs: list[int] = []
        eval_locs: list[int] = []
        eval_meta: list[tuple[int, int]] = []  # (k_i, lead_us_after_r)
        slot_best: dict[int, tuple[float, float]] = {}

        for k_i, (mi, wi) in enumerate(ch):
            lo, hi = int(csr_f.move_offsets[k_i]), int(csr_f.move_offsets[k_i + 1])
            n_leg = hi - lo
            if n_leg == 0:
                slot_best[k_i] = (1.0 if after_lead_us[mi] > 0 else (0.5 if after_lead_us[mi] == 0 else 0.0), float(after_lead_us[mi]))
                continue
            opp_rk_sz = int(obs_f.my_rack[k_i].sum())
            us_rk_pts = int(np.dot(obs_f.unseen_counts[k_i].astype(np.float32), tile_pts))
            mt = csr_f.move_type[lo:hi]; tp = csr_f.tiles_played[lo:hi]; sc = csr_f.score[lo:hi]
            go_mask = (mt == 0) & (tp == opp_rk_sz)
            if np.any(go_mask):
                max_go_sc = int(sc[go_mask].max())
                fin_us = int(after_lead_us[mi]) - max_go_sc - 2 * us_rk_pts
                wp_go = 1.0 if fin_us > 0 else (0.5 if fin_us == 0 else 0.0)
                slot_best[k_i] = (wp_go, float(fin_us))
                if wp_go == 0.0:
                    continue
            # Pure score-ordered top k_opp non-going-out moves (ZERO neural proposer cost!)
            non_go = np.flatnonzero(~go_mask)
            if non_go.size > 0:
                ord_sc = non_go[np.argsort(-sc[non_go], kind="stable")][:k_opp]
                for ri in ord_sc:
                    rii = int(ri)
                    eval_envs.append(k_i)
                    eval_locs.append(rii)
                    eval_meta.append((k_i, int(after_lead_us[mi]) - int(sc[rii])))

        if eval_envs:
            ta0 = time.perf_counter()
            as_v, rep_leave, rep_unseen = _build_afterstates_from_csr(
                pool, obs_f, csr_f, np.asarray(eval_envs, dtype=np.int32), np.asarray(eval_locs, dtype=np.int32),
            )
            t_as += (time.perf_counter() - ta0) * 1000.0
            te0 = time.perf_counter()
            n_ev = len(eval_envs)
            bt = torch.from_numpy(as_v.board_tiles[:n_ev].reshape(n_ev, BOARD_SQUARES)).to(device)
            bb = torch.from_numpy(as_v.board_is_blank[:n_ev].reshape(n_ev, BOARD_SQUARES)).to(device)
            cs = torch.from_numpy(as_v.cross_sets[:n_ev].reshape(n_ev, BOARD_SQUARES, 2).astype(np.int32)).to(device)
            csc = torch.from_numpy(as_v.cross_scores[:n_ev].reshape(n_ev, BOARD_SQUARES, 2)).to(device)
            anc = torch.from_numpy(as_v.anchors[:n_ev].reshape(n_ev, BOARD_SQUARES, 2)).to(device)
            mr = torch.from_numpy(rep_unseen).to(device)
            or_ = torch.from_numpy(rep_leave).to(device)
            consec = torch.zeros((n_ev,), device=device, dtype=torch.int16)
            turn = torch.full((n_ev,), turn_next + 1, device=device, dtype=torch.int16)
            leads_us = torch.tensor([m[1] for m in eval_meta], device=device, dtype=torch.int32)
            logits_l = []
            for e_off in range(0, n_ev, 512):
                sl = slice(e_off, e_off + 512)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_l.append(
                        model(
                            board_tiles=bt[sl], board_is_blank=bb[sl], cross_sets=cs[sl],
                            cross_scores=csc[sl], anchors=anc[sl], mover_rack=mr[sl], opp_rack=or_[sl],
                            consec=consec[sl], turn=turn[sl],
                        ).float()
                    )
            logits_all = torch.cat(logits_l, dim=0)
            wp_us_r = delta_logits_to_mover_wp(logits_all, leads_us).cpu().numpy()
            ed_us_r = delta_logits_to_expected_delta(logits_all).cpu().numpy()
            torch.cuda.synchronize(device)
            t_eg0 += (time.perf_counter() - te0) * 1000.0
            for ei, (k_i, l_us) in enumerate(eval_meta):
                ck = (float(wp_us_r[ei]), float(l_us) + float(ed_us_r[ei]))
                if k_i not in slot_best or ck < slot_best[k_i]:
                    slot_best[k_i] = ck

        for k_i, (mi, wi) in enumerate(ch):
            cell_wp[mi, wi] = slot_best[k_i][0]

    return cell_wp @ w_probs, esc_frac, {"t_0ply": t_0ply, "t_fork": t_fork, "t_as": t_as, "t_eg0": t_eg0}


def _score_c_solver_state(
    v1: VecGameEnv,
    sv: VecGameEnv,
    cands: list[int],
    after_lead_us: np.ndarray,
    w_t0: np.ndarray,
    w_t1: np.ndarray,
    w_probs: np.ndarray,
    bag: int,
    eg_budget: int,
    fallback_cell_wp: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Run MAGPIE C `solve_endgame(first_win=True, movegen_budget=eg_budget)` on M×W cells; fallback to `fallback_cell_wp` when unsolved!"""
    t0 = time.perf_counter()
    M = len(cands); W = len(w_probs); S = sv.batch_size
    pairs = [(mi, wi) for mi in range(M) for wi in range(W)]
    cell_wp = fallback_cell_wp.copy()
    src_b = np.full((S,), -1, dtype=np.int32)
    cnd_b = np.zeros((S,), dtype=np.int32)
    t0_b = np.zeros((S,), dtype=np.uint8)
    t1_b = np.zeros((S,), dtype=np.uint8)
    n_ex = 0
    for off in range(0, len(pairs), S):
        ch = pairs[off : off + S]
        nu = len(ch)
        src_b[:nu] = 0
        if nu < S: src_b[nu:] = -1
        for k_i, (mi, wi) in enumerate(ch):
            cnd_b[k_i] = cands[mi]; t0_b[k_i] = w_t0[wi]; t1_b[k_i] = w_t1[wi]
        if bag == 1:
            obs_f, _ = sv.fork_bag1_exact_csr(v1, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False)
        else:
            obs_f, _ = sv.fork_bag2_exact_csr(v1, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False)
        lm = np.zeros((S,), dtype=np.uint8); lm[:nu] = 1
        bi, sp, _, st = sv.solve_endgame(env_mask=lm, plies=0, movegen_budget=eg_budget, first_win=True, return_stats=True)
        is_ex = np.asarray(st["is_exact"], dtype=bool)
        for k_i, (mi, wi) in enumerate(ch):
            if int(bi[k_i]) >= 0 and bool(is_ex[k_i]):
                n_ex += 1
                fin_opp = (-int(after_lead_us[mi])) + int(sp[k_i])
                cell_wp[mi, wi] = 0.0 if fin_opp > 0 else (0.5 if fin_opp == 0 else 1.0)
    ms = (time.perf_counter() - t0) * 1000.0
    return cell_wp @ w_probs, ms, n_ex / max(1, len(pairs))


def main() -> int:
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    eg4, _ = _load_ckpt_model(ROOT_DIR / "artifacts/tmp/r21_gate0_ckpts/eg0_as4_delta.pt", device)
    eg10, _ = _load_ckpt_model(ROOT_DIR / "artifacts/tmp/r21_gate0_ckpts/eg0_as10_delta.pt", device)

    with gzip.open(ROOT_DIR / "artifacts/tmp/r21_val_bank.jsonl.gz", "rt") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    # Use first 100 bag==1 + first 100 bag==2, restricted to top K=8 AS10 candidates (realistic inner search K!)
    sub_rows = [r for r in rows if r["bag"] == 1][:100] + [r for r in rows if r["bag"] == 2][:100]

    configs = [
        ("v1.5_AS10_K8", None, 0, 0.0),
        ("eg4_0ply", "eg4", 0, 1.0),
        ("eg4_1ply_sc_K4_all", "eg4", 4, 0.0),
        ("eg4_1ply_sc_K8_all", "eg4", 8, 0.0),
        ("eg4_1ply_sc_K8_u02", "eg4", 8, 0.02),
        ("eg4_1ply_sc_K8_u05", "eg4", 8, 0.05),
        ("eg10_1ply_sc_K8_u02", "eg10", 8, 0.02),
        ("c_solver_b500+eg4", "c500", 0, 0.0),
        ("c_solver_b2000+eg4", "c2000", 0, 0.0),
    ]
    res: dict[int, dict[str, dict[str, list[float]]]] = {
        bg: {c[0]: {"reg": [], "ms": [], "aux": []} for c in configs} for bg in (1, 2)
    }

    with GameContext() as ctx, \
         VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v1, \
         VecGameEnv(ctx, batch_size=64, num_threads=8, include_diagnostics=False) as sv, \
         AfterstatePool(ctx, num_threads=8, initial_capacity=4096) as pool:

        for r in sub_rows:
            bg = int(r["bag"])
            # Restrict to top K=8 AS10 candidates (realistic inner rollout K!)
            as10_all = np.asarray(r["as10_wp"], dtype=np.float64)
            k_sel = np.argsort(-as10_all, kind="stable")[:8]
            cands = [int(r["cands"][i]) for i in k_sel]
            M = len(cands)
            after_lead_us = np.asarray([r["after_lead_us"][i] for i in k_sel], dtype=np.int32)
            w_t0 = np.asarray(r["w_t0"], dtype=np.uint8)
            w_t1 = np.asarray(r["w_t1"], dtype=np.uint8)
            w_probs = np.asarray(r["w_probs"], dtype=np.float64)
            ed_opp = np.asarray(r["exact_delta_opp"], dtype=np.int32)[k_sel]
            true_wp = ((ed_opp < after_lead_us[:, None]).astype(float) + 0.5 * (ed_opp == after_lead_us[:, None]).astype(float)) @ w_probs
            best_wp = float(true_wp.max())

            v1.load_cgp(r["cgp"], slot=0, turn_number=int(r["turn"]))
            obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo = int(csr.move_offsets[0])
            as_v, leave_m, _ = _build_afterstates_from_csr(pool, obs, csr, np.zeros((M,), dtype=np.int32), np.asarray(cands, dtype=np.int32))
            as_bt = torch.from_numpy(as_v.board_tiles[:M].reshape(M, BOARD_SQUARES)).to(device)
            as_bb = torch.from_numpy(as_v.board_is_blank[:M].reshape(M, BOARD_SQUARES)).to(device)
            as_cs = torch.from_numpy(as_v.cross_sets[:M].reshape(M, BOARD_SQUARES, 2).astype(np.int32)).to(device)
            as_csc = torch.from_numpy(as_v.cross_scores[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
            as_anc = torch.from_numpy(as_v.anchors[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
            unseen_u = obs.unseen_counts[0].copy()
            my_sc_after = int(obs.my_score[0]) + np.asarray([int(csr.score[lo + c]) for c in cands], dtype=np.int32)
            opp_sc = int(obs.opp_score[0])

            # v1.5 AS10 baseline
            res[bg]["v1.5_AS10_K8"]["reg"].append(max(0.0, best_wp - float(true_wp[0])))
            res[bg]["v1.5_AS10_K8"]["ms"].append(0.0)
            res[bg]["v1.5_AS10_K8"]["aux"].append(0.0)

            # 0-ply eg4
            t0 = time.perf_counter()
            wp0, cell0 = _score_eg0_0ply_state(eg4, "delta", as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u, w_t0, w_t1, w_probs, bg, my_sc_after, opp_sc, int(r["turn"]) + 1, device)
            ms0 = (time.perf_counter() - t0) * 1000.0
            res[bg]["eg4_0ply"]["reg"].append(max(0.0, best_wp - float(true_wp[int(np.argmax(wp0))])))
            res[bg]["eg4_0ply"]["ms"].append(ms0)
            res[bg]["eg4_0ply"]["aux"].append(0.0)

            for nm, mtag, ko, eps in configs[2:7]:
                mod = eg4 if mtag == "eg4" else eg10
                t1 = time.perf_counter()
                wp_p, ef, bk = _score_eg0_adaptive_1ply_score_order(
                    mod, v1, sv, pool, as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u,
                    cands, after_lead_us, w_t0, w_t1, w_probs, bg, my_sc_after, opp_sc, int(r["turn"]) + 1, ko, eps, device,
                )
                ms1 = (time.perf_counter() - t1) * 1000.0
                res[bg][nm]["reg"].append(max(0.0, best_wp - float(true_wp[int(np.argmax(wp_p))])))
                res[bg][nm]["ms"].append(ms1)
                res[bg][nm]["aux"].append(ef)

            for nm, bud in (("c_solver_b500+eg4", 500), ("c_solver_b2000+eg4", 2000)):
                wp_c, msc, ex_f = _score_c_solver_state(v1, sv, cands, after_lead_us, w_t0, w_t1, w_probs, bg, bud, cell0)
                res[bg][nm]["reg"].append(max(0.0, best_wp - float(true_wp[int(np.argmax(wp_c))])))
                res[bg][nm]["ms"].append(msc)
                res[bg][nm]["aux"].append(ex_f)

    for bg in (1, 2):
        print(f"\n=== Pareto Curve: VAL_R21 bag == {bg} (N=100, K=8 AS10 cands, 8 C threads + 1 H100) ===")
        print(f"{'Method':<22} | {'Regret':>7} | {'ms/st':>7} | {'esc%/ex%':>8}")
        print("-" * 55)
        for nm, _, _, _ in configs:
            rg = 100.0 * float(np.mean(res[bg][nm]["reg"]))
            ms = float(np.mean(res[bg][nm]["ms"]))
            ax = 100.0 * float(np.mean(res[bg][nm]["aux"]))
            print(f"{nm:<22} | {rg:6.2f}% | {ms:7.1f} | {ax:7.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
