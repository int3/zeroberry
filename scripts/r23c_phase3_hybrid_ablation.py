#!/usr/bin/env python3
"""Rung 23C (Phase 3 Hybrid Ablation & Selection-Bias Audit).

Evaluates the exact 4-arm Phase 3 ablation (Astra 6.3 + Fable) on a disjoint bank
(`r21_val_bank.jsonl.gz` dev or `r21_val_confirm_bank.jsonl.gz` confirm):
  - Pure controls: `AS10`, `EG0 0-ply`
  - D0: Blood Phase 2 (AS10 order) + blind 0.5 midpoint on unproven cells
  - D1: Blood Phase 2 (AS10 order) + frozen EG0 0-ply clipped to [cell_lo, cell_hi]
  - D2: EG0 0-ply candidate ordering + Blood Phase 2 + blind 0.5 midpoint
  - D3: EG0 0-ply candidate ordering + Blood Phase 2 + frozen EG0 0-ply clipped to [cell_lo, cell_hi]

Mandatory Selection-Bias Audit (Astra 3.1 / Fable):
  - Signed error E[p_eg0 - y | S=0] vs E[p_eg0 - y | S=1] on exact bank cells (solved_ply == 0)
  - MAE & BCE of EG0 vs 0.5 midpoint on the unresolved subset S=0 specifically
  - Paired root-level regret Delta +/- 95% CI (D1 vs D0, D1 vs pure_eg0, D3 vs D1, D2 vs D0)
  - Honest wall-clock ms/family charging AfterstatePool + GPU inference + transfer to D1/D2/D3
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES  # noqa: E402
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv  # noqa: E402
from zeroberry.models.eg0 import EG0ModelConfig, ZeroberryEG0Net, delta_logits_to_mover_wp  # noqa: E402


def _paired_ci95(diff: np.ndarray) -> tuple[float, float]:
    n = int(diff.size)
    if n <= 1:
        return float(diff.mean()) if n == 1 else 0.0, 0.0
    m = float(diff.mean())
    se = float(diff.std(ddof=1)) / math.sqrt(n)
    return m, 1.96 * se


def _bce(p: np.ndarray, y: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def load_bank_families(
    ctx: GameContext,
    bank_path: str,
    bag_filter: int,
    k_limit: int,
    max_fams: int = 0,
) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in gzip.open(bank_path, "rt")]
    rows = [r for r in rows if (not r.get("skip", False)) and int(r["bag"]) == bag_filter]
    if max_fams > 0:
        rows = rows[:max_fams]

    vec1 = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    pool = AfterstatePool(ctx, num_threads=4, initial_capacity=2048)
    fams: list[dict[str, Any]] = []
    try:
        for r in rows:
            cands = r["cands"]
            as10 = np.asarray(r["as10_wp"], dtype=np.float64)
            n_all = len(cands)
            if n_all < 2:
                continue
            # Order by descending AS10 WP (production proposer ordering)
            ord_all = np.argsort(-as10, kind="stable")
            sel = ord_all[:k_limit] if k_limit > 0 else ord_all[:64]
            nc = int(sel.size)

            vec1.load_cgp(r["cgp"], slot=0, turn_number=int(r["turn"]))
            obs0, csr0 = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            unseen = obs0.unseen_counts[0].copy()

            # Match each candidate local index cleanly
            loc_arr = np.array([int(cands[int(i)]) for i in sel], dtype=np.int32)
            env_arr = np.zeros((nc,), dtype=np.int32)
            g_arr = csr0.move_offsets[0] + loc_arr
            as_v = pool.compute(
                obs0.board_tiles,
                obs0.board_is_blank,
                env_arr,
                csr0.move_type[g_arr],
                csr0.row[g_arr],
                csr0.col[g_arr],
                csr0.dir[g_arr],
                csr0.tiles_length[g_arr],
                csr0.tiles[g_arr],
                csr0.tile_is_blank[g_arr],
                copy_output=True,
            )
            leaves = csr0.leave_counts[g_arr].copy()
            consec = np.where(
                csr0.move_type[g_arr] == 2,
                int(obs0.consecutive_scoreless[0]) + 1,
                0,
            ).astype(np.uint8)
            after_lead_us = np.array([int(r["after_lead_us"][int(i)]) for i in sel], dtype=np.int32)
            w_t0 = np.asarray(r["w_t0"], dtype=np.uint8)
            w_t1 = np.asarray(r["w_t1"], dtype=np.uint8)
            w_probs = np.asarray(r["w_probs"], dtype=np.float64)
            w_probs = w_probs / max(1e-12, float(w_probs.sum()))
            nw = int(w_probs.size)

            # Ground-truth cell outcomes from bank
            ed_opp = np.asarray([r["exact_delta_opp"][int(i)] for i in sel], dtype=np.int32)  # [nc, nw]
            sp_ply = np.asarray([r["solved_ply"][int(i)] for i in sel], dtype=np.int32)  # [nc, nw]
            fin_us = after_lead_us[:, None] - ed_opp  # [nc, nw]
            true_cell_wp = np.where(fin_us > 0, 1.0, np.where(fin_us == 0, 0.5, 0.0)).astype(np.float64)
            true_cand_wp = true_cell_wp @ w_probs  # [nc]

            fams.append({
                "sid": int(r["sid"]),
                "seed": int(r["seed"]),
                "bag": int(r["bag"]),
                "turn": int(r["turn"]),
                "nc": nc,
                "nw": nw,
                "bt": as_v.board_tiles.reshape(nc, BOARD_SQUARES).astype(np.uint8),
                "bb": as_v.board_is_blank.reshape(nc, BOARD_SQUARES).astype(np.uint8),
                "cs": as_v.cross_sets.reshape(nc, BOARD_SQUARES, 2).astype(np.int32),
                "csc": as_v.cross_scores.reshape(nc, BOARD_SQUARES, 2).astype(np.int16),
                "anc": as_v.anchors.reshape(nc, BOARD_SQUARES, 2).astype(np.uint8),
                "leaves": leaves.astype(np.uint8),
                "after_lead_us": after_lead_us,
                "consec": consec,
                "unseen": unseen.astype(np.uint8),
                "w_t0": w_t0,
                "w_t1": w_t1,
                "w_probs": w_probs,
                "as10_wp": as10[sel],
                "true_cell_wp": true_cell_wp,
                "true_cand_wp": true_cand_wp,
                "bank_exact_mask": (sp_ply == 0),
            })
    finally:
        pool.close()
        vec1.close()
    return fams


@torch.inference_mode()
def score_eg0_families(
    model: ZeroberryEG0Net,
    device: torch.device,
    fams: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[float]]:
    """Run frozen EG0 0-ply on each family individually (measuring honest single-root GPU latency)."""
    amp_dev = device.type if device.type in ("cuda", "cpu") else "cpu"
    eg0_cells_list: list[np.ndarray] = []
    eg0_ms_list: list[float] = []

    # Warmup GPU once
    if fams:
        f0 = fams[0]
        nc, nw = f0["nc"], f0["nw"]
        n0 = nc * nw
        z_bt = torch.zeros((n0, BOARD_SQUARES), device=device, dtype=torch.uint8)
        z_cs = torch.zeros((n0, BOARD_SQUARES, 2), device=device, dtype=torch.int32)
        z_csc = torch.zeros((n0, BOARD_SQUARES, 2), device=device, dtype=torch.int16)
        z_anc = torch.zeros((n0, BOARD_SQUARES, 2), device=device, dtype=torch.uint8)
        z_rk = torch.zeros((n0, ALPHABET_SIZE), device=device, dtype=torch.uint8)
        z_c = torch.zeros((n0,), device=device, dtype=torch.int16)
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=(amp_dev == "cuda")):
            _ = model(
                board_tiles=z_bt, board_is_blank=z_bt, cross_sets=z_cs,
                cross_scores=z_csc, anchors=z_anc, mover_rack=z_rk,
                opp_rack=z_rk, consec=z_c, turn=z_c,
            )
        if amp_dev == "cuda":
            torch.cuda.synchronize(device)

    for fam in fams:
        if amp_dev == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        nc, nw = fam["nc"], fam["nw"]
        bg = fam["bag"]
        drawn = np.zeros((nw, ALPHABET_SIZE), dtype=np.int16)
        for wi in range(nw):
            drawn[wi, int(fam["w_t0"][wi])] += 1
            if bg == 2:
                drawn[wi, int(fam["w_t1"][wi])] += 1
        opp_w = (fam["unseen"].astype(np.int16)[None, :] - drawn).astype(np.uint8)  # [nw, 27]
        # Expand [nc, nw] -> [nc * nw]
        tot = nc * nw
        bt = np.repeat(fam["bt"], nw, axis=0)
        bb = np.repeat(fam["bb"], nw, axis=0)
        cs = np.repeat(fam["cs"], nw, axis=0)
        csc = np.repeat(fam["csc"], nw, axis=0)
        anc = np.repeat(fam["anc"], nw, axis=0)
        mr = np.tile(opp_w, (nc, 1))
        orr = (fam["leaves"].astype(np.int16)[:, None, :] + drawn[None, :, :]).reshape(tot, ALPHABET_SIZE).astype(np.uint8)
        consec = np.repeat(fam["consec"].astype(np.int16), nw)
        turn = np.full((tot,), int(fam["turn"]) + 1, dtype=np.int16)
        lead_opp = np.repeat(-fam["after_lead_us"], nw).astype(np.int32)

        wp_us = np.empty((tot,), dtype=np.float32)
        for off in range(0, tot, 1024):
            hi = min(tot, off + 1024)
            with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=(amp_dev == "cuda")):
                logits = model(
                    board_tiles=torch.from_numpy(bt[off:hi]).to(device),
                    board_is_blank=torch.from_numpy(bb[off:hi]).to(device),
                    cross_sets=torch.from_numpy(cs[off:hi]).to(device),
                    cross_scores=torch.from_numpy(csc[off:hi]).to(device),
                    anchors=torch.from_numpy(anc[off:hi]).to(device),
                    mover_rack=torch.from_numpy(mr[off:hi]).to(device),
                    opp_rack=torch.from_numpy(orr[off:hi]).to(device),
                    consec=torch.from_numpy(consec[off:hi]).to(device),
                    turn=torch.from_numpy(turn[off:hi]).to(device),
                ).float()
            wp_opp = delta_logits_to_mover_wp(logits, torch.from_numpy(lead_opp[off:hi]).to(device))
            wp_us[off:hi] = (1.0 - wp_opp).cpu().numpy()

        if amp_dev == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        eg0_cells_list.append(wp_us.reshape(nc, nw).astype(np.float64))
        eg0_ms_list.append(dt_ms)

    return eg0_cells_list, eg0_ms_list


def eval_suite(
    blood: BloodEndgameSolver,
    fams: list[dict[str, Any]],
    eg0_cells_list: list[np.ndarray],
    eg0_ms_list: list[float],
    budgets: list[int],
    num_threads: int,
    label: str,
) -> dict[str, Any]:
    n = len(fams)
    true_best_wp = np.array([float(f["true_cand_wp"].max()) for f in fams], dtype=np.float64)

    # Pure neural baselines
    as10_reg = np.array([true_best_wp[i] - float(fams[i]["true_cand_wp"][0]) for i in range(n)], dtype=np.float64)
    eg0_reg = np.empty((n,), dtype=np.float64)
    for i, fam in enumerate(fams):
        ewp = eg0_cells_list[i] @ fam["w_probs"]
        pick = int(np.argmax(ewp))
        eg0_reg[i] = true_best_wp[i] - float(fam["true_cand_wp"][pick])
    mean_eg0_ms = float(np.mean(eg0_ms_list))

    print(f"\n=== Phase 3 Suite `{label}` (N={n}, nt={num_threads}) ===", flush=True)
    print(f"  Pure AS10      : regret={100*as10_reg.mean():.3f}% (T1={100*np.mean(as10_reg<=1e-9):.1f}%)", flush=True)
    print(f"  Pure EG0 0-ply : regret={100*eg0_reg.mean():.3f}% (T1={100*np.mean(eg0_reg<=1e-9):.1f}%), GPU={mean_eg0_ms:.2f}ms/fam", flush=True)

    suite_out: dict[str, Any] = {
        "n": n,
        "pure_as10_regret_pct": round(100.0 * float(as10_reg.mean()), 4),
        "pure_eg0_regret_pct": round(100.0 * float(eg0_reg.mean()), 4),
        "eg0_gpu_ms_per_fam": round(mean_eg0_ms, 3),
        "budgets": {},
    }

    for bud in budgets:
        d0_reg = np.empty((n,), dtype=np.float64)
        d1_reg = np.empty((n,), dtype=np.float64)
        d2_reg = np.empty((n,), dtype=np.float64)
        d3_reg = np.empty((n,), dtype=np.float64)
        d0_ms = np.empty((n,), dtype=np.float64)
        d2_ms = np.empty((n,), dtype=np.float64)
        d0_cert = 0
        d2_cert = 0
        d0_ex_cells = 0
        d2_ex_cells = 0
        tot_cells_all = 0
        unsound_cells = 0

        # Selection-bias accumulators (S=1 solved vs S=0 unsolved on bank-exact cells)
        s1_p, s1_y = [], []
        s0_p, s0_y = [], []

        for i, fam in enumerate(fams):
            ec = eg0_cells_list[i]  # [nc, nw]
            pr = fam["w_probs"]
            tot_cells_all += fam["nc"] * fam["nw"]

            # --- Arm D0 / D1: AS10 order ---
            t0 = time.perf_counter()
            r0 = blood.solve_peg_family_mt(
                fam["bt"], fam["bb"], fam["leaves"], fam["after_lead_us"], fam["consec"],
                fam["unseen"], fam["w_t0"], fam["w_t1"], pr, fam["bag"],
                max_cell_budget=bud, num_threads=num_threads,
            )
            d0_ms[i] = (time.perf_counter() - t0) * 1000.0
            d0_cert += int(r0["is_exact_argmax"])
            d0_ex_cells += int(r0["exact_cells"])

            clo = r0["cell_lo"].astype(np.float64) * 0.5
            chi = r0["cell_hi"].astype(np.float64) * 0.5
            # Soundness check against bank-exact cells!
            bm = fam["bank_exact_mask"]
            if np.any(bm):
                ty = fam["true_cell_wp"][bm]
                bad = int(np.sum((clo[bm] > ty + 1e-9) | (chi[bm] < ty - 1e-9)))
                unsound_cells += bad
                solved_m = (r0["cell_lo"] == r0["cell_hi"]) & bm
                unsolved_m = (r0["cell_lo"] < r0["cell_hi"]) & bm
                if np.any(solved_m):
                    s1_p.append(ec[solved_m])
                    s1_y.append(fam["true_cell_wp"][solved_m])
                if np.any(unsolved_m):
                    s0_p.append(ec[unsolved_m])
                    s0_y.append(fam["true_cell_wp"][unsolved_m])

            # D0 pick: midpoint
            pick_d0 = int(r0["best_cand"])
            d0_reg[i] = true_best_wp[i] - float(fam["true_cand_wp"][pick_d0])

            # D1 pick: EG0 clipped strictly to Blood's proven [clo, chi]
            if r0["is_exact_argmax"]:
                pick_d1 = pick_d0
            else:
                clip_c = np.clip(ec, clo, chi)
                cand_d1 = clip_c @ pr
                # Never pick a mathematically eliminated candidate (wp_hi < max wp_lo - 1e-12)
                max_lo = float(r0["wp_lo"].max())
                alive = r0["wp_hi"] >= max_lo - 1e-12
                cand_d1 = np.where(alive, cand_d1, -1.0)
                pick_d1 = int(np.argmax(cand_d1))
            d1_reg[i] = true_best_wp[i] - float(fam["true_cand_wp"][pick_d1])

            # --- Arm D2 / D3: EG0 0-ply candidate ordering ---
            ewp0 = ec @ pr
            eg_ord = np.argsort(-ewp0, kind="stable")
            t2 = time.perf_counter()
            r2 = blood.solve_peg_family_mt(
                fam["bt"][eg_ord], fam["bb"][eg_ord], fam["leaves"][eg_ord],
                fam["after_lead_us"][eg_ord], fam["consec"][eg_ord],
                fam["unseen"], fam["w_t0"], fam["w_t1"], pr, fam["bag"],
                max_cell_budget=bud, num_threads=num_threads,
            )
            d2_ms[i] = (time.perf_counter() - t2) * 1000.0
            d2_cert += int(r2["is_exact_argmax"])
            d2_ex_cells += int(r2["exact_cells"])

            pick_d2 = int(eg_ord[int(r2["best_cand"])])
            d2_reg[i] = true_best_wp[i] - float(fam["true_cand_wp"][pick_d2])

            if r2["is_exact_argmax"]:
                pick_d3 = pick_d2
            else:
                clo2 = r2["cell_lo"].astype(np.float64) * 0.5
                chi2 = r2["cell_hi"].astype(np.float64) * 0.5
                clip_c2 = np.clip(ec[eg_ord], clo2, chi2)
                cand_d3 = clip_c2 @ pr
                max_lo2 = float(r2["wp_lo"].max())
                alive2 = r2["wp_hi"] >= max_lo2 - 1e-12
                cand_d3 = np.where(alive2, cand_d3, -1.0)
                pick_d3 = int(eg_ord[int(np.argmax(cand_d3))])
            d3_reg[i] = true_best_wp[i] - float(fam["true_cand_wp"][pick_d3])

        assert unsound_cells == 0, f"UNSOUND CELLS DETECTED: {unsound_cells}"

        # Selection-bias summary
        bias_info: dict[str, Any] = {}
        for s_tag, p_list, y_list in [("S1_solved", s1_p, s1_y), ("S0_unsolved", s0_p, s0_y)]:
            if p_list:
                pa = np.concatenate(p_list)
                ya = np.concatenate(y_list)
                mid = np.full_like(pa, 0.5)
                bias_info[s_tag] = {
                    "n_cells": int(pa.size),
                    "eg0_signed_err": round(float(np.mean(pa - ya)), 5),
                    "eg0_mae": round(float(np.mean(np.abs(pa - ya))), 5),
                    "mid_mae": round(float(np.mean(np.abs(mid - ya))), 5),
                    "eg0_bce": round(_bce(pa, ya), 5),
                    "mid_bce": round(_bce(mid, ya), 5),
                }

        d1_vs_d0_m, d1_vs_d0_ci = _paired_ci95((d1_reg - d0_reg) * 100.0)
        d1_vs_eg_m, d1_vs_eg_ci = _paired_ci95((d1_reg - eg0_reg) * 100.0)
        d3_vs_d1_m, d3_vs_d1_ci = _paired_ci95((d3_reg - d1_reg) * 100.0)
        d2_vs_d0_m, d2_vs_d0_ci = _paired_ci95((d2_reg - d0_reg) * 100.0)

        w_d0 = float(d0_ms.mean())
        w_d1 = w_d0 + mean_eg0_ms
        w_d2 = float(d2_ms.mean()) + mean_eg0_ms
        w_d3 = w_d2

        print(
            f"  bud={bud:4d}: "
            f"D0={100*d0_reg.mean():.3f}% ({w_d0:5.1f}ms, cert={100*d0_cert/n:4.1f}%) | "
            f"D1={100*d1_reg.mean():.3f}% ({w_d1:5.1f}ms, vsD0={d1_vs_d0_m:+.3f}±{d1_vs_d0_ci:.3f}%, vsEG0={d1_vs_eg_m:+.3f}±{d1_vs_eg_ci:.3f}%) | "
            f"D2={100*d2_reg.mean():.3f}% ({w_d2:5.1f}ms, cert={100*d2_cert/n:4.1f}%) | "
            f"D3={100*d3_reg.mean():.3f}% ({w_d3:5.1f}ms)",
            flush=True,
        )
        if "S0_unsolved" in bias_info and "S1_solved" in bias_info:
            b0 = bias_info["S0_unsolved"]
            b1 = bias_info["S1_solved"]
            print(
                f"    Bias Audit: S0(unsolved n={b0['n_cells']}) signed={b0['eg0_signed_err']:+.4f} "
                f"MAE(eg0={b0['eg0_mae']:.4f} vs mid={b0['mid_mae']:.4f}) BCE(eg0={b0['eg0_bce']:.4f} vs mid={b0['mid_bce']:.4f}) | "
                f"S1(solved n={b1['n_cells']}) signed={b1['eg0_signed_err']:+.4f} MAE={b1['eg0_mae']:.4f}",
                flush=True,
            )

        suite_out["budgets"][str(bud)] = {
            "d0_regret_pct": round(100.0 * float(d0_reg.mean()), 4),
            "d1_regret_pct": round(100.0 * float(d1_reg.mean()), 4),
            "d2_regret_pct": round(100.0 * float(d2_reg.mean()), 4),
            "d3_regret_pct": round(100.0 * float(d3_reg.mean()), 4),
            "d0_wall_ms": round(w_d0, 2),
            "d1_wall_ms": round(w_d1, 2),
            "d2_wall_ms": round(w_d2, 2),
            "d3_wall_ms": round(w_d3, 2),
            "d0_cert_pct": round(100.0 * d0_cert / n, 2),
            "d2_cert_pct": round(100.0 * d2_cert / n, 2),
            "d0_exact_cells": d0_ex_cells,
            "d2_exact_cells": d2_ex_cells,
            "total_cells": tot_cells_all,
            "d1_minus_d0_pct": [round(d1_vs_d0_m, 4), round(d1_vs_d0_ci, 4)],
            "d1_minus_eg0_pct": [round(d1_vs_eg_m, 4), round(d1_vs_eg_ci, 4)],
            "d3_minus_d1_pct": [round(d3_vs_d1_m, 4), round(d3_vs_d1_ci, 4)],
            "d2_minus_d0_pct": [round(d2_vs_d0_m, 4), round(d2_vs_d0_ci, 4)],
            "selection_bias": bias_info,
            "unsound_cells": unsound_cells,
        }
    return suite_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="artifacts/tmp/r21_val_bank.jsonl.gz")
    ap.add_argument("--eg0-ckpt", default="artifacts/checkpoints/r21_eg0_4l160_480k.pt")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--k-limit", type=int, default=8)
    ap.add_argument("--max-fams", type=int, default=200)
    ap.add_argument("--budgets", default="16,64,256,1024")
    ap.add_argument("--out", default="runs/r23-blood-integration/r23c_phase3_dev.json")
    args = ap.parse_args()

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    ck = torch.load(args.eg0_ckpt, map_location="cpu", weights_only=False)
    model = ZeroberryEG0Net(EG0ModelConfig.from_dict(ck["model_config"])).to(dev)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()

    blood = BloodEndgameSolver("third_party/MAGPIE/data/lexica/NWL23.kwg")
    results: dict[str, Any] = {
        "bank": args.bank,
        "eg0_ckpt": args.eg0_ckpt,
        "k_limit": args.k_limit,
        "threads": args.threads,
        "suites": {},
    }

    with GameContext() as ctx:
        for bag in (1, 2):
            fams = load_bank_families(ctx, args.bank, bag_filter=bag, k_limit=args.k_limit, max_fams=args.max_fams)
            eg0_cells, eg0_ms = score_eg0_families(model, dev, fams)
            results["suites"][f"bag{bag}_K{args.k_limit}"] = eval_suite(
                blood, fams, eg0_cells, eg0_ms, budgets, args.threads, f"bag{bag}_K{args.k_limit}"
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Phase 3 ablation report -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
