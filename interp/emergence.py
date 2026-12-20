#!/usr/bin/env python3
"""Step 4.2: Concept Emergence Across Gen 2 -> Gen 12 + Publication-Ready Plots.

Evaluates 11 ZeroBerry self-play milestone checkpoints (Gen 2 Q through Gen 12 v1.0 AS-a)
on held-out VAL midgame & late-game positions, measuring when each of our extracted
coordinate-free strategic concepts emerges across self-play generations.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from zeroberry._lib import BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from interp.slices_and_baseline import _pos_offsets, demean_by_pos

DATA_DIR = Path("artifacts/tmp/interp-pilot")
CKPT_DIR = Path("artifacts/tmp/interp-pilot/emergence_ckpts")
OUT_DIR = Path("runs/interp-pilot")

MILESTONES = [
    (2, "Gen 2 (R3 Q)", "q", CKPT_DIR / "gen02_q.pt"),
    (3, "Gen 3 (R4 AS)", "as", CKPT_DIR / "gen03_as.pt"),
    (4, "Gen 4 (R4 AS)", "as", CKPT_DIR / "gen04_as.pt"),
    (5, "Gen 5 (R4 AS)", "as", CKPT_DIR / "gen05_as.pt"),
    (6, "Gen 6 (R5 EG)", "as", CKPT_DIR / "gen06_as.pt"),
    (7, "Gen 7 (R6 AS)", "as", CKPT_DIR / "gen07_as.pt"),
    (8, "Gen 8 (R6 AS)", "as", CKPT_DIR / "gen08_as.pt"),
    (9, "Gen 9 (R7 pcs)", "as", CKPT_DIR / "gen09_as.pt"),
    (10, "Gen 10 (10L)", "as", CKPT_DIR / "gen10_as.pt"),
    (11, "Gen 11 (4ply)", "as", CKPT_DIR / "gen11_as.pt"),
    (12, "Gen 12 (v1.0)", "as", Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")),
]


def _subsample_split(data: dict[str, np.ndarray], R_mat: np.ndarray, max_pos: int, seed: int):
    n_pos = int(data["pos_scalars"].shape[0])
    offs = _pos_offsets(data["mv_pos_idx"], n_pos)
    rng = np.random.default_rng(seed)
    sel_p = np.sort(rng.choice(n_pos, size=min(max_pos, n_pos), replace=False))
    mv_slices = [np.arange(int(offs[p]), int(offs[p + 1]), dtype=np.int32) for p in sel_p]
    mv_idx = np.concatenate(mv_slices)
    new_pos_idx = np.concatenate([np.full((s.size,), i, dtype=np.int32) for i, s in enumerate(mv_slices)])

    sub = {k: v[sel_p] for k, v in data.items() if k.startswith("pos_")}
    for k, v in data.items():
        if k.startswith("mv_"):
            sub[k] = v[mv_idx]
    sub["mv_pos_idx"] = new_pos_idx
    return sub, R_mat[mv_idx]


@torch.inference_mode()
def _score_as_ckpt(
    ckpt_path: Path,
    ctx: GameContext,
    sub: dict[str, np.ndarray],
    as_view,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = AfterstateModelConfig.from_dict(payload["model_config"])
    model = ZeroBerryASNet(
        config=cfg,
        bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    model.load_state_dict(payload["model_state_dict"])
    model = model.to(device).eval()

    p_idx = sub["mv_pos_idx"]
    mt = sub["mv_type"]
    lv = sub["mv_leave"]
    ms = sub["mv_score"]
    tp = sub["mv_tplay"]
    bg = sub["mv_bingo"]
    pre_un = sub["pos_unseen"]
    pre_rk = sub["pos_my_rack"]
    pre_sc = sub["pos_scalars"][:, :6]
    un_after = pre_un[p_idx].copy()
    exm = mt == 1
    if np.any(exm):
        ret = pre_rk[p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
        un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)

    n = int(mt.shape[0])
    wp_out = np.empty((n,), dtype=np.float32)
    sp_out = np.empty((n,), dtype=np.float32)

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            w_log, sp_norm, _ = model(
                _t(as_view.board_tiles[s:e]),
                _t(as_view.board_is_blank[s:e]),
                _t(as_view.cross_sets[s:e].astype(np.int32, copy=False)),
                _t(as_view.cross_scores[s:e]),
                _t(as_view.anchors[s:e]),
                _t(as_view.newly_placed[s:e]),
                _t(lv[s:e]),
                _t(un_after[s:e]),
                _t(pre_sc[p_idx[s:e]]),
                _t(mt[s:e]),
                _t(ms[s:e]),
                _t(tp[s:e]),
                _t(bg[s:e]),
            )
        pr = torch.softmax(w_log.float(), dim=-1)
        wp_out[s:e] = (pr[:, 2] + 0.5 * pr[:, 1]).cpu().numpy()
        sp_out[s:e] = (sp_norm.float() * 100.0).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return wp_out, sp_out


@torch.inference_mode()
def _score_q_ckpt(
    ckpt_path: Path,
    ctx: GameContext,
    sub: dict[str, np.ndarray],
    device: torch.device,
    pos_batch: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidate moves with a ZeroBerryQNet checkpoint (for Gen 2)."""
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(payload["model_config"])
    model = ZeroBerryQNet(
        config=cfg,
        bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    model.load_state_dict(payload["model_state_dict"])
    model = model.to(device).eval()

    # Recompute pre-move cross_sets/scores/anchors via AfterstatePool with dummy PASS move!
    n_pos = int(sub["pos_scalars"].shape[0])
    with AfterstatePool(ctx, num_threads=12, initial_capacity=n_pos) as pool:
        pre_as = pool.compute(
            pre_board_tiles=sub["pos_board_tiles"],
            pre_board_is_blank=sub["pos_board_is_blank"],
            parent_idx=np.arange(n_pos, dtype=np.int32),
            move_type=np.full((n_pos,), 2, dtype=np.uint8),
            row=np.zeros((n_pos,), dtype=np.uint8),
            col=np.zeros((n_pos,), dtype=np.uint8),
            direction=np.zeros((n_pos,), dtype=np.uint8),
            tiles_length=np.zeros((n_pos,), dtype=np.uint8),
            tiles=np.zeros((n_pos, 15), dtype=np.uint8),
            tile_is_blank=np.zeros((n_pos, 15), dtype=np.uint8),
            copy_output=True,
        )

    offs = _pos_offsets(sub["mv_pos_idx"], n_pos)
    n_mv = int(sub["mv_pos_idx"].shape[0])
    wp_out = np.empty((n_mv,), dtype=np.float32)
    sp_out = np.empty((n_mv,), dtype=np.float32)

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    for p0 in range(0, n_pos, pos_batch):
        p1 = min(p0 + pos_batch, n_pos)
        lo, hi = int(offs[p0]), int(offs[p1])
        if hi <= lo:
            continue
        ei = _t((sub["mv_pos_idx"][lo:hi] - p0).astype(np.int32))
        sc_p = sub["pos_scalars"][p0:p1, :6]
        lead_p = _t((sc_p[:, 0] - sc_p[:, 1]).astype(np.float32))
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cls_h, sq_q, tile_ctx, sq_perim, board_empty = model.encode_board_with_perim(
                board_tiles=_t(sub["pos_board_tiles"][p0:p1]),
                board_is_blank=_t(sub["pos_board_is_blank"][p0:p1]),
                cross_sets=_t(pre_as.cross_sets[p0:p1].astype(np.int32, copy=False)),
                cross_scores=_t(pre_as.cross_scores[p0:p1].astype(np.int32)),
                anchors=_t(pre_as.anchors[p0:p1]),
                my_rack=_t(sub["pos_my_rack"][p0:p1]),
                unseen_counts=_t(sub["pos_unseen"][p0:p1]),
                scalars=_t(sc_p),
            )
            w_log, sp_norm = model._score_moves_chunk(
                cls_h, sq_q, tile_ctx, ei,
                _t(sub["mv_type"][lo:hi]), _t(sub["mv_row"][lo:hi]), _t(sub["mv_col"][lo:hi]),
                _t(sub["mv_dir"][lo:hi]), _t(sub["mv_tlen"][lo:hi]), _t(sub["mv_tplay"][lo:hi]),
                _t(sub["mv_tiles"][lo:hi]), _t(sub["mv_tblank"][lo:hi]), _t(sub["mv_score"][lo:hi].astype(np.int32)),
                _t(sub["mv_leave"][lo:hi]), _t(sub["mv_bingo"][lo:hi]),
                cur_lead=lead_p, sq_perim=sq_perim, board_empty=board_empty,
            )
        pr = torch.softmax(w_log.float(), dim=-1)
        wp_out[lo:hi] = (pr[:, 2] + 0.5 * pr[:, 1]).cpu().numpy()
        sp_out[lo:hi] = (sp_norm.float() * 100.0).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return wp_out, sp_out


def _concept_alignment(wp_gen: np.ndarray, eq: np.ndarray, R_mat: np.ndarray, w_vec: np.ndarray, pos_idx: np.ndarray, n_pos: int, valid: np.ndarray, r_indices: list[int]) -> tuple[dict[int, float], dict[int, int]]:
    """Measure how strongly generation `g`'s preference agrees with each rule group on moves where
    that rule group significantly disagrees with HastyBot (`Δrule >= 1.0 pts` vs Hasty's #1)."""
    offs = _pos_offsets(pos_idx, n_pos)
    out = {}
    counts = {}
    for ri in r_indices:
        r_sc = w_vec[ri] * R_mat[:, ri]
        wins = 0
        total = 0
        for p in range(n_pos):
            lo, hi = int(offs[p]), int(offs[p + 1])
            v = valid[lo:hi]
            if not np.any(v):
                continue
            eq_s = np.where(v, eq[lo:hi], -1e9)
            ih = int(np.argmax(eq_s))
            ir = int(np.argmax(np.where(v, eq[lo:hi] + r_sc[lo:hi], -1e9)))
            if ir != ih and (r_sc[lo + ir] - r_sc[lo + ih]) >= 1.0:
                total += 1
                if float(wp_gen[lo + ir] - wp_gen[lo + ih]) > 0.0:
                    wins += 1
        out[ri] = round(wins / max(total, 1), 4)
        counts[ri] = int(total)
    return out, counts


def make_plots(out_dir: Path, emergence_data: dict, pareto_data: dict, baseline_data: dict):
    """Render publication-ready Pareto curve and Gen 2->12 Concept Emergence plots."""
    # 1. Pareto Curve Plot
    plt.figure(figsize=(8.2, 5.0), dpi=160)
    ks = [0, 1, 3, 5, 10, 15, 18]
    wrs = [50.0]
    cis = [0.0]
    sps = [0.0]
    for k in [1, 3, 5, 10, 15, 18]:
        rec = pareto_data["val_arena_pareto"][str(k)]
        wrs.append(rec["win_rate"] * 100.0)
        cis.append(rec["ci95"] * 100.0)
        sps.append(rec["mean_spread"])

    fig, ax1 = plt.subplots(figsize=(8.4, 5.0), dpi=160)
    ax1.errorbar(ks, wrs, yerr=cis, fmt="-o", color="#1f77b4", lw=2.2, ms=7, capsize=4, label="Cyborg-HastyBot (WR %, VAL 4k games)")
    # Plot 14-feature textbook Control Baseline
    cb_wr = baseline_data["control_baseline_arena_val_spread_fit"]["win_rate"] * 100.0
    cb_ci = baseline_data["control_baseline_arena_val_spread_fit"]["ci95"] * 100.0
    ax1.errorbar([14], [cb_wr], yerr=[cb_ci], fmt="s", color="#d62728", ms=8, capsize=4, label=f"Control Baseline (14 textbook: {cb_wr:.2f}%)")
    # Plot held-out TEST_SEED=42 frozen 16-rule result if present
    test_p = out_dir / "test_seed42_final.json"
    if test_p.exists():
        td = json.loads(test_p.read_text(encoding="utf-8"))
        ax1.errorbar(
            [16], [td["win_rate"] * 100.0], yerr=[td["ci95"] * 100.0],
            fmt="*", color="#e377c2", ms=13, capsize=4, zorder=10,
            label=f"Frozen 16-Rule TEST_SEED=42 ({td['win_rate']*100:.2f}%, {td['mean_spread']:+.2f} pts)",
        )
    ax1.axhline(50.0, color="gray", ls=":", lw=1.0, label="Vanilla HastyBot (50.0%)")
    ax1.axhline(54.14, color="#2ca02c", ls="--", lw=1.3, label="50% Gap Gate (54.14%)")
    ax1.axhline(58.27, color="#9467bd", ls="-.", lw=1.3, label="ZeroBerry v1.0 Single-Pass (58.27%)")

    ax1.set_xlabel("Number of Extracted Coordinate-Free Rules (<= 15 lines each)", fontsize=11)
    ax1.set_ylabel("Paired Win Rate vs Vanilla HastyBot (%)", fontsize=11, color="#1f77b4")
    ax1.set_ylim(48.5, 59.5)
    ax1.set_xticks(ks)
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(ks, sps, "--^", color="#ff7f0e", lw=1.8, ms=6, alpha=0.85, label="Mean Spread vs HastyBot (pts)")
    ax2.set_ylabel("Mean Spread vs Vanilla HastyBot (pts)", fontsize=11, color="#ff7f0e")
    ax2.set_ylim(-1.0, 14.5)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, frameon=True)
    ax1.set_title("Cyborg-HastyBot Pareto Curve: Win Rate & Spread vs. Rule Count (VAL_SEED=100k)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "pareto_curve.png")
    plt.close(fig)

    # 2. Concept Emergence Across Gen 2 -> Gen 12 (unclipped 0-100%, including r02 & sample sizes)
    gens = [r["gen"] for r in emergence_data["generations"]]
    flip_counts = emergence_data.get("concept_flip_counts", {})
    overall_n = emergence_data.get("overall_18rule_mid_flip_count")
    concepts = [
        ("r01_pool_vc", "r01 Pool V/C", "#2ca02c", "-^"),
        ("r04_tw_lanes", "r04 TW Lanes", "#1f77b4", "-o"),
        ("r07_hotspots", "r07 Hotspots", "#ff7f0e", "-s"),
        ("r15_peg_empty", "r15 PEG Empty", "#e377c2", ":o"),
        ("r11_lead_tempo", "r11 Lead Tempo", "#8c564b", "--P"),
        ("r09_private_setup", "r09 Private Setup", "#d62728", "-D"),
        ("r10_lead_openness", "r10 Lead Openness", "#9467bd", "--v"),
        ("r02_power_draw", "r02 Power Draw (<50%)", "#7f7f7f", "-.x"),
        ("r18_eg_stranding", "r18 EG Stranding", "#17becf", ":s"),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 5.8), dpi=160)
    ov_ys = [r["overall_18rule_mid_flip_agree"] * 100.0 for r in emergence_data["generations"]]
    ov_lbl = f"Overall 18-Rule Midgame (n={overall_n})" if overall_n else "Overall 18-Rule Midgame"
    ax.plot(gens, ov_ys, "-o", color="#111111", lw=2.6, ms=6.5, zorder=10, label=ov_lbl)
    for key, label, col, fmt in concepts:
        ys = [r["concept_agreement"][key] * 100.0 for r in emergence_data["generations"]]
        n_tag = f" (n={flip_counts[key]})" if key in flip_counts else ""
        ax.plot(gens, ys, fmt, color=col, lw=1.7, ms=5.2, alpha=0.9, label=label + n_tag)
    ax.axvline(3, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax.axvline(6, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax.axvline(9, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax.text(3.1, 4.0, "G3: AS", fontsize=8, color="gray")
    ax.text(6.1, 4.0, "G6: Exact EG", fontsize=8, color="gray")
    ax.text(9.1, 4.0, "G9: playable_cs", fontsize=8, color="gray")
    ax.axhline(50.0, color="black", ls="--", lw=0.9, alpha=0.5)
    ax.set_xlabel("Self-Play Generation (Gen 2 Q -> Gen 12 v1.0 AS [teacher])", fontsize=11)
    ax.set_ylabel("Model Agreement on Rule-Flipped VAL Positions (%)", fontsize=11)
    ax.set_xticks(gens)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=8.0, frameon=True, framealpha=0.9)
    ax.set_title("Concept Emergence Across ZeroBerry Self-Play (Gen 2 -> Gen 12; 18-Rule Weights, Unclipped 0-100%)", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "concept_emergence_gen2_to_gen12.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Gen 2->12 concept emergence study & generate plots.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--mid-pos", type=int, default=2500)
    p.add_argument("--late-pos", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device)
    frozen_final = json.loads((args.out_dir / "frozen_final_rules.json").read_text(encoding="utf-8"))
    frozen_18 = json.loads((args.out_dir / "frozen_18_rules.json").read_text(encoding="utf-8"))
    rv = np.load(args.data_dir / "rule_mat_val.npz", allow_pickle=False)
    rnames = [str(x) for x in rv["rule_names"]]
    fw16_map = dict(zip(frozen_final["rule_names"], frozen_final["rule_weights"]))
    fw18_map = dict(zip(frozen_18["rule_names"], frozen_18["rule_weights"]))
    w_single = np.array([fw16_map.get(rn, fw18_map[rn]) for rn in rnames], dtype=np.float32)
    w_patch = np.array([fw16_map.get(rn, 0.0) for rn in rnames], dtype=np.float32)

    va_mid = dict(np.load(args.data_dir / "val_dataset.npz"))
    va_late = dict(np.load(args.data_dir / "late" / "val_dataset.npz"))
    sub_mid, R_mid = _subsample_split(va_mid, rv["R_mid"], args.mid_pos, seed=101)
    sub_late, R_late = _subsample_split(va_late, rv["R_late"], args.late_pos, seed=202)

    n_mid = int(sub_mid["pos_scalars"].shape[0])
    n_late = int(sub_late["pos_scalars"].shape[0])
    valid_mid = (sub_mid["mv_type"] != 2) & np.isfinite(sub_mid["mv_eq"]) & (sub_mid["mv_in_hasty"] > 0)
    valid_late = (sub_late["mv_type"] != 2) & np.isfinite(sub_late["mv_eq"]) & (sub_late["mv_in_hasty"] > 0)

    mid_concepts = ["r01_pool_vc", "r02_power_draw", "r04_tw_lanes", "r07_hotspots", "r09_private_setup", "r10_lead_openness", "r11_lead_tempo"]
    late_concepts = ["r15_peg_empty", "r16_peg_stick1", "r18_eg_stranding"]
    mid_c_idx = [rnames.index(c) for c in mid_concepts]
    late_c_idx = [rnames.index(c) for c in late_concepts]

    with GameContext() as ctx, AfterstatePool(ctx, num_threads=16, initial_capacity=80000) as pool:
        as_mid = pool.compute(
            sub_mid["pos_board_tiles"], sub_mid["pos_board_is_blank"], sub_mid["mv_pos_idx"],
            sub_mid["mv_type"], sub_mid["mv_row"], sub_mid["mv_col"], sub_mid["mv_dir"],
            sub_mid["mv_tlen"], sub_mid["mv_tiles"], sub_mid["mv_tblank"], copy_output=True,
        )
        as_late = pool.compute(
            sub_late["pos_board_tiles"], sub_late["pos_board_is_blank"], sub_late["mv_pos_idx"],
            sub_late["mv_type"], sub_late["mv_row"], sub_late["mv_col"], sub_late["mv_dir"],
            sub_late["mv_tlen"], sub_late["mv_tiles"], sub_late["mv_tblank"], copy_output=True,
        )

        gen_rows = []
        for gen_num, label, kind, ckpt_p in MILESTONES:
            if not ckpt_p.exists():
                print(f"Skipping missing {ckpt_p}", flush=True)
                continue
            tg = time.perf_counter()
            if kind == "q":
                wp_m, sp_m = _score_q_ckpt(ckpt_p, ctx, sub_mid, device)
                wp_l, sp_l = _score_q_ckpt(ckpt_p, ctx, sub_late, device)
            else:
                wp_m, sp_m = _score_as_ckpt(ckpt_p, ctx, sub_mid, as_mid, device)
                wp_l, sp_l = _score_as_ckpt(ckpt_p, ctx, sub_late, as_late, device)

            am, cm = _concept_alignment(wp_m, sub_mid["mv_eq"], R_mid, w_single, sub_mid["mv_pos_idx"], n_mid, valid_mid, mid_c_idx)
            al, cl = _concept_alignment(wp_l, sub_late["mv_eq"], R_late, w_single, sub_late["mv_pos_idx"], n_late, valid_late, late_c_idx)
            c_agree = {rnames[k]: v for k, v in {**am, **al}.items()}
            c_counts = {rnames[k]: v for k, v in {**cm, **cl}.items()}

            # Overall deployed-rule flip precision under this generation's WP
            patch_m = R_mid @ w_patch
            offs_m = _pos_offsets(sub_mid["mv_pos_idx"], n_mid)
            flips_ok = flips_tot = 0
            for i in range(n_mid):
                lo, hi = int(offs_m[i]), int(offs_m[i + 1])
                v = valid_mid[lo:hi]
                if not np.any(v): continue
                ih = int(np.argmax(np.where(v, sub_mid["mv_eq"][lo:hi], -1e9)))
                ic = int(np.argmax(np.where(v, sub_mid["mv_eq"][lo:hi] + patch_m[lo:hi], -1e9)))
                if ic != ih:
                    flips_tot += 1
                    if wp_m[lo + ic] > wp_m[lo + ih]:
                        flips_ok += 1

            row = {
                "gen": gen_num,
                "label": label,
                "overall_18rule_mid_flip_agree": round(flips_ok / max(flips_tot, 1), 4),
                "concept_agreement": c_agree,
                "elapsed_sec": round(time.perf_counter() - tg, 1),
            }
            gen_rows.append(row)
            print(
                f"  {label:16s} | all={row['overall_18rule_mid_flip_agree']*100:5.1f}% (n={flips_tot}) | "
                f"VC={c_agree['r01_pool_vc']*100:4.1f}% TW={c_agree['r04_tw_lanes']*100:4.1f}% "
                f"Hot={c_agree['r07_hotspots']*100:4.1f}% Priv={c_agree['r09_private_setup']*100:4.1f}% "
                f"LeadO={c_agree['r10_lead_openness']*100:4.1f}% PEG={c_agree['r15_peg_empty']*100:4.1f}% "
                f"EG={c_agree['r18_eg_stranding']*100:4.1f}% ({row['elapsed_sec']}s)",
                flush=True,
            )

    out = {
        "weights_source": "frozen_final_rules.json (16 deployed; r16 fallback from frozen_18_rules.json)",
        "overall_18rule_mid_flip_count": int(flips_tot),
        "concept_flip_counts": c_counts,
        "generations": gen_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "emergence_gen2_to_gen12.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    pareto_data = json.loads((args.out_dir / "step3_final_pareto.json").read_text(encoding="utf-8"))
    baseline_data = json.loads((args.out_dir / "step2_baseline.json").read_text(encoding="utf-8"))
    make_plots(args.out_dir, out, pareto_data, baseline_data)
    print(f"Generated plots -> {args.out_dir}/pareto_curve.png & concept_emergence_gen2_to_gen12.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
