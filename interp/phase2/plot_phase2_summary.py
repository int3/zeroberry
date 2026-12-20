#!/usr/bin/env python3
"""Generate publication-grade Phase 2 summary plots and exact paired-seed bootstrap contrasts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("runs/interp-phase2")
TMP_DIR = Path("artifacts/tmp/interp-phase2")


def _paired_diff_boot(p0_a: np.ndarray, p1_a: np.ndarray, p0_b: np.ndarray, p1_b: np.ndarray, n_boot: int = 5000, seed: int = 2026) -> dict[str, float]:
    """Exact paired-seed bootstrap of Arm A minus Arm B (each array [N, 2] game scores vs Hasty)."""
    sp_a = (p0_a - p1_a).astype(np.float64)
    sp_b = (p0_b - p1_b).astype(np.float64)
    w_a = np.where(sp_a > 0, 1.0, np.where(sp_a == 0, 0.5, 0.0)).mean(axis=1)
    w_b = np.where(sp_b > 0, 1.0, np.where(sp_b == 0, 0.5, 0.0)).mean(axis=1)
    s_a = sp_a.mean(axis=1)
    s_b = sp_b.mean(axis=1)

    dw = (w_a - w_b) * 100.0
    ds = s_a - s_b
    n = len(dw)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bw = dw[idx].mean(axis=1)
    bs = ds[idx].mean(axis=1)
    return {
        "d_wr_pp": round(float(dw.mean()), 2),
        "d_wr_ci95": [round(float(np.percentile(bw, 2.5)), 2), round(float(np.percentile(bw, 97.5)), 2)],
        "d_sp_pts": round(float(ds.mean()), 2),
        "d_sp_ci95": [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
    }


def main() -> int:
    s2b = json.loads((OUT_DIR / "stage2b_verify_survivors.json").read_text())
    s2d = json.loads((OUT_DIR / "stage2d_active_leave_dispersion.json").read_text())
    s3c = json.loads((OUT_DIR / "stage3c_val1000p.json").read_text())
    s3d = json.loads((OUT_DIR / "stage3d_cyborg19_20.json").read_text())
    s3e = json.loads((OUT_DIR / "stage3e_bin3_replication.json").read_text())
    s3f = json.loads((OUT_DIR / "stage3f_substitution_audit.json").read_text())

    # Exact paired-seed contrasts inside Stage 3C (matched 1,000 VAL pairs!)
    npz3c = np.load(TMP_DIR / "stage3c_val1000p_pairs.npz")
    paired_contrasts = {}
    for arm in ("S1_2ply_sp", "S1_2ply_wp", "S2_4ply_sp", "S3_4ply_wp"):
        paired_contrasts[f"Z_minus_{arm}"] = _paired_diff_boot(
            npz3c["Z_as_tta_p0"], npz3c["Z_as_tta_p1"],
            npz3c[f"{arm}_p0"], npz3c[f"{arm}_p1"],
        )
    paired_contrasts["S1_wp_minus_S1_sp"] = _paired_diff_boot(
        npz3c["S1_2ply_wp_p0"], npz3c["S1_2ply_wp_p1"],
        npz3c["S1_2ply_sp_p0"], npz3c["S1_2ply_sp_p1"],
    )
    paired_contrasts["S3_wp_minus_S2_sp"] = _paired_diff_boot(
        npz3c["S3_4ply_wp_p0"], npz3c["S3_4ply_wp_p1"],
        npz3c["S2_4ply_sp_p0"], npz3c["S2_4ply_sp_p1"],
    )
    paired_contrasts["S2_sp_minus_S1_sp"] = _paired_diff_boot(
        npz3c["S2_4ply_sp_p0"], npz3c["S2_4ply_sp_p1"],
        npz3c["S1_2ply_sp_p0"], npz3c["S1_2ply_sp_p1"],
    )
    (OUT_DIR / "stage3c_paired_contrasts.json").write_text(json.dumps(paired_contrasts, indent=2) + "\n")
    print("Paired 1,000-pair Stage 3C contrasts:", json.dumps(paired_contrasts, indent=2))

    # =========================================================================
    # FIGURE 1: Two-Ledger VAL Win Rate & Spread vs Classic HastyBot
    # =========================================================================
    c18 = s2b["arenas_val2000p"]["C16+a02+a01b vs HastyBot"]
    c19 = s3d["arenas_val_seed100k"]["C19_vs_Hasty_4000p"]
    c20 = s3d["arenas_val_seed100k"]["C20_vs_Hasty_2000p"]
    a3c = s3c["arms"]

    labels = [
        "HastyBot\n(baseline)",
        "Cyborg-16\n(Phase 1, 4kp)",
        "Cyborg-18\n(+a02+a01b, 2kp)",
        "Cyborg-19\n(+r19 dup, 4kp)",
        "Cyborg-20\n(+r20 blk, 2kp)",
        "Pure-C 2-ply\n(spread, 1kp)",
        "Pure-C 4-ply\n(spread, 1kp)",
        "Pure-C 2-ply\n(+Gauss WP, 1kp)",
        "Pure-C 4-ply\n(+Gauss WP, 1kp)",
        "ZeroBerry v1.0\nAS-a+TTA (1kp)",
    ]
    wrs = [
        50.0, 52.06,
        c18["win_rate"] * 100, c19["win_rate"] * 100, c20["win_rate"] * 100,
        a3c["S1_2ply_sp"]["win_rate"] * 100, a3c["S2_4ply_sp"]["win_rate"] * 100,
        a3c["S1_2ply_wp"]["win_rate"] * 100, a3c["S3_4ply_wp"]["win_rate"] * 100,
        a3c["Z_as_tta"]["win_rate"] * 100,
    ]
    wr_cis = [
        0.0, 0.87,
        c18["ci95"] * 100, c19["ci95"] * 100, c20["ci95"] * 100,
        a3c["S1_2ply_sp"]["ci95"] * 100, a3c["S2_4ply_sp"]["ci95"] * 100,
        a3c["S1_2ply_wp"]["ci95"] * 100, a3c["S3_4ply_wp"]["ci95"] * 100,
        a3c["Z_as_tta"]["ci95"] * 100,
    ]
    sps = [
        0.0, 5.25,
        c18["mean_spread"], c19["mean_spread"], c20["mean_spread"],
        a3c["S1_2ply_sp"]["mean_spread"], a3c["S2_4ply_sp"]["mean_spread"],
        a3c["S1_2ply_wp"]["mean_spread"], a3c["S3_4ply_wp"]["mean_spread"],
        a3c["Z_as_tta"]["mean_spread"],
    ]
    sp_cis = [
        0.0, 1.49,
        c18["spread_ci95"], c19["spread_ci95"], c20["spread_ci95"],
        a3c["S1_2ply_sp"]["spread_ci95"], a3c["S2_4ply_sp"]["spread_ci95"],
        a3c["S1_2ply_wp"]["spread_ci95"], a3c["S3_4ply_wp"]["spread_ci95"],
        a3c["Z_as_tta"]["spread_ci95"],
    ]
    colors = (
        ["#888888"]
        + ["#2b7bba"] * 4
        + ["#e07a24"] * 4
        + ["#2ca02c"]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=160)
    y = np.arange(len(labels))
    ax1.barh(y, [w - 50.0 for w in wrs], left=50.0, xerr=wr_cis, color=colors, alpha=0.88, capsize=3, height=0.68)
    ax1.axvline(50.0, color="#444444", lw=1.0)
    ax1.axvline(58.27, color="#2ca02c", ls="--", lw=1.2, alpha=0.75, label="v1.0 10k-pair TEST ref (58.27%)")
    ax1.axhline(4.5, color="#bbbbbb", ls=":", lw=1.0)
    ax1.set_yticks(y); ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(49.0, 62.5)
    ax1.set_xlabel("Paired VAL Win Rate vs Classic HastyBot (%)", fontsize=10)
    ax1.set_title("Ledger 1 (Compact Rules) vs Ledger 2 (Pure-C Lookahead)", fontsize=11, fontweight="bold")
    for yi, w, ci in zip(y, wrs, wr_cis):
        if yi > 0:
            ax1.text(w + ci + 0.18, yi, f"{w:.2f}%", va="center", fontsize=8)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y, sps, xerr=sp_cis, color=colors, alpha=0.88, capsize=3, height=0.68)
    ax2.axvline(0.0, color="#444444", lw=1.0)
    ax2.axvline(13.48, color="#2ca02c", ls="--", lw=1.2, alpha=0.75, label="v1.0 10k-pair TEST ref (+13.48)")
    ax2.axhline(4.5, color="#bbbbbb", ls=":", lw=1.0)
    ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(-1.0, 17.5)
    ax2.set_xlabel("Mean Paired Spread vs Classic HastyBot (pts)", fontsize=10)
    ax2.set_title("Spread Recovery (Pure-C 4-ply = 72.8% of Matched ZB)", fontsize=11, fontweight="bold")
    for yi, s, ci in zip(y, sps, sp_cis):
        if yi > 0:
            ax2.text(s + ci + 0.2, yi, f"{s:+.2f}", va="center", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("ZeroBerry v1.0 Phase 2 — Two-Ledger VAL Win-Delta Accounting (Strictly VAL_SEED=100k)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p1 = OUT_DIR / "phase2_two_ledger_win_delta.png"
    fig.savefig(p1)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Mechanistic & Alien Audit (Stage 2D, Stage 3E, Stage 3F)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160)

    # Panel A: Stage 2D Counterfactual Partner-Swap (S-hook boards)
    ax = axes[0]
    cc = s2d["counterfactual_partner_swap"]["causal_contrasts"]
    k_a = [
        ("Total ΔV\n{S,T} - {M,T}", cc["total_dv_gain_leave_ST_minus_leave_MT"]["mean"], 1.96 * cc["total_dv_gain_leave_ST_minus_leave_MT"]["se"], "#2ca02c"),
        ("Bystander T\n{S,T} - {M,T}", cc["bystander_T_shift_when_S_added_ST_minus_MT"]["mean"], 1.96 * cc["bystander_T_shift_when_S_added_ST_minus_MT"]["se"], "#d62728"),
        ("S slot active\nvs inactive", cc["S_slot_shift_when_S_active_ST_minus_inactive_MT"]["mean"], 1.96 * cc["S_slot_shift_when_S_active_ST_minus_inactive_MT"]["se"], "#ff7f0e"),
        ("Within-leave\nS - T in {S,T}", cc["within_leave_S_minus_T_in_leave_ST"]["mean"], 1.96 * cc["within_leave_S_minus_T_in_leave_ST"]["se"], "#1f77b4"),
    ]
    x_a = np.arange(len(k_a))
    ax.bar(x_a, [v[1] for v in k_a], yerr=[v[2] for v in k_a], color=[v[3] for v in k_a], alpha=0.88, capsize=4, width=0.58)
    ax.axhline(0.0, color="#444", lw=0.9)
    ax.set_xticks(x_a); ax.set_xticklabels([v[0] for v in k_a], fontsize=8)
    ax.set_ylabel("L10 Value Shift (pts, 95% CI)", fontsize=9)
    ax.set_title("A. Active-Leave Broadcasting Catch\n(Stage 2D, n=82 S-hook boards)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Stage 3E Bin-3 Fresh 128w Replication
    ax = axes[1]
    c3e_all = s3e["contrasts"]["all_bin3"]
    c3e_nb = s3e["contrasts"]["no_blank_on_rack"]
    items_b = [
        ("Stage 3A\nG_own (32w sel)", 4.90, 2.23, "#9467bd"),
        ("Fresh 128w\nG_own (all 66)", c3e_all["G_own_primary"]["mean"], 1.96 * c3e_all["G_own_primary"]["se"], "#1f77b4"),
        ("Fresh 128w\nG_own (54 no-?)", c3e_nb["G_own_primary"]["mean"], 1.96 * c3e_nb["G_own_primary"]["se"], "#17becf"),
        ("Fresh 128w\nC2: QQ-HQ (66)", c3e_all["C2_QQ_minus_HQ"]["mean"], 1.96 * c3e_all["C2_QQ_minus_HQ"]["se"], "#d62728"),
        ("Fresh 128w\nH/H truth (66)", c3e_all["fresh_HH_rlex_dir"]["mean"], 1.96 * c3e_all["fresh_HH_rlex_dir"]["se"], "#2ca02c"),
    ]
    x_b = np.arange(len(items_b))
    ax.bar(x_b, [v[1] for v in items_b], yerr=[v[2] for v in items_b], color=[v[3] for v in items_b], alpha=0.88, capsize=4, width=0.58)
    ax.axhline(0.0, color="#444", lw=0.9)
    ax.axhline(2.0, color="#888", ls="--", lw=1.0, label="Pre-reg meaningful (+2.0 pts)")
    ax.set_xticks(x_b); ax.set_xticklabels([v[0] for v in items_b], fontsize=7.5)
    ax.set_ylabel("Signed Spread Advantage (pts, 95% CI)", fontsize=9)
    ax.set_title("B. Bin-3 Alien Replication\n(Stage 3E, 66 pos x 128 fresh worlds)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Stage 3F Decision-Level Pure-C Substitution Partition (C8Z_sp)
    ax = axes[2]
    part = s3f["part_b_substitution_audit"]["pure_c_arms"]["C8Z_sp"]["partition"]
    bnames = ["Z=C!=H", "All_diff", "Z!=H_C=H", "C!=H_Z=H"]
    blabels = ["Z=C!=H\n(shared)", "All diff\n(both!=H)", "Z!=H, C=H\n(ZB only)", "C!=H, Z=H\n(PureC only)"]
    z_vals = [part[b]["total_z_wp_contrib_pp"] for b in bnames]
    c_vals = [part[b]["total_c_wp_contrib_pp"] for b in bnames]
    x_c = np.arange(len(bnames))
    w = 0.35
    ax.bar(x_c - w / 2, z_vals, width=w, color="#2ca02c", alpha=0.88, label="ZeroBerry (Z - H)")
    ax.bar(x_c + w / 2, c_vals, width=w, color="#e07a24", alpha=0.88, label="Pure-C 4-ply (C8Z - H)")
    ax.axhline(0.0, color="#444", lw=0.9)
    ax.set_xticks(x_c); ax.set_xticklabels(blabels, fontsize=8)
    ax.set_ylabel("Aggregate Indep. H/H WP Contrib (pp/turn)", fontsize=8.5)
    n_aud = s3f["part_b_substitution_audit"]["n_audit_ok"]
    ax.set_title(f"C. Pure-C Substitution Audit\n(Stage 3F, n={n_aud} VAL positions)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p2 = OUT_DIR / "phase2_mechanisms_and_alien_audit.png"
    fig.savefig(p2)
    plt.close(fig)
    print(f"Saved plots -> {p1} & {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
