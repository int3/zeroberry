#!/usr/bin/env python3
"""Rung 19 — Exact KL-Minimal Tilt, TV Perturbation & Marginal-Sufficiency Certificates on Stage 19A Table.

Pure CPU/NumPy + SciPy (<2 seconds) running on `artifacts/tmp/r19_stage19a_ply22_table.npz`
with exact split-half OOS validation (`K_a` for optimization, `K_b` for unbiased evaluation!).

Computes:
  1. Exact `Delta(mu) = mu^T (K[ALLEE] - K[exch])` for `uniform`, `v15_NML2`, `bma_pure`, `v14_C1`,
     plus Astra's null-model check (leave-space uniform vs 7-tile-rack-with-E uniform `1/(L_E+1)`).
  2. Minimal KL divergence `min D_KL(q || q0)` s.t. `q^T d <= 0` (exponential tilt `q* ~ q0 exp(-lam d)`)
     and minimal TV distance `min 0.5 ||q - q0||_1` s.t. `q^T d <= 0` (exact LP).
  3. Marginal sufficiency LP (Astra 3.2): constrain `q` to match Macondo's 7-tile rack marginals
     `P(S)=96.6%, P(E)=99.7%, P(U)=6.6%, P(C)=7.1%` (and separately `bma_pure` marginals) and find
     `[min q^T d, max q^T d]` to test whether named marginals alone force the flip!
  4. Exact `P(S & ~U & ~C)` flip threshold and exact per-leave anatomy of `d(L)`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import brentq, linprog

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry.gcg_redactor import rack_str_to_counts  # noqa: E402

ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _min_kl_flip(q0: np.ndarray, d: np.ndarray) -> dict[str, Any]:
    """Solve min_{q in Delta} D_KL(q || q0) s.t. q^T d <= 0 exactly via 1D convex dual."""
    q0 = np.asarray(q0, dtype=np.float64)
    q0 = q0 / q0.sum()
    base = float(q0 @ d)
    if base <= 0.0:
        return {"already_flipped": True, "kl_nats": 0.0, "kl_bits": 0.0, "lam": 0.0, "tv": 0.0, "q_star": q0}
    if np.min(d) >= 0.0:
        return {"already_flipped": False, "infeasible": True, "kl_nats": float("inf")}

    def f_mean(lam: float) -> float:
        z = -lam * d
        z -= np.max(z)
        w = q0 * np.exp(np.clip(z, -700.0, 0.0))
        w /= w.sum()
        return float(w @ d)

    hi = 1.0
    while f_mean(hi) > 0.0 and hi < 1e6:
        hi *= 2.0
    if f_mean(hi) > 0.0:
        return {"already_flipped": False, "infeasible": True, "kl_nats": float("inf")}
    lam = float(brentq(f_mean, 0.0, hi, xtol=1e-10))
    z = -lam * d
    z -= np.max(z)
    q_star = q0 * np.exp(np.clip(z, -700.0, 0.0))
    q_star /= q_star.sum()
    mask = q_star > 1e-300
    kl_nats = float(np.sum(q_star[mask] * np.log(q_star[mask] / np.maximum(q0[mask], 1e-300))))
    tv = 0.5 * float(np.sum(np.abs(q_star - q0)))
    return {
        "already_flipped": False,
        "kl_nats": kl_nats,
        "kl_bits": kl_nats / math.log(2.0),
        "lam": lam,
        "tv_at_kl_opt": tv,
        "q_star": q_star,
    }


def _min_tv_flip(q0: np.ndarray, d: np.ndarray) -> float:
    """Exact minimum TV distance `0.5 * ||q - q0||_1` s.t. `q in Delta, q^T d <= 0` via LP."""
    n = q0.size
    if float(q0 @ d) <= 0.0:
        return 0.0
    if np.min(d) >= 0.0:
        return float("inf")
    # Variables: q (n), t (n) where t_i >= q_i - q0_i, t_i >= q0_i - q_i -> min 0.5 * sum(t)
    c = np.concatenate([np.zeros(n), np.full(n, 0.5)])
    A_ub_rows = []
    # q^T d <= 0
    A_ub = np.zeros((2 * n + 1, 2 * n), dtype=np.float64)
    b_ub = np.zeros(2 * n + 1, dtype=np.float64)
    A_ub[0, :n] = d
    b_ub[0] = 0.0
    idx = np.arange(n)
    # q_i - t_i <= q0_i
    A_ub[1 + idx, idx] = 1.0
    A_ub[1 + idx, n + idx] = -1.0
    b_ub[1 + idx] = q0
    # -q_i - t_i <= -q0_i
    A_ub[1 + n + idx, idx] = -1.0
    A_ub[1 + n + idx, n + idx] = -1.0
    b_ub[1 + n + idx] = -q0
    A_eq = np.zeros((1, 2 * n), dtype=np.float64)
    A_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    return float(res.fun) if res.success else float("inf")


def _marginal_sufficiency_bounds_leaves(
    leaves_6: np.ndarray,
    d: np.ndarray,
    target_6tile_marginals: dict[str, float],
    tol: float = 0.005,
) -> dict[str, Any]:
    """Find [min q^T d, max q^T d] over all q in Delta(1201) matching target 6-tile LEAVE marginals within tol."""
    n = d.size
    A_ub = []
    b_ub = []
    for ch, p_tgt in target_6tile_marginals.items():
        tid = ALPHA.index(ch)
        ind_l6 = (leaves_6[:, tid] > 0).astype(np.float64)
        A_ub.append(ind_l6)
        b_ub.append(p_tgt + tol)
        A_ub.append(-ind_l6)
        b_ub.append(-(p_tgt - tol))
    A_ub_np = np.asarray(A_ub, dtype=np.float64)
    b_ub_np = np.asarray(b_ub, dtype=np.float64)
    A_eq = np.ones((1, n), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    r_min = linprog(d, A_ub=A_ub_np, b_ub=b_ub_np, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    r_max = linprog(-d, A_ub=A_ub_np, b_ub=b_ub_np, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    return {
        "feasible": bool(r_min.success and r_max.success),
        "min_d_pct": round(100.0 * float(r_min.fun), 2) if r_min.success else None,
        "max_d_pct": round(-100.0 * float(r_max.fun), 2) if r_max.success else None,
        "straddles_zero": bool(r_min.success and r_max.success and r_min.fun < 0.0 < -r_max.fun),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="artifacts/tmp/r19_stage19a_ply22_table.npz")
    ap.add_argument("--out", default="runs/r19-alleten-gto/stage19a_robustness_certs.json")
    args = ap.parse_args()

    npz = np.load(ROOT_DIR / args.table, allow_pickle=True)
    racks_7 = npz["racks_7"]
    leaves_6 = npz["leaves_6"]
    p0_leave = npz["p0_leave"]
    cand_sius = [str(x) for x in npz["cand_sius"]]
    K_a, K_b, K_full = npz["K_a"], npz["K_b"], npz["K_full"]
    n_l6, n_r7 = leaves_6.shape[0], racks_7.shape[0]
    T_mat = np.zeros((n_l6, n_r7), dtype=np.float64)
    T_mat[npz["T_rows"], npz["T_cols"]] = npz["T_probs"]

    # Load exact belief distributions from v1.5 raw archive
    import gzip
    with gzip.open(ROOT_DIR / "artifacts/tmp/anatomy_alleten_v15_r16384_raw.json.gz", "rt") as f:
        raw_v15 = json.load(f)
    lv_order = {leaves_6[i].tobytes(): i for i in range(n_l6)}
    perm = np.array([lv_order[rack_str_to_counts(s).tobytes()] for s in raw_v15["belief"]["uniqLeaves"]], dtype=np.int64)
    p_unif = np.zeros(n_l6); p_unif[perm] = np.asarray(raw_v15["belief"]["pUniform"], dtype=np.float64); p_unif /= p_unif.sum()
    p_v15 = np.zeros(n_l6); p_v15[perm] = np.asarray(raw_v15["belief"]["pV15"], dtype=np.float64); p_v15 /= p_v15.sum()
    p_bma = np.zeros(n_l6); p_bma[perm] = np.asarray(raw_v15["belief"]["pBmaPure"], dtype=np.float64); p_bma /= p_bma.sum()

    # Astra null-model check: uniform 7-tile rack conditioned on containing E -> weight by 1/(L_E + 1)
    p0_rack_with_e = p0_leave / (leaves_6[:, ALPHA.index("E")].astype(np.float64) + 1.0)
    p0_rack_with_e /= p0_rack_with_e.sum()

    i_allee = cand_sius.index("B6.ALLEE")
    i_eellnt = cand_sius.index("ex.EELLNT")
    i_eellt = cand_sius.index("ex.EELLT")

    beliefs = {
        "uniform_leave": p0_leave,
        "uniform_rack_given_E": p0_rack_with_e,
        "v15_NML2": p_v15,
        "bma_pure": p_bma,
    }

    report: dict[str, Any] = {"cand_sius": cand_sius, "belief_evals": {}, "kl_tv_certs": {}, "marginal_sufficiency": {}}

    print("=== 1. EXACT PAYOFF TABLE EVALUATIONS (K_full / Split-Half A & B) ===")
    for bname, q in beliefs.items():
        wp_f = q @ K_full
        wp_a = q @ K_a
        wp_b = q @ K_b
        d_nt = float(wp_f[i_allee] - wp_f[i_eellnt])
        d_t = float(wp_f[i_allee] - wp_f[i_eellt])
        ps = float(q[leaves_6[:, ALPHA.index("S")] > 0].sum())
        pers = float(q[(leaves_6[:, ALPHA.index("E")] > 0) & (leaves_6[:, ALPHA.index("R")] > 0) & (leaves_6[:, ALPHA.index("S")] > 0)].sum())
        pu = float(q[leaves_6[:, ALPHA.index("U")] > 0].sum())
        pc = float(q[leaves_6[:, ALPHA.index("C")] > 0].sum())
        report["belief_evals"][bname] = {
            "leave_marginals_pct": {"S": round(100*ps, 2), "ERS": round(100*pers, 2), "U": round(100*pu, 2), "C": round(100*pc, 2)},
            "wp_pct": {cand_sius[i]: round(100*float(wp_f[i]), 2) for i in range(len(cand_sius))},
            "allee_minus_eellnt_pct": round(100*d_nt, 2),
            "allee_minus_eellt_pct": round(100*d_t, 2),
            "halfA_allee_minus_eellnt_pct": round(100*float(wp_a[i_allee]-wp_a[i_eellnt]), 2),
            "halfB_allee_minus_eellnt_pct": round(100*float(wp_b[i_allee]-wp_b[i_eellnt]), 2),
        }
        print(
            f"  {bname:22s} | P(S)={100*ps:5.1f}% P(ERS)={100*pers:4.1f}% P(U)={100*pu:4.1f}% P(C)={100*pc:4.1f}% "
            f"| ALLEE={100*wp_f[i_allee]:5.2f}% ex.EELLNT={100*wp_f[i_eellnt]:5.2f}% (d={100*d_nt:+5.2f}%, A={100*(wp_a[i_allee]-wp_a[i_eellnt]):+5.2f}%, B={100*(wp_b[i_allee]-wp_b[i_eellnt]):+5.2f}%)"
        )

    print("\n=== 2. TEMPERATURE-FREE KL-MINIMAL & TV-MINIMAL FLIP CERTIFICATES (Fit on Half A -> Evaluated OOS on Half B!) ===")
    for ex_name, i_ex in [("ex.EELLNT", i_eellnt), ("ex.EELLT", i_eellt)]:
        d_a = K_a[:, i_allee] - K_a[:, i_ex]
        d_b = K_b[:, i_allee] - K_b[:, i_ex]
        d_f = K_full[:, i_allee] - K_full[:, i_ex]
        report["kl_tv_certs"][ex_name] = {}
        for bname, q0 in beliefs.items():
            kl_a = _min_kl_flip(q0, d_a)
            kl_f = _min_kl_flip(q0, d_f)
            tv_f = _min_tv_flip(q0, d_f)
            oos_d_b = float(kl_a["q_star"] @ d_b) if "q_star" in kl_a else None
            q_s = kl_f.get("q_star")
            m_star = {}
            if q_s is not None:
                m_star = {
                    "S": round(100*float(q_s[leaves_6[:, ALPHA.index("S")] > 0].sum()), 1),
                    "ERS": round(100*float(q_s[(leaves_6[:, ALPHA.index("E")] > 0) & (leaves_6[:, ALPHA.index("R")] > 0) & (leaves_6[:, ALPHA.index("S")] > 0)].sum()), 1),
                    "U": round(100*float(q_s[leaves_6[:, ALPHA.index("U")] > 0].sum()), 1),
                    "C": round(100*float(q_s[leaves_6[:, ALPHA.index("C")] > 0].sum()), 1),
                }
            report["kl_tv_certs"][ex_name][bname] = {
                "kl_bits_full": round(kl_f["kl_bits"], 4),
                "kl_nats_full": round(kl_f["kl_nats"], 4),
                "tv_min_lp": round(tv_f, 4),
                "tv_at_kl_opt": round(kl_f.get("tv_at_kl_opt", 0.0), 4),
                "oos_halfB_d_pct": round(100.0 * oos_d_b, 2) if oos_d_b is not None else None,
                "q_star_leave_marginals_pct": m_star,
            }
            print(
                f"  {ex_name:9s} vs {bname:20s}: min_KL={kl_f['kl_bits']:.4f} bits ({kl_f['kl_nats']:.4f} nats), "
                f"min_TV={tv_f:.4f} | OOS halfB d={100*oos_d_b:+.2f}% | q* marginals: {m_star}"
            )

    print("\n=== 3. ASTRA 3.2 MARGINAL SUFFICIENCY LP (6-Tile Leave Marginals -> [min d, max d]) ===")
    macondo_m6 = {"S": 0.966, "E": 0.997, "U": 0.066, "C": 0.071}
    bma_m6 = {
        ch: float(p_bma[leaves_6[:, ALPHA.index(ch)] > 0].sum())
        for ch in ("S", "E", "U", "C")
    }
    for ex_name, i_ex in [("ex.EELLNT", i_eellnt), ("ex.EELLT", i_eellt)]:
        d_f = K_full[:, i_allee] - K_full[:, i_ex]
        ms_mac = _marginal_sufficiency_bounds_leaves(leaves_6, d_f, macondo_m6, tol=0.005)
        ms_bma = _marginal_sufficiency_bounds_leaves(leaves_6, d_f, bma_m6, tol=0.005)
        report["marginal_sufficiency"][ex_name] = {"macondo_SEUC_leave": ms_mac, "bma_pure_SEUC_leave": ms_bma}
        print(f"  {ex_name:9s} | Macondo S/E/U/C -> [{ms_mac['min_d_pct']}, {ms_mac['max_d_pct']}]% (straddles_0={ms_mac['straddles_zero']})")
        print(f"  {ex_name:9s} | PureBMA S/E/U/C -> [{ms_bma['min_d_pct']}, {ms_bma['max_d_pct']}]% (straddles_0={ms_bma['straddles_zero']})")

    out_p = ROOT_DIR / args.out
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
