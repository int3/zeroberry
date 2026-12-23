# Rung 15 — Exact-Paired `v1.3` vs. Uncapped Macondo `bestbot-infer` (`VAL offset=80000`, `512` pairs)

## Setup
Exact seed-matched comparison against `r13-phase1a-v12-vs-bestbot-infer` (`VAL_SEED=100000, pair_offset=80000, pairs=512 = 1,024 games`, uncapped `MacondoZig v1.0.2 bestbot-infer`, `inferbudget=200`, `trunc=0`).

## Result (`runs/r15-val-v13-vs-bestbot-infer-80k/eval.json`, 13,535s on 4×H100)
- **`v1.3` raw (`512p = 1,024g`)**: **`WR = 51.86% ± 2.31%`** (`+1.57σ`, `83` 2–0 vs `62` 0–2), **`Spread = +1.48 ± 4.07`** (`+0.71σ`), `median_sp = +4.5`, **`close(<=10) = 63.2% (95g)`**, `bag0_lead = +2.6pt` (`WR|lead = 90.7%`, `WR|trail = 14.2%`).
- **Matched `v1.2` (`r13-phase1a-v12-vs-bestbot-infer`)**: `WR = 51.90% ± 2.43%`, `Spread = +1.70 ± 4.02`.
- **Exact Paired (`v1.3 − v1.2`, `512p`)**: `dWR = -0.05% ± 2.80%` (`z = -0.03`), `dSp = -0.22 ± 4.86`.
- **Latency:** `v1.3` **`p50 = 1,073 ms`**, `mean = 6,104 ms` vs Macondo **`p50 = 8,495 ms`** (`7.9×` faster median!), `mean = 9,920 ms` (`1.63×` faster mean!).
- **Combined with live disjoint `80512` slice (`288/512` done so far -> `800p = 1,600g`)**: **`WR = 52.62% ± 1.86%` (`z = +2.76`, `137` 2–0 vs `94` 0–2), `Spread = +3.33 ± 3.32`**.
