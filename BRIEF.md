# Zeroberry Active Brief — Rung 10 In Progress (`MovegenBudget`, Continuous $\tau(b)$, & Loose Ends)

> **Status:** **`Zeroberry v1.1` (`R8-Champ-Z4a`, published at `int3/zeroberry@v1.1`, native Apple M4 Mac Mini `13.7 s` mean / `10.0 s` p50) has unambiguously beaten truly uncapped `MacondoZig v1.0.2 bestbot-infer` at BOTH `inferbudget=200` and `inferbudget=1000` on pre-registered untouched `TEST_SEED = 42` slices (`4,096` pairs = `8,192` games each, `0` truncations):**
>
> - **vs. `bestbot-infer (inferbudget=1000)` (`offset 50000`, `trunc=0/68,526`, `mean_sims=660.8`, `mean_bits=1.509`):** **`51.32% ± 0.83%` (`+3.11σ`, `p = 0.001875`, `+9.2 [+3.4, +15.0]` Elo)**, Spread **`+1.59 ± 1.39 pts` (`+2.24σ`)**, `8.02 s / 3.21 s` vs. Macondo `37.48 s / 22.87 s` on 8×H100 (`runs/r9-test-z4a-vs-bestbot-infer1000/`).
> - **vs. `bestbot-infer (inferbudget=200)` (`offset 35000`, `trunc=0/68,453`):** **`51.57% ± 0.81%` (`+3.78σ`, `p = 0.000158`, `+10.9` Elo)**, Spread **`+1.66 ± 1.42 pts` (`+2.30σ`)** (`runs/r8-test-z4a-vs-bestbot-infer/`).
>
> **Reports:** [notes/rung9-report.md](notes/rung9-report.md) | [notes/rung8-report.md](notes/rung8-report.md) | [notes/rung7-report.md](notes/rung7-report.md) | [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md) | [notes/README.md](notes/README.md)

---

## Active Rung 10 Plan

1. **Deterministic Endgame `MovegenBudget`:** Measure wall-clock cap-hit rates and `movegen_budget_get_spent` distributions across `late_eg_solve` and `bag 0/1/2` on H100; expose MAGPIE's `MovegenBudget` in `csrc/magpie_rl.c` and switch endgame solving off wall-clock timers so rollouts and $\tau(b)$ are 100% hardware-invariant.
2. **Definitive Continuous $\tau(b)$ Study ([notes/tau-modeling-audit.md](notes/tau-modeling-audit.md)):** Collect game-clustered split-half diagnostics under deterministic `movebudget`, compare 4-bucket vs. continuous functional forms via game-grouped K-fold CV and paired VAL H2H.
3. **High-EV Strength / Speed / Loose Ends:** Guided by Fable + Astra 6.3 (e.g., H2H of neutral `r9-vleaf-V001-opp1` vs. `r8-cached-vleaf-10L` and any clean high-EV wins).
