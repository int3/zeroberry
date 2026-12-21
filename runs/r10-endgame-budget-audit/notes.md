# Rung 10 Pillar 1: Legacy Endgame Wall-Clock Audit & `MovegenBudget` Calibration

- **Hypothesis:** `late_eg_solve` (`10/30 ms`) and `bag 0/1/2` wall-clock timers cap out frequently on H100, creating hardware-dependent search behavior and $\tau(b)$ drift; calibrating deterministic MAGPIE `MovegenBudget` values from `F⁻¹(p_legacy)` will match exactness with `0.00%` `d<1` aborts and `wdl_err <= legacy`.
- **Result (`96` real `v1.1` `TRAIN` games, `seed 1_200_000..1_200_095`):**
  - `late_eg_solve` (`10/30 ms`, `542,527` calls): `50.1%` exact (`49.9%` cap hit), `mg` mean `3,696` / p50 `3,571` / p95 `9,027`. `B = 8,000` (`F⁻¹ = 8,331`) achieved `50.1%` exact, `0.00%` `d<1`, `wdl_err 0.96% < 1.44%`.
  - `bag == 1` (`30/100 ms`, `8,694` calls): `57.7%` exact → `B = 32,000` (`57.4%` exact, `0.00%` `d<1`, `sp_mae 2.66 < 2.81`).
  - `bag == 2` (`50/150 ms`, `16,617` calls): `64.3%` exact → `B = 32,000` (`64.6%` exact, `65.8 ms < 72.9 ms`).
  - Root `bag == 0` (`1000/3000 ms`, `273` calls): `83.2%` exact → `B = 256,000` (`83.5%` exact, `0.0%` move disagree, `202 ms` vs. `421 ms`, `2.1×` faster).
- **Root cause & fixes:** Fixed upstream MAGPIE bug where `endgame_solve_inline` never set `solver->movegen_budget`, exposed `proved_exact` (`is_exact`), and verified `99.6–100.0%` prefix property + bit-identical `4t == 1t` determinism.
