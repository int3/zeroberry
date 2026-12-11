# Rung 1 Gen 1 — Zero-Prior Q(s, a) Transformer on Gen 0 Greedy+Exploration

- **Hypothesis:** Training a compact 1.78M-param Pre-LN Transformer + CSR all-moves `Q(s, a)` head with strictly outcome-only supervision (`WDL + 0.25 * SmoothL1(spread)`) on 2M positions from 1M Gen 0 Greedy+exploration games (`eps=0.08`, `exch_boost=0.25`, `open=2`) should surpass pure Greedy (`33.20%` vs HastyBot) by learning leave value and board/bingo geometry from terminal outcomes alone.
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games):**
  - **vs. Greedy:** **64.69% ± 0.56%** (`+34.46 ± 1.00` spread; `435.98` vs `401.51`).
  - **vs. Classic HastyBot:** **47.33% ± 0.56%** (`-7.28 ± 0.98` spread; `427.84` vs `435.13`) — a **+14.13 pp / +34.04 pt** leap over Gen 0 Greedy in a single generation.
  - **Behavior vs. HastyBot:** `bingo_rate = 15.19%` (2× Gen 0's `7.58%`), `exchange_rate = 0.84%`, `pass_rate = 0.04%`, `avg_tiles_played = 4.24`, `avg_move_score = 36.66`.
- **Diagnostics / Mechanism:**
  - Monotonic climb on `VAL_SEED` screen (`41.35% -> 44.85% -> 45.85% -> 47.05%`), no overfitting across 3 epochs (`5,859` steps, `3.9 steps/s`, `26 min` train).
  - Per-head grad norms stayed well-balanced (`g_wdl ≈ 0.054`, `g_spread ≈ 0.018`, ~3:1 ratio).
  - Exchange rate (`0.84%`) is conservative as expected: Gen 0 only observed random exchanges during greedy play, biasing initial exchange Q-values downward. Gen 1 Boltzmann+epsilon self-play should sharpen exchange and leave calibration for Gen 2.
