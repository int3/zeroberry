# Rung 10 Combined Paired `VAL` H2H: Deterministic `MovegenBudget` + Adaptive-`k_min` BnB vs. `v1.1` Legacy Timers

- **Hypothesis:** Replacing all 4 wall-clock endgame timers with deterministic `MovegenBudget` (`late_eg=8k`, `bag1=32k`, `bag2=32k`, `root bag0=256k`), true `is_exact`, `first_win` proven-loss guard, and exact adaptive-`k_min` `bag == 1/2` Branch-and-Bound is strength-neutral vs. `v1.1` legacy wall-clock timers.
- **Result (`VAL_SEED=100_000`, `1,024` pairs = `2,048` games, `--peg-prefix-bag 14`, `6,957.5 s`):**
  - **Win Rate:** `49.88% ± 0.44%` (`z = -0.55`)
  - **Spread:** `-0.04 ± 0.48 pts` (`z = -0.16`), `bag0_mean_lead = -0.07 pts` (`50.37%`)
  - **Latency (`bag <= 14`):** `p50 461 ms / mean 14,637 ms` vs. `p50 456 ms / mean 13,939 ms` (`~+1.5%` full-game).
- **Verdict:** Confirmed strength-neutral within `±0.44%` WR / `±0.48 pt` spread while guaranteeing 100% hardware-invariant endgame solving across H100 and Apple Silicon. Promoted as Rung 10 defaults.
