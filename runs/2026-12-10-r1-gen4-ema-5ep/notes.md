# Rung 1 Gen 4 — Strict 1-Variable Data-Mix Comparison vs. Exp A1 (`84.4%` Neural, 5ep + EMA)

- **Hypothesis:** Keeping Exp A1's exact recipe (`1.78M` params, `3.2M` total samples, `5.0 epochs` = `15,625` steps, `EMA(0.998)`, `lr 6e-4 -> 1e-5`, `residual_spread`, `hybrid`) while shifting the data mix from `37.5%` neural / `62.5%` Gen 0 → **`84.4%` neural / `15.6%` Gen 0** (`1.5M gen3_topk + 600k gen2_topk + 600k gen1_clean + 500k gen0`) tests whether predominantly neural Top-K data beats the Greedy-heavy mix.
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games):**
  - **vs. Classic HastyBot:** `48.21% ± 0.56%` (`-5.95 ± 0.97` spread; `429.09` vs `435.03`).
  - **vs. Greedy:** `65.55% ± 0.56%` (`+36.39 ± 1.02` spread; `437.88` vs `401.49`).
  - **vs. Exp A1 (`vs_prev`, matched `hybrid` mode):** `49.83% ± 0.54%`, `-1.31 ± 0.90` spread (`z = -2.85σ`).
  - **Behavior vs. HastyBot:** `exch=1.15%`, `bingo=15.52%`, `avg_tiles=4.31`, `score/turn=36.95`.
- **Mechanism:** Under pure Monte Carlo outcome-only `Q(s, a)`, shrinking Gen 0 from `62.5%` to `15.6%` slightly reduced playing strength (`-1.31` spread vs Exp A1), consistent with our `gen3a` finding that wide bad-leave vs. good-leave action contrast from Gen 0 helps calibrate Q-values across the full legal move space. Serves as the exact controlled Rung 1 baseline for Rung 2a (`2026-12-10-r2-01-spatial-aux`) on the identical `3.2M` dataset.
