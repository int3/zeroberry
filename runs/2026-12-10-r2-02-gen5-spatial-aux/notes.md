# Rung 2b — Gen 5 Self-Play Follow-Up (+4 Spatial Aux Heads on 3.2M Balanced Mix)

- **Hypothesis:** Generating `350k` fresh Top-K self-play games (`700k` samples) from Rung 2a (`49.18%`) and training a matched `1.78M` + 4 spatial aux model (`5 epochs` + `EMA 0.998`) on a balanced `3.2M` buffer (`700k` Rung 2a + `1.5M` Gen 3 Top-K + `1.0M` Gen 0 anchor [31%]) might push Rung 2 higher via a new self-play generation.
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games; n=1):**
  - **vs. Classic HastyBot:** `49.22% ± 0.56%` (`[48.66%, 49.78%]`), spread `-2.80 ± 0.96` (`427.73` vs `430.54`).
  - **vs. Greedy:** `66.39% ± 0.56%`, spread `+38.28 ± 1.00` (`435.71` vs `397.43`).
  - **vs. Rung 2a (`vs_prev`, matched `hybrid` mode):** `49.74% ± 0.54%`, `-0.67 ± 0.88` spread — statistically tied with Rung 2a.
  - **Behavior vs. HastyBot:** `exch=1.30%`, `bingo=15.01%`, `score/turn=36.44`.
- **Key Finding (Self-Play Generation Stall):**
  - Gen 5 tied Rung 2a head-to-head (just as Gen 3 → Gen 4 stalled in Rung 1). Self-play data iterations have stopped adding strength beyond Gen 3 under 1-ply MC Q-learning; recent gains came from training/loss improvements (EMA + 5 epochs, residual spread, and Rung 2 spatial aux heads). Keeping Rung 2a (`-2.40` spread vs Hasty, clean 1-var provenance) as the promoted milestone checkpoint.
