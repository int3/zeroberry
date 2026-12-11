# Rung 1 Gen 3 — Full 3.2M Sliding Window (`gen0 + gen1_clean + gen2_topk`)

- **Hypothesis:** Adding 600k Top-K=6 counterfactual Gen 2 self-play positions to the full diverse replay buffer (`3.2M` samples total, fresh init, residual spread skip, Huber `beta=2.0`, `spread_weight=1.0`, `hybrid` ranking, 3 epochs = `9,375` steps) should push beyond Gen 2 (`47.60%` vs HastyBot).
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games):**
  - **vs. Greedy:** `64.55% ± 0.56%` (`+34.17 ± 1.00` spread).
  - **vs. Classic HastyBot:** `47.23% ± 0.56%` (`-6.99 ± 0.96` spread).
  - **vs. Gen 2 (`vs_prev`):** `50.08% ± 0.54%` (`+0.60 ± 0.91` spread) — statistically tied with Gen 2.
  - **Behavior vs. HastyBot:** `exch=1.38%`, `bingo=15.29%`, `avg_tiles=4.37`, `score/turn=36.98`.
- **Interpretation:**
  - Gen 3 tied with Gen 2 head-to-head and remained slightly below Gen 2 on Hasty/Greedy confirm, marking a plateau around ~47.2–47.6% under this fixed 1.78M-param, 3-epoch outcome-only Rung 1 setup (not promoted; Gen 2 remains the best checkpoint).
  - Working hypothesis (untested within Rung 1): outcome-only `WDL + spread` supervision may have hit a diminishing-returns regime where board-defense signal is weak relative to ±100-pt terminal draw noise, motivating Rung 2's dense per-square spatial auxiliary heads on the same replay datasets.
