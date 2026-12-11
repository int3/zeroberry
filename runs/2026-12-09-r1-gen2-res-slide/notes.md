# Rung 1 Gen 2 (Promoted) — Residual Spread + Huber beta=2.0 + Sliding Window (2.6M)

- **Hypothesis:** Bundling strictly outcome-only Rung 1 changes — rule-derived residual spread skip `(cur_lead + move_score)/100 + delta_head`, `spread_weight=1.0`, Huber `beta=2.0`, `hybrid` (`bag > 7` spread / endgame WP) ranking, and fresh-init training on the 2.6M sliding window (`gen0` 2M + `gen1_clean` 600k) — should improve over Gen 1 (`47.33%` vs HastyBot).
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games):**
  - **vs. Greedy:** **65.35% ± 0.56%** (`+35.57 ± 1.01` spread; Gen 1 was `64.69% / +34.46`).
  - **vs. Classic HastyBot:** **47.60% ± 0.56%** (`-6.27 ± 0.96` spread; Gen 1 was `47.33% / -7.28`).
  - **vs. Gen 1 (`vs_prev`):** **50.39% ± 0.55%**, **`+1.86 ± 0.92` spread** (`z ≈ 3.96`, ≈4σ spread gain over Gen 1; WR CI includes 50%).
  - **Behavior vs. HastyBot:** `exch=1.13%`, `bingo=15.24%`, `avg_tiles=4.35`, `score/turn=37.07`.
- **Diagnostics / Caveats:**
  - `g_wdl` (`0.039`) and `g_spread` (`0.010–0.060`) stayed well-balanced across 7,617 steps.
  - Because 6 levers changed together (residual skip, Huber `beta=2.0`, `spread_weight=1.0`, `hybrid` ranking, fresh init, and 2.6M data window), the `+1.86` pt gain vs Gen 1 is a bundled effect rather than isolated attribution.
