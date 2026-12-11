# Rung 1 Gen 2a (Diagnostic Ablation) — Full-Support Boltzmann Self-Play (`temp=0.025`)

- **Hypothesis:** Warm-start from Gen 1 on 600k positions from 300k Gen 1 self-play games generated with full-support Boltzmann (`temp=0.025`, `eps=0.03`, `exch_boost=0.35`, `open=1`).
- **Result (Validation Screen, `VAL_SEED=100_000`, 2,000 pairs = 4,000 games):**
  - **vs. HastyBot:** `47.55% ± 1.25%` (`-11.25 ± 2.20` spread) — flat WR, `-4.0 pt` spread regression vs Gen 1 (`-7.28`).
  - **vs. Greedy:** `64.19% ± 1.28%` (`+31.67 ± 2.31` spread) — slight regression vs Gen 1 (`64.69%`, `+34.46`).
  - **vs. Gen 1 (`vs_prev`):** `49.81% ± 1.23%` (`-3.04 ± 2.11` spread).
  - **Behavior vs. HastyBot:** `exch=2.11%` (up from `0.84%`), `bingo=15.56%`.
- **Diagnosed Cause (Tail-Entropy Dilution):**
  - In crossword (`~600–2,000` legal moves/turn), full-support Boltzmann with `T=0.025` lets 500 mediocre moves (`-0.07` WP each, weight `0.06 × 500 = 30`) overwhelm the top move (`weight 1.0`).
  - Consequently Gen 1 self-play games degraded to `mean_score = 338.1`, `bingo = 5.67%`, `exch = 11.11%`, `37 turns/game` (vs `428` pts, `15.2%` bingo, `24 turns/game` on-policy). Training on weak noisy trajectories stalled policy improvement.
- **Fix:** Added GPU-side `--wp-margin` filter to `NeuralQPolicy` restricting Boltzmann support to moves within `wp_margin` of the per-env best win probability, preserving strong on-policy play (~420+ pts) while exploring near-optimal strategic tradeoffs. Rejected `gen2a`; proceeding with margin-filtered `gen1_clean` self-play.
