# Rung 2 Milestone — Held-Out Test Evaluation (`TEST_SEED=42`, 10,000 pairs)

- **Checkpoint Evaluated:** `artifacts/checkpoints/2026-12-10-r2-01-spatial-aux/ckpt_best.pt` (promoted Rung 2a checkpoint, selected on `VAL_SEED=100_000` 10k-pair confirm; never tuned on test).
- **Config:** `1.78M`-param zero-prior Pre-LN Transformer + 4 per-square spatial auxiliary heads (`my_placed`, `opp_reply`, `my_placed|win`, `opp_reply|opp_win`, auto gradient-norm balanced), `5.0 epochs` + `EMA(0.998)`, residual spread skip, `hybrid` (`bag > 7` spread / endgame WP) ranking.
- **Held-Out Test Results (`TEST_SEED=42`, 10,000 pairs = 20,000 games per opponent):**
  - **vs. Classic HastyBot:** **49.40% ± 0.56%** (`[48.84%, 49.97%]`), spread **-1.34 ± 0.96** (`428.72` vs `430.07`).
    - Still **statistically below HastyBot** (`CI [48.84%, 49.97%]`; spread ~`2.7σ` below zero), closing within `0.60 pp` / `1.34 pts`.
    - **+16.20 pp / +39.98 pts** above Rung 0 pure Greedy's baseline vs. HastyBot (`33.20% / -41.32`) on the exact same 10,000 paired seeds.
    - **+1.54 pp (~3.8σ unpaired) / +4.92 pts** above our Rung 1 milestone (`47.86% / -6.26`) on the exact same 10,000 paired seeds (HastyBot mean score dropped `433.73 -> 430.07`, own score rose `427.47 -> 428.72`).
  - **vs. Greedy:** **66.32% ± 0.57%** (`[65.75%, 66.88%]`), spread **+39.16 ± 1.02** (`436.96` vs `397.79`).
  - **Behavior vs. HastyBot:** `exch=1.53%`, `bingo=15.35%`, `pass=0.05%`, `tiles/turn=4.30`, `score/turn=36.55`.
- **Generalization:** Consistent with `VAL_SEED` confirm (`49.18% / -2.40` vs Hasty, `66.21% / +38.59` vs Greedy) within eval noise.
