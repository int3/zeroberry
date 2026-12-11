# Rung 1 Milestone — Held-Out Test Evaluation (`TEST_SEED=42`, 10,000 pairs)

- **Checkpoint Evaluated:** `artifacts/checkpoints/2026-12-09-r1-gen2-res-slide/ckpt_best.pt` (selected strictly on `VAL_SEED=100_000` 10,000-pair Validation Confirm; never tuned on test).
- **Config:** 1.78M-param zero-prior Pre-LN Transformer (`d_model=192, n_heads=6, n_layers=4, d_ff=576`), trained strictly on outcome-only `WDL + spread` over 2.6M positions (`gen0` + `gen1_clean`). Uses rule-derived residual skip `(cur_lead + move_score)/100` (inductive bias anchoring spread at immediate greedy score) and `hybrid` (`bag > 7` spread / endgame WP) ranking.
- **Held-Out Test Results (`TEST_SEED=42`, 10,000 pairs = 20,000 games per opponent):**
  - **vs. Classic HastyBot:** **47.86% ± 0.56%** (`[47.30%, 48.42%]`), spread **-6.26 ± 0.96** (`427.47` vs `433.73`) — **+14.66 pp / +35.06 pts** over Rung 0 pure Greedy (`33.20% ± 0.56%`, `-41.32 ± 1.03`) on the exact same 10,000 paired seeds.
  - **vs. Greedy:** **64.33% ± 0.56%** (`[63.77%, 64.89%]`), spread **+34.74 ± 1.01** (`435.20` vs `400.45`).
  - **Behavior vs. HastyBot:** `exch=1.17%`, `bingo=15.27%`, `pass=0.03%`, `tiles/turn=4.36`, `score/turn=37.07`.
- **Generalization:** vs-Hasty WR (`47.86%`) is consistent with `VAL_SEED` confirm (`47.60%`, ~0.65σ); vs-Greedy (`64.33%`) shows ~1.0 pp (~2.5σ) drop vs val (`65.35%`), consistent with mild selection optimism across ~5 validation variants. (Note: `VAL_SCREEN` 2k pairs is a prefix of `VAL_CONFIRM` 10k pairs under `VAL_SEED`; `TEST_SEED=42` is fully disjoint.)
