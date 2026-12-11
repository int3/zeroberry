# 2026-12-10-r3-best-test (Held-Out Milestone — TEST_SEED=42)

## Setup
- **Checkpoint:** `artifacts/checkpoints/2026-12-10-r3-01-crn-distill/ckpt_best.pt` (`1.78M` params, 4L `d=192` Pre-LN Transformer, single forward pass, `rank_mode=hybrid`, `hybrid_bag_threshold=21`, zero search at inference, zero KLV2 / static equity inputs).
- **Canonical Evaluator:** `scripts/eval_paired.py --test` (`TEST_SEED=42`, 10,000 paired seeds = 20,000 games, Classic HastyBot without PAT/pegadjust/poolshift, `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`).

## Held-Out Test Results (`TEST_SEED=42`, 10,000 pairs = 20,000 games)
- **vs. Classic HastyBot:** **`52.64% ± 0.57%`** (`95% CI [52.08%, 53.21%]`, `+9.2σ`), **`+5.04 ± 0.97` pts** (`95% CI [+4.08, +6.01]`, `+10.2σ`), `434.05` vs. `429.00`, `143.6 games/s`, `exch=1.69%`, `bingo=16.60%`.
- **vs. Greedy:** **`68.98% ± 0.55%`** (`[68.42%, 69.53%]`), **`+45.44 ± 1.02` pts** (`441.45` vs. `396.01`).
- **vs. Rung 2a (`2026-12-10-r2-01-spatial-aux`):** `53.45% ± 0.56%`, `+8.32 ± 0.94` pts *(caveat: `eval_paired.py` loaded `--prev` with default `rank_mode=wp` rather than Rung 2a's `hybrid bag>7`; in `train_distill.py`'s VAL confirm where `--prev` read Rung 2b's saved `hybrid bag>21` config, Rung 3 Gen 1 won `52.90% ± 0.54%`, `+6.07 ± 0.89` pts)*.

## Conclusion & Caveats
Strictly zero-prior single-forward-pass `ZeroBerryQNet` decisively beats Classic HastyBot on held-out `TEST_SEED=42` (`+3.24 pp` WR / `+6.39 pts` spread over Rung 2a's held-out `49.40% / -1.34`). Caveat: trained with a single seed (`seed=3001`, `ckpt_best` picked from 4 evals on 500 `VAL_SEED` pairs; `TEST_SEED=42` untouched prior to this milestone run).
