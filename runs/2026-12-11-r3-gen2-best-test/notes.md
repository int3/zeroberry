# 2026-12-11-r3-gen2-best-test (Held-Out Milestone — TEST_SEED=42)

## Setup
- **Checkpoint:** `artifacts/checkpoints/2026-12-11-r3-gen2-1.78M/ckpt_best.pt` (`1.78M` params, 4L `d=192`, single forward pass, `rank_mode=hybrid`, `hybrid_bag_threshold=21`, zero search at inference, zero KLV2 / static equity inputs). Selected strictly on `VAL_SEED` 10k confirm (higher spread `+5.65` vs `4.30M`'s `+5.18` and head-to-head `50.46% / +0.59`).
- **Canonical Evaluator:** `scripts/eval_paired.py --test` (`TEST_SEED=42`, 10,000 paired seeds = 20,000 games; `--prev` automatically matched Gen 1's saved `hybrid bag>21` config).

## Held-Out Test Results (`TEST_SEED=42`, 10,000 pairs = 20,000 games)
- **vs. Classic HastyBot:** **`53.16% ± 0.57%`** (`95% CI [52.59%, 53.73%]`, `+10.9σ`), **`+6.56 ± 0.97` pts** (`95% CI [+5.59, +7.52]`, `+13.3σ`), `436.10` vs `429.54`, `141.6 games/s`, `exch=1.85%`, `bingo=17.05%`.
- **vs. Rung 3 Gen 1 (`2026-12-10-r3-01-crn-distill`, matched `hybrid bag>21`):** **`50.91% ± 0.51%`** (`[50.40%, 51.42%]`, `+3.5σ`), **`+1.44 ± 0.80` pts** (`[+0.63, +2.24]`, `+3.5σ`).
- **vs. Greedy:** **`69.88% ± 0.55%`** (`[69.32%, 70.43%]`), **`+47.18 ± 1.02` pts** (`443.36` vs `396.18`).

## Conclusion & Caveats
Rung 3 Gen 2 compounds cleanly on held-out `TEST_SEED=42`: `+0.52 pp` WR / `+1.51 pts` spread over Gen 1 (`52.64% / +5.04`) and `+3.76 pp` WR / `+7.90 pts` spread over Rung 2a (`49.40% / -1.34`). Caveat: single training seed (`3101`), `ckpt_best` selected from 4 periodic 500-pair VAL evals (`TEST_SEED=42` strictly held out until this single milestone evaluation).
