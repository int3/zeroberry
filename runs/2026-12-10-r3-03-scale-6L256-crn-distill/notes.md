# 2026-12-10-r3-03-scale-6L256-crn-distill (Exp 2: 4.30M Capacity Scaling Gatekeeper)

## Hypothesis
Under noisy Rung 1 Monte Carlo labels, scaling from `1.78M` (`4L d=192`) to `4.29M` (`6L d=256`) regressed by `-0.98 pp` (`47.68%` vs `48.66%`). Under dense 6-move 2-ply CRN targets (`100k` states = `600k` move labels) + `5.4M` replay co-training, test whether `4.30M` (`6L d=256, n_heads=8, d_ff=768`) trained **from scratch** (`7,800` steps, `20` epochs of `100k` CRN) scales cleanly without regressing.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games)
- **vs. Classic HastyBot:** **`52.22% ± 0.56%`** (`[51.66%, 52.78%]`), **`+4.24 ± 0.96` pts** (`[+3.28, +5.20]`), `434.90` vs `430.66`, `125.4 games/s`, `exch=1.63%`, **`bingo=16.87%`**.
- **vs. `r3-01` (`1.78M`, warm-started from `21k`-step Rung 2b):** `49.61% ± 0.54%`, `-0.14 ± 0.89` pts — statistically tied despite zero pretraining (`7.8k` total steps vs `r3-01`'s `25.8k` steps!).
- **vs. Greedy:** `69.14% ± 0.56%` (`+44.71 ± 1.01` pts).

## Mechanism & 8×H100 Verdict
- **GREEN LIGHT for larger models on 8×H100 (paired with data scaling)!** Unlike Rung 1, `4.30M` did NOT regress under CRN targets — from random initialization it immediately matched warm-started `1.78M` in spread (`+4.24` vs `+4.25`) while achieving **higher own score (`434.90` vs `433.45`, `+1.45 pts`)** and **higher bingo rate (`16.87%` vs `16.53%`)**, at only `14%` lower inference throughput (`125.4` vs `145.8 games/s`).
- Why it only tied on `100k` states: (1) `distill_sp_mae_pts` dropped to `6.45` (vs `r3-01`'s `6.99`) and `distill_wdl` to `0.353` (vs `0.374`), showing `4.30M` started saturating `100k` states after ~15 epochs; (2) it only saw `0.74` epoch of the `5.4M` replay shards (`Hasty 430.66` vs `r3-01`'s `429.20`). Warm-starting `4.30M` onto Gen-2 CRN states (next) and scaling to `1M–3M` CRN states on 8×H100 will unlock its full capacity advantage.
