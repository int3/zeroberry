# 2026-12-11-r3-gen2-1.78M-leavepres (A/B: Leave-Preserving CRN)

## Hypothesis
Uniform CRN (`preserve_opp_leave=0`) deals the opponent 7 uniformly random unseen tiles, underestimating how strong real kept-leave racks (`kept_leave + random_refill`) are and blunting defensive valuation. Generating `120,000` Gen-2 CRN states (`gen=12`, `K=6, R=12`, 4-ply `bag<=7`) with **`preserve_opp_leave=1`** (preserving opponent's real kept leave while CRN-resampling only their refill tiles + bag, excluding just-exchanged tiles) and distilling with the identical `2026-12-11-r3-gen2-1.78M` training recipe should improve defensive play against Classic HastyBot without slowing inference.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games, single forward pass)
- **vs. Classic HastyBot:** **`53.39% ± 0.56%`** (`[52.83%, 53.95%]`, `+11.9σ` vs 50%), **`+6.37 ± 0.96` pts** (`[+5.41, +7.33]`, `+13.0σ` vs 0), `435.87` vs `429.50`, `145.0 games/s`, `exch=1.82%`, `bingo=16.95%`.
  - **vs. Uniform Gen 2 (`52.98% / +5.65`, `435.79` vs `430.14`):** `+0.41 pp` WR (~`1.0σ`), `+0.72 pts` spread (~`1.0σ`), with HastyBot's score lower by `-0.64 pts` (`430.14 -> 429.50`) and own score flat (`+0.09 pts`).
- **vs. Uniform Gen 2 (`2026-12-11-r3-gen2-1.78M`, 10k direct head-to-head; logged as `vs_prev`):** `50.14% ± 0.49%` (`+0.28σ` WR), `+0.48 ± 0.78` pts (`+1.2σ` spread), `427.46` vs `426.98`.
- **vs. Greedy:** `70.19% ± 0.56%`, `+47.13 ± 1.03` pts (`+0.30 pp / +0.47 pts` vs Uniform's `69.89% / +46.66`).

## Mechanism, Caveats & 8×H100 Verdict
- Consistent with the hypothesized defensive mechanism (all headline metrics lean favorably with `-0.64 pts` HastyBot score), though **not individually significant**: `n=1` training seed (`3101`), **different `120k` state sample** (`gen=12` vs `gen=11` to preserve disjoint training seeds), and `ckpt_best` picked at `step 1,170` on 500p VAL (~5% overlap with 10k confirm).
- Training `distill_sp_mae` was higher (`~8.6` vs `~6.9 pts`) due to conditioning on one real hidden opponent leave, and CRN data gen was 3% slower (`15.5` vs `16.0 states/s`).
- **8×H100 decision:** Adopted (`PRESERVE_OPP_LEAVE=1`) on theoretical soundness + consistent `~1σ` lean across all 3 opponents, with no measured downside apart from 3% slower generation. Compute: `2.16h` CRN data gen (excluded from `runs/index.jsonl`'s `gpu_hours=0.41` to match uniform row convention) + `0.41h` train & confirm.
