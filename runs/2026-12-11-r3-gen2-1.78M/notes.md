# 2026-12-11-r3-gen2-1.78M (Rung 3 Gen 2 — 1.78M)

## Hypothesis
Iterating our strictly zero-prior AlphaZero loop one more generation — generating `120,000` fresh CRN states (`K=6, R=12`, disjoint `gen=11`) using `r3-01-crn-distill` (`52.64%` TEST) with **4-ply CRN enabled whenever `bag <= 7`** (targeting our only remaining losing phase, `pre_end bag=1..7`), then distilling into warm-started `1.78M` (`10` epochs, `lr=2e-4 -> 2e-5`, `replay_weight=0.5`, `pair_weight=10`, `EMA 0.998`) — should compound cleanly over Gen 1 (`52.45% / +4.25`).

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games, single forward pass)
- **vs. Classic HastyBot:** **`52.98% ± 0.56%`** (`[52.43%, 53.54%]`, `+10.5σ`), **`+5.65 ± 0.96` pts** (`[+4.69, +6.61]`, `+11.5σ`), `435.79` vs `430.14`, `144.4 games/s`, `exch=1.82%`, `bingo=16.99%`.
- **vs. Gen 1 (`2026-12-10-r3-01-crn-distill`, matched `hybrid bag>21`):** **`50.86% ± 0.51%`** (`[50.35%, 51.37%]`), **`+1.28 ± 0.82` pts** (`+3.0σ`).
- **vs. Greedy:** **`69.89% ± 0.55%`**, **`+46.66 ± 1.02` pts** (`443.62` vs `396.96`).

## Mechanism / Caveats
- Clean Gen 1 → Gen 2 compounding: `+0.53 pp` WR / `+1.40 pts` spread vs. HastyBot and `+3.0σ` head-to-head over Gen 1. Own score climbed `+2.34 pts` (`433.45 -> 435.79`) and bingo rate climbed `+0.46 pp` (`16.53% -> 16.99%`).
- Compute: `2.09h` CRN data generation (`120k` states with 4-ply for `bag<=7` at `16.0 states/s`) + `0.26h` training + `0.15h` confirm eval. Single training seed (`3101`); `ckpt_best` selected from 4 periodic 500-pair VAL evals (`step 2,340`).
