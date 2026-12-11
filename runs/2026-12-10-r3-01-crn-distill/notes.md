# 2026-12-10-r3-01-crn-distill

## Hypothesis
Rung 2b (`50.38%`, `-1.09` pts on 10k VAL) was limited by single-move full-game Monte Carlo label noise. Wrapping Rung 2b in a strictly zero-prior **2-ply Common-Random-Number (CRN) neural simulation** (`K=4, R=32`) scored `58.67% ± 4.70%` (`+12.01 ± 7.52` pts) vs. `50.67% ± 4.25%` (`+0.24 ± 7.76` pts) for 1-ply Rung 2b on the exact same 150 VAL pairs (`+8.00 pp` / `+11.77 pts`). Distilling `100,000` diverse states (`K=6, R=12` = `600,000` 2-ply CRN move labels, oversampling `bag <= 10` at 3× rate) into a single-forward-pass `ZeroBerryQNet` with wide-beta MSE pointwise + per-state pairwise spread/WP difference losses and 50% co-training on our `5.4M` real-game replay shards should decisively beat Classic HastyBot at full 1-ply inference speed.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games, single forward pass)
- **vs. Classic HastyBot:** **`52.45% ± 0.56%`** (`95% CI [51.89%, 53.01%]`, `+8.6σ`), **`+4.25 ± 0.95` pts** (`95% CI [+3.30, +5.20]`, `+8.8σ`), `433.45` vs. `429.20`, `145.8 games/s`, `exch=1.65%`, `bingo=16.53%`.
- **vs. Rung 2b (`2026-12-10-r2b-all54m-trans-oppreply`, matched `hybrid bag>21` via `train_distill.py`):** **`52.90% ± 0.54%`** (`[52.36%, 53.44%]`), **`+6.07 ± 0.89` pts** (`+13.4σ`).
- **vs. Greedy:** **`70.00% ± 0.55%`**, **`+46.61 ± 1.02` pts** (`442.34` vs. `395.72`).

## Mechanism / Caveats
- **Own score rose `+5.30 pts` (`428.15 -> 433.45`)** and **bingo rate rose `+1.34 pp` (`15.19% -> 16.53%`)** while maintaining Rung 2b's defensive lockdown against HastyBot (`429.20` vs. `429.24`), and exchanges rose from `1.31% -> 1.65%`.
- Design choices bundled in this run (not separately ablated): wide-beta MSE pointwise + per-state pairwise losses (`spread_beta=1.0`, `pair_beta=0.5`), 3× pre-endgame/endgame oversampling (`bag<=7 = 41.3%`), and 50% co-training on `5.4M` real-game replay shards.
- **Caveats:** Single training seed (`seed=3001`); `ckpt_best.pt` was selected as the best of 4 periodic checkpoints (`step 3,510`) on 500 `VAL_SEED` pairs (slight optimistic bias on VAL confirm; held-out `TEST_SEED=42` is unaffected). Total compute was `~2.0` GPU-hours (`1.58h` CRN data gen + `0.26h` distillation training + `0.15h` confirm eval; `runs/index.jsonl` records train+eval `0.41h`). `config.yaml` captured `git_sha: 92043a8` prior to committing the 1-line `donated_buffer=False` fix (`1dcfa62`).

