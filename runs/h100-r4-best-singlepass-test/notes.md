# H100 Track 1 Held-Out Milestone — Single-Pass `ZeroBerry-Q` (`TEST_SEED=42`)

- **Checkpoint:** `artifacts/checkpoints/h100-r4-gen5-1.78M-asdistill/ckpt_best.pt` (`1.78M` params, `4L d=192 + sq-tile-interaction`, single forward pass, `rank_mode=hybrid, bag>21`).
- **Selected strictly on `VAL_SEED=100,000` (`56.16% ± 0.55%`, `+10.13 ± 0.95` pts vs HastyBot).**
- **Held-out `TEST_SEED=42` (10,000 paired seeds = 20,000 games per opponent):**
  - **vs Classic HastyBot:** **`55.43% ± 0.55%`** (`[54.87%, 55.98%]`, `+19.2σ`), **`+10.05 ± 0.95` pts** (`438.39` vs `428.34`), `425.1 games/s`, `exch=2.08%`, `bingo=17.18%`.
  - **vs Greedy:** **`72.35% ± 0.54%`** (`+50.86 ± 1.01` pts, `446.26` vs `395.40`).
  - **Direct H2H vs Spark Gen-2 TEST Champion (`2026-12-11-r3-gen2-1.78M`, `53.16%` TEST):** **`52.80% ± 0.54%`** (`+10.1σ` WR), **`+3.98 ± 0.87` pts** (`+8.9σ` spread).
- **Note on VAL → TEST gap:** Track 1 dropped `-0.73 pp` (`~1.8σ`) from 10k `VAL_SEED` (`56.16%`) to held-out `TEST_SEED=42` (`55.43%`), consistent with selection bias from picking `ckpt_best` on 500 `VAL_SEED` pairs (spread held steady: `+10.13` VAL vs `+10.05` TEST).
- **Mechanism:** Three H100 CRN generations (`6.0M` total states, `K=8, R=16, 4ply<=5, leave-preserving`) + zero-init multiplicative square-letter interaction (`+3.8σ` H2H) + AS→Q distillation lifted single-pass `1.78M` by **`+2.27 pp / +3.49 pts`** on held-out TEST (`425.1 games/s`).
