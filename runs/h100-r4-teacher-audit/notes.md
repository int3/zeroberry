# Phase 1 — H100 CRN Teacher Ceiling Audit (`VAL_SEED=100,000`)

**Base model:** `2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt` (`4L d=192`, `1.78M`, `rank_mode=hybrid, bag>21`).

## Results vs Classic HastyBot (paired seeds, live public CRN `preserve_opp_leave=False`)

| Arm | Config | Pairs | WR vs Hasty | Spread vs Hasty | Own / Opp | Exch | Bingo |
|---|---|---:|---:|---:|---:|---:|---:|
| `T8` | Base single-pass `Q` | 2,000 | `53.97% ± 1.24%` | `+7.13 ± 2.21` | `435.8 / 428.7` | `1.82%` | `16.84%` |
| `T2` | `K=16, R=8`, `neural_topk`, `4ply<=10` | 2,000 | `47.66% ± 1.32%` | `-9.70 ± 2.41` | `424.8 / 434.5` | `2.96%` | `16.62%` |
| `T4` | `K=8, R=16`, `legacy_reserved`, `4ply<=10` | 2,000 | `53.29% ± 1.29%` | `+4.47 ± 2.29` | `433.5 / 429.0` | `2.75%` | `17.11%` |
| `T1` | `K=8, R=16`, `neural_topk`, `4ply<=10` | 2,000 | `53.62% ± 1.29%` | `+3.44 ± 2.27` | `432.6 / 429.1` | `2.36%` | `17.19%` |
| `T3` | `K=8, R=16`, `neural_topk`, pure `2ply` | 2,000 | `54.31% ± 1.28%` | `+4.19 ± 2.27` | `432.7 / 428.5` | `2.49%` | `17.14%` |
| `T6` | `K=8, R=64`, `neural_topk`, pure `2ply` | 1,000 | `57.60% ± 1.79%` | `+13.67 ± 3.16` | `439.3 / 425.6` | `2.12%` | `17.69%` |
| `T5` | `K=4, R=64`, `neural_topk`, pure `2ply` | 1,000 | **`58.67% ± 1.79%`** | **`+16.38 ± 3.08`** | `440.8 / 424.5` | `1.97%` | `17.75%` |
| `T7` | `K=4, R=64`, `neural_topk`, `4ply<=5` | 1,000 | **`58.75% ± 1.77%`** | **`+16.80 ± 3.14`** | `440.9 / 424.1` | `1.95%` | `17.56%` |

## Diagnosed Mechanisms

1. **Massive real teacher headroom confirmed:** Zero-prior 2-ply CRN wrapping our existing `1.78M` Gen-2 net hits **`58.75% ± 1.77%` (`+16.80 ± 3.14` pts)** — `+9.7 pts` over single-pass and already in `macondo-tf` (`58.42%`) territory.
2. **Online `argmax` winner's curse explains `K=16, R=8` collapse:** Within-world CRN spread-diff std is `22.4 pts` (`rho ≈ 0.63`, because different plays draw different tile counts and trigger different replies), giving `diff_SE = 8.10 pts` at `R=8`, `5.50 pts` at `R=16`, `3.96 pts` at `R=32`, and `2.87 pts` at `R=64`. Taking single-state `argmax` over `K=16` at `R=8` loses `16.8 pts` to winner's curse. (Offline regression distillation averages out zero-mean noise across `2M` states without single-state `argmax` selection bias.)
3. **`4ply<=5` beats `4ply<=10`:** Extending to 4 plies at `bag=6..10` adds two extra random draw phases (hurting spread by `-0.75 pts` at `R=16` and costing `1.45×` wall time), whereas `4ply<=5` improves `R=64` spread (`+16.38 -> +16.80`).
4. **Split-sample `Recall@K` / `Regret@K` (`N=940, R=32+32`):** `K=1` regret vs `K=24` is `-0.08 pts` in midgame (`bag>10`), **`+5.11 pts/turn`** in pre-endgame (`bag=1..10`), and **`+4.11 pts/turn`** at `bag==0`. `K=8` captures `88.5%` recall (`+0.215 pt` overall regret).

## Gen-3 Decision
Launch `2.0M` Gen-3 CRN states (`GEN=20`) with `K=8, R=16, 4ply<=5, preserve_opp_leave=1, candidate_mode=neural_plus_explore` across 8×H100 (`~500–600 states/s`), feeding both pre-move `ZeroBerryQNet` pilots and `ZeroBerry-AS` after-state reranker training.
