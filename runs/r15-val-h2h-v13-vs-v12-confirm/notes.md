# Rung 15 — Pre-Registered 512-Pair `v1.3` vs. Pinned `v1.2` VAL Confirmation H2H

## Hypothesis
Pre-registered `512`-pair (`1,024`-game) disjoint `VAL` confirmation (`pair_offset=97000`) of `v1.3` candidate (`W1 exactness` + `lagged_v5_x_qfull` `N=128` + fixed-batch Q speedup `58388ed`) vs exact pinned `v1.2` (`Belief v2`).

## Result (`runs/r15-val-h2h-v13-vs-v12-confirm/eval.json`, 9,187s on 4×H100)
- **Fresh 512p (`97000..97511`)**: `WR = 49.27% ± 2.05%` (`z = -0.70`, `54` 2–0 vs `60` 0–2, `395` splits), `Spread = -0.51 ± 3.46` (`z = -0.29`), `bag0_lead = -1.68`
- **Pooled 768p (`95000..95255` + `97000..97511`, `1,536` games)**: **`WR = 49.90% ± 1.66%`** (`z = -0.12`, **`84` 2–0 vs `84` 0–2**), **`Spread = +0.07 ± 2.84 pts`** (`z = +0.05`).
- **Latency (16 workers across 4 GPUs):** `p50 = 1,093 vs 1,060 ms` (`+3.1%`), `mean = 6,293 vs 4,937 ms` (`+27.5%`).

## Diagnosed Cause & Next Step
- In `Zeroberry vs Zeroberry` self-play, `v2_prod` is on its exact in-distribution training opponent (Zeroberry self-play), so `v1.3` matches `v1.2` dead-even (`49.90% ± 1.66%`, `84 vs 84`) — zero regression, while `lagged_v5_x_qfull` dominates `v2_prod` by `+0.490` bits on Macondo and `2.75×` on sealed human games and `#1` (`+33.5 bps/g` vs `v2`, `+39.6 bps/g` vs `v5`) on the paired belief decision bank.
- Next: test `v1.3` directly against uncapped Macondo `bestbot-infer` on the exact same `512` `VAL` pairs (`pair_offset=80000`) as `r13-phase1a-v12-vs-bestbot-infer` (`51.90% ± 2.43%`) to measure the paired OOD lift against Macondo!
