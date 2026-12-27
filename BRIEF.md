# Zeroberry Active Brief — Rung 23 Complete (`v1.5` Published, MIT Blood Production Integration Confirmed)

> **Headline Status:** **`Zeroberry v1.5` (`R18-v1.5`, 0-new-param zero-prior Shtarkov `NML2` belief + R17 speed pass) is live at `int3/zeroberry`, and Rung 23 confirmed production MIT Blood integration (`eg_backend="blood_late"`, deterministic within-family PEG, and `blood_eg0` hybrid) on 1,536 paired VAL games.**
>
> - **Held-Out `TEST_SEED = 42` Benchmark (`v1.5`, `offset 85000`, `4,096` pairs = `8,192` games, `trunc = 0/68,209`):**
>   - **vs. Uncapped MacondoZig `bestbot-infer (inferbudget=200)`:** **`51.62% ± 0.84%` (`+3.78σ`, `p = 0.000157`, `+11.2` Elo)**, Spread **`+1.49 ± 1.47 pts` (`+1.99σ`)**, `p50 1.63s / mean 5.94s` (`8.3× / 2.47×` faster than Macondo; `runs/r18-test-nml2-vs-bestbot-infer-85k/`).
>   - **vs. Uncapped `bestbot-infer (inferbudget=1000)` (`v1.1`, `offset 50000`, `8,192` games):** **`51.32% ± 0.83%` (`+3.11σ`, `+9.2` Elo)**, Spread **`+1.59 ± 1.39 pts`** (`runs/r9-test-z4a-vs-bestbot-infer1000/`).
> - **Rung 19–22 Pre-Endgame & Clean-Sheet MIT Blood Solver:**
>   - Proved `v1.5`'s `ALLETEN` Ply 22 `B6.ALLEE` pick was a Ply 23 `bag == 2` static-continuation artifact; shipped opt-in `bag2_honest_1tile`, `ZeroBerryEG0Net` (`0.85%` pure-neural `bag == 2` regret), and clean-sheet MIT Blood `v0.0.24` (`solvers/blood_endgame/`, `100%` parity, zero `std.Unsafe`, Opus audited).
> - **Rung 23 Production Blood Integration & Phase 3 Hybrid (Opus audited, `0` contradictions):**
>   - **Full-Game Paired VAL H2H vs. Frozen `v1.5` (`peg_prefix = 0`, 8×H100, `8T`):**
>     - Exactness-matched `blood_late (s1=250, s23=3000)` (`512p = 1,024g`): **`49.90% ± 0.64%` (`z = -0.30`), Spread `+0.25 ± 0.64`**, **`1.20×` full-game speedup** (`15.18s` vs `18.18s/pg`, `1.43×` `p95` move latency).
>     - Max-speed `blood_late (s1=250, s23=1000)` (`256p = 512g`): **`50.00% ± 1.12%` (`z = +0.00`), Spread `+0.62 ± 1.50`**, **`1.44×` full-game speedup** (`12.88s` vs `18.51s/pg`, `1.95×` `p95` move latency).
>   - **Deterministic Within-Family Parallel PEG (`solve_peg_family_mt`):** Bit-exact `1T == 16T`; `fam=52` 2-blank outlier **`14.79×` faster @ 16T** (`16.0s → 1.08s`).
>   - **Phase 3 `EG0`-Blood Hybrid (`mode="blood_eg0"`):** **`0.41% / 0.42%`** `bag 1/2` regret on untouched `VAL_R21_CONFIRM` (`15–40 ms/fam`); flips live `ALLETEN` Ply 22 to **`ex.AEELLNT` (#1 GTO) in `26.88 s`** (`14.8×` faster than exact C).
>
> **Reports:** [notes/rung23-report.md](notes/rung23-report.md) | [notes/rung22-report.md](notes/rung22-report.md) | [notes/rung21-report.md](notes/rung21-report.md) | [notes/rung20-report.md](notes/rung20-report.md) | [notes/rung19-alleten-gto.md](notes/rung19-alleten-gto.md) | [notes/rung18-report.md](notes/rung18-report.md) | [notes/README.md](notes/README.md)
