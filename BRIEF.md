# Zeroberry Active Brief — Rung 22 Complete (`v1.5` Published, `ZeroBerryEG0Net`, Clean-Sheet MIT Blood Solver)

> **Headline Status:** **`Zeroberry v1.5` (`R18-v1.5`, 0-new-param zero-prior Shtarkov `NML2` belief + R17 speed pass) is live at `int3/zeroberry`, and Rung 22 completed the clean-sheet MIT Blood (`v0.0.24`) endgame (`bag == 0`) & shared-board multi-world PEG (`bag ∈ {1, 2}`) solver.**
>
> - **Held-Out `TEST_SEED = 42` Benchmark (`v1.5`, `offset 85000`, `4,096` pairs = `8,192` games, `trunc = 0/68,209`):**
>   - **vs. Uncapped MacondoZig `bestbot-infer (inferbudget=200)`:** **`51.62% ± 0.84%` (`+3.78σ`, `p = 0.000157`, `+11.2` Elo)**, Spread **`+1.49 ± 1.47 pts` (`+1.99σ`)**, `p50 1.63s / mean 5.94s` (`8.3× / 2.47×` faster than Macondo; `runs/r18-test-nml2-vs-bestbot-infer-85k/`).
>   - **vs. Uncapped `bestbot-infer (inferbudget=1000)` (`v1.1`, `offset 50000`, `8,192` games):** **`51.32% ± 0.83%` (`+3.11σ`, `+9.2` Elo)**, Spread **`+1.59 ± 1.39 pts`** (`runs/r9-test-z4a-vs-bestbot-infer1000/`).
> - **Rung 19–21 Pre-Endgame Findings (`ALLETEN`, Honest `bag == 2`, `ZeroBerryEG0Net`):**
>   - Proved `v1.5`'s `ALLETEN` Ply 22 `B6.ALLEE` pick was a Ply 23 `bag == 2` static-continuation artifact; shipped opt-in `bag2_honest_1tile` (fixing `+2.24%` sloppy 1-tile inflation / `7.4 bps/pg`) and zero-leak `inner_exact_bag12`.
>   - Open-hands score-invariant `ZeroBerryEG0Net` + 1-ply (`eg10_480k_deploy_1ply`) broke sub-1% pure-neural `bag == 2` regret (`0.85%` vs `AS10` `1.56%` on untouched `VAL_R21_CONFIRM`), recovered `78%` of exact C `bag 3..14` gain at `18.6×` speedup (`+20.07 bps/pg`), and flipped live `ALLETEN` Ply 22 to exchange in `22.7–48.2 s`.
> - **Rung 22 Clean-Sheet MIT Blood Solver (`solvers/blood_endgame/`, `100%` parity, zero `std.Unsafe`, Opus audited):**
>   - **Phase 1 (`256` real `bag == 0` roots):** **`3.38×` 1T / `3.14×` 16T** faster than MAGPIE `v2_fast` (**`6.86× / 6.54×`** vs `default`) at `57.8%` exact; **`1.50×–1.75×`** 1T faster up to `77.0%` exact; `183/183` MTD(f) spreads in `8.42 ms` (8T).
>   - **Phase 2 (`100 b1` + `100 b2` families, `400/400` boards `u64` superset parity, `0` unsound):** **`6.90×` 1T / `24.6×` 16T** faster on `b1` (`4.68 ms/fam`, `14.31×` scaling); **`2.96×`** 1T (`bud=64`) and **`2.06×–5.90×`** 16T on `99 b2` families excl. 2-blank serial outlier `fam=52`.
> - **Active Rung 23:** Production `v1.5` workload census + solver replay (`G0`), drop-in MIT Blood backend in `zeroberry/search.py` (`G1`), deterministic within-family parallelism + financing `bag2_honest_1tile` + Phase 3 `EG0`-Blood hybrid (`G2–G3`).
>
> **Reports:** [notes/rung22-report.md](notes/rung22-report.md) | [notes/rung21-report.md](notes/rung21-report.md) | [notes/rung20-report.md](notes/rung20-report.md) | [notes/rung19-alleten-gto.md](notes/rung19-alleten-gto.md) | [notes/rung18-report.md](notes/rung18-report.md) | [notes/README.md](notes/README.md)
