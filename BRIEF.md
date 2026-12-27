# Zeroberry Active Brief — Rung 24 Complete (Real-Time Strength Reinvestment & Live `ALLETEN` Solved)

> **Headline Status:** **`Zeroberry v1.5` (`R18-v1.5`, 0-new-param zero-prior Shtarkov `NML2` belief + R17 speed pass) is live at `int3/zeroberry`. Rung 23 delivered a `-5.63 s/pg` (`1.44×`) strength-neutral MIT Blood speedup, and Rung 24 reinvested that dividend into real-time midgame depth (`M2_2x`) + batched `bag 3..7` `blood_eg0`, flipping live `ALLETEN` Ply 22 to `#1 GTO` (`ex.EELLNT`) in `8.14–11.51 s` while cutting `p95` move latency `1.49×` vs. `v1.5`.**
>
> - **Held-Out `TEST_SEED = 42` Benchmark (`v1.5`, `offset 85000`, `4,096` pairs = `8,192` games, `trunc = 0/68,209`):**
>   - **vs. Uncapped MacondoZig `bestbot-infer (inferbudget=200)`:** **`51.62% ± 0.84%` (`+3.78σ`, `p = 0.000157`, `+11.2` Elo)**, Spread **`+1.49 ± 1.47 pts` (`+1.99σ`)**, `p50 1.63s / mean 5.94s` (`8.3× / 2.47×` faster than Macondo; `runs/r18-test-nml2-vs-bestbot-infer-85k/`).
>   - **vs. Uncapped `bestbot-infer (inferbudget=1000)` (`v1.1`, `offset 50000`, `8,192` games):** **`51.32% ± 0.83%` (`+3.11σ`, `+9.2` Elo)**, Spread **`+1.59 ± 1.39 pts`** (`runs/r9-test-z4a-vs-bestbot-infer1000/`).
> - **Rung 23 — Production MIT Blood Integration (`eg_backend="blood_late"`, Opus audited):**
>   - `blood_late (250/3000)` (`512p = 1,024g` VAL): **`49.90% ± 0.64%` (`+0.25 ± 0.64`)**, **`1.20×`** full-game (`15.18s` vs `18.18s/pg`), `1.43×` `p95` move.
>   - `blood_late (250/1000)` (`256p = 512g` VAL): **`50.00% ± 1.12%` (`+0.62 ± 1.50`)**, **`1.44×`** full-game (`12.88s` vs `18.51s/pg`), `1.95×` `p95` move.
> - **Rung 24 — Real-Time Strength Reinvestment & Pre-Endgame Trust (Opus audited, `0` Critical bugs):**
>   - **Midgame `1×/2×/4×` (`1,135` turns, `R=2048` judge):** Clean `+4.6σ` sampling headroom — `M2_2x` (`+2.60 s/pg`) **`+11.31 ± 9.42 bps/pg`** (`z = +2.35`); `M3_4x` (`+7.96 s/pg`) **`+17.88 ± 8.05 bps/pg`** (`z = +4.35`).
>   - **Batched `blood_eg0` + `bag 3..7` Gating:** `zb_blood_solve_peg_batch_cells` + alive-only `EG0` + proven-cell `_move_eg_cache` reuse slashed overhead **`2.40×`** (`+7.28 → +3.03 s/pg`); Gate 1 (`471` fresh `bag 3..14` roots) showed `bag 8..14` (`73%` cost) is zero gain while `bag 3..7` carries the signal (`+12.72 ± 8.82 bps/pg` exploratory pooled, `35W/16L`; `CONFIRM` all-bag `+5.40 ± 16.46`).
>   - **Live `ALLETEN` Ply 22 Production Canary (exact `v1.5` `NML2`):** `batched_q8_s23` (`8.14 s`) & `batched_qas4_12_s23` (`11.51 s`) both pick **`ex.EELLNT` (#1 GTO)** (vs `v1.5` `3.69 s → B6.ALLEE`).
>   - **Full-Game Paired VAL H2H (`512p = 1,024g`, `R24-Full` vs. frozen `v1.5`):** **`50.63% ± 2.16%` (`z = +0.58`, `67` 2–0 / `60` 0–2)**, Spread **`+0.78 ± 3.55`**, `bag0_lead = +2.85 pts`, **`1.49×` faster `p95` move** (`5.93s` vs `8.84s`), warm `20.35s` vs `17.85s/pg` (`+2.50s/pg`; budget-neutral `R24-Fast` dropping `bag2_honest_1tile` / using `q8` sits under `v1.5`).
>
> **Reports:** [notes/rung24-report.md](notes/rung24-report.md) | [notes/rung23-report.md](notes/rung23-report.md) | [notes/rung22-report.md](notes/rung22-report.md) | [notes/rung21-report.md](notes/rung21-report.md) | [notes/rung20-report.md](notes/rung20-report.md) | [notes/rung19-alleten-gto.md](notes/rung19-alleten-gto.md) | [notes/README.md](notes/README.md)
