# Rung 22: Clean-Sheet MIT Blood Endgame & Multi-World PEG Solver

## Hypothesis
Redesigning the independent MIT Blood `v0.0.24` solver from first principles around Zeroberry's workload — score-invariant threshold proofs (`prove_ge`), lead-independent 2-bound TT, lazy incremental cross-sets, per-root SWAR line play-table cache, `u64`-masked shared-board superset movegen, sibling-world refutation sharing, and exact `[L_a, U_a]` Star-minimax elimination — will outperform Stock MAGPIE (`mrl_vec_solve_endgame_v2`) at matched exact-proof rates on both `bag == 0` roots and `bag ∈ {1, 2}` multi-world families with 100.00% mathematical soundness.

## Result
**Confirmed across all phases, 100.00% parity, zero `std.Unsafe`, 0 Blood lint findings, Opus high-effort audited:**
- **Phase 0 (`256` unfiltered `bag0_roots` + `200` `b1/b2` families):** Blood `v0` was `49.3%` cross-sets + `48.3%` GADDAG; line-state recurrence `90.50%`; sibling-world move sharing `4.71×` (`b1`) and `12.13×` (`b2`).
- **Phase 1 (`256` `bag0_roots`, same-session 3-repeat batched C calls, exact% vs wall-clock):**
  - `57.8%` vs `57.4%`: **`189.4 ms` 1T / `15.6 ms` 16T** vs MAGPIE `v2_fast` `641.1 / 49.0 ms` (**`3.38× / 3.14×` faster**) and MAGPIE `default` `1,299.3 / 102.0 ms` (**`6.86× / 6.54×` faster**).
  - `67.6%` vs `65.2%`: **`960.9 ms` 1T / `70.9 ms` 16T** vs MAGPIE `v2_fast` `1,464.1 / 110.7 ms` (**`1.52× / 1.56×` faster**).
  - `77.0%` vs `77.0%`: **`5,661.9 ms` 1T / `529.0 ms` 16T** vs MAGPIE `v2_fast` `9,893.8 / 695.3 ms` (**`1.75× / 1.31×` faster**).
  - `183/183` exact MTD(f) spreads in `8.42 ms` (8T) / `41.19 ms` (1T) with verified optimal `best_move`.
- **Phase 2 (`100 b1` + `100 b2` families, `400/400` boards `6,650` worlds `u64` superset 1-to-1 parity, `0` unsound bounds):**
  - `100 b1` (`5,472` cells): Blood `bud=64` (`19.0%` cert, `2,034` exact cells) **`6.70 s` 1T / `468.4 ms` 16T** (`14.31×` 16T scaling) vs MAGPIE `bud=2000` (`20.0%` cert, `1,976` exact cells) `46.26 s` 1T / `11.53 s` 16T (**`6.90×` 1T / `24.6×` 16T faster**).
  - `100 b2` (`21,128` cells): Blood `bud=64` 1T **`44.35 s`** (`7,342` exact) vs MAGPIE `bud=500` `131.37 s` (`5,313` exact, **`2.96×` faster**); Blood `bud=1024` 16T **`25.62 s`** (`9.0%` cert, `0.78%` regret) vs MAGPIE `bud=2000` `36.14 s` (`6.0%` cert, `1.01%` regret). Excluding single 2-blank outlier `fam=52` (`16.0 s` on 1 core), the 99 `b2` families run in **`2.93 s` (`bud=64`) / `5.34 s` (`bud=256`) / `15.33 s` (`bud=1024`)** at 16T (**`2.06×–5.90×` faster** than MAGPIE).

## Mechanism & Lessons
- **Lazy cross-set materialization** (`cs_ensure_synced`/`cs_lazy_pop`) + **TT/killer witness-first cutoffs** eliminated cross-set updates on ~97% of searched nodes, more than doubling search throughput.
- **Case 2 right-occupied-word GADDAG suffix walk** eliminated exponential blank branching on suffixes (`9DRYERS`, `14E`, `14W`), cutting `fam=52` 2-blank movegen from `19.4 ms → 11.9 ms` and halving `b1` PEG wall time.
- **Longest-first public-metadata batch scheduling** lifted `b1` 16-core scaling from `10.6× → 14.3×`; single-family 2-blank outliers (`fam=52`) remain serial per family and motivate within-family candidate/world parallelism in Phase 3.
- See full report in [notes/rung22-report.md](../../notes/rung22-report.md).
