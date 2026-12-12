# Rung 5 Phase A — Baseline H2H vs Macondo (`VAL_SEED=100_000`)

**Hypothesis:** Benchmark our Rung 4 zero-prior, zero-search champions (`ZeroBerry-Q` `1.78M` single-pass `55.43%` TEST; `ZeroBerry-AS` `4.50M` top-12 `57.16%` TEST) head-to-head against Macondo `v1.0.2` (`macondo-zig` SIU + `macondo-tf` / `macondo-tf-selfplay` ONNX on H100 GPU) under matched paired seeds (`VAL_SEED=100_000`) and measured wall-clock ms/move.

## Results (`VAL_SEED=100_000`, paired seeds; uncontended p50 ms/mv in parens)

| Matchup | Pairs | ZeroBerry WR ± 95% CI | ZeroBerry Spread ± 95% CI | Latency p50 (uncontended) |
|---|---:|---:|---:|---|
| Calibration: Classic HastyBot vs `macondo-tf` | 2,000 | `41.21% ± 1.26%` (`macondo-tf` **`58.79%`**) | `-10.62 ± 2.23` (`425.4` vs `436.0`) | `0.35 ms` vs `11.1 ms` |
| `ZeroBerry-Q` (`1.78M`) vs `macondo-tf` (`9.6M`) | 2,000 | **`49.90% ± 1.26%`** (`-0.16σ`) | **`+2.93 ± 2.14`** (`+2.69σ`) | **`4.88 ms`** vs `11.18 ms` |
| `ZeroBerry-AS` (`4.50M` K=12) vs `macondo-tf-selfplay` (`3.7M`) | 2,000 | **`49.56% ± 1.17%`** (`-0.73σ`) | **`+1.68 ± 2.03`** (`+1.63σ`) | **`8.69 ms`** vs `~11 ms` |
| `ZeroBerry-AS` (`4.50M` K=12) vs `macondo-tf` (`9.6M`) | 2,000 | `48.88% ± 1.20%` (`-1.83σ`) | `+1.44 ± 2.08` (`+1.35σ`) | **`8.69 ms`** vs `11.09 ms` |
| `ZeroBerry-AS` vs `macondo-sim2` (`c=15, 100ms`) | 250 | **`54.40% ± 3.39%`** (`+2.54σ`) | **`+8.53 ± 6.46`** (`+2.59σ`) | **`8.69 ms`** vs `105 ms` |
| `ZeroBerry-AS` vs `macondo-sim2` (`c=50`, uncapped Stop99) | 250 | **`50.90% ± 3.27%`** (`+0.54σ`) | **`+2.57 ± 5.77`** (`+0.87σ`) | **`8.69 ms`** vs **`748 ms`** |
| `ZeroBerry-AS` vs `macondo-sim5` (`c=15, 250ms`) | 150 | `59.67% ± 4.44%` (`+4.27σ`) | `+27.29 ± 8.34` (`437.6` vs `410.3`) | `8.69 ms` vs `255 ms` |

## Diagnosed Mechanisms

1. **Calibration passed:** `macondo-tf` scored `58.79% ± 1.26%` vs Classic HastyBot, matching its published `58.42% ± 0.18%` (`0.58σ`).
2. **Positive spread (`+1.4` to `+2.9` pts) vs `~49–50%` WR against `macondo-tf`:** Both ZeroBerry tracks currently use `rank_mode="hybrid"` (maximizing expected spread when `bag > 21`), whereas `macondo-tf` maximizes win probability on every turn. Maximizing spread inflates blowout margins while sacrificing ~1–2 pp WR in close/behind positions; testing `rank_mode="wdl"` + adding an exact `bag == 0` solver (`MAGPIE/endgame.c`) directly targets this gap.
3. **Time-capped CPU sim starvation:** At `250 ms` on 1 CPU thread, `sim5` (`c=100` or `go auto`) scored only `353–360` due to <2 rollouts/candidate (winner's curse); reducing to `c=15` recovered `sim5` to `410.3`, still losing `59.7%` to zero-search `ZeroBerry-AS`. Even **uncapped** 2-ply `macondo-sim2` (`748 ms` p50, `1,371 ms` mean — >100× slower) trailed `ZeroBerry-AS` (`50.90% / +2.57`). Fair `5-ply` benchmarks require multi-threaded/uncapped Macondo (`--macondo-threads 8..16`) once ZeroBerry has online search.
