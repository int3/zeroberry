# r8-test-z4a-vs-bestbot-infer1000-cv

- **Pre-registration:** `runs/r8-test-z4a-vs-bestbot-infer1000-cv/prereg.json` (`3cd6160`); fixed `512` pairs (`1,024` games), `TEST_SEED=42`, `pair_offset=35000..35511` (identical seeds to the first `512` pairs of `r8-test-z4a-vs-bestbot-infer`), uncapped `MacondoZig v1.0.2 bestbot-infer` with `--macondo-infer-budget 1000 --macondo-infer-time-ms 600000 --macondo-movetime-ms 900000`.
- **Macondo Diagnostics:** `infer ran=8,591`, `trunc=0`, `mean_sims=660.2` (vs. `170.9` at `budget=200`), `mean_bits=1.508` (`+0.213 bits` stronger rack inference vs. `1.295`), Macondo mean `36.47 s/mv` (`p95=87.79 s`, `2.61×` slower than `budget=200`).
- **Results (`512` pairs = `1,024` games):**
  - Raw `inferbudget=1000`: **`WR = 52.34% ± 2.22% (+2.07σ)`**, **`Spread = +2.96 ± 3.90 pts (+1.49σ)`**, `median = +4.5`, `close(<=10) = 54.1%`, `bag0_lead = +4.0 pts`.
  - Same `512` pairs at `inferbudget=200`: `WR = 53.08%`, `Spread = +2.82 pts` (`479 / 1,024 = 46.8%` identical-spread games, pair correlation `ρ = 0.658` WR / `0.647` spread).
  - **Paired delta (`infer=1000` − `infer=200`):** **`-0.73% ± 1.85% (z = -0.78)`** WR, **`+0.14 ± 3.24 pts (z = +0.08)`** Spread.
  - **Pre-registered unbiased control-variate estimate ($\beta = 1$, anchored to `4,096p` `51.57% ± 0.81%`):**
    - **`p_1000_CV = 50.84% ± 1.91% (z = +0.86, p = 0.39)`**
    - **`Spread_1000_CV = +1.80 ± 3.35 pts (z = +1.05, p = 0.29)`**
- **Takeaway:** Raising Macondo's `inferbudget` `5×` (`200 → 1000`, `+0.213 bits`, `2.6×` slower) produced no statistically significant drop vs. `R8-Champ-Z4a` (`-0.73% ± 1.85%` WR, `+0.14 ± 3.24 pts` spread), and every estimator remains positive (`52.34%` raw, `50.84%` CV, `+1.80 pts` spread CV). However, `512` CV pairs (`±1.91%` CI) is not yet tight enough to exclude `50.0%` at 95% confidence against `inferbudget=1000`; formal proof vs. `inferbudget=1000` is deferred to Rung 9.
