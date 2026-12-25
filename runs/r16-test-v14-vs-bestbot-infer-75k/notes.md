# r16-test-v14-vs-bestbot-infer-75k — Pre-Registered Untouched 4,096-Pair (8,192-Game) TEST: Zeroberry v1.4 vs. Uncapped `bestbot-infer`

## Setup
- Strictly untouched, pre-registered held-out `TEST_SEED = 42` slice (`pair_offset = 75000..79095`, `4,096` pairs = `8,192` games, zero interim peeking).
- **Zeroberry `v1.4`** (`--weights-dir artifacts/weights/v1.4/nwl23`: W1 exactness + `Belief v5` DP lagged prior + Rung 16 `C1_proper` strictly zero-prior spread conditional stacking, `N=128`, `--compile`) vs. **uncapped `MacondoZig v1.0.2 bestbot-infer`** (`inferbudget = 200`, `movetime = 0`, `infertime = 0`, `--macondo-threads 3`).
- Executed across `64` workers (`8`/GPU across 8×H100 80GB, `--search-threads 2`) in `38,232s` (`10h 37m`).

## Results (`runs/r16-test-v14-vs-bestbot-infer-75k/eval.json`)
- **Win Rate:** **`51.39% ± 0.82%`** (`z = +3.33σ`, two-sided `p = 0.00088`, **`+9.6` Elo**)
- **Pairs:** `637` 2–0 vs `520` 0–2 (`655` won pairs vs `545` lost pairs, `2,896` splits; net **`+110` pairs**)
- **Spread:** **`+1.48 ± 1.41` pts** (`z = +2.05σ`, `419.95` vs `418.47`)
- **Close games (`<= 10` pts):** **`52.8%`** (`802` games)
- **Bag-0 lead:** `+2.55` pts (`WR | lead = 90.3%`, `WR | trail = 12.3%`)
- **Macondo verification:** `trunc = 0 / 68,450`, `mean_sims = 170.9`, `mean_bits = 1.289`
- **Latency (64 concurrent workers):** Zeroberry `p50 = 1.97s` vs Macondo `13.24s` (`6.7×` faster median), `mean = 9.31s` vs `14.12s` (`1.52×` faster mean).

## Verdict
**STRONG PASS (`+3.33σ`, `p = 0.00088`).** Replicates and improves on `v1.3` (`51.01% ± 1.17%`, Spread `+0.20` -> `v1.4` `51.39% ± 0.82%`, Spread `+1.48`, right in the `+0.2%–0.5%` WR gain predicted by the 240-game decision bank) while delivering `+4.11σ` stronger sealed human rack inference and flipping both iconic Nigel Richards positions (`ALLETEN` and `TRIGO`) to Nigel's plays.
