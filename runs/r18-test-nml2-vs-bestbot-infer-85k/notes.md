# r18-test-nml2-vs-bestbot-infer-85k — Pre-Registered Untouched 4,096-Pair (8,192-Game) TEST: ZeroBerry R18 (`NML2` + R17 Speed) vs. Uncapped `bestbot-infer`

- **Setup:** Strictly untouched, pre-registered held-out `TEST_SEED = 42` slice (`pair_offset = 85000..89095`, `4,096` pairs = `8,192` games, zero interim WR peeking).
  - **ZeroBerry R18 (`A7_nml2_0p + R17_2k_eoc64`):** `belief_bma_agg_mode = "nml2"`, `belief_eps = 0.0`, `belief_bma_eps = 0.0`, zero stacking weights (0 new parameters, exact `-1.000` bit floor; eliminates all 19 tainted `v1.4` parameters) + R17 speed profile (`late_s1_eg_movegen_budget=2000`, `late_s1_eg_retry=False`, `late_eoc=True`, `eoc_prune_cands=True`, `late_eoc_chunk_worlds=64`, `--compile`).
  - **Opponent:** Uncapped `MacondoZig v1.0.2 bestbot-infer` (`inferbudget = 200`, `movetime = 0`, `infertime = 0`, `--macondo-threads 3`).
  - **Runtime:** `64` workers (`8`/GPU across 8×H100 80GB, `--search-threads 2`) in `33,641s` (`9h 21m`, `74.76` GPU-h).
- **Results (`runs/r18-test-nml2-vs-bestbot-infer-85k/eval.json`):**
  - **Win Rate:** **`51.62% ± 0.84%`** (`z = +3.78σ`, two-sided `p = 0.000157`, **`+11.2` Elo**)
  - **Pairs:** `675` 2–0 vs `548` 0–2 (`701` won vs `563` lost, `2,832` splits; net **`+138` pairs**)
  - **Spread:** **`+1.49 ± 1.47` pts** (`z = +1.99σ`, `420.18` vs `418.69`, median `+3.0`)
  - **Close games (`<= 10` pts):** **`54.5%`** (`774` games); **Bag-0:** `+2.51` pts (`WR | lead = 90.7%`, `WR | trail = 12.4%`)
  - **Macondo verification:** `trunc = 0 / 68,209`, `mean_sims = 170.4`, `mean_bits = 1.282`
  - **Latency (64w):** ZeroBerry `p50 = 1.63s` / `mean = 5.94s` vs Macondo `13.48s` / `14.70s` (`8.3×` faster median / `2.47×` faster mean than Macondo; `1.57×` faster mean than `v1.4`'s `9.31s`).
- **Verdict:** **DECISIVE PASS (`+3.78σ`, `p = 0.000157`).** Highest 8,192-game held-out `TEST` win rate in ZeroBerry history — beating tainted `v1.4` (`51.39%`, `+9.6` Elo) while eliminating all 19 hand-picked/tainted belief parameters and running `1.57×` faster mean under identical 64w cluster conditions.
