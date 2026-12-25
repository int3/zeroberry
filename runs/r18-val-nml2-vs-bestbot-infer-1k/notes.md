# r18-val-nml2-vs-bestbot-infer-1k

- **Hypothesis:** Confirm on a fresh `512`-pair (`1,024`-game) `VAL` slice (`VAL_SEED=100_000`, `pair_offset=200_000`) that the locked 0-new-parameter zero-prior Rung 18 winner (`A7_nml2_0p`: `belief_bma_agg_mode='nml2'`, `belief_eps=0.0`, zero stacking weights) + Rung 17 speed profile (`R17_2k_eoc64`) maintains a commanding lead over uncapped MacondoZig `v1.0.2` `bestbot-infer` (`inferbudget=200`, `trunc=0`).
- **Result (`512p = 1,024g`, `96w` on 8×H100, `5,908s`, `trunc=0/8,470`):**
  - **Win Rate:** **`51.81% ± 2.25%` (`+1.58σ`, `+12.6 Elo`)**
  - **Spread:** **`+3.79 ± 4.12 pts/game` (`+1.81σ`, `423.91` vs `420.12`)**
  - **Close games (`<=10` pts):** `53.1%` (`97` games); **`bag==0` lead:** `51.3%` (`+4.4 pts`)
  - **Latency:** ZeroBerry **`1.12s` p50 / `4.26s` mean** vs. Macondo **`26.56s` p50 / `26.87s` mean** (**`23.7×` faster p50 / `6.3×` faster mean**).
- **Takeaway:** Dropping all 19 tainted belief parameters from `v1.4` and replacing them with 0-new-parameter Shtarkov `NML2` preserves full external strength (and R17's `2×` speed gain) against uncapped `bestbot-infer`.
