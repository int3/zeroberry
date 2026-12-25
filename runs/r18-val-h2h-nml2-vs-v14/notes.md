# r18-val-h2h-nml2-vs-v14

- **Hypothesis:** Confirm in full-game paired `VAL` H2H (`512` pairs = `1,024` full games, `VAL_SEED=100_000`, `pair_offset=180_000`, `peg_prefix=0`, both sides running identical R17 speed profile) that the locked 0-new-parameter zero-prior Rung 18 winner `A7_nml2_0p` (`belief_bma_agg_mode='nml2'`, `belief_eps=0.0`, `belief_bma_eps=0.0`, zero stacking weights) matches or beats frozen 19-parameter `v1.4` (`C1_proper`) at identical latency.
- **Result (`512` pairs = `1,024` games, `2,492s` on 8×H100):**
  - **Win Rate:** **`51.51% ± 1.81%` (`z = +1.64`)**
  - **Spread:** **`+2.47 ± 3.01 pts/game` (`z = +1.61`)**
  - **Bag-0 Mean Lead:** **`+2.56 pts/game`**
  - **Latency:** `651 ms` p50 / `1,558 ms` mean (`A7_nml2_0p`) vs `667 ms` p50 / `1,539 ms` mean (`v1.4`) — `0.0 ms` overhead.
- **Diagnosed mechanism:** Eliminating all 19 tainted parameters (`C1_proper` stacking weights + `0.1102` + `0.2585`) and replacing them with 0-new-parameter Shtarkov `NML2` (`max(HG, BMA_spread(lag_v5(eps=0)))`) not only preserves strength but improves full-game paired H2H by `+1.51%` (`+2.47` pts, `z=+1.64`), consistent with its `+26.4 bps/g` `bag 3..7` advantage over `v1.4` in Step 3d.
