# Rung 15 — Disjoint `VAL` `v1.3` vs. Uncapped Macondo `bestbot-infer` (`VAL offset=80512`, `512` pairs)

## Setup
Fresh disjoint `512`-pair (`1,024`-game) `VAL` block (`VAL_SEED=100000, pair_offset=80512`) expanding `r15-val-v13-vs-bestbot-infer-80k` to a full **`1,024`-pair (`2,048`-game)** `VAL` benchmark of `Zeroberry v1.3` (`W1 exactness` + `lagged_v5_x_qfull`) vs uncapped `MacondoZig v1.0.2 bestbot-infer` (`inferbudget=200`, `trunc=0`).

## Result (`runs/r15-val-v13-vs-bestbot-infer-80512/eval.json`, 12,881s on 4×H100)
- **Fresh `80512..81023` (`512p = 1,024g`)**: **`WR = 53.27% ± 2.26%` (`+2.84σ`)**, **`Spread = +3.17 ± 4.05` (`+1.53σ`)**, `median_sp = +7.0`, `close(<=10) = 52.3% (108g)`, `bag0_lead = 52.1% (+5.9pt)`, `p50 = 1,103 ms` vs Macondo `8,607 ms` (`7.8×` faster median!), `mean = 6,201 ms` vs `9,759 ms` (`1.57×` faster mean!).
- **Combined `1,024` `VAL` pairs (`2,048` games, `80000..81023`, `trunc=0`):**
  - **Win Rate:** **`52.56% ± 1.61%`** (**`z = +3.11`, `p = 0.00185`, `+17.8` Elo**)
  - **Arms:** **`168` 2–0 vs `116` 0–2** (`729` splits — **`+52` net 2–0 sweeps**)
  - **Spread:** **`+2.32 ± 2.87 pts`** (`z = +1.59`)
  - **`close(<=10)`:** **`57.4%`** (`203` games) | **`bag0_lead`:** **`+4.25 pts`**
