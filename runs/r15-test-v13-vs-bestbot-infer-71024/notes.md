# r15-test-v13-vs-bestbot-infer-71024

## Setup
- Pre-registered second untouched `TEST_SEED=42` slice (`pair_offset=71024`, `1,024` pairs = `2,048` games) of frozen `Zeroberry v1.3` (`--weights-dir artifacts/weights/v1.3/nwl23`, `W1 exactness` + `Belief v5` + `lagged_v5_x_qfull` `N=128`) vs uncapped `MacondoZig v1.0.2 bestbot-infer` (`inferbudget=200`, `movetime=0`, `infertime=0`, `trunc=0`).

## Result
- **Slice 2 (`71024`, `1,024p`):** `WR = 50.49% ± 1.70%` (`+0.56σ`), `Spread = -0.61 ± 2.91` (`418.41 vs 419.02`), `close(<=10) = 49.8% (209g)`, `agent p50 = 1.11s` vs `macondo p50 = 8.57s`, `mean = 5.93s vs 9.59s`, `trunc = 0`.
- **Pooled Pre-Registered Untouched `TEST` (`70000..72047`, `2,048` pairs = `4,096` games, `trunc = 0`):**
  - **`WR = 51.01% ± 1.17%`** (`z = +1.70`, two-sided `p = 0.089`, `+7.0` Elo)
  - **Pairs:** `317` 2–0 vs `273` 0–2 (`1,458` splits; net `+44` pairs)
  - **`Spread = +0.20 ± 2.02`** (`z = +0.19`)
  - **Latency:** `p50 = 1.12s` vs `8.62s` (`7.7×` faster median), `mean = 5.96s` vs `9.46s` (`1.59×` faster mean).

## Verdict
Statistically consistent with `v1.1`'s `4,096p` `TEST` (`51.57% ± 0.81%`, diff `-0.56% ± 1.42%`, `z = -0.77`) and `v1.3 vs v1.2` `VAL` H2H (`49.90% ± 1.66%`), while delivering `2.75×` faster median latency than `v1.1`, `2.75×` stronger sealed human rack belief (`+0.844b`), and certified `bag 0–2` endgame exactness.
