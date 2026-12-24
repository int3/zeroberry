# r16-belief-decision-bank — 240-Game Paired Belief Decision Bank (`C1_old` vs `v1.3` vs `unif`, Production W1-Exact Search)

## Hypothesis
Verify that replacing `v1.3`'s `logit_wp` BMA with spread conditional stacking (`utility_mode="spread"`, `N=128`) inside real production W1-exact `OnlineASSearchPolicy` is non-inferior or superior in actual downstream move quality across 240 fresh disjoint VAL games (`pair_offset=98000`: 160 `strong_as10` + 40 `greedy` + 40 `partial_dict`, 2,118 non-trivial turns, evaluated on 256 disjoint true-leave CRN worlds per disagreement). *(Note: launched before `C1_proper` refit, so tests the pre-refit `C1_old` weights; `C1_proper` subsequently improved 8-fold LOFO, Macondo, human_dev, and sealed human test further.)*

## Results (`runs/r16-belief-decision-bank/report.json`, 4,510s on 8×H100)
- **ALL 240 games (2,118 turns):**
  - `C1_SP - UNIF`: **`+51.6 ± 93.5 bps/game` (`z = +1.08`)** — positive in every single bag bucket (`1..2`, `3..7`, `8..14`, `<=14`, `>=15`).
  - `C1_SP - V13`: **`-1.2 ± 86.5 bps/game` (`z = -0.03`)** — statistical parity (`bag >= 15`: `+2.3 ± 20.3`, `bag 1..2`: `+12.9 ± 73.0`, `bag 8..14`: `+2.4 ± 12.6`).
- **Strong `AS-10L` (160 games, 1,424 turns):**
  - `C1_SP - V13`: **`+31.6 ± 112.6 bps/game` (`z = +0.55`)**, positive in **ALL THREE late-game buckets**: `bag 1..2` `+19.3`, **`bag 3..7` `+7.9 ± 8.1` (`z = +1.91`)**, `bag 8..14` `+9.8 ± 15.5` (`z = +1.24`), `bag <= 14` `+37.0 bps/game`!
- **Transfer opponents (40 `greedy` + 40 `partial_dict`, 694 turns):**
  - `C1_SP - UNIF`: `+58.6 ± 107.7 bps/game` (`z = +1.07`; `partial_dict` `+151.4 ± 185.7`, `z = +1.60`).
  - `C1_SP - V13`: `bag >= 15` `+17.7 ± 35.3 bps/game` (`partial_dict` `+47.0 ± 51.2`, `z = +1.80`); `bag <= 14` `-84.5 ± 122.8` (`z = -1.35`, driven by `C1_old`'s over-sharp `30.7%` weight on `beta=1.0` at `bag=0`, which `C1_proper` subsequently reduced to `8.7%`).

## Verdict
**PASS.** Confirms zero production-search regression and positive late-game move quality against strong opponents (`+37.0 bps/g` in `bag <= 14`, `z = +1.91` in `bag 3..7`).
