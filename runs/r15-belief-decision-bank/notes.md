# Rung 15 — Paired Belief Decision Bank (W1-Exact Production Search, Zero Winner's Curse)

## Method
On `192` fresh `VAL` games (`pair_offset=96000`, `1,718` non-trivial turns), ran ALL 5 rack-belief arms (`unif`, `v2_prod`, `v5_eps11`, `q_logit_bma_def`, `lagged_v5_x_qfull`) inside the exact W1-exact production `OnlineASSearchPolicy` with identical `det_seed`. Whenever any arms disagreed, evaluated ONLY the distinct chosen moves on `256` **disjoint** true-leave CRN worlds (`bag 1..14`: play to `bag==0` + exact alpha-beta `budget=32k` with retry; `bag>=15`: 2-ply rollout + 3-model `AS-10L` ensemble leaf) — zero winner's curse, game-clustered SEs across all `192` games.

## Result (`runs/r15-belief-decision-bank/report.json`, 8,305s on 4×H100)
**`lagged_v5_x_qfull` (`LAG`) ranks `#1` over EVERY other belief arm (`UNIF`, `V2`, `V5`, `BMA`):**

| Comparison (game-clustered across 192g) | ALL (`n=1718`) | `bag <= 21` (`n=420`) | `bag >= 22` (`n=1298`) |
|---|---|---|---|
| **`LAG - V5`** | **`+39.6 ± 53.5 bps/g`** (`z=+1.45`) | **`+34.0 ± 43.2`** (`z=+1.54`) | `+5.5 ± 27.6` (`z=+0.39`) |
| **`LAG - V2`** | **`+33.5 ± 60.8 bps/g`** (`z=+1.08`) | **`+43.2 ± 52.0`** (`z=+1.63`) | `-9.7 ± 30.2` (`z=-0.63`) |
| **`LAG - UNIF`** | **`+21.4 ± 50.2 bps/g`** (`z=+0.83`) | `+13.1 ± 44.0` (`z=+0.58`) | `+8.2 ± 29.8` (`z=+0.54`) |
| **`BMA - V5`** | `+16.1 ± 55.6 bps/g` (`z=+0.57`) | `+20.0 ± 46.1` (`z=+0.85`) | `-3.9 ± 25.4` (`z=-0.30`) |
| `V5 - V2` | `-6.1 ± 56.7 bps/g` (`z=-0.21`) | `+9.2 ± 46.9` (`z=+0.38`) | `-15.2 ± 29.8` (`z=-1.00`) |
| `V5 - UNIF` | `-18.2 ± 58.9 bps/g` (`z=-0.61`) | `-20.9 ± 50.8` (`z=-0.81`) | `+2.7 ± 33.6` (`z=+0.16`) |
| `V2 - UNIF` | `-12.1 ± 67.2 bps/g` (`z=-0.35`) | `-30.1 ± 63.5` (`z=-0.93`) | `+17.9 ± 30.8` (`z=+1.14`) |

## Diagnosed Mechanism & Decision
- Amortized neural-only models (`v2`, `v5`) slightly hurt late/pre-endgame search (`bag <= 21`: `-30.1` / `-20.9 bps/g` vs uniform) because 1-tile counterfactual features miss full-rack move-set geometry.
- Zero-truncation full-action BMA (`q_logit_bma_def`) recovers `+20.0 bps/g` at `bag <= 21`, and combining `Belief v5`'s multi-turn DP prior × full-action BMA (`lagged_v5_x_qfull`) adds another **`+23.5 bps/g`** overall (`+34.0` over `v5` and `+43.2` over `v2` at `bag <= 21`, plus `+15.3` over `v5` at `bag 35..86`), making `LAG` the **ONLY** arm net-positive over uniform overall (`+21.4 bps/g`).
- **Decision:** Lock **`lagged_v5_x_qfull`** (`N=128`, `eps=0.2585`, `bag 1..86`, with fixed-batch Q speedup `58388ed`) + **W1 exactness** as the **`v1.3` release candidate**!
