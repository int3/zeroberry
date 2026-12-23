# Rung 15 — High-N (`R = 16,384`) Exact `bag == 0` Certification of Iconic Nigel Richards Positions

## Setup
`R = 16,384` paired CRN worlds per candidate (`eg_budget = 128,000` with retry -> **`100.00%` exact `bag == 0` across all 10 cells / ~2.2M exact alpha-beta solves**, `6h43m` on 4×H100), comparing strictly zero-leak priors:
- `uniform`, `belief_v5_cal` (`eps=0.1102`), `q_logit_bma_def` (`N=1024, eps=0.2585`), **`lagged_v5_x_qfull`** (using Nigel's own turn `t-1` rack `FUNATEN` / `?EIIKOR` to prime the exact DP lagged prior, zero opponent rack leakage), and `oracle` (diagnostic).

## Results (`runs/r15-iconic-nigel-16k/report.json`)

### 1. ALLETEN Ply 22 (`02_johnson_richards_55430.gcg`, `bag=7`, Nigel `ALLETEN`, +53)
| Prior (`exact=100.00%`) | `#1` Move (WP ± 95% CI) | `#2` Move (`Δ`, `z`) | `ex.EELLT` (Nigel) | `8K.(YE)NTE` (Macondo 15-ply) | `D11.ALLEE` |
|---|---|---|---|---|---|
| `uniform` | `B6.ALLEE` (`87.74% ± 0.50%`) | `ex.EELLNT` (`-3.38%`, `z=-9.64`) | `#4` (`83.46%`, `-4.28%`, `z=-12.11`) | `#15` (`67.28%`, `z=-47.81`) | `#14` (`68.58%`) |
| `belief_v5_cal` | `ex.EELLNT` (`74.89% ± 0.66%`) | `ex.ELLT` (`-0.23%`, `z=-0.56`); `#3 B6.ALLEE` (`74.35%`, `z=-1.23`) | `#4` (`73.55%`, `-1.34%`, `z=-3.42`) | `#13` (`62.79%`, `z=-25.52`) | `#15` (`51.76%`) |
| `q_logit_bma_def` | `B6.ALLEE` (`85.59% ± 0.53%`) | `ex.EELLNT` (`-3.33%`, `z=-9.06`) | `#3` (`81.64%`, `-3.95%`, `z=-10.66`) | `#14` (`66.77%`, `z=-42.69`) | `#15` (`65.76%`) |
| **`lagged_v5_x_qfull`** | **`B6.ALLEE` (`81.01% ± 0.60%`)** | **`B6.ANELE` (`77.76%`, `-3.24%`, `z=-8.90`)** | `#4` (`77.32%`, `-3.69%`, `z=-9.13`) | `#13` (`64.87%`, `z=-34.70`) | `#15` (`59.90%`) |
| `oracle` (`DUSTIER`) | `B6.ANELE` (`100.00% ± 0.00%`) | `B6.ALLEE` (`97.65%`, `-2.35%`) | `#6` (`88.96%`, `-11.04%`) | `#14` (`64.81%`, `z=-94.32`) | `#5` (`90.47%`) |

- **Headline:** `lagged_v5_x_qfull` is the **only** public belief prior whose top-2 (`#1 B6.ALLEE`, `#2 B6.ANELE`) matches `oracle`'s exact top-2 (`B6.ANELE`, `B6.ALLEE`), beating Nigel's exchanges by `+3.4–3.7%` (`z = -8.4/-9.1`) and crushing Macondo 15-ply's `#1 8K.(YE)NTE` (`-16.1%`, `z = -34.7`). Under `belief_v5_cal` alone, `ex.EELLNT`, `ex.ELLT`, and `B6.ALLEE` remain statistically tied (`z = -1.23`).

### 2. TRIGO Ply 22 (`00_schoenbrun_richards_2013_trigo.gcg`, `bag=6`, Nigel `?EGIORT`, -56)
| Prior (`exact=100.00%`) | `#1` Move (WP ± 95% CI) | `#2` Move (`Δ`, `z`) | `15B.TRIGO` Rank & WP |
|---|---|---|---|
| `uniform` | **`15B.TRIGO` (`53.01% ± 0.76%`)** | `D4.GROT` (`47.74%`, `-5.27%`, `z=-11.66`) | `#1` (`53.01%`) |
| `belief_v5_cal` | `D4.GROT` (`38.30% ± 0.74%`) | `15B.TRIGO` (`35.69%`, `-2.61%`, `z=-5.99`) | `#2` (`35.69%`) |
| `q_logit_bma_def` | `D4.GROT` (`39.00% ± 0.74%`) | `15B.TRIGO` (`37.24%`, `-1.76%`, `z=-4.07`) | `#2` (`37.24%`) |
| **`lagged_v5_x_qfull`** | `D4.GROT` (`35.50% ± 0.73%`) | **`15B.TRIGO` (`34.43%`, `-1.07%`, `z=-2.53`)** | `#2` (`34.43%`, closest to `oracle`'s `33.86%`!) |
| `oracle` (`CGINNST`) | `M1.TEG` (`67.94% ± 0.69%`) | `3K.(BE)IG(Y)` (`64.83%`, `-3.11%`) | `#9` (`33.86%` vs `D4.GROT` `#10` `26.87%` -> `+7.0%` over `GROT`!) |
