# r14-iconic-nigel-qfull — `100%`-Exact `bag == 0` Verification on `ALLETEN` Ply 22 & `TRIGO` Ply 22

**Script:** `scripts/r14_verify_iconic_nigel_qfull.py` (`R = 4,096` paired CRN worlds, `128k` MovegenBudget exact `bag == 0` alpha-beta → **`100.00%` exact solves across ALL 10 position × prior cells!**)
**Fixed Bug Included:** Includes the `zeroberry/gcg_redactor.py` play-through marker fix (`tiles_arr[k] = 0` vs board letter) + `D11.ALLEE` on `ALLETEN` + `Belief v5` (`v5_eps11`) + stateless `ZeroPriorLogitBMAInferrer` (`q_logit_bma_def`).

## Results (`R = 4,096`, `100.00%` exact `bag == 0`)

### 1. `ALLETEN` Ply 22 (`02_johnson_richards_55430.gcg`, `bag = 7`, Nigel up `+53`)
- **`uniform`:** `#1 B6.ALLEE` (`87.24% ± 1.02%`) beats `#2 ex.EELLNT` (`83.84%`, `z = -4.79`); `D11.ALLEE` `#14` (`67.87%`); Macondo's `8K.(YE)NTE` `#15` (`66.70%`, `z = -23.99`).
- **`belief_v2_fixed` (post-redactor fix!):** `#1 B6.ALLEE` (`76.48%`) is **statistically tied (`z = -1.00`)** with Nigel's `#2 ex.EELLT` (`75.63%`), `#3 ex.EELLNT` (`75.55%`), `#4 ex.ELLT` (`75.49%`); `8K.(YE)NTE` `#13` (`64.59%`, `z = -12.36`); `D11.ALLEE` `#15` (`48.06%`).
- **`belief_v5_cal` (`ep4-s1, eps=0.1102`):** `#1 B6.ALLEE` (`75.35%`) is **statistically tied (`z = -0.99`)** with `#2 ex.EELLNT` (`74.49%`), `#3 ex.ELLT` (`74.46%`), `#4 ex.LLNT` (`74.01%`), `#5 ex.EELLT` (`73.74%`); `8K.(YE)NTE` `#13` (`62.49%`, `z = -13.28`); `D11.ALLEE` `#15` (`50.38%`).
- **`q_logit_bma_def` (stateless, 1-turn only):** `#1 B6.ALLEE` (`86.02%`) vs `#2 ex.EELLT` (`80.85%`) — demonstrating why multi-turn `Belief v5` history (`lagged_v5_x_qfull`) matters on 1-tile plays like `J11 (WO)E +6`.
- **`oracle DUSTIER`:** `#1 B6.ANELE` (`100.00%`), `#2 B6.ALLEE` (`97.72%`), `#3 ex.AEELLNT` (`94.17%`), `#5 D11.ALLEE` (`89.89%`), `#6 ex.EELLT` (`89.65%`), `#14 8K.(YE)NTE` (`64.09%`, `z = -47.90`).

### 2. `TRIGO` Ply 22 (`00_schoenbrun_richards_2013_trigo.gcg`, `bag = 6`, Nigel trailing `-56`)
- **`uniform`:** **`#1 15B.TRIGO (+9)` (`52.62% ± 1.53%`)** decisively beats `#2 D4.GROT` (`47.55%`, `Δ = +5.08%`, **`z = +5.66`**) and `#3 C1.I(N)GOT` (`47.09%`, `z = -6.34`).
- **`q_logit_bma_def`:** **`#1 D4.GROT` (`38.51%`) & `#2 15B.TRIGO` (`38.48%`) in a dead heat (`Δ = -0.04%`, `z = -0.04`)**, beating `#3 C1.I(N)GOT` (`36.15%`, `z = -2.88`) and `#4 3K.(BE)IG(Y)` (`34.97%`, `z = -3.58`).
- **`belief_v5_cal` / `belief_v2_fixed`:** `#1 D4.GROT` (`37.89% / 36.39%`) & `#2 15B.TRIGO` (`36.98% / 35.50%`) statistically tied (`z = -1.05 / -1.03`), crushing `#3 D4.TROG` (`32.63%`, `z = -9.13`).
- **`oracle CGINNST`:** `#1 M1.TEG` (`67.52%`) vs `#2 3K.(BE)IG(Y)` (`65.70%`, `z = -1.98`); `15B.TRIGO` `34.08%`.
