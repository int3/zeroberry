# r16-step0-alleten-ply21

## Hypothesis
Check whether Mike Johnson's ply-21 fish `J11.(WO)E` in the famous Nigel Richards `ALLETEN` game was objectively superior to Zeroberry's top plays (which would imply a pre-endgame fishing valuation gap in `Q`/`AS`/`search`), or whether Mike genuinely blundered before Nigel's ply-22 turn.

## Setup
- Exact `bag == 0` endgame playout (`128k` movegen budget, `100.00%` exact across all 3 priors, `R = 4,096` paired CRN worlds per move) over 17 candidate moves (top 10 Stage-1 `AS-10L` moves + 7 fishing candidates including `J11.(WO)E`, `J11.(WO)T`, `J11.(WO)S`, `13H.TI`, `13H.SI`, `13H.SIT`, `13H.TIS`).
- Priors evaluated: `uniform`, `lagged_v5_x_qfull` (`v1.3` production belief; `exact_enum=True`, `n_unique_leaves=199`, `ESS=19.50`, `eff_beta=34.01`), and `oracle_alleten` (conditioning on Nigel's true hidden rack `ALLETEN`).

## Result
- **`uniform` (`100.00%` exact):** `#1 13H.TIE` (`12.52% ± 1.01%`) > `#2 9G.EE(K)` (`11.74%`, `z=-1.12`) > **`#9 J11.(WO)E` (`7.34% ± 0.79%`, `-5.19%`, `z=-8.12`)**.
- **`lagged_v5_x_qfull` (`100.00%` exact):** `#1 9G.EE(K)` (`11.25% ± 0.96%`), `#2 11E.(r)USE` (`10.29%`, `z=-1.59`), `#3 13H.TIE` (`10.05%`, `z=-1.83`) > **`#9 J11.(WO)E` (`7.60% ± 0.81%`, `-3.65%`, `z=-5.75`)**.
- **`oracle_alleten` (`100.00%` exact):** **`#1 13H.TIE` (`43.33% ± 1.52%`)** crushes `#2 13F.ETUI` (`18.29%`, `z=-25.32`) and **`#3 J11.(WO)E` (`15.70% ± 1.11%`, `-27.64%`, `z=-29.32`)**.

## Diagnosed Cause & Verdict
Mike's `J11.(WO)E` fish was a genuine blunder under every prior (`-5.2%` at `8.1σ` under uniform, `-3.7%` at `5.8σ` under `v1.3` belief, `-27.6%` at `29.3σ` vs Nigel's actual `ALLETEN`). Zeroberry's `Q`/`AS`/`search` correctly rated `13H.TIE` (`#2` by Stage-1 `AS-10L` at `19.17%`) well ahead of `J11.(WO)E` (`9.47%`). **No pre-endgame fishing valuation bug here.**
