# r16-crab2-prior-lik-diag

## Hypothesis
Test Fable's Crab #2 diagnostic: whether `lagged_v5_x_qfull` (`v1.3` production belief) double-counts or over-sharpens information between the lagged `Belief v5` prior (`log_v5`) and the exact all-legal `ZeroBerry-Q` BMA likelihood (`lp_q`) across bag regimes (`ALL`, `bag >= 35`, `15..34`, `8..14`, `3..7`, `1..2`), keeping the combinatorial hypergeometric base measure strictly outside the exponents (`a`, `b`).

## Setup
- 5-fold game-grouped CV across `sp_as10_eval` (`64g`, `521` turns), `macondo_eval` (`64g`, `515` turns), and `human_dev` (`49g`, `241` turns; `69` `human_sealed_test` games untouched), `N = 128` proposals, shipped `defensive_eps = 0.2585`.
- Arms: `lagged_v5_only (1,0)`, `qfull_only (0,1)`, `product_1_1 (1,1 shipped v1.3)`, `exp_ab_global` (2-param `(a, b)` fit OOF), `exp_ab_split14` (separate `(a, b)` for `bag >= 15` vs `<= 14`).

## Result
- **Exact Bayes' rule `product_1_1` beats `qfull_only` across ALL 3 populations and ALL bag buckets, with virtually unchanged `CVaR5`:**
  - `sp_as10_eval`: `qfull_only = +1.306` -> `product_1_1 = +1.461 (+0.155 [+0.109, +0.202], CVaR5 -0.98 vs -0.92)`.
  - `macondo_eval`: `qfull_only = +0.981` -> `product_1_1 = +1.084 (+0.103 [+0.054, +0.152], CVaR5 -1.38 vs -1.35)`; even `bag 1–2` improves `+0.260 -> +0.394`.
  - `human_dev`: `qfull_only = +0.701` -> `product_1_1 = +0.788 (+0.087 [+0.022, +0.157], CVaR5 -1.45 vs -1.43)`.
- **Zero double-counting:** Fitted `a_v5` is `>= 1.0` across every population (`human_dev ~ 1.05`, `macondo ~ 1.17`, `sp_as10 ~ 1.78`), never `< 1.0`.
- **Exponent tempering (`exp_ab_global` / `exp_ab_split14`) fails robustness:** Gives `+0.002b [-0.044, +0.049]` on `human_dev`, regresses on late-game Macondo (`bag 8..14`: `-0.176b`, `bag 1..2`: `-0.047b`), and severely degrades `CVaR5` everywhere (`sp_as10 -0.98 -> -1.80`, `macondo -1.38 -> -1.80`, `human_dev -1.45 -> -1.73`).

## Verdict
**KILL exponent tempering; KEEP exact Bayes' rule `product_1_1` (`a=1, b=1`) shipped in `v1.3`.** Zero double-counting and strictly positive multi-turn synergy across every bag regime and population.
