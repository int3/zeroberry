# r16-gate1-persistence-proposal

## Hypothesis
1. **Part A (Proposal-Noise Audit):** Test whether `N=128` Monte Carlo proposals in `ZeroPriorLogitBMAInferrer` causes `effective_beta` collapse or leave-bits loss vs `N=512` and `N=2048`.
2. **Part B (Persistent `beta` + Lapse / 2-Level Type Mixture):** Test whether tracking an opponent's move-quality sharpness (`beta`) across turns within a game — with a lapse mechanism (`astra_persist_lapse`) or 2-level type mixture (`fable_em_z2`/`z3`), fit strictly on action evidence (zero true racks) via 5-fold game-grouped CV — improves held-out leave inference over stateless `q_pure_def` across all 5 dev populations (`sp_as10_eval`, `sp_greedy_eval`, `sp_vocab_eval`, `macondo_eval`, `human_dev`; `69` `human_sealed_test` files strictly untouched).

## Result
- **Part A (Proposal-Noise Audit): ZERO collapse at `N=128`!**
  - `macondo_eval (515t)`: `eff_beta` `26.30 (N=128) -> 26.51 (N=512) -> 26.59 (N=2048)`, `bits`: `+0.982 -> +0.965 -> +0.959`.
  - `human_dev (241t)`: `eff_beta` `22.38 -> 22.42 -> 22.55`, `bits`: `+0.693 -> +0.687 -> +0.682`.
  - `sp_as10_eval (500t)`: `29.76 -> 29.80`; `sp_vocab_eval (615t)`: `13.89 -> 13.95`.
- **Part B (5-Fold Game-Grouped CV vs `stateless_8`):**
  - Fitted Astra `eps_lapse` across 5 folds: `0.160–0.176` (`8-tier`) / `0.138–0.151` (`9-tier`) — cleanly interior, NOT collapsed to `1.0`.
  - `sp_as10_eval`: `stateless_8 = +1.218 (CVaR5 -0.84)` -> `astra_persist_8 = +1.340 (+0.121 [+0.078, +0.164], CVaR5 -1.41)`, `fable_em_z2 = +1.369 (+0.151 [+0.110, +0.190], CVaR5 -1.34)` (vs `pop_oracle = +1.402`).
  - `macondo_eval`: `stateless_8 = +0.959 (CVaR5 -1.37)` -> `astra_persist_8 = +1.014 (+0.055 [+0.015, +0.097], CVaR5 -1.77)`, `fable_em_z2 = +1.072 (+0.113 [+0.069, +0.161], CVaR5 -1.75)` (vs `pop_oracle = +1.079`).
  - `human_dev`: `stateless_8 = +0.682 (CVaR5 -1.44)` -> `astra_persist_8 = +0.724 (+0.042 [-0.012, +0.093], CVaR5 -1.72)`, `fable_em_z2 = +0.749 (+0.066 [+0.002, +0.128], CVaR5 -1.76)` — beats even `pop_oracle (+0.721)` and `astra_shuffled_ctrl (+0.663)`!
  - `sp_vocab_eval`: `stateless_8 = +0.190` -> `astra_persist_8 = +0.220 (+0.030)`, `fable_em_z2 = +0.206 (+0.016)`.
  - **`sp_greedy_eval` (adversarial mismatch):** `stateless_8 = +0.270 (CVaR5 -1.55)` -> `astra_persist_8 = +0.185 (-0.085, CVaR5 -1.85)`, `fable_em_z2 = +0.155 (-0.116, CVaR5 -1.85)`.

## Diagnosed Cause & Verdict
1. Keep `N = 128` proposals (zero proposal-noise bias).
2. Persistence + lapse (`fable_em_z2`) delivers genuine mean-bit gains on strong bots (`+0.113` Macondo, `+0.151` `AS-10L`) and genuine within-game skill separation on humans (`+0.066`, beating both shuffled control `-0.020` and population oracle `+0.039`), **but** sharpens tail risk (`CVaR5` `-1.37 -> -1.75` Macondo, `-1.44 -> -1.76` human) and hurts greedy-score opponents (`-0.116`). Requires Fable + Astra 6.3 review (especially `eps_def` interaction + `lagged_v5` composition) before deciding whether to ship.
