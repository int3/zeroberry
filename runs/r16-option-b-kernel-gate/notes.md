# r16-option-b-kernel-gate

## Hypothesis
Fable + Astra 6.3 pre-registered kill-first gate testing whether Option B (1-param Lomax / Student-t heavy-tailed action likelihood `f(g) = (1 + beta*g/nu)^(-nu)`) or raw-WP gaps beat a free-weight 8-tier softmax mixture (`free8_lgt`) on 5-fold game-grouped CV true-rack action NLL across `bestbot_infer` (`128g`, `1,390t`) and `human_dev` (`59g`, `826t`; `69` `human_sealed_test` untouched).

## Result
- **Option B (`lomax_lgt`) DECISIVELY KILLED on BOTH populations:**
  - `bestbot_infer`: `lomax_lgt` vs `free8_lgt` = **`-0.207b [-0.242, -0.175]`** (`-0.095b` midgame, `-0.691b` late); even 12-knot monotone spline loses **`-0.332b`**!
  - `human_dev`: `lomax_lgt` vs `free8_lgt` = **`-0.177b [-0.230, -0.124]`** (`-0.139b` midgame, `-0.471b` late); monotone spline loses **`-0.181b`**!
  - Mechanism: Any single-kernel `f(gap)` shares one partition function `Z(R)`, so lifting tail weights inflates `Z(R)` across all mediocre moves, whereas a mixture of softmaxes gives each `beta` tier its own `Z_k(R)`.
- **`logit(WP)` cleanly beats raw `WP`:** `free8_wp` loses `-0.251b` (`bestbot_infer`, `-0.715b` on lopsided) and `-0.170b` (`human_dev`, `-0.511b` on lopsided).
- **Major Phase-Shift Discovery in `free8_lgt` vs shipped `unif8_lgt`:**
  - Empirical tier weights put `<2%` mass on `beta <= 2` (`bestbot_infer`: `[0.008, 0.0, 0.010, 0.063, 0.173, 0.053, 0.518, 0.173]`; `human_dev`: `[0.011, 0.0, 0.009, 0.243, 0.093, 0.299, 0.173, 0.171]`).
  - Global sharp weights gain hugely in **midgame (`bag >= 15`)**: **`+0.788b`** (`bestbot_infer`), **`+0.206b`** (`human_dev`), while **regressing in late game (`bag <= 14`)**: **`-0.527b`** (`bestbot_infer`), **`-0.145b`** (`human_dev`)!
  - Directly explains Gate 1's `CVaR5` degradation: strong players track 1-ply `Q` tightly in midgame (`beta ~ 16–64`) but diverge in `bag <= 14` when PEG/EG search/fishing dominates (`beta ~ 2–8`).

## Verdict
**KILL Option B (Lomax) and raw-WP gaps.** Next clean zero-state test: bag-phase-conditioned tier prior `pi(bag >= 15)` vs `pi(bag <= 14)` fit strictly on zero-prior self-play (`zb_search`) action evidence and evaluated on `lagged_v5_x_qfull` leave-bits vs matched-`CVaR5` frontier.
