# r16-phase-beta-frontier-gate

## Hypothesis
Test whether replacing the a-priori uniform `1/8` prior over `{0.5, 1, 2, 4, 8, 16, 32, 64}` in `ZeroPriorLogitBMAInferrer` with a zero-state, bag-aware empirical prior `pi(bag)` — fit STRICTLY on zero-prior self-play (`zb_search`, 256 disjoint games) action evidence ONLY (ZERO Macondo/human fitting, ZERO `human_sealed_test` touched, `0.00 ms` runtime overhead!) — dominates shipped `v1.3` (`unif8`) on the `(mean_bits, CVaR5)` Pareto frontier inside the actual shipped `lagged_v5_x_qfull` composition.

## Fitted Zero-Prior Priors (`zb_search` action evidence ONLY, `beta = 0.5..64`)
- `zb_global`: `[0.002, 0.003, 0.005, 0.027, 0.083, 0.045, 0.499, 0.337]`
- `zb_ge15`:   `[0.001, 0.001, 0.002, 0.003, 0.009, 0.182, 0.305, 0.497]` (98% on `beta >= 16`)
- `zb_le14`:   `[0.004, 0.004, 0.017, 0.068, 0.581, 0.037, 0.264, 0.025]` (58% on `beta = 8`, 26% on `32`)
- `zb_smooth_bag`: smoothly transitions `b=50` (`[0,0,0,0,0.01,0.18,0.37,0.45]`) -> `b=10` (`[0,0,0,0.05,0.27,0.49,0.17,0.01]`) -> `b=3` (`[0,0,0,0.27,0.58,0.14,0.02,0]`).

## Result (Strictly OOD inside shipped `lagged_v5_x_qfull`)
- **`macondo_eval` (`128` disjoint games) — MASSIVE FRONTIER DOMINANCE:**
  - Shipped `v1.3` (`unif8` @ `eps=0.2585`): **`+1.188b` (`CVaR5 -1.34`)**
  - **`zb_smooth_bag` @ `eps=0.35`**: **`+1.390b` (`+0.202b` higher!)**, **`CVaR5 = -1.29` (SAFER tail!)**
  - **`zb_phase2` @ `eps=0.35`**: **`+1.362b` (`+0.174b` higher!)**, **`CVaR5 = -1.32` (SAFER tail!)**
  - Beats `unif8` in **BOTH** `bag >= 15` (`+1.714 vs +1.393` @ `0.2585`) AND `bag <= 14` (`+0.571 vs +0.491` for `zb_phase2`, `+0.553` for `zb_smooth_bag`; whereas `zb_global` regressed `-0.064` in `bag <= 14`).
- **`human_dev` (`49` games, `69` `human_sealed_test` untouched) — POSITIVE ON MATCHED `CVaR5` FRONTIER:**
  - Shipped `v1.3` (`unif8` @ `eps=0.2585`): `+0.789b` (`CVaR5 -1.44`) | @ `eps=0.30`: `+0.776b` (`CVaR5 -1.30`)
  - **`zb_phase2` @ `eps=0.35`**: **`+0.812b` (`+0.023b` higher!)**, `CVaR5 -1.47` | @ `eps=0.40`: **`+0.802b` (`+0.026b` vs matched `unif8`!)**, **`CVaR5 -1.29` (SAFER!)**
  - In `bag <= 14`, BOTH `zb_phase2 (+0.605)` and `zb_smooth_bag (+0.611)` beat `unif8 (+0.568)`, while `zb_global (+0.478)` regressed `-0.089`!

## Verdict
**STRONG BREAKTHROUGH CANDIDATE.** Zero-state bag-aware tier prior fit strictly on zero-prior `zb_search` action evidence dominates shipped `v1.3` on the `(mean_bits, CVaR5)` Pareto frontier on Macondo (`+0.20b` at safer tail!) and improves `human_dev` (`+0.023–0.026b` at matched tail!) with `0.00 ms` runtime overhead and zero per-game state. Next: Fable + Astra 6.3 audit + `ALLETEN` Ply 22 diagnostic + Macondo decision-bank verification before touching `human_sealed_test`.
