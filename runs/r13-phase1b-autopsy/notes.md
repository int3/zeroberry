# r13-phase1b-autopsy

- **Hypothesis:** Decompose `0–2` loss pairs vs. `2–0` and `split` pairs (`225` Horvitz-Thompson weighted pairs: all `71` `0–2`, all `90` `2–0`, `64` random `split`) into tile-draw luck (R11 AIVAT), exact `bag==0` endgame errors (`2M`), unconditional `Belief v2` info gain, and phase/mode move-quality gaps (`R_A=R_B=192` late, `R_A=R_B=96` mid; with & without belief).
- **Result:**
  - **Draw luck dominates `0–2`:** R11 AIVAT (zero-mean verified: `ALL = -0.14 ± 0.98 pp`): `0–2 = -9.84 ± 2.75 pp` vs `2–0 = +8.59 ± 2.28 pp` (`18.43 pp` swing; logistic `AIVAT z = 8.94`, `regret_diff z = 0.69`).
  - **ZeroBerry outplays `bestbot-infer` even inside `0–2`:** Overall signed `MAC - ZB = -2.09 ± 1.44 pp/game` (`-2.15 ± 0.97` without belief); `0–2` signed `-3.24 pp/game` vs `2–0` `-3.09 pp/game`. Split-half fixable mass `+0.35 ± 0.55 pp/game` (`p = 0.116`; `+0.04 pp` without belief).
  - **`bag == 0` exact audit (`2M`):** `0/675 (0.00%, CI [0%, 0.545%])` WDL flips.
  - **`Belief v2` (`8,793` turns):** `+0.7370 ± 0.0231 nats (+1.063 bits)` over hypergeometric prior, invariant across arms (`0–2: +0.746`, `2–0: +0.705`).
  - **`decided_wp_thresh = 0.99` calibration (`512` pairs):** `>=0.99` (`n=888`): `0.9977` pred vs `0.9977` realized; `<=0.01` (`n=536`): `0.0023` pred vs `0.0019` realized.
  - **No phase/recall bucket ≥ 0.80 pp:** `not_in_q24 = +0.186 pp` (Holm `p=0.0025`).
- **Diagnosed Root Cause (Real Engine Bug Caught):** Inspecting the top 3 `bag==1` flips (`80249`, `80273`, `80508`) exposed `zeroberry/search.py:1125` (`tried_eg |= eg_m`): once a world hit the `solve_endgame` movegen cap (`is_exact == False`), `tried_eg` permanently disabled exact solving on all later `bag == 0` plies, forcing noisy neural rollouts that inflated opponent blunder rates by +25–38% WP.
