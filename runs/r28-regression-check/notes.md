# R28 Post-TEST Regression Check (`v1.6 + R28 Blood` vs. Frozen `v1.5`)

- **Motivation:** After `v1.6+Blood` scored `50.89% ± 0.81%` on `TEST` (`offset 95k`) vs `v1.5`'s `51.62% ± 0.84%` (`offset 85k`, `-0.73% ± 1.17%, z=-1.22`), ran two paired same-seed `VAL` H2H checks (`VAL_SEED=100_000`) to rule out a real regression.
- **Check 1 (`2,048p = 4,096g`, `peg-prefix-bag=7`, `offset 800k`, isolating `bag <= 7 → bag == 0`):**
  - `WR = 50.65% ± 0.36%` (`z = +3.56, p = 0.000372`), `45` decisive wins (`39` 2–0, `6` 1.5–0.5) vs `16` decisive losses (`15` 0–2, `1` 0.5–1.5), Spread `+0.03 ± 0.39`, `bag0_lead = +0.71 pts`.
  - Decisively rules out any `bag <= 7 → bag == 0` regression (`+3.56σ` win for `v1.6+Blood`).
- **Check 2 (`1,024p = 2,048g`, full-game `peg-prefix-bag=0`, `offset 810k`):**
  - `WR = 49.98% ± 1.54%` (`z = -0.03`, `134` wins / `757` splits / `133` losses), Spread `+0.98 ± 2.48` (`z = +0.77`), `bag0_lead = +2.43 pts`.
  - Pooled across both disjoint full-game paired `VAL` H2H runs vs `v1.5` (`R24 512p` + `R28 1,024p` = `1,536p = 3,072g`): `WR = 50.20% ± 1.25%` (`z = +0.31`), Spread `+0.91 ± 2.03 pts` (`z = +0.88`).
- **Verdict:** No regression in `v1.6 + R28 Blood` vs `v1.5`; `bag <= 7 → bag == 0` is a confirmed `+3.56σ` gain (`45–16`), full-game H2H is strict parity-to-slightly-ahead (`50.20% ± 1.25%, +0.91 pts`), and the `-0.73%` independent-block `TEST` gap (`z = -1.22`) is normal seed variance.
