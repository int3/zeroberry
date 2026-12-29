# R28 Track 3 — Pre-Registered `4,096`-Pair (`8,192`-Game) Held-Out `TEST` Confirmation

- **Pre-registration (`342a9b0`):** `preregistration.json` committed before launch; untouched `TEST_SEED=42`, `pair_offset=95000..99095`, `0` peeking, `0` early stopping, two-sided `α=0.05`.
- **Champion:** Frozen `Zeroberry v1.6` (`artifacts/weights/v1.6/nwl23`) + R28 Track 2 pure-MIT Blood (`iter10_audit_clean`).
- **Opponent:** `MacondoZig v1.0.2 bestbot-infer (inferbudget=200, no time caps: movetime=0, infertime=0)`; observed `trunc=0/68,344` inference-active turns, `mean_sims=170.6`, `mean_bits=1.294`.
- **Result:**
  - **Win Rate:** `50.89% ± 0.81%` (`95% CI [50.08%, 51.70%]`, `z = +2.16`, two-sided `p = 0.0305`, `+6.2` Elo `[+0.6, +11.8]`).
  - **Spread:** `-0.12 ± 1.38 pts` (`z = -0.17`, median `+2.0 pts`, `420.15` vs `420.27`).
  - **Exploratory Diagnostics:** `close <= 10` = `55.24%` (`n = 802`, binomial CI `~±3.4 pp`); `bag == 0` mean lead = `+2.75 pts` (both statistically indistinguishable from `v1.5`).
  - **Latency (cross-run, confounded):** Agent `5.66s` mean / `2.07s` p50 / `20.96s` p95 vs Macondo `14.03s` / `13.28s` / `24.52s` (`2.48× / 6.43× / 1.17×` faster than Macondo; `2.00×` faster `p95` and `+27%` slower `p50` vs `v1.5`'s `5.94s / 1.63s / 41.90s`).
- **Comparison vs `v1.5` (`51.62% ± 0.84%`):** `-0.73% ± 1.17%` (`z = -1.22`), spread `-1.61 ± 2.02` (`z = -1.57`) — no detectable `TEST` win-rate improvement since `v1.4`. Post-hoc lineage average across all three disjoint `4,096p` blocks (`v1.4/v1.5/v1.6+Blood`, `24,576` games): `51.30% ± 0.48%` (`z = +5.34`, Cochran `Q ≈ 1.6, p ≈ 0.45`).
