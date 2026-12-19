# r8-test-champ-vs-bestbot-infer (ABORTED)

- **Status:** Aborted at `416 / 2,048` pairs (`832` games), `TEST_SEED=42`, `pair_offset=30000` (non-citable partial).
- **Partial stats:** `WR = 51.68% ± 2.64%`, `Spread = +0.35 ± 4.37`.
- **Reason:** Per Fable + Astra 6.3 + Jez pivot away from accepting `~1–1.3 pp` H2H loss vs. `v1.0` (`48.73%` VAL H2H), cancelled to preserve ~6h of 8×H100 time for the zero-loss `~20–30 s` p50 `R8-ZeroLoss` candidate. `R8-Champ` (`3.4 s` M4 p50) remains a separate **Fast Consumer Mode** preset; `v1.0` stays flagship.
- **Seed hygiene:** Reserve `TEST_SEED=42` offsets `30000–30415` (do not reuse; next fresh `TEST` offset starts at `35000`).
