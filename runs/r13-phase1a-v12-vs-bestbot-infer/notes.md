# r13-phase1a-v12-vs-bestbot-infer

- **Hypothesis:** Collect an untouched `512`-pair (`1,024`-game) `VAL` trace bank (`VAL_SEED=100_000, pair_offset=80000`) of published `Zeroberry v1.2` vs. uncapped `MacondoZig v1.0.2 bestbot-infer (inferbudget=200, trunc=0)` for Phase 1 loss-pair autopsy and Phase 2 VOI collection.
- **Result:** `WR = 51.90% ± 2.43% (+1.54σ)`, `Spread = +1.70 ± 4.02 pts (+0.83σ)` (`421.95` vs `420.25`), `close(<=10) = 61.8% (85g)`, `0` Macondo infer truncations. Pair outcomes: `0–2: 71 (13.9%)`, `split: 351 (68.6%)`, `2–0: 90 (17.6%)`; `511/512` pairs had a first-divergence natural experiment.
- **Mechanism / Artifacts:** Saved full zero-leak turn-by-turn traces (`artifacts/r13/phase1a_traces.jsonl`, 37.4 MB) with exact `v1.2` belief diagnostics, search telemetry, and public move histories. Verified 100% bit-exact replay on 2 smoke pairs before launch.
