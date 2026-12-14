# ZeroBerry Active Brief — Rung 6 Complete → Rung 7

> **Status:** Rung 6 is **COMPLETE**! On held-out `TEST_SEED = 42` (strictly zero-prior, zero KLV2, zero static equity, zero rack inference), `ZeroBerry` reaches **`57.60% ± 0.56% (+11.35)`** vs Classic HastyBot (`AS7-M` `4.50M` single compact, zero search), beats `macondo-tf` **`51.61% (+6.61, +8.85σ)`** zero-search single model (`14.5 ms` p50) / **`52.01% (+7.88, +10.62σ)`** (`ens3+TTA`) / **`55.17% ± 1.69% (+9.61, +5.99σ)`** with search, and is **statistically indistinguishable from 50% parity** against both uncapped `Macondo v1.0.2 BestBot` (`50.22% ± 1.70%` across `2,048` TEST games, `4.3×` faster p50) and uncapped **`Macondo v1.0.2 bestbot-infer` (`inferbudget=200`)** (`49.73% ± 1.68%, +0.04 ± 2.80 pts` on `2,048` TEST games; `49.98% ± 1.18%, +0.20 ± 2.03 pts` across `4,096` combined VAL+TEST games) at **`14.3×` faster p50 (`1.64s` vs `23.55s`)**.  
> **Full Rung 6 report:** [notes/rung6-report.md](notes/rung6-report.md) | **Chronological record:** [notes/README.md](notes/README.md)

---

## Next Frontier (Rung 7 — Breaking Past 50% Parity to Decisively Beat `bestbot-infer`)

1. **Search-Distilled Self-Play Teacher (Breaking the 2-Ply CRN Ceiling):** Distill `ZeroBerry-Q` and `ZeroBerry-AS` on full `OnlineASSearch` (`256`-world + exact-EG PEG v2) targets rather than `R=32` 2-ply CRN rollouts so static models learn true PEG parity and deeper midgame foresight.
2. **Learned Behavioral Opponent-Action Policy + Large-`N` Sequential Belief (`P(a_opp | s, R_opp)`):** Train a calibrated behavioral policy head on ZeroBerry's own search trajectories (replacing `softmax(beta * Q/AS)`) with `N >= 512` sequential SMC particles so rack inference transfers cleanly to searching opponents like `bestbot-infer`.
3. **Native Consumer Hardware Demo (M4 Max MacBook Pro):** Port the compact `1.78M Q + 4.50M AS` (`12.5 MB` bf16, backed up at `dropbox:ZeroBerry/h100_checkpoints/`) to Apple Silicon MPS/CoreML and benchmark natively against 12-core `BestBot` under matched wall-clock budgets.
4. **Concept-Emergence Probes & Interactive Writeup:** Re-run Rung 2 linear probes on Rung 6 champions and publish an interactive writeup.
