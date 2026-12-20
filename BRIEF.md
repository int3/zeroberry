# Zeroberry Active Brief — Rung 8 Complete (`< 30 s` Modelled Apple M4 Compute)

> **Status:** **Rung 8 is COMPLETE!** Adding only **`+8.7 MB`** (`r8-cached-vleaf-10L` `3.5 MB` + `r8-as-4L160-leaf-distill` `5.2 MB`) to frozen `v1.0` weights, **`R8-Champ-Z4a`** cuts modelled Apple M4 Mac Mini compute **`3.1×` mean (`69.6 s → 22.2 s`) and `4.5×` p50 (`89.7 s → 19.8 s`)** and **decisively beats truly uncapped `MacondoZig v1.0.2 bestbot-infer`** on pre-registered held-out `TEST`:
>
> - **Pre-registered Held-Out `TEST_SEED=42` (`pair_offset=35000`, `4,096p = 8,192g`, `trunc=0/68,453`) vs. uncapped `MacondoZig v1.0.2 bestbot-infer` (`inferbudget=200`):** **`51.57% ± 0.81%` (`z = +3.78σ`, `p = 0.000158`, `+10.9 [+5.2, +16.6]` Elo)**, **`Spread = +1.66 ± 1.42 pts` (`+2.30σ`, `median = +3.0`)**, `close(<=10) = 54.8%` (unpaired vs. `v1.0` `51.61% ± 0.83%`: `-0.04 ± 1.17 pp`, exploratory).
> - **Paired Control-Variate Check vs. `bestbot-infer` at `inferbudget=1000` (`512p = 1,024g`, `offset 35000`, `trunc=0/8,591`, Macondo `+0.213 bits` & `2.6×` slower):** Raw `52.34% ± 2.22% (+2.07σ)`, paired `Δ = -0.73% ± 1.85%` WR / `+0.14 ± 3.24 pts` spread (`ρ = 0.658`), unbiased CV `50.84% ± 1.91%` WR / `+1.80 ± 3.35 pts` spread.
> - **Compact Single-Pass Pareto Tier (`TEST_SEED=42`, zero search):** `4L160+6L192+TTA` (`3.8M`, `~40 ms` M4, `10×` faster than `v1.0`) reaches **`50.02% ± 0.84% (+2.75 pts)`** vs. `macondo-tf` (`4,000p`, zero-EG); `4L160` (`1.3M`, `~10 ms` M4) scores `57.00% (+11.01)` vs. HastyBot & `72.97%` vs. Greedy (`10,000p`).
>
> **Rung 8 Report:** [notes/rung8-report.md](notes/rung8-report.md) | **$\tau(b)$ Audit:** [notes/tau-modeling-audit.md](notes/tau-modeling-audit.md) | **Rung 7 (`v1.0`) Report:** [notes/rung7-report.md](notes/rung7-report.md) | **Chronological Index:** [notes/README.md](notes/README.md)

---

## Next Frontier (Rung 9 — Joint Fable + Astra 6.3 Priorities)

1. **Rung 9A — Belief-Aware Empirical-Bayes Shrinkage Anchor (`CachedVLeaf-10L`, zero retraining):** Re-anchor Stage 2/3 EB shrinkage using Astra's residual control-variate $\mu_b = \mu_{\text{AS}} + \mathbb{E}_b[V_{\text{leaf}}] - \mathbb{E}_u[V_{\text{leaf}}]$ and re-calibrate split-half $\tau(b)$ with Belief ON around $\mu_b$ (fixing belief-blind shrinkage on high-signal turns like Sherman `-UU` → Richards `-OQ`).
2. **Rung 9B — Raw Public-History Root `AS` & `Belief v2 @ scale=0.92`:** Run cheap held-out feature probe (raw public history vs. Belief marginals) for Instant/Single-Pass mode; ablate unmodified `Belief v2 @ scale=0.92` (`1.1108` top offline `val_search` bits, `+0.20 bits` safer tail).
3. **Native Apple M4 Verification & Formal `bestbot-infer (inferbudget=1000)` Milestone:** Measure `R8-Champ-Z4a` natively on an Apple M4 Mac Mini (8–32 games) and target a decisive `> 50%` held-out `TEST` victory against `inferbudget=1000` in Rung 9.
4. **Principled $\tau(b)$ Revisit & Longitudinal Concept-Emergence Probes:** Execute [notes/tau-modeling-audit.md](notes/tau-modeling-audit.md) CV protocol and extend linear probes + counterfactual KLV2 board-edit analyses across Rung 1 → Rung 8.
