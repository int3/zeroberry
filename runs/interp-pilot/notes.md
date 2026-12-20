# Interp Pilot — Cyborg HastyBot Residual Distillation

**Hypothesis:** Distill ZeroBerry `v1.0`'s `+8.27 pp` (`+13.48 pts`) edge over Classic `HastyBot` (`score + KLV2`) into `≤ 20` short, coordinate-free, dictionary-free Python rules (`≤ 15` lines each) spliced onto `HastyBot`, and measure causal recovery on untouched `TEST_SEED = 42` (`4,000` paired seeds = `8,000` games).

**Result (`TEST_SEED = 42`, evaluated once):**
- **Frozen 16-rule Cyborg-HastyBot:** **`52.49% ± 0.87%`** (`95% CI [51.61%, 53.36%]`, $z = +5.57$, $p \approx 2.5 \times 10^{-8}$), **`+5.76 ± 1.49 pts`** ($z = +7.59$).
- **Gap recovery:** **`30.1%` WR** (`95% CI [19.5%, 40.7%]`, straddling the `25%` gate; VAL was `24.9%`) / **`42.7%` spread**. Meets the pre-registered **Solid Result** point-estimate gate (`25%–50%` WR recovery); falls short of the `≥ 50%` Headline Win bar.
- **Control Baseline (14 textbook linear features, `VAL` 4k games):** `51.64% ± 1.24% (+3.49 pts)`.
- **Unpruned 129 coordinate-free primitives (`VAL` 4k games):** `53.06% ± 1.21% (+6.60 pts)`.
- **VAL Slice A (`44,338` exact same-tile matched pairs):** deployed 16-rule model `raw R² = 0.3195` (`cal R² = 0.3228`), `81.72%` sign acc (`|Δ| ≥ 2 pts`), `84.15%` (`|Δ| ≥ 3 pts`).

**Diagnosed Mechanism & Audit Takeaways:**
1. **Where the recovered ~30–43% lives:** Dynamic pool V/C tracking (`r01`), bag-phase KLV2 rescaling (`r03`), concave TW/DW lane & openness penalties (`r04`, `r05`), exact hypergeometric 1-tile hotspot defense (`r07`, `r08`), pre-move lead-adaptive defense/tempo (`r10`, `r11`), and PEG/EG bag-emptying/stranding (`r15`, `r17`, `r18`).
2. **Critical bug caught mid-pilot:** Using `lead_after = lead_pre + move_score` leaked a move-score multiplier into openness interactions (`pp/pt = 0.362`); switching strictly to pre-move `lead_z = tanh(lead_pre / sigma_0(bag))` fixed the sign of `lead_x_openness` and jumped `ALL(v3)` from `51.98%` to `53.06%`.
3. **Why ~60–70% did not compress:** Depth-3 GBDT on all primitives matched linear (`R² = 0.3380` vs `0.3414` on Slice B), indicating the remaining gap is high-order board×rack lexical geometry (multi-tile through-plays, parallel overlaps, multi-ply endgame races), not missed shallow nonlinearities among summary counts.
4. **Honest caveats (from Opus spot-check):** Each rule is `≤ 9` lines on top of a ~150-line shared coordinate-free helper layer (`build_rule_context` + `primitives.py`, ~70–90 internal scalars + 16 outer weights + `α = 1.20`). In standalone/marginal CRN rollouts, the full 16-rule policy is strongly verified (midgame `+1.71% WP / +4.41 pts`, late `+3.40% WP`), and `r10` leading (`+1.59% WP, z=+3.62`) + `r01/r04/r07` spread are verified, whereas `r09` and `r02` are negative in isolation/marginal checks and `r10` trailing relaxation is unverified (`-0.16% ± 0.80%`). No conventional-wisdom reversal was rollout-verified.

**Artifacts:** `report.md`, `frozen_final_rules.json`, `test_seed42_final.json`, `test_provenance.json`, `rollout_verification_and_counterfactuals.json`, `emergence_gen2_to_gen12.json`, `pareto_curve.png`, `concept_emergence_gen2_to_gen12.png`.
