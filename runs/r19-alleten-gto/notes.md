# Rung 19 — Offline GTO & Continuation-Robustness Study of `ALLETEN` (Ply 22)

- **Hypothesis:** `B6.ALLEE` beating exchanges (`ex.EELLNT`/`ex.EELLT`) under `Zeroberry v1.5` (`+1.49%` static) could stem from either (A) static `AS-10L` continuation at Ply 23 (`bag == 2`) or (B) `1-ply Q` observer misspecification across Ply 19/21.
- **Result:** **Definitively resolved as (A) — a massive Ply 23 `bag == 2` continuation artifact.**
  - **Gate 0 (`R=256`, 4 arms) & Gate 0B (`R=512`, full `search_both`, 6 contenders):** Upgrading Ply 23–24 from static `AS-10L` to `OnlineASSearchPolicy` + exact `bag <= 2` drops `B6.ALLEE` to 5th/6th across every belief regime, making **`ex.EELLNT` decisively `#1`**:
    - `uniform`: `ex.EELLNT 82.23%` vs `B6.ALLEE 76.27%` (`+5.96% ± 4.47%`, `2.61σ`).
    - `v15_NML2`: `ex.EELLNT 80.37%` (`+8.79% ± 4.64%`, `3.71σ`) & `ex.EELLT 78.52%` (`+6.93% ± 4.83%`, `2.81σ`) vs `B6.ALLEE 71.58%` (6th/6).
    - `search_G1_BMA`: `ex.EELLNT 81.15%` (`+6.84% ± 4.71%`) & `ex.EELLT 79.39%` (`+5.08% ± 4.62%`) vs `B6.ALLEE 74.32%`.
    - `DUSTIER` oracle: `8K.(YE)NTE 75.29%` ≈ `ex.EELLNT 75.20%` (`+12.79% ± 5.31%`, `4.72σ`) vs `B6.ALLEE 62.40%` (6th/6).
  - **Mechanism (`Stage 19A` exact `1,346`-rack tables, 100% exact `bag == 0`):** On `524/1,346` racks (`42.1%` mass), Mike's exact `bag == 2` solver plays `8K.(YE)*` (emptying the bag straight to exact `bag == 0` alpha-beta and blocking `8K`), driving `-10.08%` of the `-13.06%` `B6.ALLEE` drop (`77.2%`) and `-6.27%` of the `-8.32%` gap shift (`75.4%`).
  - **Observer & Equilibrium (`Gate 1`, `Stage 19C`, `Stage 19D`, post-Opus audit):** Under static continuation, no monotone function of Ply 21 search WP regret flips `B6.ALLEE` (TRUE-OOS MLR `+3.26%..+4.11%`); under `SearchM`, `ex.EELLNT` wins across all `beta ∈ [0, 200]` (`-3.74%..-4.52%`, TRUE-OOS MLR `-4.02%..-4.30%`). Ply 19 `N10 .ONES` shows no detectable `C`-exclusion (`+14.87 ± 5.22` vs `+14.21 ± 3.65`, `diff = +0.66 ± 6.37`).
- **Deep dive:** [notes/rung19-alleten-gto.md](../../notes/rung19-alleten-gto.md).
