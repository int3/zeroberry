# Empirical-Bayes $\tau(b)$ Modeling Audit & Revisit Protocol

**Date:** 2026-12-19  
**Context:** Post-mortem & future revisit design following Rung 8's attempt to replace `v1.0`'s 4-bucket self-play calibrated shrinkage constants `calibrated_tau = (0.0098, 0.0176, 0.0341, 0.0861)` with a continuous power law $\tau(b) = c \cdot (b + b_0)^{-\alpha}$. Incorporates independent statistical critiques from **Fable** and **Astra 6.3**.

---

## 1. Current State & Why Goodness-of-Fit Was Unmeasured

[scripts/calibrate_search_tau.py](../scripts/calibrate_search_tau.py) fits $\tau(b) = c \cdot (b + b_0)^{-\alpha}$ across `4,871` per-bag split-half covariance samples (`raw_bag`, `raw_cov`), but currently only persists the 3 fitted parameters and 9 summary points to [runs/r8-tau-curve-champ/tau.json](../runs/r8-tau-curve-champ/tau.json) — it does **not** persist `(game_id, raw_bag, raw_cov)` or evaluate cross-validated goodness-of-fit against the 4-bucket step function.

In VAL H2H, switching from 4 buckets ([r8-val-h2h-champ-vs-v1](../runs/r8-val-h2h-champ-vs-v1/eval.json): `-0.98 ± 3.34 pts`) to the unfloored power law ([r8-val-h2h-final-vs-v1](../runs/r8-val-h2h-final-vs-v1/eval.json): `-5.07 ± 3.96 pts`) trended negative, though the difference (`-4.1 ± 5.2 pts`) is **not statistically conclusive on its own** and may have been confounded if `prune_tau_mult` / `early_exit_tau_mult` were active.

---

## 2. Diagnosed Issues in the Current Calibration & Shrinkage Path

Both Fable and Astra 6.3 confirmed all three original findings and surfaced three deeper statistical/code issues:

1. **No early-game floor / single elasticity across distinct phases:**  
   Forcing a single power law across `bag = 3..86` pushes `b = 80` down to `0.0054` (`~2.6–3.3×` smaller $\tau^2$ than the `bag >= 35` bucket mean `0.0087–0.0098`), compressing opening/early-midgame search back toward the static prior. *(Caveat from Fable: because the `bag >= 35` bucket mean is sample-weighted, inspect per-bag binned means first before assuming $\tau(b)$ is flat out to `b = 80`.)*

2. **Wrong `(b + 2)^4` regression weights:**  
   [scripts/calibrate_search_tau.py](../scripts/calibrate_search_tau.py) weights each sample by `(b + 2)^4` (~`540×` higher weight at `b = 80` than `b = 15`, and ~`18,800×` higher than `b = 5`). Even conceptually, $\operatorname{Var}(\widehat{\operatorname{cov}}) \approx (\tau^2 + s_A^2)(\tau^2 + s_B^2) + \tau^4$, **not** $\tau^4$. When half-SE $s \gg \tau$, sampling variance is nearly flat in $b$, so optimal weights are near-uniform (or inverse cluster-bootstrap variance), not `(b + 2)^4`.

3. **WP vs. spread `/ 100` unit mismatch when `search_hybrid_bag > 0` (and hidden `0.01 / R` floor bug):**  
   - *(Note: In shipped `v1.0` `manifest.json`, `hybrid_bag_threshold = 21` applies only to single-pass AS reranking; online search runs with `search_hybrid_bag = 0`, i.e., pure WP units throughout. The mismatch below activates whenever `--search-hybrid-bag > 0` is enabled!)*
   - [scripts/calibrate_search_tau.py](../scripts/calibrate_search_tau.py) always calibrates $\tau(b)$ in **WP units** (`use_spread=False`), whereas [zeroberry/search.py](../zeroberry/search.py) (when `hybrid_bag_thresh > 0`, e.g., `21`) plugs that same WP-scale $\tau(b)$ directly into shrinkage over **spread `/ 100`** for `bag > 21`. At `bag = 60..86`, `1` point of spread is `~0.0045–0.005` WP, so `spread / 100` is `~2×` larger than WP ($\tau_{\text{sp}}^2 \approx 4\times \tau_{\text{wp}}^2$ in the opening), creating a hidden unit jump at `b = 21`.
   - **Related bug (Fable):** The variance floor `0.01 / R` in [zeroberry/search.py](../zeroberry/search.py) is also a WP-scale constant (`0.1² / R`) applied directly in spread `/ 100` space when `use_spread=True`.
   - **Unit-sharing hazard:** `early_exit_tau_mult` and `prune_tau_mult` compare gaps in **WP**, so a single $\tau(b)$ must never serve both spread-unit shrinkage (`bag > 21`) and WP-unit pruning.

4. **Shared rollout bias / estimand mismatch (Fable + Astra 6.3):**  
   Let independent split halves estimate $D_h = \delta + \beta + \epsilon_h$, where $\delta$ is true value improvement over the static prior, $\beta$ is systematic 2-ply rollout policy bias common to both halves, and $\epsilon_h$ is Monte Carlo noise. Then:
   $$\mathbb{E}[D_1 D_2] = \mathbb{E}[(\delta + \beta)^2]$$
   Split-half covariance removes independent Monte Carlo noise $\epsilon_h$, **but counts reproducible 2-ply rollout bias $\beta$ as real signal**. Consequently, split-half $\hat\tau$ systematically **overstates** true signal $\tau_{\text{true}}$. Moreover, centered covariance should be distinguished from the raw second moment required by a zero-mean shrinker. This is a plausible mechanism for why `v1.0`'s accidental tighter shrinkage in spread space at `bag > 21` may partially compensate for 2-ply bias / winner's curse.

5. **Within-position & within-game clustering + population / tail mismatch:**  
   - Candidates within a position share the root baseline and $\mu_0$, and positions within a game are correlated; unclustered `tau2_se` understates uncertainty. Use game-clustered bootstrap SEs.
   - Verify calibration candidates match the pruned Stage-2/3 survivors that shrinkage is actually applied to.
   - Residuals are likely heavy-tailed (a Gaussian prior can over-shrink exactly the rare large tactical deltas where search earns most of its Elo).

---

## 3. Clean Protocol When We Revisit Continuous $\tau(b)$

### A. Data & Instrumentation (`scripts/calibrate_search_tau.py`)
1. Persist per-sample diagnostics: `(game_id, bag, spread, cand_rank, is_spread_unit, half_a_delta, half_b_delta, prod_ab)`.
2. Calibrate **separately in native units** with **no continuity constraint across `b = 21`**:
   - **`bag > 21`:** `use_spread=True` ($\tau_{\text{sp}}(b)$ in spread `/ 100` units).
   - **`bag <= 21`:** `use_spread=False` ($\tau_{\text{wp}}(b)$ in WP units).
3. Fix the `0.01 / R` variance floor in [zeroberry/search.py](../zeroberry/search.py) so it is unit-matched when `use_spread=True`.

### B. Candidate Models & Fitting
Compare on equal footing:
1. Legacy 4-bucket WP constants (baseline).
2. Native-unit 4-bucket constants (`bag <= 21` WP, `bag > 21` spread `/ 100`).
3. Floored power law fitted separately per unit regime:
   $$\tau^2(b) = \tau_\infty^2 + c \cdot (b + b_0)^{-2\alpha}$$
   (fix $b_0$ to avoid collinearity/identifiability issues).
4. Nonparametric check: isotonic regression or log-$b$ spline on per-bag binned means (to inspect whether a floor actually exists empirically).

Fit on signed split-half products (or per-bag binned means) using **regularized inverse cluster-bootstrap variance weights** (clustered by `game_id`, capped for leverage).

### C. Evaluation & Promotion Gate
1. **Decision-relevant game-grouped $K$-fold CV:** On each held-out fold of games, shrink half-A deltas using the candidate $\tau(b)$ and score predictive MSE against held-out half-B means (plus high-budget independent 4-ply CRN move regret).
2. **Bias-diagnostic scalar sweep (priority experiment):** Hold pruning gaps fixed, use native-unit $\tau_{\text{sp}}$ at `bag > 21`, and sweep a single multiplier $\kappa \in \{0.25, 0.5, 1.0, 2.0\}$ on $\tau_{\text{sp}}^2$ on the VAL screen (note $\kappa \approx 0.25$ approximates `v1.0`'s legacy WP-in-spread precision).
   - If offline CV prefers $\kappa \approx 1$ while VAL H2H prefers $\kappa < 1$, that directly measures reproducible 2-ply rollout bias $\beta$.
3. **Final promotion:** Direct paired H2H of the winning curve/calibration vs. buckets at high pair count (never infer causality from two noisy indirect H2Hs against `v1.0`). Optimize **decision quality**, not calibration purity.

---

## 4. Rung 10 Resolution (2026-12-21 — Closed)

We executed the full protocol above on top of deterministic `MovegenBudget` (`8k / 32k / 32k / 256k`), pure WP (`search_hybrid_bag=0`), and independent `Belief v2` draws (`16,363` split-half rows across `632` `TRAIN` games; `runs/r10-continuous-tau/cv_report.json`), followed by an independent `200`-game (`3,396`-turn) `VAL` disagreement-only decision-regret bank (`R_ref=256`; `runs/r10-continuous-tau/decision_bank.json`). Full details live in [notes/rung10-report.md](rung10-report.md).

**Definitive conclusions:**
1. **Keep the frozen 4 self-play buckets (`M2_frozen`: `[0.0098, 0.0176, 0.0341, 0.0861]`).** Two of the three jumps (`bag 7|8`: `0.0835 → 0.0383`, `4.8×` in $\tau^2$ from `late_peg_all_legal`; `bag 14|15`: `0.0299 → 0.0202` from `terminal+EG` to 2-ply neural leaves) are true discrete search-regime switches, and `34|35` already captures ~99% of the smooth midgame decay to the `~0.009` floor (`bag 51..86`).
2. **No pure-1D continuous model beats 4 buckets** in 5-fold game-grouped CV (`M3_3reg_pl +0.017`, `M5_3reg_iso +0.074`, `M4_3reg_spline +0.083 × 1e-4`) or on the `3,396`-turn `VAL` decision bank (`M2_4buckets -0.35`, `M3_3reg_pl -0.38`, `M4_3reg_spline -0.55*`, `M5_3reg_iso +0.03 bps/turn`).
3. **Bernoulli $p_0$-scaling ($\tau(b,p_0) = c(b)\sqrt{4p_0(1-p_0)}$) illustrates the exact estimand gap predicted in §2.4:** It won squared split-half CV (`-0.370 [-0.643, -0.110]* × 1e-4`, confirmed by nested-CV $\gamma \in [0.75, 1.0]$), **yet trended negative on real move decisions (`-0.78` to `-1.02 bps/turn`)** because inflating $\tau$ at `p0 ≈ 0.50` under-shrank reproducible 2-ply rollout bias (`-0.58%/flip`) while shrinking $\tau$ at extreme `p0` over-shrank rescue moves against the `0.01/R` variance floor (`-0.26%/flip`).
4. **Stage 2 vs. Stage 3 parity confirmed:** `tau_S3 = 0.0175 vs tau_S2 = 0.0175` (`bag 15..34`) and `0.0089 vs 0.0089` (`bag 35..86`).
5. **Variance floor `0.01/R` validated:** Removing `0.01/R` significantly hurts held-out predictive loss (`+0.004 [+0.002, +0.007] × 1e-4`); `se_floor_wp = 0.005` is inert at `R < 400`.

