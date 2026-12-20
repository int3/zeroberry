# ZeroBerry Interpretability Pilot — Residual Strategy Distillation ("Cyborg HastyBot")

**Date:** 2026-12-18  
**Hardware:** NVIDIA DGX Spark (GB10 CUDA, 20 Grace Arm cores, 128 GB unified RAM)  
**Code boundary:** All pilot code in `interp/`; all outputs in `runs/interp-pilot/`; cached datasets in gitignored `artifacts/tmp/interp-pilot/`. Zero modifications to `zeroberry/` or `csrc/`.  
**Provenance:** SHA256 hashes and pre-TEST modification timestamps for `interp/rules.py`, `interp/eval_cyborg.py`, `runs/interp-pilot/frozen_final_rules.json`, and `runs/interp-pilot/test_seed42_final.json` are recorded in `runs/interp-pilot/test_provenance.json` (`mtime_monotone_before_test: true`). `interp/rules.py` was left completely untouched after `TEST_SEED = 42` execution.

---

## 1. Executive Summary & Pre-Registered Verdict

Single-pass **ZeroBerry `v1.0`** (`Q + AS-a + TTA`, zero search) beats Classic **`HastyBot`** (`score + KLV2`) **`58.27% ± 0.55% (+13.48 ± 0.96 pts)`** over 20,000 held-out games (`+8.27 pp` win-rate edge; `scripts/eval_paired.py`, `runs/index.jsonl` row `h100-r7-test-v1.0-primary-singlepass-vs-hasty-greedy-10000p`).

We distilled ZeroBerry's strategy residual beyond `score + KLV2` into **16 deployed** (out of 18 defined in `interp/rules.py`) standalone, human-readable, strictly coordinate-free and dictionary-free Python rules — each `≤ 9` physical lines of pure Python on top of a ~150-line shared coordinate-free feature layer (`build_rule_context` in `interp/rules.py` plus graph/hypergeometric helpers in `interp/primitives.py`; zero ML imports; ~70–90 internal hand-set or TRAIN-fitted scalars plus 16 outer rule weights and global scale `α = 1.20`) — spliced onto vanilla `HastyBot` (`argmax_{a ∈ H32} [static_equity(a) + Σ_i w_i rule_i(s, a)]`).

### Pre-Registered Held-Out `TEST_SEED = 42` Result (Evaluated ONCE: 4,000 paired seeds = 8,000 games)

| Agent (vs. Vanilla Classic `HastyBot`) | Split & Games | Paired Win Rate | 95% CI / $z$ | Mean Spread | Gap Recovery (WR / Spread) |
|---|---|---:|---:|---:|---:|
| Vanilla `HastyBot` (baseline) | — | 50.00% | — | +0.00 | 0.0% / 0.0% |
| Step 2 Control Baseline (14 textbook features) | `VAL_SEED=100k` (4,000g) | 51.64% | ±1.24% (+2.59σ) | +3.49 ± 2.13 | 19.8% / 25.9% |
| All 129 Coordinate-Free Primitives (unpruned ceiling) | `VAL_SEED=100k` (4,000g) | 53.06% | ±1.21% (+4.96σ) | +6.60 ± 2.10 | 37.0% / 49.0% |
| Frozen 16-Rule `Cyborg-HastyBot` (VAL selection) | `VAL_SEED=100k` (8,000g) | 52.06% | ±0.87% (+4.64σ) | +5.25 ± 1.49 | 24.9% / 38.9% |
| **Frozen 16-Rule `Cyborg-HastyBot` (FINAL TEST)** | **`TEST_SEED=42` (8,000g)** | **52.49%** | **±0.87% (+5.57σ)** | **+5.76 ± 1.49 (+7.59σ)** | **30.1% / 42.7%** |
| Single-Pass `ZeroBerry v1.0` (`Q + AS-a + TTA`) | `TEST_SEED=42` (20,000g) | 58.27% | ±0.55% | +13.48 ± 0.96 | 100.0% / 100.0% |

*Harness compatibility note:* The `58.27%` ZeroBerry `v1.0` anchor was measured by `scripts/eval_paired.py` (10,000 paired seeds from `TEST_SEED = 42`), while Cyborg-HastyBot was measured by `interp/eval_cyborg.py` (first 4,000 paired seeds from `TEST_SEED = 42`). Both harnesses use identical `GameContext.xoshiro_seeds(TEST_SEED, ...)`, identical `VecGameEnv` classic `HastyBot` opponent (`Policy.HASTY`, no PAT/pegadjust/poolshift), and identical `summarize_paired_scores` paired-seed statistics.

> **Verdict against Pre-Registered Gates:** **SOLID RESULT on the point estimate** (`25%–50%` gap recovery / `52.1%–54.1%` win rate on untouched `TEST_SEED = 42`), falling short of the `≥ 54.2%` (50% WR) Headline Win bar. On `TEST_SEED = 42`, Cyborg-HastyBot recovers **30.1% of the win-rate edge (`+2.49 pp`, $z = +5.57$, $p \approx 2.5 \times 10^{-8}$) and 42.7% of the spread edge (`+5.76 pts`, $z = +7.59$)**, cleanly outperforming the 14-feature textbook linear Control Baseline (`51.64%`, `+3.49 pts`).  
> **Important Statistical Caveat:** The 95% confidence interval on `TEST_SEED = 42` is **`[51.61%, 53.36%]`**, corresponding to **`19.5%–40.7%` WR gap recovery**, which **straddles the 25% Solid gate**, and the VAL confirmation estimate for this exact frozen configuration was **`24.9%` (`52.06%`)**, just below 25%. The Solid classification holds on the pre-registered point-estimate gate, with the caveat that true recovery could lie anywhere in ~20%–41%.  
> **VAL Slice A Fidelity (`44,338` exact same-tile matched-move pairs, zero KLV2 confound; VAL split, not TEST):** The **deployed 16-rule model (`α = 1.20`)** achieves **`raw R² = 0.3195`** (`calibrated R² = 0.3228`), **`81.72%`** sign accuracy on `|Δ| ≥ 2 pts`, and **`84.15%`** on `|Δ| ≥ 3 pts` (the full 18-rule model in `step3_final_pareto.json` achieved `R² = 0.3225`, `81.62%` / `84.03%`).

---

## 2. Dataset, Dual-Lens Decomposition & Structural Ceilings

### 2.1 Strictly Disjoint Seeds & Datasets
- **Midgame (`bag >= 8`):** `80,000` TRAIN (`seeds 2_500_001/2`, `2,389,570` candidate after-states, `176,839` Slice A pairs) + `20,000` VAL (`seeds 2_600_001/2`, `596,591` moves, `44,338` Slice A pairs) — archived in `runs/interp-pilot/dataset_summary.json`. 50% HastyBot-vs-HastyBot + 50% Q(τ=0.015)-vs-HastyBot; union of HastyBot top-24 and ZeroBerry-Q top-24 scored by `ZeroBerry v1.0 AS-a + TTA`.
- **Late-Game (`bag 0..7`):** `12,000` TRAIN (`seeds 2_700_001/2`, `367,910` moves) + `3,000` VAL (`seeds 2_800_001/2`, `92,312` moves) — archived in `runs/interp-pilot/late_dataset_summary.json`.
- **Online Validation Arena:** `VAL_SEED = 100_000` (`2,000–4,000` paired seeds).
- **Held-Out Test:** `TEST_SEED = 42` (`4,000` paired seeds = `8,000` games), unlocked and executed **exactly once** via `--allow-test-once` (`runs/interp-pilot/test_seed42_final.json`).

### 2.2 Where ZeroBerry's `+8.27 pp` Edge Lives (Phase, Implied-Leave & Oracle Decomposition)

1. **ZeroBerry Phase Decomposition (`VAL_SEED = 100k`, 500 pairs = 1,000 games; *from mid-pilot diagnostic console log, not separately archived as JSON*):**
   - `AS-a` on `bag >= 8` only (Hasty on `bag 0..7`): `55.15% ± 2.57% (+9.19 ± 4.59 pts)`
   - `AS-a` on `bag 0..7` only (Hasty on `bag >= 8`): `52.00% ± 1.60% (+1.17 ± 2.35 pts)` (`~1.7 pp/pt` win conversion)
   - `AS-a` on all bags (`0..99`): `57.75% ± 2.50% (+12.65 ± 4.56 pts)`
2. **Candidate-Set & Oracle Ceilings (VAL; *oracle percentages from mid-pilot diagnostic console log; opp-reply `R²` archived in `runs/interp-pilot/step3c_v3_pareto.json`*):**
   - HastyBot top-24 contains `96.91%` of midgame WP gain, `91.17%` of PEG (`bag 1..7`), and `92.50%` of EG (`bag == 0`) — candidate truncation is not the bottleneck.
   - Adding exact teacher `as_opp_reply_score` (`static_eq - 0.85 * as_opp`) recovers `34.84%` of midgame WP gap; our v3 coordinate-free primitives predict `as_opp_reply_score` to **`R² = 0.5585`** (`val_midgame_opp_reply_r2`, RMSE `2.29 pts`, `step3c_v3_pareto.json`).
   - Adding exact teacher `as_spread` recovers `82.50%` of midgame WP gap (`83.06%` EG, `56.48%` PEG), indicating that pure variance/win-conversion control accounts for `14.9%` of midgame WP gain and `38.1%` of pre-endgame (`bag 1..7`) WP gain.
3. **Slice B Implied Leave `L_zb(leave, bag_bucket)` vs. Static `KLV2` (Zero Board Info; *archived in `runs/interp-pilot/step2_baseline.json` under `implied_leave_lzb`*):**
   - Overall correlation `r = 0.9459` (`val_r2_lzb = 0.7694` vs `val_r2_klv = 0.7208`), with `KLV2` degrading sharply as the bag empties:
     - `bag 56–86`: `KLV2 R² = 0.8411` vs `L_zb R² = 0.8604` (KLV2 slightly undervalues leaves early)
     - `bag 31–55`: `KLV2 R² = 0.7715` vs `L_zb R² = 0.7820` (KLV2's calibration sweet spot)
     - `bag 16–30`: `KLV2 R² = 0.6091` vs `L_zb R² = 0.6792`
     - **`bag 8–15`**: `KLV2 R² = 0.4337` vs `L_zb R² = 0.6091` (`std_r_hasty = 6.156` vs `std_r_pure = 5.114`)
   - Note: `sigma_bag = clip(30.83 + 0.9105*b - 0.00190*b^2, 22, 95)` used for `lead_z = tanh(lead_pre / sigma_bag)` was fitted strictly on `TRAIN` (`wp_sigma_poly: [-0.00190087, 0.91053722, 30.8325]` archived in `runs/interp-pilot/step2_baseline.json`, `interp/slices_and_baseline.py`).
4. **Why the Remaining ~60–70% of ZeroBerry's Gap Did Not Compress into `≤ 20` Rules (*archived in `runs/interp-pilot/step3a_discovery.json`*):**
   - A depth-3 GBDT microscope trained on our primitive set achieved `R² = 0.3380` vs linear `0.3414` on Slice B (`0.2816` vs `0.2692` on Slice A), showing the gap is **not** missed shallow interactions among summary counts. Instead, it reflects high-order board×rack lexical geometry (exact multi-tile through-plays, exact parallel overlap combinations, and multi-turn endgame race trees) that `ZeroBerry-AS`'s 10-layer attention over all 225×52 playable cross-set channels resolves directly.

---

## 3. Pareto Curve, VAL Selection Log & Closed-Loop Arena Performance

All rule weights were fitted strictly on `TRAIN` (`92,000` positions) via deployment-matched H24 WP-regret optimization, with greedy forward selection and closed-loop arena screening on `VAL_SEED = 100_000`.

![Pareto Curve](pareto_curve.png)

| Rules ($K$) | Last Added Rule | VAL Offline WP-Regret Rec (All / Mid / PEG / EG) | VAL Arena WR (`2,000p = 4,000g`) | VAL Arena Spread (pts) |
|---:|---|---:|---:|---:|
| 0 | Vanilla `HastyBot` | 0.0% / 0.0% / 0.0% / 0.0% | 50.00% | +0.00 |
| 1 | `r09_private_setup` | 6.0% / 3.8% / 0.6% / 19.5% | 49.61% ± 1.04% | -0.37 ± 1.72 |
| 3 | `+r01_pool_vc`, `+r03_bag_klv` | 10.9% / 9.1% / 8.6% / 19.5% | 49.70% ± 1.12% | +1.35 ± 1.87 |
| 5 | `+r04_tw_lanes`, `+r15_peg_empty` | 16.9% / 17.5% / 15.5% / 16.0% | 50.50% ± 1.19% | +2.60 ± 1.97 |
| 10 | `+r02,r05,r17,r07,r13` | 25.8% / 28.1% / 19.2% / 24.9% | 51.98% ± 1.24% | +5.53 ± 2.12 |
| 15 | `+r10,r12,r08,r14,r11` | **27.6% / 30.5% / 19.7% / 26.4%** | **52.58% ± 1.20%** | **+5.55 ± 2.13** |
| 18 | `+r18,r16,r06` | 26.7% / 30.3% / 18.8% / 23.2% | 52.12% ± 1.20% | +4.57 ± 2.13 |
| **16 (Frozen, α=1.20)** | **Top 15 + `r18_eg_stranding`** | **27.6% / 30.4% / 19.7% / 26.3%** | **52.06% ± 0.87% (8k VAL) / 52.49% ± 0.87% (8k TEST)** | **+5.25 (VAL) / +5.76 (TEST)** |

### VAL Selection Log & Hyperparameter Transparency
Multiple iterative synthesis passes were evaluated on `VAL_SEED = 100_000` (never touching `TEST_SEED = 42`):
- **Step 2 Control Baseline (`step2_baseline.json`, 2,000p):** spread-fit `51.64% (+3.49)`, WP-fit `51.09% (+2.28)`.
- **Step 3b v2 121-primitive Pareto (`step3b_unified_pareto.json`, 2,000p):** `k=1..20` + `ALL(121)` peaking at `51.98% (+5.47)` (used confounded `lead_after`).
- **Step 3c v3 129-primitive Pareto (`step3c_v3_pareto.json`, 2,000p):** switched strictly to pre-move `lead_z = tanh(lead_pre / sigma_bag)` — jumped `ALL(129)` to `53.06% ± 1.21% (+6.60)`.
- **Step 3d Final 18-rule Pareto (`step3_final_pareto.json`, 2,000p):** `k = 1, 3, 5, 10, 15, 18` shown above (`k=15: 52.58%`, `k=18: 52.12%`), plus `val_confirm_18` (4,000p = 8,000g: `51.51% ± 0.87%, +4.19 pts`).
- **Final Freeze Selection (console-run 4,000p VAL confirmation sweep; *individual sweep rows were not saved to a separate JSON, only the winning config in `frozen_final_rules.json`*):** Evaluated candidate subsets (`k=15`, `k=16 = top-15 + r18_eg_stranding`, `k=18`), weight scaling `α ∈ {1.0, 1.2}`, and candidate truncation `top_k = 32` (chosen as a fast midpoint between the brief's `top-24` and `top-48` — note this deviates slightly from literal `24` or `48`). Because multiple configurations were screened on `VAL`, the `52.06%` VAL figure carries selection bias; **`TEST_SEED = 42` (`52.49% ± 0.87%`) is the sole unbiased estimate**, and it came in slightly *above* VAL, ruling out severe VAL overfitting.

**Key Lesson Discovered During Synthesis (Pre-Move Lead vs. Post-Move Lead):** Early prototypes computed `lead_tanh = tanh((lead_pre + move_score) / 60)`, accidentally smuggling a board-openness-weighted `move_score` multiplier into every lead interaction (`pp/pt = 0.362`). Switching strictly to pre-move `lead_z = tanh(lead_pre / sigma_0(bag))` eliminated score leakage, flipped `leadz_x_open_tw_win` to the game-theoretically correct negative sign, and immediately jumped `ALL(v3)` from `51.98% (+5.47)` to `53.06% (+6.60)`.

---

## 4. Independent Full-Game Rollout Verification (Zero Neural Nets!)

To verify whether ZeroBerry and our extracted rules genuinely improve win probability under an independent evaluator (zero neural networks), we evaluated held-out `VAL` positions where each rule (or the full 16-rule policy) flipped `HastyBot`'s #1 move using **192 paired Common-Random-Numbers (CRN) full-game playouts to terminal end with pure-C `Policy.HASTY`** (`runs/interp-pilot/rollout_verification_and_counterfactuals.json`). **All 17 executed checks** (12 standalone + 5 full/marginal) are reported transparently below, including all negative/null checks:

| Verification Slice (Held-Out `VAL` Flips, `R = 192` CRN worlds/pos) | $n$ pos | Pure-C CRN $\Delta$WP | CRN $z_{\text{WP}}$ | Pure-C CRN $\Delta$Spread | CRN $z_{\text{sp}}$ | ZeroBerry $\Delta$WP |
|---|---:|---:|---:|---:|---:|---:|
| **Full 16-Rule Policy vs HastyBot (midgame `bag >= 8`)** | 60 | **+1.71% ± 1.35%** | **+2.49** | **+4.41 ± 2.30** | **+3.75** | +2.35% |
| **Full 16-Rule Policy vs HastyBot (late `bag 0..7`)** | 60 | **+3.40% ± 3.12%** | **+2.14** | **+2.97 ± 3.38** | **+1.72** | +2.55% |
| `r01_pool_vc` (Pool V/C Balance) standalone | 60 | +0.54% ± 1.65% | +0.64 | **+2.56 ± 2.39** | **+2.11** | +1.65% |
| `r02_power_draw` (Power-Tile Draw) standalone | 60 | -0.64% ± 1.40% | -0.90 | -0.43 ± 3.03 | -0.28 | -0.53% |
| `r04_tw_lanes` (TW Lane Control) standalone | 60 | +1.16% ± 1.19% | +1.91 | **+2.65 ± 2.29** | **+2.26** | +0.44% |
| `r07_hotspots` (Hypergeom Hotspots) standalone | 60 | +0.50% ± 1.14% | +0.86 | **+2.92 ± 2.01** | **+2.84** | +1.01% |
| `r09_private_setup` (Private Setup) standalone | 60 | -1.50% ± 1.32% | -2.22 | -2.07 ± 2.60 | -1.56 | -1.11% |
| `r10_lead_openness` [LEADING `> +35` → CLOSE] standalone | 60 | **+1.59% ± 0.86%** | **+3.62** | **+4.02 ± 2.06** | **+3.82** | +1.27% |
| `r10_lead_openness` [TRAILING `< -35` → OPEN] standalone | 60 | -1.51% ± 0.77% | -3.84 | -5.92 ± 2.25 | -5.16 | -1.24% |
| `r11_lead_tempo` [LEADING `> +35` → BURN BAG] standalone | 60 | +0.50% ± 0.91% | +1.08 | +2.27 ± 2.32 | +1.91 | +0.60% |
| `r11_lead_tempo` [TRAILING `< -35` → SLOW BAG] standalone | 60 | -0.42% ± 1.36% | -0.60 | -2.82 ± 3.05 | -1.81 | -0.26% |
| `r15_peg_empty` (PEG Bag-Empty Defense, `bag 1..7`)* | 60 | +1.91% ± 2.79% | +1.35 | +2.43 ± 3.93 | +1.21 | +0.42% |
| `r16_peg_stick1` [LEADING `> +15`, `bag 2..7`]* *(not deployed)* | 60 | **+2.64% ± 1.89%** | **+2.74** | +2.22 ± 2.82 | +1.54 | +1.33% |
| `r18_eg_stranding` (`bag == 0` Out & Stranding)* | 31 | +1.61% ± 3.16% | +1.00 | -0.48 ± 5.61 | -0.17 | +0.84% |
| *Marginal Checks (Rule Added on Top of Base Rules):* | | | | | | |
| Marginal `r10_lead_openness` over `r04+r05+r07` [TRAILING `< -35`] | 60 | -0.16% ± 0.80% | -0.38 | -1.83 ± 2.16 | -1.66 | +0.43% |
| Marginal `r09_private_setup` over `r04+r05+r07` (midgame) | 60 | -1.55% ± 1.20% | -2.53 | -3.31 ± 2.33 | -2.79 | -1.76% |
| Marginal `r02_power_draw` over `r03_bag_klv` (midgame) | 60 | -0.93% ± 1.92% | -0.95 | -2.26 ± 3.17 | -1.40 | -0.93% |

*\*Determinism caveat on late-game rollouts (`bag 0..7`):* At `bag == 0`, opponent's rack is completely known and both sides play deterministic `Policy.HASTY`, so all 192 CRN "worlds" yield one identical deterministic outcome per position (`frac_positive_wp = 0.032` means the `+1.61%` mean for `r18` comes from ~1 of 31 positions, i.e., underpowered). Similarly, `bag 1..7` (`r15`, `r16`) has far fewer distinct tile-bag permutations than midgame (`frac_positive_wp = 0.32–0.35`).

**Honest Scientific Takeaways from Rollout Verification:**
1. **System-level verification is strong; single-rule sign agreement is nuanced:** The **full 16-rule policy** is cleanly verified by zero-neural-net CRN playouts in both midgame (`+1.71% ± 1.35%` WP, $z=+2.49$; `+4.41 ± 2.30 pts`, $z=+3.75$) and late game (`+3.40% ± 3.12%` WP, $z=+2.14$). Across individual probes, ZeroBerry and pure-C CRN agree in sign on **12/12 standalone rows (16/17 overall)** — **however**, 4 of those 12 agreements are both evaluators agreeing the isolated rule is *harmful*, 6 of 12 have `|z_WP| < 1.4` (noisy), and among deployed standalone rules only **`r10_lead_openness` [LEADING]** is individually significant on WP after multiple-comparison adjustment (`+1.59%`, $z=+3.62$).
2. **Exact `r10_lead_openness` pricing & honest verdict on conventional-wisdom reversals:** Combining deployed outer weights (`w_r04 = 1.1964`, `w_r10 = 0.8876`), the effective `tw_win` coefficient is **`-0.335 - 0.222 · lead_z` pts/window** (plus `-1.436 - 0.391 · lead_z` on `log1p(tw_win)` and `-0.311 · lead_z` on `live_tw`). At a `+35` midgame lead (`bag ≈ 45`, `σ ≈ 68`, `lead_z ≈ 0.47`), TW-lane penalty tightens from `-0.335` to `-0.440` (~1.3×, reaching `-0.557` at large leads); at large deficits (`lead_z → -1`), it relaxes to `-0.113` (~66% relaxation, never flipping sign). Note that the `+1.59%` ($z=+3.62$) verification above tested `r10` **alone** when leading, whereas **trailing relaxation is NOT verified** (marginal `r10` over defense when trailing is `-0.16% ± 0.80%`, spread $z = -1.66$). Consequently, **no conventional-wisdom reversal is rollout-verified** in this pilot (earlier Slice A correlation on `dead_prem_adj = +0.79` was neither deployed nor rollout-tested).
3. **Anti-verified deployed rules (`r09_private_setup`, `r02_power_draw`):** Contrary to naive intuition, **both `r09` and `r02` are negative in standalone AND marginal CRN checks** (`r09` marginal over defense: `-1.55%` WP, $z=-2.53$, ZeroBerry `-1.76%`; `r02` marginal over `r03`: `-0.93%` WP, ZeroBerry `-0.93%`, and `r02` agrees with ZeroBerry `< 45%` across all generations). Both were retained by greedy forward selection because they improve full-model joint fit/arena performance when interacting with all other rules (e.g., `r09` counterbalancing aggregate openness penalties across all 16 rules, and `r02` interacting with bag-burn/leave rules), not because they work cleanly in isolation.

---

## 5. Verified Counterfactuals & Rule-Flip Showcase Positions

All 7 positions below are held-out `VAL` boards verified with **256 paired CRN `Policy.HASTY` full-game rollouts** (full ASCII boards and metadata archived in `runs/interp-pilot/rollout_verification_and_counterfactuals.json`).

**Selection & Methodology Disclosure:** Examples were **post-selected by rollout filter** (survivorship bias — intended as illustrative verified cases, not an unbiased sample; exact script filters in `interp/verify_surprising_rules.py`: Type 1 scanned `VAL` midgame every 7th position up to the first 3 passing `delta_wp > +1.5%` on *both* `+75` and `-75` leads; Types 2–3 checked up to `24` top flips per rule until the first passing `delta_wp >= +3.0%` [and `delta_sp >= +4.0` midgame]; total candidates tried before hitting the first matches were not logged, and `r18_eg_stranding` had 0/24 matches pass). Only **#1–3 are true counterfactuals** (varying `lead_pre = +75` vs `-75` on the exact same board and rack, reusing the same 256 rollout worlds re-scored at the two starting leads so `Δspread` is exact mirror-opposites). **#4–7 are single-rule flip showcases** (rule vs HastyBot on natural VAL positions; no single-unseen-tile counterfactual swap was synthesized).

### True Score-Lead Counterfactuals (`+75` vs `-75` on Identical Board & Rack)
1. **Pure Tempo Flip (`VAL pos 1932`, `bag=43`, rack `DEILMRT`):**
   - **Leading `+75`:** Rule 11 (`r11_lead_tempo`, `+3.36` pt swing) chooses **`C3 TRI*DLE` (6 tiles, `sc=22, lv=M`)** to burn down the bag — sacrificing `-8.43` spread yet **gaining `+2.73%` WP** in 256 CRN worlds.
   - **Trailing `-75`:** On the *exact same board*, Rule 11 flips to **`F10 MI` (2 tiles, `sc=23, lv=DELRT`)** to preserve bingo synergy — **gaining `+6.64%` WP (`+8.43` spread)** in the same 256 CRN worlds.
2. **Openness + Tempo Flip (`VAL pos 6293`, `bag=31`, rack `?ADEIKU`):**
   - **Leading `+75`:** Chooses **`A10 *AIKED` (5 tiles, `sc=42, lv=?U`)** (`+2.93%` WP, `+4.36` spread).
   - **Trailing `-75`:** Flips (`-0.95` openness + `3.18` tempo swing) to **`A8 KA*U` (3 tiles, `sc=30, lv=?DEI`)** keeping the blank bingo leave (`+1.95%` WP, `-4.36` spread).
3. **Score-Lead Flip (`VAL pos 3969`, `bag=47`, rack `ILNNRRX`):**
   - **Leading `+75`:** Chooses **`8L *XIL` (`sc=33, lv=NNRR`)** (`+2.34%` WP, `+3.25` spread).
   - **Trailing `-75`:** Flips (`-1.20` openness + `2.56` tempo swing) to **`F7 N*RL` (`sc=6, lv=INRX`)** (`+1.95%` WP, `-3.25` spread).

### Rule-Flip Showcases (Natural `VAL` Positions)
4. **Extreme Vowel-Rich Pool (`r01_pool_vc` — `VAL pos 6843`, `bag=11`, `unseen = 77.8% vowels`, rack `BDLNRTT`):**
   - HastyBot plays `7A T*DB*T` (`sc=10, klv=-4.24, lv=LNR`). Rule 1 adds **`+10.70 pts`** to **`2L D*B` (`sc=20, klv=-16.49, lv=LNRTT`)** because the bag is 78% vowels. CRN256: **`+13.09%` WP, `+16.54 pts` ($z = +8.00\sigma$)**; ZeroBerry agrees (`+7.71%` WP).
5. **Declining a 2-Blank Bingo Down `-114` (`r09_private_setup` — `VAL pos 11006`, `bag=11`, rack `??AEHIO`):**
   - HastyBot plays `L8 HAEmOId` (`sc=86, klv=0.00`). Static `KLV2` already puts `B14 OH` (`sc=43, klv=+42.38, lv=??AEI`) within `0.62 pts`, and Rule 9 (`+7.33 pts`) tips the choice to **`B14 OH`**. CRN256: **`+6.45%` WP, `+8.59 pts` ($z = +3.13\sigma$)**; ZeroBerry agrees (`+11.17%` WP).
6. **Hypergeometric Hotspot Defense (`r07_hotspots` — `VAL pos 19059`, `bag=36`, lead `+78`, rack `BBCHORR`):**
   - HastyBot plays `15C BROCH` (`sc=18, klv=-0.63`). Rule 7 (`+5.11 pts`) plays **`I10 COBB` (`sc=22, klv=-5.03`)**. CRN256: **`+3.91%` WP, `+13.94 pts` ($z = +3.06\sigma$)**; ZeroBerry agrees (`+2.30%` WP).
7. **Pre-Endgame Bag-Emptying Defense (`r15_peg_empty` — `VAL pos 1355`, `bag=3`, lead `-86`, rack `ACEEOPV`):**
   - HastyBot plays `2A VAC` (`sc=27`), emptying the bag with `EEOP`. Rule 15 (`+11.76 pts`) plays **`2J PE` (`sc=22`, sticking 1 tile in the bag)**. CRN256: **`+7.81%` WP**, though with **`-0.55` spread** and only **`+0.26%` ZeroBerry ΔWP**.

---

## 6. Concept Emergence Across Self-Play Generations (Gen 2 → Gen 12)

We scored 11 milestone checkpoints (`Gen 2` Rung 3 Q through `Gen 12` `v1.0` AS-a) on `2,500` held-out VAL midgame + `1,000` late-game positions (`runs/interp-pilot/emergence_gen2_to_gen12.json`).

**Methodological & Power Caveats:**
- This probe used **`frozen_18_rules.json` (18-rule TRAIN-fit weights, `α = 1.0`)**, not the deployed 16-rule `α = 1.20` weights.
- **`Gen 12` (`v1.0` AS-a) is the distillation teacher**, so its agreement is circular rather than out-of-teacher.
- **`Gen 2` (`ZeroBerryQNet`)** is scored through a different pre-move Q-net code path than `Gen 3–12` (`ZeroBerryASNet`).
- **Small per-concept sample sizes:** Exact flip denominators are `overall 18-rule midgame n = 543` (`±4.0%` 95% CI), `r02 n = 282 (±5.7%)`, `r04 n = 151 (±7.6%)`, `r07 n = 69 (±11%)`, `r01 n = 67 (±11%)`, `r15 n = 65 (±12%)`, `r09 n = 48 (±14%)`, `r11 n = 39 (±16%)`, `r16 n = 33 (±17%)`, `r10 n = 22 (±21%)`, and `r18 n = 12 (±27%)`. Consequently, **individual generation-to-generation wobbles on single concepts lie well within sampling noise**.

![Concept Emergence Across Gen 2 to Gen 12](concept_emergence_gen2_to_gen12.png)

- **Main Statistically Robust Signal (`n = 543`):** Overall 18-rule midgame flip agreement jumps from **`63.3%`** at `Gen 2` (Q-net) to **`68.0%`** at `Gen 3` (first Afterstate Transformer) and peaks at **`70.7%`** at `Gen 5` (`h100-r4-best-afterstate-test`, `57.16%` vs HastyBot on `TEST_SEED = 42` in `runs/index.jsonl`), then **plateaus at `67.0%–69.8%`** through `Gen 12` (`68.0%`, `58.27%` vs HastyBot). This confirms our coordinate-free rule set captures the core Gen 2–5 strategic leap, while Gen 5 → Gen 12 gains (`+1.11 pp`) come largely from higher-order board×cross-set interactions.
- **High-Agreement Core Concepts (`> 60%` across all gens):** `r01_pool_vc` (`65.7%–73.1%`, `n=67`), `r04_tw_lanes` (`62.9%–68.9%`, `n=151`), and `r07_hotspots` (`60.9%` at Gen 2 → `71.0%` at Gen 3, staying `63.8%–73.9%`, `n=69`).
- **Sub-50% / Noisy Isolated Concepts (Transparently Shown):** `r02_power_draw` (`n=282`) sits at `39.0%–44.7%` in every generation (consistent with its negative standalone/marginal CRN checks); `r10_lead_openness` (`n=22`, pooling both leading and trailing flips) sits at `36.4%–54.5%`; `r18_eg_stranding` (`n=12`) swings `16.7%–50.0%`; and `r09_private_setup` (`n=48`) fluctuates within noise (`41.7%` Gen 7–8, `43.8%` Gen 9, `50.0%` Gen 10, `54.2%` Gen 11, falling back to `45.8%` at Gen 12).

---

## 7. Complete Source Code of All 16 Deployed Rules (`interp/rules.py`)

`interp/rules.py` defines 18 coordinate-free rules (`RULES`), of which **16 are deployed** in `runs/interp-pilot/frozen_final_rules.json` (`r06_direct_prem` and `r16_peg_stick1` are excluded). Every rule function below is strictly `≤ 9` physical lines of pure Python on top of a ~150-line shared coordinate-free feature layer (`build_rule_context` in `interp/rules.py` + graph/hypergeometric helpers in `interp/primitives.py`), with zero coordinate tables, zero word-identity lookups beyond public MAGPIE `cross_sets`/`cross_scores`, and zero ML imports. **Parameter-count disclosure:** Counting internal rule-body coefficients (e.g., `r05` has 6 terms), shared-context constants (`sigma_bag` 3 TRAIN-fit poly coefficients + clip `[22, 95]`, `opp_exp_spot`/`my_spot_pts` `1.5×`/`0.5×` scaling, `8.0` threshold, `_TIER_VALS`), plus the 16 outer rule weights and `α = 1.20`, the full deployed system has **~70–90 tuned/fitted scalar constants** organized into 16 readable strategic mechanisms.

*(Note: `interp/rules.py` was intentionally not modified after `TEST_SEED = 42` to preserve strict pre-TEST provenance; note that `rule_10_lead_adaptive_openness`'s docstring in `interp/rules.py` says "reverse conventional defense…", whereas Section 4 above documents that in the deployed model it relaxes TW defense when trailing and that trailing relaxation is unverified.)*

```python
# w = +14.9599
def rule_01_pool_vowel_consonant_balance(c: RuleContext) -> np.ndarray:
    """Keep consonants when the unseen pool is vowel-rich (>42%), vowels when consonant-rich."""
    un_vowel_excess = c.unseen[:, VOWEL_IDS].sum(axis=1) / c.unseen_total - 0.42
    lv_vowels = c.leave[:, VOWEL_IDS].sum(axis=1)
    lv_cons = c.leave[:, CONS_LUT > 0].sum(axis=1)
    return (c.bag_pre >= 1.0) * un_vowel_excess * (lv_cons - lv_vowels)

# w = +5.0555
def rule_02_power_tile_draw_density(c: RuleContext) -> np.ndarray:
    """Turn over more tiles when the unseen bag is dense in blanks and S tiles."""
    power_density = (3.0 * c.unseen[:, BLANK_ID] + c.unseen[:, S_ID]) / c.unseen_total
    return (c.bag_pre >= 1.0) * c.tiles_drawn * (power_density + 0.14)

# w = +1.3562
def rule_03_bag_phase_klv_rescaling(c: RuleContext) -> np.ndarray:
    """Boost static KLV2 leave value early (bag>35) and decay it as the bag empties."""
    early = np.clip((c.bag_pre - 35.0) / 45.0, 0.0, 1.0)
    late = np.clip((30.0 - c.bag_pre) / 30.0, 0.0, 1.0)
    peg = (c.bag_pre >= 1.0) & (c.bag_pre <= 7.0)
    return (c.bag_pre >= 1.0) * c.klv2 * (0.13 * early - 0.17 * late - 0.10 * peg - 0.03)

# w = +1.1964
def rule_04_tw_lane_control(c: RuleContext) -> np.ndarray:
    """Penalize opening Triple-Word bingo lanes (with concave shock) and reward consuming TWs."""
    used_tw = (c.newly_placed & c.is_tw).sum(axis=(1, 2)).astype(np.float32)
    return -0.28 * c.tw_win - 1.20 * np.log1p(c.tw_win) + 1.25 * used_tw

# w = +1.0770
def rule_05_dw_lane_and_concave_openness(c: RuleContext) -> np.ndarray:
    """Punish cracking open a tight board (concave log openness, DW lanes & playable hooks)."""
    return (
        -0.05 * c.dw_win - 0.62 * np.log1p(c.dw_win)
        - 0.025 * c.all_win - 0.65 * np.log1p(c.all_win)
        - 0.18 * c.dw_reach_2_4 - 0.45 * np.log1p(c.playable_hooks)
    )

# w = +0.9994
def rule_07_hypergeom_hotspot_defense(c: RuleContext) -> np.ndarray:
    """Defend against highest exact-hypergeometric expected 1-tile opponent reply hotspots."""
    return (
        -0.115 * c.prem_hotspot_max
        - 0.022 * c.prem_hotspot_sum
        - 0.048 * c.opp_exp_top2
        - 0.030 * c.opp_exp_sum
    )

# w = +1.2388
def rule_08_unseen_s_and_power_hooks(c: RuleContext) -> np.ndarray:
    """Guard S-hooks and J/Q/X/Z premium hooks scaled by exact unseen opponent draw probability."""
    un_bl = c.unseen[:, BLANK_ID]
    return -0.14 * c.s_hook_prem - 0.60 * c.jqxz_prem_danger - 0.11 * un_bl * np.log1p(c.tw_win)

# w = +1.1651
def rule_09_asymmetric_private_setup(c: RuleContext) -> np.ndarray:
    """Reward hooks YOU can play onto that opponent probably cannot (asymmetric setups)."""
    my_has = (c.my_fit_cnt >= 0.5).astype(np.float32)
    priv = my_has * (1.0 - c.opp_p_fit) * c.my_spot_pts
    priv_sum = priv.sum(axis=(1, 2, 3))
    priv_max = priv.reshape(c.n, -1).max(axis=1)
    asym = (my_has * c.my_spot_pts - c.opp_exp_spot).sum(axis=(1, 2, 3))
    return 0.021 * priv_sum + 0.088 * priv_max + 0.008 * asym

# w = +0.8876
def rule_10_lead_adaptive_openness(c: RuleContext) -> np.ndarray:
    """Close TW/bingo lanes when leading; reverse conventional defense to keep lanes open trailing."""
    live_tw = (c.empty & c.is_tw & c.adj_tile).sum(axis=(1, 2)).astype(np.float32)
    return c.lead_z * (-0.25 * c.tw_win - 0.44 * np.log1p(c.tw_win) - 0.35 * live_tw - 0.08 * np.log1p(c.all_win))

# w = +1.1113
def rule_11_lead_adaptive_bag_burn(c: RuleContext) -> np.ndarray:
    """Burn tiles & cash score over leave when leading; slow the bag & preserve leave when trailing."""
    is_place = (c.move_type == 0) & (c.bag_pre >= 1.0)
    inv_bag = 30.0 / (c.bag_pre + 10.0)
    return c.lead_z * (is_place * c.tiles_played * (0.24 + 0.29 * inv_bag) - 0.065 * (c.bag_pre >= 1.0) * c.klv2)

# w = +2.1799
def rule_12_bingo_exposure_offset(c: RuleContext) -> np.ndarray:
    """Offset board-exposure overcharging when landing a 7-tile bingo."""
    return (c.bag_pre >= 1.0) * c.is_bingo

# w = +1.3678
def rule_13_context_aware_exchange(c: RuleContext) -> np.ndarray:
    """Exchange poor racks more readily when late/trailing on open boards; avoid on closed boards."""
    is_exch = (c.move_type == 1).astype(np.float32)
    late = np.clip((25.0 - c.bag_pre) / 18.0, 0.0, 1.0)
    closed = np.maximum(0.0, 3.5 - np.log1p(c.all_win))
    return is_exch * (0.30 + 3.74 * late - 1.25 * closed - 0.35 * c.lead_z)

# w = +1.0655
def rule_14_q_scarcity_and_late_disposal(c: RuleContext) -> np.ndarray:
    """Avoid U-less Q risk, drawing into an unseen Q without U, and scarce heavy tiles late."""
    late = np.clip((25.0 - c.bag_pre) / 18.0, 0.0, 1.0) * (c.bag_pre >= 1.0)
    q_no_u = ((c.leave[:, Q_ID] > 0.5) & (c.leave[:, U_ID] < 0.5)).astype(np.float32)
    q_u_scarcity = q_no_u / (c.unseen[:, U_ID] + 1.0)
    q_draw_risk = c.tiles_drawn * (c.unseen[:, Q_ID] / c.unseen_total) * (c.unseen[:, U_ID] < 0.5)
    scarcity = (c.leave[:, 1:] * _TILE_SCORES_F32[None, 1:] / (1.0 + c.letter_outlets)).sum(axis=1)
    pwr_cnt = c.leave[:, POWER_IDS].sum(axis=1)
    return (c.bag_pre >= 1.0) * (-3.16 * q_u_scarcity - 5.48 * q_draw_risk) - late * (0.40 * scarcity + 1.77 * pwr_cnt + 2.0 * q_no_u)

# w = +1.0038
def rule_15_peg_bag_emptying_defense(c: RuleContext) -> np.ndarray:
    """When emptying the bag (bag 1..7 -> 0), heavily penalize keeping heavy or hook-stranded tiles."""
    peg_empty = ((c.bag_pre >= 1.0) & (c.bag_pre <= 7.0) & (c.bag_after == 0.0)).astype(np.float32)
    lv_pts = (c.leave * _TILE_SCORES_F32[None, :]).sum(axis=1)
    lv_sz = c.leave.sum(axis=1)
    stranded = (c.leave[:, 1:] * _TILE_SCORES_F32[None, 1:] * (c.letter_outlets < 0.5)).sum(axis=1)
    return peg_empty * (-2.50 + 1.43 * c.lead_z - 0.68 * lv_pts - 0.93 * lv_sz - 2.08 * stranded)

# w = +1.0621
def rule_17_peg_lead_tempo_and_shedding(c: RuleContext) -> np.ndarray:
    """In pre-endgame (bag 1..7), shed tiles/points faster when leading instead of fishing."""
    is_peg = ((c.bag_pre >= 1.0) & (c.bag_pre <= 7.0)).astype(np.float32)
    lv_pts = (c.leave * _TILE_SCORES_F32[None, :]).sum(axis=1)
    lv_sz = c.leave.sum(axis=1)
    return is_peg * (0.91 * c.lead_z * c.tiles_played * (c.move_type == 0) - 0.26 * lv_pts - 0.24 * lv_sz)

# w = +1.3363
def rule_18_endgame_out_and_stranding(c: RuleContext) -> np.ndarray:
    """At bag==0 (exact opponent rack known), favor going out, avoid own scarcity, strand opponent."""
    is_eg = (c.bag_pre == 0.0).astype(np.float32)
    go_out = ((c.leave.sum(axis=1) < 0.5) & (c.move_type == 0)).astype(np.float32)
    my_scarcity = (c.leave[:, 1:] * _TILE_SCORES_F32[None, 1:] / (1.0 + c.letter_outlets)).sum(axis=1)
    opp_stranded = (c.unseen[:, 1:] * _TILE_SCORES_F32[None, 1:] * (c.letter_outlets < 0.5)).sum(axis=1)
    return is_eg * (3.59 * go_out - 1.23 * my_scarcity + 0.39 * opp_stranded)
```

---

## 8. Anti-Cheating & Reproducibility Checklist

- `pytest interp/test_interp_invariants.py`: **4/4 passed** — verifies (1) exact $D_4$ dihedral symmetry invariance (4 rotations × 2 reflections, `atol=1e-4`) on midgame primitives & rules, (2) exact $D_4$ symmetry on active **late-game (PEG/EG) + exchange** batches with explicit non-zero assertions on `r13`–`r18`, (3) AST check enforcing `≤ 20` rules, `≤ 15` total source lines per rule, and zero ML imports, and (4) `TEST_SEED = 42` hard lock without explicit `--allow-test-once`. *(Note: $D_4$ symmetry is necessary, not sufficient, to exclude D4-symmetric coordinate tables — zero coordinate-table compliance is confirmed directly by inspecting `interp/rules.py` and `interp/primitives.py`, where the only 15×15 layout is the standard Scrabble bonus board `default_bonus_types()`.)*
- `git status`: zero modifications to `zeroberry/` or `csrc/`; all new code lives strictly in `interp/` and outputs in `runs/interp-pilot/` (`runs/index.jsonl` left untouched pending commit approval to honor the strict directory boundary).

---

## 9. Opus Spot-Check Audit & Resolution

An adversarial read-only audit was run via `claude -p --model opus` across `RESIDUAL_DISTILL_BRIEF.md`, `interp/rules.py`, `interp/test_interp_invariants.py`, `interp/eval_cyborg.py`, `interp/verify_surprising_rules.py`, `interp/emergence.py`, and all `runs/interp-pilot/` JSONs/report.

- **Opus Verdict:** **Pass with caveats (core TEST result, gate arithmetic, and zero coordinate-table/word-lookup/ML compliance verified; initial draft of `report.md` required substantial transparency & accuracy fixes).**
- **Every Opus Finding Resolved Above (without re-running `TEST_SEED = 42` or altering `interp/rules.py`):**
  1. Corrected `TEST_SEED = 42` $z$/$p$ arithmetic (`z = +5.57`, `p ≈ 2.5×10⁻⁸`, spread `z = +7.59`), explicitly disclosed that the 95% WR recovery CI (`19.5%–40.7%`) straddles the `25%` gate and VAL was `24.9%`, and computed exact **deployed 16-rule** VAL Slice A metrics (`R² = 0.3195`, `81.72% / 84.15%`).
  2. Explicitly disclosed the ~150-line shared coordinate-free helper layer (`build_rule_context` + `primitives.py`), ~70–90 internal scalar constants, `sigma_bag` TRAIN fit source (`step2_baseline.json`), and harness compatibility (`eval_paired.py` vs `eval_cyborg.py`).
  3. Added the VAL selection log (noting `top_k = 32` deviates slightly from `24`/`48` and that final sweep rows were console-only) and sourced or clearly tagged every Section 2 diagnostic figure.
  4. Added all 4 omitted negative rollout rows (`r02` standalone/marginal, `r11` trailing, `r09` marginal), corrected `r10` weighted coefficient arithmetic, explicitly stated that **no conventional-wisdom reversal is rollout-verified**, noted `bag == 0` rollout determinism, and honestly flagged `r09` and `r02` as anti-verified in isolation/marginal checks.
  5. Added survivorship-bias disclosure for Section 5, separated true `±75` lead counterfactuals (#1–3, noting shared worlds) from rule-flip showcases (#4–7), and reported all omitted negative spreads / small ZeroBerry ΔWP (#2, #3, #7) and KLV2 context (#5).
  6. Updated Section 6 and re-rendered `concept_emergence_gen2_to_gen12.png` unclipped (`0–100%`) with `r02_power_draw` included, exact per-concept flip denominators (`n = 12..543`), 18-rule / teacher circularity caveats, and corrected `r09` trajectory (`within noise`); updated `interp/emergence.py` to save `concept_flip_counts` and default to `frozen_final_rules.json` for future runs.
  7. Added `test_final_rules_d4_symmetry_late_game_and_exchanges` to `interp/test_interp_invariants.py`, wrote `runs/interp-pilot/test_provenance.json` (SHA256 + pre-TEST mtime verification) and `runs/interp-pilot/notes.md`.
