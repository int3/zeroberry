# Zeroberry Rung 8 Report — Consumer-Hardware Efficiency, Board-Cached `V_leaf`, and `< 30 s` Apple M4 Compute

**Dates:** 2026-12-18 – 2026-12-20  
**Hardware:** Ephemeral 8× NVIDIA H100 80GB (224 CPUs), cost-modelled to Apple M4 Mac Mini (10-core GPU, 16 GB; [apple-silicon-bench.md](apple-silicon-bench.md))  
**Frozen Pre-Registration Commit:** `3cd6160` ([runs/r8-test-z4a-vs-bestbot-infer/prereg.json](../runs/r8-test-z4a-vs-bestbot-infer/prereg.json))  
**Hugging Face Release:** `v1.1` (`int3/zeroberry@v1.1`, `139.51 MB` total: all `v1.0` weights + `zeroberry-cached-vleaf-0.9m.pt` [`3.55 MB`] + `zeroberry-as-4l160-1.3m.pt` [`5.22 MB`], `+8.77 MB` total)  
**Zero-Prior Invariant:** 100% preserved (`sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`, zero KLV2 / static equity, verified hidden-rack invariance `5/5` on production `R8-Champ-Z4a` weights).

---

## 1. Headline Result

Rung 8 tackled the consumer-hardware compute bottleneck measured in [apple-silicon-bench.md](apple-silicon-bench.md) (`v1.0` measured `65.5 s` mean / `87.3 s` p50 across 45 native M4 moves, and `69.57 s` mean / `89.72 s` p50 / `114.11 s` p90 in our 6-game 141-turn op-count model). With only **`+8.7 MB`** of lightweight auxiliary checkpoints on top of frozen `v1.0` weights (`r8-cached-vleaf-10L` `3.5 MB` + `r8-as-4L160-leaf-distill` `5.2 MB`), **`R8-Champ-Z4a`** cuts modelled Apple M4 compute **`3.1×` mean (`69.57 s → 22.24 s`) and `4.5×` p50 (`89.72 s → 19.84 s`)** and **decisively beats truly uncapped `MacondoZig v1.0.2 bestbot-infer`** on pre-registered held-out `TEST`:

| Configuration | Apple M4 Mean / Move *(modelled)* | Apple M4 p50 / Move *(modelled)* | Apple M4 p90 *(modelled)* | Held-Out `TEST_SEED=42` (`4,096p = 8,192g`, `trunc=0`) | Spread (`TEST`) | Close (`<=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rung 7 `v1.0` Flagship** (`offset 20000`) | `69.57 s` *(native: `65.5 s`)* | `89.72 s` *(native: `87.3 s`)* | `114.11 s` | `51.61% ± 0.83%` (`+3.78σ`, `p=0.000154`, `+11.2` Elo) | `+1.65 ± 1.42` (`+2.28σ`) | `54.8%` |
| **Rung 8 `R8-Champ-Z4a`** (`offset 35000`, pre-reg) | **`22.24 s`** `[19.26, 25.55]`* | **`19.84 s`** `[17.56, 22.78]`* | **`42.39 s`** | **`51.57% ± 0.81%`** (**`+3.78σ`**, `p=0.000158`, **`+10.9 [+5.2, +16.6]` Elo**) | **`+1.66 ± 1.42`** (`+2.30σ`, `med +3.0`) | **`54.8%`** (`767g`) |

- **VAL → TEST regression disclosure:** On the `1,024`-pair VAL selection slice (`offset 0`), `R8-Champ-Z4a` scored `54.00% ± 1.55% (+5.06σ), +4.02 ± 2.79 pts`. On the untouched `4,096`-pair held-out `TEST` slice (`offset 35000`), it regressed naturally to **`51.57% ± 0.81% (+3.78σ)`** (diff `z ≈ 2.7`, matching Fable & Astra's pre-TEST expectation of winner's-curse regression on VAL).
- **Comparison vs. `v1.0` disclosure:** In unpaired held-out `TEST`, `R8-Champ-Z4a` vs. `v1.0` is **`-0.04 ± 1.17 pp`** — statistically indistinguishable, though as noted in [prereg.json](../runs/r8-test-z4a-vs-bestbot-infer/prereg.json), an unpaired comparison is exploratory; formal equivalence vs. `v1.0` would require a direct `>= 2,048`-pair H2H.
- **\*M4 latency model & caveats:** Op-count model (`32` games, `785` turns, [profile.json](../runs/r8-z3-z4-m4-cons-profile-32g/profile.json)) calibrated to [apple-silicon-bench.md](apple-silicon-bench.md). Because `ZeroBerry-Q.encode` (`4L d=192`, `B=256`) measured `125.93 ms` (`0.492 ms/item` vs. `0.32 ms` pure FLOP scaling), we extrapolated a conservative `1.7×` overhead factor for `4L160` (`0.38 ms/item`; pure FLOP-scaled model gives `21.40 s` mean / `19.54 s` p50). Reported bootstrap 95% CIs capture game-sampling variance only, not systematic cost-model bias; native Apple M4 Mini timing verification is recommended upon delivery.

### Paired Control-Variate Check vs. `bestbot-infer` at `inferbudget=1000`
Following the positive `inferbudget=200` `TEST` outcome, we ran a conditionally triggered **`512`-pair (`1,024`-game)** paired control-variate study (`runs/r8-test-z4a-vs-bestbot-infer1000-cv/`, `offset 35000..35511`, `--macondo-infer-budget 1000 --macondo-infer-time-ms 600000 --macondo-movetime-ms 900000`, `trunc = 0 / 8,591`; spec recorded in `prereg.json` after the `budget=200` run completed):
- Raising Macondo's `inferbudget` `5×` (`200 → 1000`) increased Macondo's inference by **`+0.213 bits`** (`1.295 → 1.508`, `mean_sims = 660.2` vs. `170.9`) at **`2.61×` higher Macondo move latency** (`36.47 s` mean, `87.79 s` p95).
- `479 / 1,024` (`46.8%`) games produced identical final spreads between `budget=200` and `budget=1000` (pair correlation `ρ = 0.658` WR / `0.647` spread).
- **Raw `512`p (`inferbudget=1000`):** **`52.34% ± 2.22% (+2.07σ)`**, **`+2.96 ± 3.90 pts`** (same `512` pairs at `budget=200`: `53.08%`, `+2.82 pts`).
- **Paired delta (`1000 − 200`):** **`-0.73% ± 1.85% (z = -0.78)`** WR, **`+0.14 ± 3.24 pts (z = +0.08)`** Spread — no statistically significant strength drop.
- **Unbiased sample-overlap CV estimate ($\hat p_{\text{CV}} = \bar y_N + (\bar x_n - \bar y_n)$, plug-in overlap variance $\operatorname{Var}(x - (1 - f)y)/n + (1 - f)^2 \operatorname{Var}(y)/(N - n)$ with $f = n/N = 512/4096$):**
  - **`p_1000_CV = 50.84% ± 1.91% (z = +0.86, p = 0.39)`**
  - **`Spread_1000_CV = +1.80 ± 3.35 pts (z = +1.05, p = 0.29)`**
- Every estimator remains positive, though `512` CV pairs (`±1.91%` CI) is not yet tight enough to formally exclude `50.0%` at 95% confidence against `inferbudget=1000` (deferred to Rung 9).

---

## 2. Architecture of `R8-Champ-Z4a` (`+8.7 MB` over `v1.0`)

`R8-Champ-Z4a` eliminates `~70%` of `v1.0`'s consumer-GPU FLOPs while keeping root `ens3+TTA`, rollout `Q11-S`, `AS12-10L` leaves, Stage 2/3 world budgets, and exact `bag <= 2` solving intact:

1. **Board-Cached Stage-1 Screening (`ZeroBerryCachedVLeaf`, [zeroberry/models/vleaf.py](../zeroberry/models/vleaf.py), `3.5 MB`):**
   - Runs the frozen `AS12-10L` trunk **once per root candidate (`M=18`)**, pre-projects 253 board+tile K/V tokens and tile-hook summaries, then scores **`R1 = 256`** CRN `(my_rack_after, opp_rack)` worlds (sampled strictly from public `unseen_counts` / `Belief v2`) via a `2`-layer zero-init cross-attention residual head (`880k` params, VAL WDL CE `-0.02989` nats vs. blind `AS12-10L`).
   - Replaces `18 × 128 = 2,304` 2-ply `Q11-S + AS12-10L` Stage-1 rollouts (`~14 s` modelled M4) with **`~0.04 s`**, always retaining incumbent `AS #1` into Stage 2.
2. **Fresh Unbiased Stage 2 (`M2 = 6, R2 = 384`, zero Stage-1 pooling):**
   - Evaluates the 6 Stage-1 finalists on `384` completely fresh, independent CRN worlds using frozen `v1.0` `Q11-S` (`1.78M`) and `AS12-10L` single no-TTA (`leaf_fast_single=True`), eliminating Stage-1 winner's-curse pooling bias while matching `v1.0`'s total `128 + 256 = 384` Stage-2 world budget.
3. **Decoupled Fast Rollout Selection (`rollout_as_policy`, [zeroberry/search.py](../zeroberry/search.py), `5.2 MB`):**
   - In `v1.0` Stage 3 (`as_sym_de_ply2`), `92.3%` of `AS-10L` calls (`13,824 / 14,976` at `k=6`) were spent solely on inner ply-1/2 move *selection*, not leaf evaluation.
   - `R8-Champ-Z4a` uses compact distilled `4L160` (`1.30M`, `57.00%` TEST vs HastyBot, `72.97%` vs Greedy) strictly for **inner rollout move selection** in Stage 3 (`opp_as_k = 4`) and `bag 3..14` pre-`bag==0` rollouts (`rollout_as_min_bag = 3`, `late_rollout_as_k = 8`, retaining root `Q11-S` proposals), while **all leaf evaluations stay on strictly disjoint frozen `v1.0` `AS12-10L-midfocus`** (`model_idx = 0`).
4. **Adaptive Stage-3 Stopping & Search-Knob Disclosure:**
   - Uses `adaptive_halve_z = 2.0` on Stage 2 → Stage 3 (audited at `-0.002 ± 0.022 pp` on `N=512` midgame regret) and inherits `v1.0` structural budget settings (`M=18, M2=6, M3=3, R3=384, late_rollout_as_k=8, Belief eps=0.15`) plus `opp_as_k=4` (audited at `-0.002 ± 0.028 pp` on `N=1,024`). Note these discrete search-budget parameters are audited/inherited rather than derived from closed-form optimization.
   - Keeps `v1.0` `ens3+TTA` root, `Q11-S` (`1.78M`), `calibrated_tau = (0.0098, 0.0176, 0.0341, 0.0861)`, `search_hybrid_bag = 0` (pure WP), `Belief v2`, and exact `bag 0/1/2` solvers untouched.

---

## 3. Complete Rung 8 Consumer-Hardware Pareto Frontier

All single-pass models were distilled on 8×H100 and evaluated on held-out `TEST_SEED=42`; all search tiers are cost-modelled to the Apple M4 Mac Mini:

| Tier / Preset | Extra Weights | Est. M4 Mean / p50 | Held-Out `TEST_SEED=42` Strength | Recommended Role |
| :--- | :---: | :---: | :--- | :--- |
| **`v1.0` Flagship** (`ens3+TTA`, full search) | `0 MB` (`131 MB` total) | `69.57 s / 89.72 s` *(native `65.5 / 87.3 s`)* | **`51.61% ± 0.83% (+1.65)`** vs `bestbot-infer` (`4,096p`) | Reference flagship |
| **`R8-Champ-Z4a`** (`CachedVLeaf-10L` + `4L160` rollout) | `+8.7 MB` | **`22.24 s / 19.84 s`** | **`51.57% ± 0.81% (+1.66)`** vs `bestbot-infer` (`4,096p`) | **Recommended `< 30 s` M4 flagship (`4.5×` faster p50, `-0.04 ± 1.17 pp` vs `v1.0`)** |
| **`R8-Champ` (Fast Consumer Mode)** (`CachedVLeaf-10L` + `4L+6L+TTA` + `Q-2L128`) | `+17 MB` | `~6.5 s / 3.4 s` *(nn)* | `48.73% ± 1.95% (-0.98)` VAL H2H vs `v1.0` (`512p`) | Optional `~3–6 s` fast search preset (~`1.3 pp` below `v1.0`) |
| **`R8-Light` (Ultra-Compact Search)** (`4L160` + `Q-2L128` + `CachedVLeaf-4L`) | `~10 MB` total | `~1.05 s / 0.75 s` *(nn)* | *(unvalidated on TEST)* | Sub-second browser/mobile search tier |
| **Compact Single-Pass `4L160+6L192+TTA`** (`3.8M`, zero search) | `~15 MB` total | `~40 ms` | **`50.02% ± 0.84% (+2.75)`** vs `macondo-tf` (`4,000p`, zero-EG) | `10×` faster zero-search parity vs `macondo-tf` |
| **Compact Single-Pass `6L192+TTA`** (`2.53M`, zero search) | `~10 MB` total | `~28 ms` | `49.80% ± 0.84% (+1.88)` vs `macondo-tf` (`4k`); `57.22% (+11.04)` vs Hasty (`10k`) | Ultra-fast single-model student |
| **Tiny Single-Pass `4L160` (no-TTA)** (`1.30M`, zero search) | `5.2 MB` total | `~10 ms` | `49.18% ± 0.86% (+1.42)` vs `macondo-tf` (`4k`); `57.00% (+11.01)` vs Hasty (`10k`) | WebGPU / Instant tier (`72.97%` vs Greedy) |

---

## 4. Key Ablations, Rejected Dead Ends & Bug Fixes

Every experiment is logged in [runs/index.jsonl](../runs/index.jsonl); major lessons from Rung 8:

1. **Aggressive `M/R` cuts lose ~1 pp even with pure `v1.0` weights (`Z2_astra`, rejected):**
   - Cutting `M=18/6/3, R=128/256/384 → M=10/4/2, R=64/128/256` (`13.05 s` modelled M4 p50) looked tied on `512` VAL pairs (`49.95% ± 2.14%`), but extending to `2,048` VAL pairs (`4,096` games) exposed a **`-1.05 pp` (`48.95% ± 1.06%, z = -1.94, Spread = -1.64 ± 1.75`)** loss vs. frozen `v1.0` from irreversible candidate elimination + `bag 8..14` truncation. Preserving full `v1.0` `M/R` in `Z3`/`Z4a` eliminated the midgame/late regret-audit gap (`+0.000 ± 0.035 pp` midgame `N=1,024`, `-0.002 ± 0.127 pp` late `N=512`) and matched `v1.0`'s `TEST` score vs. `bestbot-infer`.
2. **Do not shrink rollout `Q11-S` (`1.78M`) to `Q-2L128` (`0.45M`) in `bag <= 14`:**
   - Shrinking `Q` lost `-1.9 pp` vs HastyBot (`55.41%` vs `57.34%`) and trended `-1.30 pp` on `bag <= 14` H2H (`r8-val-latediag-old-vs-v1`: `48.70% ± 1.57%`, CI includes `50%`). Keeping `Q11-S` (`1.78M`) and offloading Stage 1 to `CachedVLeaf-10L` gave far better strength-per-FLOP.
3. **Population-trained `Belief v4` trailed incumbent `Belief v2` (`rejected`):**
   - `r8-belief-v4-pop` (`980k` diverse population + search/PEG actors, unablated `cf_dropout=0.15`, `late_bag_weight=1.5`, `scale=0.92`) gained `+0.035 bits` on `bag 8..14` and safer tail (`-1.42 → -1.13`), but lost `-0.018 bits` on `bag >= 35` (`val_search` overall `1.1032` vs `v2@1.00 = 1.1079` and `v2@0.92 = 1.1108`). In paired `1,024`-pair VAL vs. uncapped `bestbot-infer` (`Z3`), `v4` scored `50.88%` vs `v2`'s `51.44%` (paired **`-0.56% ± 1.70%, z = -0.65`, `-1.24 pts`**). Retained incumbent `Belief v2` and codified pre-launch anti-eyeballing / isolated-control rules in [AGENTS.md](../AGENTS.md).
4. **Unfloored continuous `tau_curve` & `(b+2)^4` weighting (`rejected` & documented):**
   - Replacing 4-bucket `calibrated_tau` with unfloored $\tau(b) = c(b+b_0)^{-\alpha}$ pushed `b=80` down to `0.0054` (`3.3×` smaller $\tau^2$); the bundled run `r8-val-h2h-final-vs-v1` (which also varied pruning gates, leaves, and Belief) trended `-5.07 ± 3.96 pts` vs `v1.0` (`-4.1 ± 5.2 pts` vs `R8-Champ`, not statistically conclusive or isolated to `tau_curve` alone). Full statistical audit + revisit protocol recorded in [tau-modeling-audit.md](tau-modeling-audit.md).
5. **Code & correctness fixes landed in Rung 8:**
   - Fixed Discord-reported **`bag == 2` exact solver floating-point cancellation crash** (`ae34fb9`, reproduced on `CEFGNWY/AEIIRTU 375/337` where BLAS `dgemm` minus diagonal sum emitted `~3.5e-18` on singleton unseen letters; replaced with exact zero-cancellation diagonal + `u_cnt >= 2` mask + regression test).
   - Fixed `early_exit_wp_gap` / `prune_wp_gap` unit-overload bug (always compares WP `c_wp[0] - c_wp`, never hybrid spread).
   - Added strict 3-role disjoint `as_sym_de_ply2`, fail-fast `cached_vleaf` validation, centralized `leaf_min_bag` / `rollout_as_min_bag` gating, and `proposal_policy` consistency in `score_top_k`.

---

## 5. Rung 9 Priorities (Synthesized with Fable & Astra 6.3)

1. **Rung 9A — Belief-Aware Empirical-Bayes Shrinkage Anchor (`CachedVLeaf-10L`, zero retraining):**
   - Currently in `Z4a`, Stage 1's belief-averaged `CachedVLeaf-10L` estimate selects survivors and is then discarded, so Stage 2 shrinks belief-sampled rollouts back toward belief-blind `root_AS` (confirmed on the 2018 US Nationals Sherman `-UU` → Richards `AELNOQT` case study, where `CachedVLeaf` cut `8G QAT`'s lead nearly in half `2.57 pp → 1.46 pp`, yet belief-blind shrinkage still picked `QAT`).
   - Test Astra's residual control-variate anchor $\mu_b = \mu_{\text{AS}} + \mathbb{E}_b[V_{\text{leaf}}] - \mathbb{E}_u[V_{\text{leaf}}]$ + re-calibrate split-half $\tau(b)$ with Belief ON around $\mu_b$ (no ad-hoc KL-scaled $\tau$).
2. **Rung 9B — Raw Public-History Root `AS` (for Single-Pass / Instant mode) & `Belief v2 @ scale=0.92`:**
   - Run cheap held-out feature probe regressing `(high-R belief rollout − AS prior)` on raw public history vs. Belief marginals before retraining; also ablate unmodified `Belief v2 @ scale=0.92` (`1.1108` top offline `val_search` bits, `+0.20 bits` safer tail).
3. **Formal `bestbot-infer (inferbudget=1000)` Milestone & Native Apple M4 Verification:**
   - Benchmark `R8-Champ-Z4a` natively on an Apple M4 Mac Mini (8–32 games) to confirm measured vs. modelled `22.2 s / 19.8 s` latency, and push Rung 9's belief-anchored search to a decisive `> 50%` held-out `TEST` victory against `bestbot-infer (inferbudget=1000)`.
4. **Longitudinal Concept-Emergence Study:** Extend linear probes & counterfactual board-edit analyses across Rung 1 → Rung 8.
