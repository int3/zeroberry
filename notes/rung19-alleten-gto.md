# Rung 19 — Offline GTO, Continuation Robustness & Equilibrium Study of `ALLETEN` (Ply 22)

**Position:** Word Cup 2025 Round 11 (`02_johnson_richards_55430.gcg`), Ply 22 (`bag = 7`, Nigel Richards leading `379–326` holding `ALLETEN` after Mike Johnson played `J11 (WO)E +6` from `SEUTIER`, leaving `EIRSTU` and drawing `D → DUSTIER`). Nigel famously played **`ex.EELLT`** (keeping `AN`).
**Prior Paradox (`v1.5` & `R = 16,384` `anatomy_alleten`):** Under `Zeroberry v1.5` (`NML2`) and unhedged `Pure BMA` evaluated with static `AS-10L` rollouts on `bag > 0` + exact `bag == 0` alpha-beta, **`B6.ALLEE`** beat exchanging (`ex.EELLNT` / `ex.EELLT`) by `+1.49%` (`v1.5 NML2`) to `+2.88%` (`uniform`). Meanwhile Macondo (`bestbot-infer`) ranked exchanges `#1`.
**Core Scientific Question:** Does `B6.ALLEE` genuinely beat exchanging under true search-level, game-theoretically optimal play, OR is `B6.ALLEE` an artifact of **(A) continuation policy** (static 1-ply `AS-10L` at Ply 23–24 instead of exact `bag <= 2` search) and/or **(B) observer misspecification** (`1-ply Q` failing to rule out `C`/`U` across Ply 19 `N10 .ONES` and Ply 21 `J11 (WO)E`)?

---

## Executive Verdict

**`B6.ALLEE` winning in `Zeroberry v1.5` was a massive continuation-policy artifact at Ply 23 (`bag == 2`), NOT primarily an observer blind spot.**

1. **The Mechanism (`Gate 0` + `Stage 19A-SearchM` Reply-Class Decomposition):**
   - Playing `B6.ALLEE` (5 tiles) drops the bag straight from `7 → 2`, handing Mike a critical `bag == 2` pre-endgame while leaving the `8K (YE__)` lane open.
   - Inside `Zeroberry v1.5`'s `bag == 7` search (`rollout_as_min_bag = 3`, `_solve_bag2_exact` only runs at root) and inside our static `R = 16,384` harness, Mike's Ply 23 `bag == 2` reply was played by **static 1-ply `AS-10L` top-1** (e.g., `11E.(r)IN / 11E.(r)UN / 11E.(r)UT`).
   - Upgrading Mike's Ply 23 reply to `OnlineASSearchPolicy` (with exact `bag == 2` enumeration) exposes devastating counterplay: on **`524 / 1,346` racks (`42.1%` prior mass)**, Mike immediately empties the bag and blocks `8K` (`8K.(YE)TI`, `8K.(YE)TT`, `8K.(YE)ET`, `8K.(YE)AN`), going straight to **100% exact `bag == 0` alpha-beta** and cutting Nigel's `B6.ALLEE` WP by **`-23.93%`** on those racks (`-10.08%` of the `-13.06%` total `B6.ALLEE` drop and **`-6.27%`** of the `-8.32%` `ALLEE − EELLNT` gap shift — **75.4%** of the entire shift comes from 2+-tile `8K` bag-emptiers alone, with zero `bag == 1` asymmetry!).
2. **Full `search_both` Ground Truth (`Gate 0B`, `R = 512` Paired CRN Worlds, Both Players Searching on `bag > 0` + Exact `bag == 0`):**
   - **`ex.EELLNT` (exchange 6, keep `A`) is decisively `#1` across every belief regime**, and **`B6.ALLEE` drops to 5th or dead last (6th/6)**:
     - **`uniform` (zero rack inference):** **`ex.EELLNT 82.23%`** vs `B6.ALLEE 76.27%` (**`+5.96% ± 4.47%`**, `2.61σ`); all 4 exchanges beat `B6.ALLEE`.
     - **`v15_NML2` (v1.5's own belief):** **`ex.EELLNT 80.37%`** (`+8.79% ± 4.64%`, `3.71σ`) and **`ex.EELLT 78.52%`** (`+6.93% ± 4.83%`, `2.81σ`) crush `B6.ALLEE 71.58%` (6th/6).
     - **`search_G1_BMA` (Gate 1 search observer):** **`ex.EELLNT 81.15%`** (`+6.84% ± 4.71%`, `2.85σ`) and **`ex.EELLT 79.39%`** (`+5.08% ± 4.62%`, `2.16σ`) beat `B6.ALLEE 74.32%`.
     - **`DUSTIER` hindsight oracle (Mike's actual rack):** `8K.(YE)NTE 75.29%` ≈ **`ex.EELLNT 75.20%`** (`+12.79% ± 5.31%`, `4.72σ` over `B6.ALLEE 62.40%`, dead last).
   - **Nigel's actual move `ex.EELLT` (keep `AN`)** is consistently `#2` under `v15_NML2` and `search_G1_BMA` (within `-1.76%` to `-1.86% ± ~4%` of `ex.EELLNT`, statistically indistinguishable at `R = 512`).
   - *Conservatism note:* Both players' `OnlineASSearchPolicy` inside `Gate 0 / 0B` used belief-free uniform unseen tiles (so Nigel did not even exploit knowing which 5–6 tiles he returned to the bag at Ply 24). Adding draw-informed Ply 24 search would make exchanges strictly stronger still.
3. **Observer & Equilibrium Results (`Kill Gate 1`, `Stage 19C`, `Stage 19D` — Post-Opus-Audit Clean Numbers):**
   - **Under static Ply 23 continuation**, **no monotone rationality model of Ply 21 search WP regret flips `B6.ALLEE`**: fixed-`M=7` softmax QRE stays `+3.84%` to `+4.95%` for `B6.ALLEE` across all `beta ∈ [0, 200]`, and the tie-grouped **TRUE split-half OOS MLR envelope** stays `+3.26%` to `+4.11%` across all support thresholds (`>=5%..50%` prior mass).
   - **Under exact Ply 23 search (`SearchM`)**, **`ex.EELLNT` beats `B6.ALLEE` across every `beta ∈ [0, 200]`** (`-3.74%` to `-4.52%`) and across every tie-grouped TRUE-OOS MLR threshold (`-4.02%` to `-4.30%`), and also has lower worst-case regret over near-optimal racks `M(5%)` (`36.33%` vs `50.39%` for `B6.ALLEE`).
   - **On-path vs. off-path test (`1,201` racks, exact WP, Holm-Bonferroni FWER `0.05`):** **`0 / 1,201` racks** prove `J11.(WO)E` strictly optimal at FWER `0.05` (`10` unadjusted `p < 0.05`, below expected `60` false positives), `85` racks (`9.5%` mass) are proven strictly dominated at FWER `0.05`, and `2.32%–9.11%` of prior mass (`[reg_in <= 0, reg_oos < 0]`) sits near indifference (with `324/1,201` racks hitting the `0/32` WP floor where WP regret is compressed).
   - **Ply 19 (`N10 .ONES` / `CONE`, Stage 19C):** Among `196` valid Ply 19 leaves (`48` with `C`, `148` without `C`, exact `ONES` Jacobian prior), 2-ply static AS + AS leaf spread regret shows **no detectable `C`-exclusion difference** (`With C = +14.87 ± 5.22` vs `Without C = +14.21 ± 3.65`, `diff = +0.66 ± 6.37`; WP `6.31%` vs `6.33%`). Even a hypothetical 100% perfect `C`-exclusion at Ply 19 only reduces Ply 21 6-tile `P(C)` from `45.03%` to `31.88%` (all newly drawn after `ONES`), and leaves `ex.EELLNT` `#1` unchanged.

---

## 1. Gate 0 — Continuation-Policy Robustness (`R = 256` Paired CRN Worlds)

Script: [r19_gate0_continuation_robustness.py](../scripts/r19_gate0_continuation_robustness.py) | Output: [gate0_continuation_robustness.json](../runs/r19-alleten-gto/gate0_continuation_robustness.json).
All 4 arms solve `bag == 0` with identical exact alpha-beta (`eg_budget = 128,000`), varying only who runs `OnlineASSearchPolicy` (with exact `bag == 1/2`) vs. static 3-model `AS-10L` top-1 on `bag > 0`:

| Regime | Arm | `B6.ALLEE` | `ex.EELLNT` | `ex.EELLT` | `ALLEE − EELLNT` (95% CI) | Shift vs Static | `ALLEE − EELLT` (95% CI) | Shift vs Static |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`uniform`** | `static_both` | `89.84%` | `83.79%` | `86.13%` | `+6.05% ± 5.57%` | — | `+3.71% ± 5.66%` | — |
| | `search_mike` | `74.61%` | `77.54%` | `78.71%` | `-2.93% ± 6.67%` | `-8.98% ± 7.27%` | `-4.10% ± 6.01%` | `-7.81% ± 7.19%` |
| | `search_nigel` | `91.80%` | `87.50%` | `87.70%` | `+4.30% ± 4.97%` | `-1.76% ± 3.13%` | `+4.10% ± 4.96%` | `+0.39% ± 3.99%` |
| | **`search_both`** | **`77.15%`** | **`84.38%`** | **`78.32%`** | **`-7.23% ± 5.99%`** | **`-13.28% ± 7.36%`** | `-1.17% ± 6.30%` | `-4.88% ± 7.54%` |
| **`v15_NML2`** | `static_both` | `87.11%` | `83.20%` | `86.33%` | `+3.91% ± 5.95%` | — | `+0.78% ± 5.50%` | — |
| | `search_mike` | `67.97%` | `77.15%` | `73.63%` | `-9.18% ± 7.06%` | `-13.09% ± 7.00%` | `-5.66% ± 6.96%` | `-6.45% ± 6.76%` |
| | `search_nigel` | `87.89%` | `86.72%` | `87.70%` | `+1.17% ± 5.45%` | `-2.73% ± 3.58%` | `+0.20% ± 5.52%` | `-0.59% ± 2.74%` |
| | **`search_both`** | **`70.70%`** | **`82.23%`** | **`80.47%`** | **`-11.52% ± 6.55%`** | **`-15.43% ± 7.18%`** | **`-9.77% ± 6.69%`** | **`-10.55% ± 6.10%`** |
| **`bma_pure`** | `static_both` | `79.49%` | `82.62%` | `75.98%` | `-3.12% ± 6.12%` | — | `+3.52% ± 6.58%` | — |
| | `search_mike` | `61.52%` | `66.21%` | `63.48%` | `-4.69% ± 7.73%` | `-1.56% ± 7.57%` | `-1.95% ± 7.76%` | `-5.47% ± 7.76%` |
| | `search_nigel` | `82.03%` | `85.94%` | `82.23%` | `-3.91% ± 5.77%` | `-0.78% ± 3.30%` | `-0.20% ± 6.00%` | `-3.71% ± 4.43%` |
| | **`search_both`** | **`64.06%`** | **`72.85%`** | **`71.29%`** | **`-8.79% ± 7.19%`** | `-5.66% ± 7.34%` | **`-7.23% ± 7.57%`** | **`-10.74% ± 7.53%`** |

Two compounding effects work in the same direction (both favoring exchanges):
1. **Mike's Ply 23 `bag == 2` solver hurts `B6.ALLEE` far more than exchanges** (`-15.2%` to `-19.1%` absolute WP drop on `B6.ALLEE` vs. `-6.1%` to `-6.3%` on `ex.EELLNT` under `uniform`/`v15`).
2. **Nigel's Ply 24 search helps exchanges far more than `B6.ALLEE`** (`+5.1%` to `+6.8%` WP gain for `ex.EELLNT` from `search_mike → search_both`, vs. only `+2.5%` to `+2.7%` for `B6.ALLEE`).

---

## 2. Gate 0B — Full `search_both` 6-Contender Confirmation (`R = 512` Paired CRN Worlds)

Script: [r19_gate0b_search_both_6moves.py](../scripts/r19_gate0b_search_both_6moves.py) | Output: [gate0b_search_both_6moves.json](../runs/r19-alleten-gto/gate0b_search_both_6moves.json).
Reuses Mike's precomputed exact Ply 23 `OnlineASSearchPolicy` reply (`r19_ply23_search_replies.npz`, verified 100% invariant to Nigel's hidden draw) and runs full `OnlineASSearchPolicy` + exact `bag == 1/2` for **every remaining `bag > 0` ply for BOTH players**, plus exact `bag == 0` alpha-beta (`eg_budget = 128,000`):

| Regime (`R = 512`) | `#1` | `#2` | `#3` | `#4` | `#5` | `#6` | `ex.EELLNT − ALLEE` (95% CI) | `ex.EELLT − ALLEE` (95% CI) |
|---|---|---|---|---|---|---|---|---|
| **`uniform`** (`H0`) | **`ex.EELLNT` `82.23%`** | `ex.AEELLNT` `80.66%` | `ex.EELLT` `79.39%` | `ex.ELLT` `78.91%` | `B6.ALLEE` `76.27%` | `8K.(YE)NTE` `71.39%` | **`+5.96% ± 4.47%`** (`2.61σ`) | `+3.12% ± 4.53%` |
| **`v15_NML2`** | **`ex.EELLNT` `80.37%`** | **`ex.EELLT` `78.52%`** | `ex.AEELLNT` `75.78%` | `ex.ELLT` `74.32%` | `8K.(YE)NTE` `71.78%` | **`B6.ALLEE` `71.58%`** | **`+8.79% ± 4.64%`** (`3.71σ`) | **`+6.93% ± 4.83%`** (`2.81σ`) |
| **`search_G1_BMA`** *(note 1)* | **`ex.EELLNT` `81.15%`** | **`ex.EELLT` `79.39%`** | `ex.ELLT` `79.10%` | `ex.AEELLNT` `79.00%` | `B6.ALLEE` `74.32%` | `8K.(YE)NTE` `70.90%` | **`+6.84% ± 4.71%`** (`2.85σ`) | **`+5.08% ± 4.62%`** (`2.16σ`) |
| **`DUSTIER` oracle** *(hindsight)* | `8K.(YE)NTE` `75.29%` | **`ex.EELLNT` `75.20%`** | `ex.AEELLNT` `72.85%` | `ex.EELLT` `66.31%` | `ex.ELLT` `63.48%` | **`B6.ALLEE` `62.40%`** | **`+12.79% ± 5.31%`** (`4.72σ`) | `+3.91% ± 6.04%` |

*Note 1:* `search_G1_BMA` inside Gate 0B used the pre-audit variable-cardinality Gate 1 BMA posterior; Stage 19D's post-audit fixed-`M=7` BMA gives virtually identical `ex.EELLNT` dominance (`-4.46%` on `SearchM`, vs `-4.72%` pre-audit). Pre-registered pairwise contrasts (`vs_ALLEE` and `ex.EELLNT vs ex.EELLT`) are free of `top1` selection bias (`ex.EELLNT − ex.EELLT = +2.83% ± 4.11%` uniform, `+1.86% ± 4.30%` v1.5, `+1.76% ± 3.88%` search_G1).

---

## 3. Stage 19A Exact `1,346`-Rack Payoff Tables & Reply-Class Decomposition

Scripts: [r19_precompute_ply23_search_replies.py](../scripts/r19_precompute_ply23_search_replies.py), [r19_stage19a_search_mike_table.py](../scripts/r19_stage19a_search_mike_table.py), [r19_stage19a_ply22_payoff_table.py](../scripts/r19_stage19a_ply22_payoff_table.py), [r19_stage19a_robustness_certs.py](../scripts/r19_stage19a_robustness_certs.py).
Both tables enumerate all `1,346` post-draw 7-tile Mike racks compatible with `ALLETEN` (`14` unseen tiles: `ACDEEIILNRSTTU`), exact sparse `1,201 × 1,346` leave-to-rack transition matrix `T` (`8,138` nonzeros), `R = 32` uncorrelated split-half CRN worlds per rack (`seed = seed_base + r * R + w`, **100.00% exact `bag == 0`** across all `602,944` combined rollouts):

### 3.1 Exact Static vs. SearchM Comparison (`K_full`, Split-Half `A/B` Agreement `0.02%–0.28%`)

| Belief Regime | Static `B6.ALLEE` | Static `ex.EELLNT` | Static `d_NT` (`A / B`) | **SearchM `B6.ALLEE`** | **SearchM `ex.EELLNT`** | **SearchM `ex.EELLT`** | **SearchM `d_NT` (`A / B`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform_leave` | `87.46%` | `84.58%` | `+2.88%` (`+2.88 / +2.88`) | `74.40%` | **`79.84%`** | `77.97%` | **`-5.44%`** (`-5.68 / -5.20`) |
| `H0_rack_given_E` (`1/(L_E+1)`) | `89.00%` | `84.56%` | `+4.44%` (`+4.40 / +4.47`) | `75.98%` | **`79.72%`** | `77.71%` | **`-3.74%`** (`-4.02 / -3.45`) |
| `v15_NML2` | `83.33%` | `81.84%` | `+1.49%` (`+1.49 / +1.49`) | `66.82%` | **`73.60%`** | `72.68%` | **`-6.78%`** (`-7.00 / -6.56`) |
| `v15_PureBMA` | `79.66%` | `77.59%` | `+2.07%` (`+2.08 / +2.07`) | `59.30%` | **`66.35%`** | `66.34%` | **`-7.05%`** (`-7.25 / -6.86`) |
| `SrchWP_M7_BMA` (Gate 1) | `88.41%` | `84.26%` | `+4.15%` | `74.65%` | **`79.11%`** | `77.44%` | **`-4.46%`** |
| `S_and_no_U_no_C` (`179` leaves) | `81.60%` | `80.67%` | `+0.93%` | `54.20%` | `65.52%` | `63.86%` | **`-11.32%`** (`8K.(YE)NTE 68.42%`) |
| `EIRSTU` (Mike's actual leave) | `90.62%` | `84.77%` | `+5.85%` | `70.70%` | **`77.93%`** | `64.06%` | **`-7.23%`** *(single row, `SE ~ ±4%`)* |

*(Note: `SearchM` upgrades only Mike at Ply 23, so on 1-tile `bag == 1` sticks Nigel still plays static `AS-10L`; `Gate 0B` above fixes that asymmetry by searching for both players and confirms an even wider `+5.96%` to `+8.79%` `ex.EELLNT` win.)*

### 3.2 Reply-Class Decomposition After `B6.ALLEE` (Uniform 7-Tile Prior)

| Mike's Exact `bag == 2` Reply Class | Racks | Prior Mass | Mean `ΔALLEE` | Contrib to `ΔALLEE` (`-13.06%`) | Mean `Δ(ALLEE−EELLNT)` | Contrib to Gap Shift (`-8.32%`) |
|---|---:|---:|---:|---:|---:|---:|
| **`8K.(YE)*` lane block + empty (`bag → 0`)** | **`524`** | **`42.1%`** | **`-23.93%`** | **`-10.08%` (77.2%)** | **`-14.90%`** | **`-6.27%` (75.4%)** |
| `1-tile` stick (`bag → 1`, e.g. `14M.I/U/E(S)`) | `502` | `38.5%` | `-5.99%` | `-2.31%` | `-4.72%` | `-1.82%` |
| Other `2-tile` bag-emptier (`bag → 0`) | `232` | `11.8%` | `-4.73%` | `-0.56%` | `-3.37%` | `-0.40%` |
| `3+`-tile play (`bag → 0`) | `88` | `7.6%` | `-1.56%` | `-0.12%` | `+2.12%` | `+0.16%` |

**75.4% of the gap shift (`-6.27%`) comes strictly from `8K.(YE)*` plays that empty the bag directly to exact `bag == 0` alpha-beta** — completely independent of any `bag == 1` static-Nigel asymmetry!

---

## 4. Kill Gate 1 (Ply 21 Search Observer), Stage 19C (Ply 19 `ONES`) & Stage 19D (QRE / MLR / Exploitability)

Scripts: [r19_gate1_ply21_search_observer.py](../scripts/r19_gate1_ply21_search_observer.py), [r19_stage19c_ply19_ones_cone.py](../scripts/r19_stage19c_ply19_ones_cone.py), [r19_stage19d_gto_and_exploitability.py](../scripts/r19_stage19d_gto_and_exploitability.py) | Outputs: [gto_analysis_searchM.json](../runs/r19-alleten-gto/gto_analysis_searchM.json), [gto_analysis_static.json](../runs/r19-alleten-gto/gto_analysis_static.json).

### 4.1 Kill Gate 1 — Ply 21 Observer Audit (`1,201` Compatible Racks, `R = 32` Split-Half Exact `bag == 0`)

- **Endgame spread integrity:** Because `solve_endgame(first_win=True)` uses a `[-1, 1]` aspiration window around final spread `0` (verified in `third_party/MAGPIE/src/impl/endgame.c:5625` & `:4601`), **WP signs are 100.00% exact**, while returned spread magnitudes are fail-soft bounds. All search-spread QRE/strata claims were dropped; only exact WP search metrics and true 1-ply `Q_sp`/`AS_sp` heads are reported.
- **On-path vs. off-path test (exact zero-SE guard + Holm-Bonferroni FWER `0.05`):**
  - `0 / 1,201` racks prove `J11.(WO)E` strictly optimal at FWER `0.05` (`10` unadjusted `p < 0.05`, below `60` expected false positives).
  - `85 / 1,201` racks (`9.5%` prior mass) are proven strictly dominated at FWER `0.05`.
  - `324 / 1,201` racks hit `J11 WP = 0/32` (`42` with `se_wp_oos == 0`); `121` racks (`9.11%` mass) have `reg_wp_oos < 0`, `110` tie at `0`, and `36` racks (`2.32%` mass) have in-sample `reg_wp_in <= 0` — giving an honest near-indifference range of **`2.3%–9.1%` prior mass**.
  - **WP floor effect:** In WP units, `S & ~U & ~C` has *higher* average search WP regret (`20.19%` oos) than `U` (`13.52%`) or `C` (`15.34%`), because dead non-`S` racks are already near `0%` WP so blundering costs fewer WP points; by contrast true 1-ply `Q_sp` spread regret separates `U` (`31.73`) and `C` (`35.51`) cleanly above `S & ~U & ~C` (`24.38`).
- **Fixed-cardinality `M = 7` Softmax QRE & Tie-Grouped TRUE-OOS MLR Envelope (`H0` prior, zero `beta = 0` confound):**
  - **Static table:** `B6.ALLEE` beats `ex.EELLNT` at **every** `beta ∈ [0, 200]` (`+4.44%` at `beta=0`, `+3.84%` at `beta=15`, `+4.94%` at `beta=200`, `+4.15%` under `BMA(M=7)`), and the tie-grouped **TRUE split-half OOS MLR envelope** stays strictly positive (`+3.57%` at `mass>=5%`, `+4.11%` at `>=10%`, `+3.84%` at `>=25%`, `+3.26%` at `>=50%`).
  - **SearchM table:** **`ex.EELLNT` beats `B6.ALLEE` at every `beta ∈ [0, 200]`** (`-3.74%` at `beta=0`, `-4.42%` at `beta=15`, `-4.52%` at `beta=200`, `-4.46%` under `BMA(M=7)`), and the tie-grouped TRUE-OOS MLR envelope stays strictly negative (`-4.30%`, `-4.02%`, `-4.02%`, `-4.30%`).
- **Anchor-free Minimax-Regret (`SearchM`, over `M(5%)`, `n = 409` racks):** Pure `ex.EELLNT` has lower worst-case regret (`36.33%`) than both `ex.EELLT` (`41.41%`) and `B6.ALLEE` (`50.39%`); optimal mixed minimax-regret is `23.59%` in-sample (`28.3%` OOS).
- **Dual-anchor Gadget LP sensitivity diagnostic:** Anchoring local outside options to `K[:, anchor] − reg_wp_oos` is inherently anchor-sensitive (`anchor_ALLEE` yields `C(ALLEE)=0.24%` vs `C(EELLNT)=0.76%`; `anchor_EELLNT` yields `C(EELLNT)=0.00%` vs `C(ALLEE)=3.55%` on `SearchM`, and Maxmargin OOS suffers winner's curse), so anchor-dependent Gadget/Maxmargin mixes are NOT presented as GTO.

### 4.2 Stage 19C — Ply 19 (`N10 .ONES` / `CONE`) Prior Sensitivity

- Among all `196` `FUNATEN`/`ELL`-compatible 3-tile Ply 19 leaves (`48` with `C`, `148` without `C`), weighting by the exact Ply 19 `rack | ONES` prior (including the $\prod_{c \in \{O,N,E,S\}} 1/(L_c+1)$ Jacobian):
  - 2-ply static AS + AS-leaf spread regret: `With C = +14.87 ± 5.22` vs `Without C = +14.21 ± 3.65` (**`diff = +0.66 ± 6.37`**, no detectable difference; WP regret `6.31%` vs `6.33%`).
  - Exact combinatorial propagation (`||p21(unif19) − p21(rack|E)||_inf = 2.17e-18`) shows even hypothetical 100% `C`-exclusion at Ply 19 only caps Ply 21 6-tile `P(C)` at **`31.88%`** (vs `45.03%` unconstrained; all `31.88%` newly drawn after `ONES`), and leaves `ex.EELLNT` `#1` across every QRE/MLR point (`SearchM` `H1_noC` `beta=20`: `ex.EELLNT 82.60%` vs `B6.ALLEE 76.4%`).

---

## 5. Verification, Opus Audit & Engine Takeaway

- **Zero-Leak Invariance Verification:** Verified `OnlineASSearchPolicy.choose_move` has zero hidden-rack leakage across `20` racks × `3` distinct Nigel draw seeds on BOTH `B6.ALLEE` (`bag == 2`, `20/20` identical) and `ex.EELLNT` (`bag == 7`, `20/20` identical) with fixed `det_seed` (`120/120` calls bit-identical).
- **Opus High-Effort Audit Fixes Applied:** Fixed zero-SE `t = -1e6` false positives (0/1,201 strictly optimal at Holm FWER `0.05`), dropped `first_win=True` spread bounds, replaced variable-cardinality softmax with fixed-`M=7` softmax, fixed tie-grouped TRUE-OOS MLR, added `valid_l19` + `ONES` Jacobian + CI to Stage 19C, decomposed Claim A by Ply 23 reply class, and disclosed dual-anchor Gadget LP sensitivity.
- **Actionable Engine Finding (Future Rung Opportunity):** `Zeroberry v1.5`'s live `bag == 3..7` search rolls out opponent `bag == 2` replies using static `AS-10L` top-1 rather than `bag <= 2` lookahead (`_solve_bag2_exact` only runs at root). On `ALLETEN`, that single blind spot mispriced `B6.ALLEE` by `+8.8%` to `+15.4%` WP! Giving late-game `bag 3..7` rollouts a lightweight `bag <= 2` opponent counterplay check (or distilling exact `bag == 2` pre-endgame moves back into `AS-10L`) is a clean, strictly zero-prior engine improvement directly surfaced by this study.
