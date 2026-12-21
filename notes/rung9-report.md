# Rung 9 Report — Search-Error Decomposition, Neutral `CachedVLeaf` Ablation & 1-Move Counterfactual Belief Audit

**Dates:** 2026-12-20 – 2026-12-21 | **Hardware:** 8× NVIDIA H100 80GB (224 CPUs) | **Parent Champion:** `Zeroberry v1.1` / `R8-Champ-Z4a` (`51.57% ± 0.81%, +3.78σ` vs. uncapped `bestbot-infer` at `inferbudget=200`; **`51.32% ± 0.83%, +3.11σ` vs. uncapped `inferbudget=1000`**; `13.7 s` mean / `10.0 s` p50 native Apple M4 Mac Mini)

---

## Executive Summary

Rung 9 delivered two major outcomes:

1. **Unambiguous Pre-Registered `TEST` Victory vs. Uncapped `bestbot-infer (inferbudget=1000)` (`runs/r9-test-z4a-vs-bestbot-infer1000/`):** On a strictly untouched, pre-registered `4,096`-pair (`8,192`-game) held-out slice (`TEST_SEED = 42`, `pair_offset = 50000`, zero peeking, `trunc = 0 / 68,526`), pinned **`Zeroberry v1.1` (`R8-Champ-Z4a`)** beat `MacondoZig v1.0.2 bestbot-infer` with `5×` rack-inference budget (`inferbudget=1000`, `mean_sims = 660.8`, `mean_bits = 1.509`) at **`51.32% ± 0.83%` (`+3.11σ`, two-sided `p = 0.001875`, `+9.2 [+3.4, +15.0]` Elo)** and **`+1.59 ± 1.39 pts` (`+2.24σ`, median `+3.0`, close `<=10`: `52.6%`, `bag == 0` mean lead `+2.67 pts`)** — while running `4.7×` faster mean / `7.1×` faster p50 on the cluster (`8.02 s / 3.21 s` vs. `37.48 s / 22.87 s`). Compared to `inferbudget=200` (`51.57% ± 0.81%, +1.66 ± 1.42 pts`), raising Macondo's inference budget `5×` narrowed Zeroberry's margin by only `-0.25 ± 1.16 pp` / `-0.07 ± 1.98 pts`.
2. **Exhaustive Search-Error Decomposition & Neutral `CachedVLeaf` Ablation:** Across **`3,680` bank positions** (`1,152` in Bank v1 with `as_de_ply4` AS12-leaf midgame referee + **`2,528` non-circular play-to-terminal + `bag==0` endgame-solver positions** across Bank v2, Kill-Gate B, Kill-Gate C Part 2, and Bank v3; embedded EG solver soft limit `10–15 ms`), a `640k`-state frozen-trunk residual probe (`Kill-Gate A`), and a 5-arm single-seed neutral `CachedVLeaf-10L` training ablation — audited by four Fable + Astra 6.3 (`--effort high`) rounds and an Opus spot-check — no incremental search, leaf, shrinkage, or 1-move belief change cleared the bar for full-game promotion over frozen `R8-Champ-Z4a`.

### Key Findings

1. **No measurable Stage 1+2 decision improvement from recalibration, Ply-2 `CachedVLeaf-10L`, or 1-move counterfactual belief (`Bank v3`, `512` strictly independent games, `VAL_SEED + 200_000`, `search_hybrid_bag = 0`, using `r9-vleaf-V001-opp1` in Stage 1 and omitting `R8-Champ-Z4a`'s Stage 3 `as_sym_de_ply2`):**
   - **Stage-2 shrinkage recalibration:** Split-half $\hat\tau$ on Stage 1+2 survivors was `0.0099` (`k* = 0.65`) for `bag >= 35` vs. frozen `0.0098`, and `0.0149` (`k* = 1.43`) for `bag 15..34` vs. frozen `0.0176` (note Bank v1's 95% CIs excluded frozen $\tau$ in 3 of 4 buckets). However, recalibrating $\tau$ (`+0.001 pp`), removing `se_floor_wp = 0.005` (`+0.032 pp, p = 0.12`), or running unshrunk (`-0.029 pp, p = 0.66`) made **no measurable decision difference** (`runs/r9-bank-v3-prod/extra_diagnostics.json`).
   - **Pure WP search (`search_hybrid_bag = 0`) validated:** In `Kill-Gate C Part 2` (`288` midgame turns, `runs/r9-killgate-c-belief-teacher/followup_summary.json`), pure WP beat `hybrid` (`spread / 100` for `bag > 21`) by **`+0.231 .. +0.391 pp/move` (`p = 0.001 .. 0.013`)** even without shrinkage (`+0.386 pp, p = 0.0013` on `v2_blind`).
   - **Ply-2 `CachedVLeaf-10L` (`A1_VLeaf`):** `+0.015 pp [-0.173, +0.195]` (`z = +0.16, p = 0.870`, `ref_4L = -0.172, ref_6L = +0.173`) — no gain detected. (An earlier `+0.281 pp, p = 0.011` in `Kill-Gate C Part 2` differed by `~1.8σ` and also differed in Stage-1 ordering, leaf checkpoint, bag range, and seeds.)
   - **1-Move Counterfactual Belief (`Kill-Gate C` + `Bank v3`):**
     - In committed `part1_report.json` (`beta` grid up to `100`, fit on `sp_z4a`), across all `540` evaluation-only Macondo turns `as4_hyb post_mix` gained `+0.259 bits` (`+0.321` midgame) and `as4_wp post_mix` gained `+0.132 bits` (`+0.149` midgame), while pure-Bayes `as4_wp` was `-0.015 bits` overall and `as4_hyb` lost `-0.701 bits` at `bag 1..7` (`12.3%` `< -3 bits`) where `Belief v2`'s 6-turn history and PEG plays dominate.
     - In follow-up analysis on `kgc_p1_records.pt` (`runs/r9-killgate-c-belief-teacher/followup_summary.json`), pure WP-unit `4L160` (`lam=0, alpha_post=0` RAW) had an interior optimum at `beta = 200` on `sp_z4a` `bag >= 15` (`+1.748 bits`), and on Macondo `bag >= 15` (`n=422`, unsmoothed) `as4_wp b=100` achieved `+1.427 bits` (`p01 = -1.36, <-3 = 0.00%`) vs. raw `Belief v2` `+1.094 bits` (`p01 = -3.13, <-3 = 1.18%`).
     - Yet on Bank v3 (`512` independent games, `AS11` opponent), `CF4L_WP` (`+1.959 bits`) was **not detected at this power** (`+0.086 pp [-0.129, +0.293]` Blind / `+0.105 pp [-0.130, +0.343]` VLeaf, `p = 0.37–0.43`), and a memoryless 1-move importance-sampled `AS11` proxy (`N_prop = 256`, `ESS_med = 80`, top-15 WP shortlist, `+2.680 bits`) scored `-0.006 / -0.092 pp (p = 0.36–0.95)` (`+0.039 / -0.039 pp` on `ESS >= 40`, `-0.171 / -0.247 pp` on `ESS < 40`, `extra_diagnostics.json`), reflecting both ESS loss and discarded 6-turn history — while the full **True Retained-Leave Oracle** scored **`+0.434 pp [+0.208, +0.662]` (`z = +3.67, p = 0.0002`)**.
2. **Other Rung 9 candidate directions cleanly gated:**
   - **Rung 9A (`mu_b` belief-aware EB anchor & per-world `V_leaf` CV, `Bank v1`):** `fresh_vleaf_shift` slope = `0.512 [0.286, 0.715]`, `r = 0.202`; unit slope worsens $\tau^2$; per-world CV `mean r = 0.309, R² = 0.126` (flat `+0.083 pp`).
   - **Rung 9B (`Belief v2 @ scale=0.92`, linear public-history probe, `BelTau`, `Bank v1`):** `0.92` vs `1.00` flat (`-0.075 pp`); linear history probe overfits (`+5.9 .. +13.2 × 10^-4` MSE); `BelTau` flips `12/1,152`.
   - **6 search/operator tweaks (`Bank v2`, `1,152` positions, `0/6` Holm `p < 0.05` + `Kill-Gate B` `288` positions):** `late_terminal` on `bag 15..21` was negative (`-0.371 pp` 4L, Holm `p = 0.15`; `-0.316 pp` Q, Holm `p = 0.27`); `bag 3..7` `R1=128, M2=10` (`-0.000 pp`) and `R2=512` (`-0.237 pp`) were flat/negative while `R1=256, M2=6` was `+0.183 pp [+0.033, +0.403]` (`p = 0.059`, Holm non-sig); `bag 8..14` `6L`/`10L`/`640w` were all null (`p > 0.15`) across 3 referees, and `Belief ON vs OFF` was `+0.438 pp` (`p = 0.19`, non-sig).
   - **Frozen-trunk blind residual probe (`Kill-Gate A`, `640k` train / `32k` VAL):** Beyond per-bucket Platt calibration (`scale` + 3 biases per bucket, `-0.0029 nats`), a blind residual MLP on frozen `AS12-a` gained **`-0.0031 nats` pooled** (driven largely by uncalibrated `bag_after = 0` rows plus `bag 1..7 = -0.0030 nats`), while midgame/early buckets gained only **`-0.00036 nats` (`bag >= 50`)** and **`-0.00059 nats` (`bag 29..49`)** (note: a frozen-trunk probe rules out a blind post-hoc head, not full end-to-end trunk retraining).
3. **Concrete code, training-default, and test improvements landed in Rung 9:**
   - **Neutral `CachedVLeaf-10L` Ablation (`r9-vleaf-V001-opp1`):** On `1.28M` train / `32k` pure-terminal VAL (single seed `8101`), removing the unablated R8 `p2_blend = 0.40` (which hurt by `+0.00065 nats`) and `dropout = 0.05` (flat `-0.00006 nats`) while keeping unit-weight `opp_reply_score` (`p2=0.0, drop=0.0, opp=1.0`) improved offline VAL WDL CE from `0.38562` to **`0.38404`** (`-0.00158 nats`, `spRMSE 59.85`; `V001h-opp05` reached `0.38388`). Updated `scripts/train_cached_vleaf.py` defaults to `(0.0, 0.0, 1.0)`. **Note:** `V001-opp1` has not yet been evaluated in full games against `r8-cached-vleaf-10L`; `R8-Champ-Z4a` (`51.57%`) remains pinned to `r8-cached-vleaf-10L`, and any promotion of `V001-opp1` requires a new preset name and full-game evaluation.
   - **Search, Leaf & Calibration Hygiene:** Added `as_ply2_vleaf`, `late_terminal`, and `late_terminal_q` modes (with explicit `ValueError` guards for `late_terminal*` + `use_spread=True` and `cached_vleaf` + `out_world_racks`); added `CachedVLeafEvaluator.eval_explicit_racks`; extracted pure `_compute_bag1_probs` / `_compute_bag2_ordered_probs` verified against exact brute-force combinatorics; removed legacy `(b + 2)^4` weighting from `scripts/calibrate_search_tau.py` in favor of raw split-half `.npz` persistence and fine-binned empirical $\hat\tau(b)$. All `94/94` unit tests pass.

---

## 1. Progressive Bank & Kill-Gate Summary

*(Seed hygiene note: Bank v1 `VAL + 20k..67k`, Bank v2 `40k..87k`, Kill-Gate B `60k..107k`, and Kill-Gate C `60k..78k` used overlapping VAL seed prefixes across different actors/settings, so cross-bank pools are not strictly independent. Bank v3 `300000..370063` is strictly disjoint with zero duplicate games, and `TEST_SEED = 42` `offset >= 50000` is 100% untouched.)*

| Study | Run ID | Design & Referee | Sample Size | Key Result | Outcome |
|---|---|---|---:|---|---|
| **Bank v1** | `r9-0c-position-bank-audit` | Stratified `Z4a` trace (`bag 3..7, 8..14, 15..34, >=35`), `128w` split true-rack `as_de_ply4` (AS12 leaf) / EG ref | `1,152` pos | `mu_b` (`slope=0.512, r=0.202`), per-world CV (`R²=0.126`), `Belief @ 0.92` (`-0.075 pp`), linear hist probe (overfit); early-game $\tau(b) \approx 0.0086$ (`bag >= 50`), $\kappa \approx 1.0$. | Dropped 9A & 9B |
| **Bank v2** | `r9-bank-v2-terminal` | Pre-registered `bag 3..28`, `96w` (`48+48`) non-circular terminal + EG ref (`10ms` soft) | `1,152` pos (`654` games) | `0/6` Holm `p < 0.05`. `late_terminal` `bag 15..21` `-0.371 / -0.316 pp` (Holm `p=0.15/0.27`); `bag 3..7` `R1=256,M2=6` `+0.183 pp (p=0.059)`, `R1=128,M2=10` `-0.000`, `R2=512` `-0.237`; `bag 8..14` Belief ON vs OFF `+0.438 pp (p=0.19)`. | Dropped 6 tweaks |
| **Kill-Gate A** | `r9-killgate-a-residual-probe` | Blind residual MLP on frozen `AS12-a` (`640k` exact-EG train / `32k` VAL) | `32,000` VAL | Beyond per-bucket Platt (`-0.0029 nats`), blind residual MLP adds `-0.0031 nats` pooled (`bag_after=0` + `bag 1..7 -0.0030`), but only `-0.00036 nats` (`bag >= 50`) & `-0.00059` (`29..49`). `CachedVLeaf` adds `-0.026..-0.042`. | Dropped blind post-hoc `AS13` |
| **Kill-Gate B** | `r9-killgate-b-cross-vleaf` | (1) `bag 8..14` 2×2×3 across 3 refs; (2) `bag 15..50` `Belief × Ply2-VLeaf` & Retained-Leave Oracle (`ref_4L+6L`) | `576` pos (`288+288`) | (1) `4L160 @ 320w` saturated (`6L/10L/640w` all `p > 0.15`). (2) `Oracle_TrueLeave` `+0.452 pp` (Blind) / `+0.662 pp` (VLeaf, `p = 0.0081`) vs `BelV2` (`+0.060 pp` over OFF). | Motivated belief & VLeaf test |
| **Kill-Gate C** | `r9-killgate-c-belief-teacher` | (1) Zero-prior defensive-proposal-corrected CF bits (`AS12`, `Z4a`, eval-only `Macondo`); (2) `bag 15..50` 5×2 (`AS11` opp) | `1,308` turns + `288` pos | (1) `part1_report.json`: `as4_hyb post_mix` `+0.259` all / `+0.321` mid on Macondo; `followup_summary.json`: raw WP `as4_wp b=100` `+1.427` (`<-3=0%`) vs raw v2 `+1.094` on `bag>=15`; loses at `bag<=14`. (2) `WP` beat `hybrid` `+0.23..+0.39 pp` (`p=0.001–0.013`). | Passed midgame bits; ran Bank v3 |
| **Neutral VLeaf Ablation** | `r9-vleaf-neutral-ablation` | Single-seed isolated single-factor `CachedVLeaf-10L` ablation (`1.28M` / `32k` VAL, `2,500` steps) | `32,000` VAL | `V001-opp1` `(0, 0, 1.0)` **`CE=0.38404, spRMSE=59.85`** vs R8 `(0.40, 0.05, 0.5)` `0.38562` (`V001h` `0.38388`); `p2_blend=0.40` hurt (`+0.00065`). | Updated defaults; needs H2H |
| **Bank v3** | `r9-bank-v3-prod` | Stage 1+2 (`search_hybrid_bag=0`, `V001-opp1` in Stage 1, no Stage 3), disjoint `512` independent games (`bag 15..86`, `10.94` qual/g), `AS11` opp, `48+48` `ref_4L+6L` | `512` independent games | `A1_VLeaf` `+0.015 pp (p=0.87)`; `A2_CF4L_Blind` `+0.086 pp (p=0.43)`; `A3_CF4L_VLeaf` `+0.105 pp (p=0.37)`; memoryless 1-move `AS11` proxy (`+2.680 bits`, `ESS=80`) `-0.006 / -0.092 pp`; `A5_Oracle` **`+0.434 pp (z=+3.67, p=0.0002)`**; `tau` recal `+0.001 pp`. | No upgrade detected |

---

## 2. Neutral `CachedVLeaf-10L` Training Ablation

All 5 arms trained on identical `1.28M` exact-EG blind self-play shards (`artifacts/selfplay_data/r8_vleaf_train`), `batch_size = 256` × 8 GPUs (`2,500` steps, `4` epochs, `lr = 6e-4 → 2e-5`, single seed `8101`), evaluated on `32,000` disjoint pure-terminal VAL states (`base_wdl_ce = 0.41551`, `base_sp_rmse = 63.23`):

| Arm | `p2_blend` | `dropout` | `opp_weight` | VAL WDL CE (↓) | `delta_ce` (↓) | `mid_delta_ce` | `late_delta_ce` | `spRMSE` (↓) | `oppRMSE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R8 bundled (`r8-cached-vleaf-10L`) | `0.40` | `0.05` | `0.5` | `0.38562` | `-0.02989` | `-0.03068` | `-0.03836` | `59.88` | `17.38` |
| `r9-vleaf-V000-neutral` | `0.0` | `0.0` | `0.0` | `0.38480` | `-0.03071` | `-0.03104` | `-0.04097` | `59.92` | `32.68` |
| `r9-vleaf-V100-p2blend` | `0.40` | `0.0` | `0.0` | `0.38545` | `-0.03006` | `-0.03073` | `-0.03854` | `59.93` | `30.99` |
| `r9-vleaf-V010-dropout` | `0.0` | `0.05` | `0.0` | `0.38474` | `-0.03077` | `-0.03112` | `-0.04088` | `59.94` | `30.83` |
| **`r9-vleaf-V001-opp1` (100% neutral)** | `0.0` | `0.0` | **`1.0`** | **`0.38404`** | **`-0.03146`** | **`-0.03211`** | **`-0.04070`** | **`59.85`** | **`17.32`** |
| `r9-vleaf-V001h-opp05` | `0.0` | `0.0` | `0.5` | `0.38388` | `-0.03163` | `-0.03220` | `-0.04093` | `59.85` | `17.40` |

*Caveat:* Single-seed offline VAL selection without paired CIs; full-game H2H vs. `r8-cached-vleaf-10L` is required before shipping `V001-opp1` under a new preset name.

---

## 3. Bank v3 Stage 1+2 Results (`512` Strictly Independent Games, `bag 15..86`)

- **Setup:** `VAL_SEED = 100_000`, `seed_offset = 200_000`, worker stride `10_000` (`300000..370063`), 1 reservoir-sampled natural qualifying turn per independent game (`10.94` qualifying `bag 15..86` turns/game = `5.47` per player). Pure WP throughout Stage 0, Stage 1 (`r9-vleaf-V001-opp1`), and Stage 2 (`search_hybrid_bag = 0`); omits `R8-Champ-Z4a`'s Stage 3 `as_sym_de_ply2`. Adjudicated by `48+48` split `ref_4L` + `ref_6L` terminal+EG referees (`10 ms` EG soft limit).

| Arm | Bits (`AS11`) | `ESS_med` | Natural-Weighted Δ vs `A0_Z4a` | `z` / `p` | `ref_4L` / `ref_6L` | Flips (`E[dV\|flip]`) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_Z4a` (`Belief v2` + Blind `AS12-a`, Stage 1+2 w/ `V001`) | `+1.137` | `1024` | `+0.000 pp` | — | `0.000 / 0.000` | `0` |
| `A1_VLeaf` (`Belief v2` + Ply-2 `V001-opp1`) | `+1.137` | `1024` | `+0.015 pp [-0.173, +0.195]` | `+0.16 / 0.870` | `-0.172 / +0.173` | `67 (13.1%, +0.00)` |
| `A2_CF4L_Blind` (`4L160` WP `beta=200` RAW + Blind) | `+1.959` | `108` | `+0.086 pp [-0.129, +0.293]` | `+0.80 / 0.426` | `+0.074 / +0.161` | `71 (13.9%, +0.85)` |
| `A3_CF4L_VLeaf` (`4L160` WP `beta=200` RAW + VLeaf) | `+1.959` | `108` | `+0.105 pp [-0.130, +0.343]` | `+0.89 / 0.371` | `+0.068 / +0.184` | `82 (16.0%, +0.79)` |
| `A4_Exact1M_Blind` (1-move `AS11` IS proxy + Blind) | `+2.680` | `80` | `-0.006 pp [-0.202, +0.188]` | `-0.06 / 0.954` | `-0.140 / +0.120` | `74 (14.5%, -0.07)` |
| `A4_Exact1M_VLeaf` (1-move `AS11` IS proxy + VLeaf) | `+2.680` | `80` | `-0.092 pp [-0.294, +0.103]` | `-0.92 / 0.360` | `-0.270 / +0.094` | `80 (15.6%, -0.56)` |
| **`A5_Oracle_VLeaf` (True Retained Leave + VLeaf)** | `∞` | `∞` | **`+0.434 pp [+0.208, +0.662]`** | **`+3.67 / 0.0002`** | **`+0.347 / +0.448`** | `111 (21.7%, +1.83)` |

- **Split-half $\hat\tau(b)$ (`192+192w`) & combiner check (`runs/r9-bank-v3-prod/extra_diagnostics.json`):**
  - `A0_Z4a`: $\hat\tau_{15..34} = 0.0149$ (`k* = 1.433`), $\hat\tau_{\ge 35} = 0.0099$ (`k* = 0.652`) vs. frozen `(0.0176, 0.0098)`.
  - Combiner ablation vs. frozen `A0_Z4a`: `recal_tau_floor = +0.001 pp (p=0.33)`, `recal_tau_nofloor = +0.032 pp (p=0.12)`, `unshrunk_inf = -0.029 pp (p=0.66)`.

---

## 4. Pre-Registered `inferbudget=1000` Milestone & Rung 10 Transition

1. **`inferbudget=1000` `TEST` Milestone (`COMPLETE`):** [runs/r9-test-z4a-vs-bestbot-infer1000/eval.json](../runs/r9-test-z4a-vs-bestbot-infer1000/eval.json) (`4,096p = 8,192g`, `offset 50000`, `trunc = 0 / 68,526`): **`51.32% ± 0.83% (+3.11σ, p = 0.001875, +9.2 Elo), +1.59 ± 1.39 pts (+2.24σ)`**.
2. **Native Apple M4 Verification & `v1.1` Release (`COMPLETE`):** `R8-Champ-Z4a` verified natively at **`13.7 s` mean / `10.0 s` p50** on base Apple M4 Mac Mini ([apple-silicon-bench.md](apple-silicon-bench.md)) and published as **`int3/zeroberry@v1.1`** (`139.51 MB`, `9f1f070`).
3. **Rung 10 Focus:** (a) Audit & replace wall-clock endgame timeouts (`late_eg_solve` + `bag 0/1/2`) with MAGPIE's deterministic hardware-invariant `MovegenBudget`; (b) definitively answer continuous $\tau(b)$ vs. 4-bucket shrinkage via game-grouped CV + paired H2H ([tau-modeling-audit.md](tau-modeling-audit.md)); (c) close out high-EV strength/speed loose ends (e.g., H2H of neutral `r9-vleaf-V001-opp1`).
