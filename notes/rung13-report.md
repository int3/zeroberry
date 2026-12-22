# Rung 13 Report — `v1.2` Release, `0–2` Loss-Pair Autopsy, `late_eg_retry` Bug Fix & Offline Paired-Dirichlet VOI Kill-Gate

**Dates:** 2026-12-22
**Hardware:** 8× NVIDIA H100 80GB (`224` CPUs)
**Baseline:** `Zeroberry v1.2` (`int3/zeroberry@v1.2`, commit `75e5fc3`)
**Strict Split Discipline:** All Rung 13 diagnostics, validation banks, VOI prefix-replay, and full-game H2H ran strictly on unused `VAL_SEED = 100_000` slices (`pair_offset = 80000..90255`). Held-out `TEST_SEED = 42` was **never touched**.

---

## Executive Summary

Rung 13 executed four parallel/sequenced deliverables synthesized with Fable and Astra 6.3 (with Opus code/validation spot-checks):

1. **Published `Zeroberry v1.2` (`int3/zeroberry@v1.2`, commit `75e5fc3`):** Uploaded and verified `10/10` release files (adding `+27 KB` `CoarseQHead K=64` alongside Rung 10–12 deterministic `MovegenBudget`, adaptive-`k_min` `bag 1/2` BnB, `C1` midgame EOC, `B1`, and exact `Q=35` sparse-readout final block) and updated all repo defaults (`106` tests green at push).
2. **Phase 1 — Weighted `0–2` / `2–0` / `split` Loss-Pair Autopsy vs. `bestbot-infer` (`VAL offset 80000`, `512` pairs = `1,024` games):**
   - **Headline match result (`v1.2` vs. uncapped `bestbot-infer inferbudget=200`, `trunc=0`):** **`WR = 51.90% ± 2.43% (+1.54σ)`**, **`Spread = +1.70 ± 4.02 pts (+0.83σ)`** (`0–2`: `71` pairs, `split`: `351`, `2–0`: `90`).
   - **Why ZeroBerry loses `0–2` pairs:** Tile-draw luck dominates (`R11` AIVAT, zero-mean verified `ALL = -0.14 ± 0.98 pp`): **`0–2` averaged `-9.84 ± 2.75 pp` vs. `2–0` `+8.59 ± 2.28 pp`** (`18.43 pp` swing; logistic `AIVAT z = 8.94`, `regret_diff z = 0.69` — per-game regret is noise-dominated). ZeroBerry still outplayed `bestbot-infer` **inside `0–2`** (`signed = -3.24 pp/game` vs. `-3.09 pp/game` on `2–0`), and overall across all `5,617` weighted ZB turns (**`signed MAC - ZB = -2.09 ± 1.44 pp/game`** with belief; **`-2.15 ± 0.97 pp/game`** without belief). Unbiased split-half fixable mass was **`+0.35 ± 0.55 pp/game` (`p = 0.116`)** (`+0.04 pp` without belief).
   - **Zero `bag == 0` exact solver bugs:** `0 / 675` (`0.00%`, 95% CI `[0.00%, 0.545%]`) proven WDL flips against `2M`-movegen `first_win=True` reference.
   - **Unconditional `Belief v2` (`8,793` turns):** **`+0.7370 ± 0.0231 nats (+1.063 bits)`** over hypergeometric prior, invariant across arms (`0–2: +0.746` vs. `2–0: +0.705`).
   - **`decided_wp_thresh = 0.99` calibration (all 512 pairs):** `>=0.99` (`n=888`): `0.9977` pred vs. `0.9977` realized (`2` losses); `<=0.01` (`n=536`): `0.0023` pred vs. `0.0019` realized (`1` win).
   - **No phase/recall bucket hit the pre-registered `0.80 pp/game` gate** (largest was `not_in_q24 = +0.186 pp`, Holm `p = 0.0025`).
3. **Real Engine Bug Caught & Fixed (`tried_eg` Permanent Endgame-Solver Lockout → `late_eg_retry`):**
   - Inspecting the top 3 `bag == 1` flips (`pair=80249, 80273, 80508`) uncovered a real bug in `zeroberry/search.py:1125` (`tried_eg |= eg_m`): once a simulated world hit the `solve_endgame` `MovegenBudget` cap (`is_exact == False`), `tried_eg` **permanently disabled** exact solving on all later `bag == 0` plies of that world, forcing noisy neural rollouts where the opponent threw forced wins (+25–38% WP inflation).
   - **Bank A (`bag 1–2`, 210 non-decided turns: 103 fresh unsampled + 107 regression, `1M` `retry=False` ref):** `late_eg_retry=True` raised eventual exact solves from **`63.97% → 97.57%`**, drove proven-exact regret to **`0.00 bps`** across all `178` proven-exact turns (vs. `26.84 bps` fresh / `13.11 bps` pooled on `v1.2`), and cut `p50` latency by **`30.8%`** (`12.78 → 8.85 s`; mean `-7.9%`, `p95 +8.3%`). Separately ablated `late_eg_faillow_fallback` was strictly dominated (`1.34×` slower in Bank B, `0.0 bps` proven-exact gain) and **dropped**.
   - **Bank B (`bag 3..14`, 128 fresh roots, 16,384 worlds, warmed + rotated arm order + unbiased `256k retry=False late_max_plies=20` ref):** **`2.12×` faster mean** under multi-worker GPU load (`9,268 → 4,367 ms`, saved `4,901 ms [+4,209, +5,592]`, `13.9σ`; `p50: 2.16×`, `p95: 1.99×`) while cutting world WDL flips by **`-26.4%`** (`2.008% → 1.477%`, paired `-0.531 pp [-0.828, -0.234]`, `3.5σ`).
   - **Full-Game Paired `VAL` H2H (`256` pairs = `512` games, `offset 90000`, `v1.2 + late_eg_retry=True` vs. pinned `v1.2`):** **`WR = 51.17% ± 1.04% (z = +2.21, p = 0.027, ~+8.1 Elo)`**, **`Spread = +0.92 ± 1.52 pts`**, **`bag == 0` lead `+1.04 pts`**! Uncontended `8t` H100 per-stage profiling showed `bag 1–2` is **`1.98×` faster** (`7.96 → 4.03 s`), `bag 8..14` Stage 2b/2c (`allow_late_as=True`) are **`1.03–1.04×` faster**, while Stage 2a Q-only screens (`allow_late_as=False`, `1,152–2,048` worlds) are `0.74–0.76×` slower on H100 due to CPU retries over cheap ~2 ms GPU plies.
   - `late_eg_retry` is wired across `search.py`, `crn_sim.py`, `eval_vs_macondo.py`, `eval_search_h2h.py`, `serve_zeroberry_custom_bot.py`, and `web_server.py` (default `False` to preserve exact `v1.2` manifest parity; opt-in via `--search-late-eg-retry` or future `v1.2.1` manifest).
4. **Phase 2 — Offline Paired-Dirichlet VOI Kill-Gate (`bag 3..14`, `601` uncensored roots) — DECISIVELY KILLED (`promote_to_online: false`):**
   - **Gate V0 (Calibration) FAILED:** `bag 3..7` (`n=142` confirm roots) `dir_eoc` `143.8` pred vs. `63.8` realized bps, slope **`0.291 [0.129, 0.467]`** (`eb_eoc`: `0.287 [0.068, 0.542]`); `bag 8..14` (`n=150`) `dir_eoc` `136.8` pred vs. `17.6` realized bps, slope **`0.069 [-0.115, 0.380]`**.
   - **Gate V1 (Pareto) FAILED for all 3 stopping rules:** On `confirm`, `r11_eb_eoc` saved `15.2%`; `dirichlet_eoc` saved `18.3%` (`UCB +0.51 bps`, **`-4.49% [-8.06%, -0.89%]` worse than fixed `r_cap=160`**); `dirichlet_voi_kg` saved `16.3%` (`+2.34 bps, UCB +7.35`, **`-6.45% [-9.93%, -2.87%]` worse than fixed `r_cap=160`**). Across the full confirm Pareto sweep (`20–70%` savings), `dirichlet_voi_kg` never beats simple EOC or fixed truncation.
5. **Phase 3 — Strip Convs / `15×15` Row-Col Mixers Loss Check — CLOSED AT `0 GPU-h`:** Joint Fable + Astra 6.3 consensus closed retraining strip convs at `0 GPU-h`: `4L160` blind VAL CE (`0.41304`) already beats `10L256`, `not_in_q24 = +0.186 pp` is 23% of the `0.80 pp` bar, and Gate G0 already proved mixers are `0.50–0.86×` slower on H100 while forfeiting `Q=35` exact sparse readout.

---

## 1. Phase 1 — Weighted `0–2` Loss-Pair Autopsy (`VAL offset 80000`)

### 1.1 Experimental Design (Zero-Leak, Horvitz-Thompson Weighted)
- **Trace Collection (`runs/r13-phase1a-v12-vs-bestbot-infer/eval.json`):** `512` fresh paired `VAL` seeds (`1,024` games, `VAL_SEED=100_000, pair_offset=80000`) of published `Zeroberry v1.2` vs. uncapped `MacondoZig v1.0.2 bestbot-infer (inferbudget=200, trunc=0)`. Full zero-leak turn telemetry was streamed via `--save-traces` (`scripts/eval_vs_macondo.py`, verified bit-exact on 2 smoke pairs before launch).
- **Stratified Sampling (`runs/r13-phase1b-autopsy/report.json`):** All `71` `0–2` pairs (`w = 1.0`), all `90` `2–0` pairs (`w = 1.0`), and `64` random `split` pairs (`w = 351 / 64 = 5.484375`) → `225` pairs (`5,617` ZB turns). Uncapped shadow `bestbot-infer` (`trunc=0`, `scripts/r13_phase1b_shadow_mac.py`) evaluated every ZB turn (`4,045/5,617 = 72.0%` raw move agreement; `29.02%` population disagreement rate).
- **Independent Split-Half Referee (`scripts/r13_phase1b_referee_and_report.py`):** Every disagreeing turn was refereed on disjoint split halves (`R_A = R_B = 192` `late_terminal` for `bag 1..14`; `R_A = R_B = 96` `late_terminal_q` for `bag >= 15`), BOTH with `Belief v2` and without belief (uniform). Signed `MAC - ZB` uses `0.5 * (Δ_A + Δ_B)`; unbiased split-half fixable mass uses `0.5 * (Δ_B · 1[Δ_A > 0] + Δ_A · 1[Δ_B > 0])` to eliminate winner's-curse selection bias.

### 1.2 Why `0–2` Pairs Happen: Draw Luck vs. Move Quality

| Metric | `0–2` (`71` pairs) | `split` (`351` pop / `64` samp) | `2–0` (`90` pairs) | Weighted Population (`512` pairs) |
|---|---:|---:|---:|---:|
| **R11 AIVAT Draw Luck (pp/pair)** | **`-9.84 ± 2.75`** | `-0.14` *(zero-mean)* | **`+8.59 ± 2.28`** | **`-0.14 ± 0.98`** *(verified zero-mean)* |
| **Signed `MAC - ZB` (pp/game, w/ belief)** | **`-3.24`** *(ZB ahead!)* | `-1.58` | **`-3.09`** *(ZB ahead!)* | **`-2.09 ± 1.44`** (`[-3.69, -0.89]`) |
| **Signed `MAC - ZB` (pp/game, no belief)** | — | — | — | **`-2.15 ± 0.97`** (`[-3.17, -1.23]`) |
| **Unbiased Fixable Mass (pp/game, w/ belief)** | — | — | — | **`+0.35 ± 0.55`** (`p = 0.116`) |
| **Unbiased Fixable Mass (pp/game, no belief)** | — | — | — | **`+0.04 ± 0.50`** (`p = 0.440`) |
| **`Belief v2` Info Gain (`8,793` turns, nats)** | **`+0.746`** | `+0.740` | **`+0.705`** | **`+0.7370 ± 0.0231`** (`+1.063` bits) |

- **Logistic regression of pair outcome (`2–0` vs `0–2`):** `AIVAT draw-luck coef = +4.44 ± 0.50 (z = +8.94)` vs. `per-game regret_diff coef = +0.47 ± 0.68 (z = +0.69)`. **Caveat (Fable + Astra):** `z = 0.69` on `regret_diff` confirms per-game regret is strongly noise-dominated (and on the top-40 high-regret turns, `14/40 = 35%` were unstable across fresh CRN seeds), so individual `0–2` outcomes are overwhelmingly tile-draw variance rather than systematic engine collapses.
- **Exact `bag == 0` audit (`scripts/r13_phase1b_zb_exact_aivat.py`, `2M` movegens `first_win=True`):** **`0 / 675` (`0.00%`, 95% CI `[0.00%, 0.545%]`)** proven WDL flips.
- **`Belief v2` breakdown by bag:** `bag >= 35: +0.851`, `15..34: +0.722`, `8..14: +0.574`, `3..7: +0.476`, `1..2: +0.268` nats over exact hypergeometric prior (`zeroberry/models/belief.py::score_leave_exact`).

### 1.3 Phase & Recall Breakdown (Weighted Population, Holm-Corrected)

| Bucket | Raw Turns (`Disagree`) | Signed `MAC - ZB` (pp/g) | Unbiased Fixable (pp/g) | `p_holm` | `>= 0.80 pp` Gate |
|---|---:|---:|---:|---:|---|
| `opening_ply0` | `225 (58)` | `+0.107 ± 0.141` | `+0.032 ± 0.119` | `1.000` | No |
| `bag >= 35` | `2,634 (552)` | `+0.059 ± 0.525` | `-0.009 ± 0.446` | `1.000` | No |
| `bag 15..34` | `1,122 (353)` | `-0.317 ± 0.268` | `+0.029 ± 0.204` | `1.000` | No |
| `bag 8..14` | `432 (224)` | `-0.373 ± 0.308` | `+0.073 ± 0.159` | `0.880` | No |
| `bag 3..7` | `289 (176)` | **`-1.074 ± 0.540`** | `+0.103 ± 0.092` | `0.047` | No |
| `bag 1..2` | `213 (127)` | **`-0.492 ± 0.600`** | **`+0.119 ± 0.093`** | **`0.0018`** | No *(led to bug!)* |
| `bag == 0` | `702 (82)` | `0.000` | `0.000` | `1.000` | No |
| *Recall: `not_in_q24`* | `76 (76)` | `+0.046 ± 0.166` | `+0.186 ± 0.144` | `0.0025` | No |
| *Exit: `early_exit_gap`* | `4 (4)` | `-0.043 ± 0.059` | `-0.018 ± 0.041` | `1.000` | No |
| *Exit: `early_exit_decided`* | `174 (174)` | `+0.195 ± 0.109` | `+0.166 ± 0.103` | `0.0025` | No *(see below)* |

- **Note on `early_exit_decided`:** Re-checking the engine's actual `decided_wp_thresh = 0.99` across all `512` pairs (the initial Phase 1B classifier had used `0.97` instead of `0.99`, caught by Fable) confirmed near-perfect calibration: `>= 0.99` (`n = 888`) had `mean_pred = 0.9977` vs. `realized_WR = 0.9977` (`2` losses); `<= 0.01` (`n = 536`) had `mean_pred = 0.0023` vs. `realized_WR = 0.0019` (`1` win). Kept `decided_wp_thresh = 0.99` frozen.
- **Note on `bag 1..2` denominators:** `213` total sampled `bag 1–2` turns (`127` disagreed with `bestbot-infer`; `107` non-decided evaluated in Bank A regression; `11` had large positive Macondo deltas in the autopsy, with the top 3 exposing the `tried_eg` bug).

---

## 2. Root Cause & Validation of `late_eg_retry` (`tried_eg` Lockout Fix)

### 2.1 Diagnosed Bug (`zeroberry/search.py:1125`)
Inspecting the top 3 `bag == 1` flips from Phase 1B (`pair=80249` `+0.317`, `80273` `+0.227`, `80508` `+0.224` — all 3 had Macondo's play at ZeroBerry `AS rank 0`!) exposed a clean engine bug in `_run_late_playout_loop`:
- Short plays left 6 tiles on ZeroBerry's rack, causing opponent's ply-0 `bag == 0` `solve_endgame` call to hit the `32k` `MovegenBudget` cap (`is_exact == False` on `7/8` worlds).
- `tried_eg |= eg_m` permanently masked those slots out of `solve_endgame` for **every subsequent ply** (`eg_m = live_cur & (bag == 0) & (~tried_eg)`), forcing blind neural rollouts all the way to game over — where opponent threw forced wins and inflated the wrong move's WP by `+25–38%`.
- The fix (`late_eg_retry=True`) simply removes the `~tried_eg` lockout when `late_eg_retry=True` (while tracking `first_try_m` so first-attempt exact/fallback telemetry stays exact and `late_eg_retry=False` remains bit-identical).

### 2.2 Controlled Bank Validation (`runs/r13-retry-eg-val/`)
Per Fable, Astra 6.3, and Opus review, we validated `late_eg_retry=True` across three clean banks (`scripts/r13_validate_retry_eg.py`):

1. **Bank A (`bag 1–2`, `210` non-decided turns: `103` fresh unsampled split + `107` regression, `1M` `retry=False` proven-exact-ply0 ref, `report.json`):**
   - `parity_ply0_exact`: **`14/14` (`100%`)** bit-identical when ply-0 had zero fallbacks (`9/9` fresh, `5/5` reg).
   - `eventual_exact_pct`: **`63.97% → 97.57%`** (`65.19% → 97.79%` fresh; `62.67% → 97.34%` reg).
   - Proven-exact `1M` regret (`n = 178` proven-exact turns): `v12_current` **`26.84 ± 26.84 bps`** (fresh) / **`13.11 ± 12.97 bps`** (pooled, CI `[-12.3, +38.5]`) → `retry_only` **`0.00 bps`** across all `178` turns (`0` proven-exact errors).
   - Timing (`40` workers, `2t`): `p50` **`12,778 → 8,846 ms` (`-30.8%`)**, `mean` **`19,880 → 18,312 ms` (`-7.9%`)**, `p95` `61,614 → 66,754 ms` (`+8.3%`).
   - Separately ablated `late_eg_faillow_fallback` gave `0.0 bps` proven-exact gain on Bank A and was `1.34×` slower with worse `mean_diff_err` on Bank B (`75.7` vs `69.0 bps`) → **dropped**.
2. **Bank B (`bag 3..14`, `128` fresh roots = `16,384` worlds at `8k` vs. unbiased `256k retry=False late_max_plies=20` ref, per-worker warmup + rotated arm order, `bank_b_clean.json`):**
   - **Opus spot-check catch:** The unrotated first pass charged worker cold-start to `v12_current` (`12.46 s`), inflating apparent speedup from `2.12×` to `2.81×`. Re-running with explicit warmup, rotated arm order, paired SE/CIs, and an unbiased `retry=False` `256k` reference confirmed:

| Stratum (`n` roots / worlds) | `v12_current` mean / p50 / p95 ms | `retry_only` mean / p50 / p95 ms | Paired Speedup (`ms_saved`, 95% CI) | World WDL Flip % (`v12 → retry`, 95% CI) |
|---|---:|---:|---:|---:|
| **`ALL 3..14` (`128` / `16,384`)** | `9,268 / 8,406 / 17,313` | **`4,367 / 3,897 / 8,701`** | **`2.12×`** (`4,901 [+4,209, +5,592]`, `13.9σ`) | **`2.008% → 1.477%`** (`-0.531 pp [-0.828, -0.234]`, `-26.4%`, `3.5σ`) |
| **`bag 3..7` (`64` / `8,192`)** | `10,591 / 9,493 / 19,077` | **`4,597 / 3,747 / 9,657`** | **`2.30×`** (`5,994 [+4,935, +7,053]`, `11.1σ`) | **`1.953% → 1.440%`** (`-0.513 pp [-0.987, -0.039]`) |
| **`bag 8..14` (`64` / `8,192`)** | `7,945 / 7,271 / 14,613` | **`4,138 / 3,945 / 6,780`** | **`1.92×`** (`3,807 [+2,995, +4,620]`, `9.2σ`) | **`2.063% → 1.514%`** (`-0.549 pp [-0.910, -0.189]`) |

3. **Bank C (Phase 1 `bag 3..14` sensitivity re-referee with `late_eg_retry=True`, `400` turns):** Confirmed Phase 1's verdict (`bag 3..7`: `-1.089` signed / `+0.106` fixable; `bag 8..14`: `-0.396` / `+0.077`).

### 2.3 Full-Game Paired `VAL` H2H & Uncontended Stage Profiling
- **Full-Game `VAL` H2H (`runs/r13-val-h2h-retry-vs-v12/eval.json`, `256` pairs = `512` games, `VAL offset 90000`, `peg_prefix=0`):**
  - `v1.2 + search_late_eg_retry=True` vs. exact pinned `v1.2` (`100%` identical on `bag > 14`):
  - **`WR = 51.17% ± 1.04% (z = +2.21, p = 0.027, ~+8.1 Elo)`**
  - **`Spread = +0.92 ± 1.52 pts (z = +1.18)`**, **`bag == 0` lead `+1.04 pts`**
- **Latency Mechanism Diagnosed (`search_threads = 1` vs. `8`, uncontended single-stream H100, rotated order):**
  - In the `40`-worker H2H (`search_threads = 1`), `p50` slightly improved (`1,658 → 1,625 ms`) while `mean` rose (`9,628 → 11,928 ms`).
  - Uncontended single-stream profiling at production `search_threads = 8` isolated the exact cause:
    - **`bag 1–2` (`exact_bag1/2`):** **`1.98×` faster** (`7,960 → 4,029 ms`).
    - **`bag 8..14` Stage 2b & 2c (`allow_late_as=True`):** **`1.03–1.04×` faster** (`4,611 → 4,457 ms`, `2,465 → 2,366 ms`).
    - **`Stage 2a` Q-only screens (`bag 3..7 s21` & `bag 8..14 s21`, `allow_late_as=False`):** **`0.74–0.76×` slower** (`8,437 → 11,445 ms`, `3,513 → 4,625 ms`) because Stage 2a evaluates `1,152–2,048` worlds using ~2 ms GPU Q-only plies, where extra CPU `solve_endgame(8k)` retries cost more than Q-only GPU plies on an uncontended H100 (whereas under GPU contention or on Apple M4 MPS, skipping `Rollout-AS` plies dominates).
- **Status:** `late_eg_retry` is wired across `zeroberry/search.py`, `zeroberry/crn_sim.py`, `zeroberry/web_server.py`, `scripts/serve_zeroberry_custom_bot.py`, `scripts/eval_vs_macondo.py`, and `scripts/eval_search_h2h.py` (default `False` so pinned `v1.2` remains bit-identical; unit-tested in `tests/test_search.py`). Enabling `late_eg_retry=True` (and optionally restricting retries to `allow_late_as=True` / `bag 1–2` if Stage 2a overhead matters on H100, after native M4 timing) is the clear candidate for `v1.2.1`.

---

## 3. Phase 2 — Offline Paired-Dirichlet VOI Kill-Gate (`bag 3..14`, `runs/r13-phase2-voi-gate/`)

### 3.1 Pre-Registered Protocol (`scripts/r13_phase2_voi_gate.py`)
- Collected **`601` non-decided uncensored `bag 3..14` roots** (`349` distinct pairs → `309` `tune` / `292` `confirm` split strictly by pair) on the post-`late_eg_retry` baseline (`R_full = 256` for `bag 3..7`, `160` for `bag 8..14`, `C = 32` chunk worlds), each graded against an independent held-out **`R_ref = 512`** (`late_eg_movegen_budget = 16000`) referee on all `M2 = 6` finalists.
- Fit swap-symmetric 9-cell Dirichlet-Multinomial priors `(y_leader, y_challenger) ∈ {0, 0.5, 1}^2` strictly on `tune` via exact marginal log-likelihood maximization (`bag 3..7: conc_mle = 2.564`; `bag 8..14: conc_mle = 3.092`; unit-tested for `E_prior[d] == 0` to `1e-12` and Jensen-exact non-negative KG-VOI in `tests/test_r13_trace_and_voi.py`).

### 3.2 Kill-Gate Results — DECISIVE KILL (`promote_to_online: false`)

1. **Gate V0 (Calibration at `r = 64` on `confirm`) — FAILED:**
   - `bag 3..7` (`n = 142`): `dir_eoc` `143.8` pred vs. `63.8` realized bps, slope **`0.291 [0.129, 0.467]`** (`eb_eoc`: `157.4` pred, slope **`0.287 [0.068, 0.542]`**) — excludes `1.0` by >6σ.
   - `bag 8..14` (`n = 150`): `dir_eoc` `136.8` pred vs. `17.6` realized bps, slope **`0.069 [-0.115, 0.380]`** (`eb_eoc`: `200.7` pred, slope **`0.061 [-0.041, 0.207]`**).
   - **Mechanism:** (a) Union-bound summation across `M2 - 1 = 5` correlated CRN challengers and (b) an exchangeable symmetric Dirichlet prior (`conc = 2.6–3.1`) blind to the strong Stage-1 `AS` prior (`v0`) over-predict expected regret by `2.3–7.8×`.
2. **Gate V1 (Pre-Registered `tune`-Selected Operating Point on `confirm`) — FAILED FOR ALL RULES:**

| Rule (`confirm`, `n = 292`) | Saving % (`95% CI`) | Regret bps (`95% CI`) | Paired Extra Saving vs. Matched Fixed `r_cap=160` (`22.8%`) | Gate V1 |
|---|---:|---:|---:|---|
| `r11_eb_eoc` (`<= 2e-4`) | `15.2% [12.4, 18.2]` | `-1.17 [-3.65, 0.00]` | — | **FAIL** (`<20%`) |
| `dirichlet_eoc` (`<= 5e-5`) | `18.3% [15.2, 21.4]` | `-2.24 [-6.37, +0.51]` | **`-4.49% [-8.06%, -0.89%]`** *(loses to fixed!)* | **FAIL** |
| `dirichlet_voi_kg` (`<= 0.0`) | `16.3% [13.1, 19.7]` | `+2.34 [0.00, +7.35]` | **`-6.45% [-9.93%, -2.87%]`** *(loses to fixed!)* | **FAIL** |

3. **Full Confirm Pareto Sweep (`n = 292` roots, `bag 3..14`, `(save %, regret ± SE bps)`):**

| Target Saving Band | Fixed `r_cap` | R11 EB-Normal EOC | Paired-Dirichlet EOC | Paired-Dirichlet VOI/s (`KG`) |
|---|---|---|---|---|
| `~22–23%` | `r=160`: `21.7%` (`-3.92 ± 5.23`) | `<=1e-3`: `23.1%` (`-1.82 ± 2.21`) | `<=2e-4`: `22.4%` (`-3.21 ± 2.12`) | — |
| `~35–42%` | `r=128`: `37.0%` (`+10.17 ± 7.71`) | `<=5e-3`: `42.3%` (`+4.05 ± 5.63`) | `<=1e-3`: `34.9%` (`-6.86 ± 3.95`) | `<=1e-4`: `36.0%` (`-2.30 ± 5.63`) |
| `~52–53%` | `r=96`: `52.4%` (`+20.11 ± 9.61`) | `<=1e-2`: `51.5%` (`+22.10 ± 8.82`) | `<=5e-3`: `53.1%` (`+13.89 ± 8.04`) | `<=5e-4`: `53.1%` (`+23.82 ± 9.57`) |
| `~64–71%` | `r=64`: `67.8%` (`+42.91 ± 11.78`) | `<=2e-2`: `63.7%` (`+28.45 ± 9.78`) | `<=2e-2`: `71.3%` (`+53.42 ± 12.02`) | `<=2e-3`: `70.3%` (`+56.80 ± 12.87`) |

`dirichlet_voi_kg` never beats simple EOC or fixed truncation anywhere on the frontier. **VOI is cleanly retired without spending H100 compute on online H2H.**

---

## 4. Phase 3 — Strip Convs / `15×15` Mixers Loss Check (`0 GPU-h` Closure)

Closed at `0 GPU-h` by unanimous Fable + Astra 6.3 consensus:
1. `4L160` global attention already achieves lower blind VAL CE (`0.41304`) than `10L256` — board-topology spatial bottlenecks are not the limiting factor.
2. Phase 1B measured `not_in_q24 = +0.186 pp/game` (23% of the `0.80 pp` bar), confirming proposal/trunk representation error is tiny.
3. Rung 12 Gate G0 already proved `15×15` mixers (`0.69–0.86×`) and `k=29` strip convs (`0.50–0.85×`) are slower than fused global SDPA on H100 and forfeit `Q=35` exact sparse readout (`1.136×`).

---

## 5. Compute Ledger & Takeaways

| Run ID | Split / Size | GPU-h | Outcome |
|---|---|---:|---|
| `r13-phase1a-v12-vs-bestbot-infer` | `VAL offset 80000`, `512p = 1,024g` | `11.9` | `51.90% ± 2.43% (+1.54σ), +1.70 ± 4.02 pts`, `trunc=0` |
| `r13-phase1b-autopsy` | `225` weighted pairs (`5,617` ZB turns) | `6.6` | AIVAT `18.43 pp` swing; `0/675` `bag==0` bugs; caught `tried_eg` bug |
| `r13-retry-eg-val` | Bank A (`210` `bag 1–2`) + Bank B (`128` `bag 3..14` clean) + Bank C (`400`) | `3.1` | Bank A `64.0% → 97.6%` exact, `0.00 bps` proven regret; Bank B **`2.12×`** faster & **`-26.4%`** flips; dropped `faillow` |
| `r13-phase2-voi-gate` | `601` uncensored `bag 3..14` roots (`R_ref=512`) | `5.8` | **KILLED VOI:** Gate V0 (`0.291` / `0.069` slope) & Gate V1 (`-4.49%` / `-6.45%` vs fixed) both failed |
| `r13-val-h2h-retry-vs-v12` | `VAL offset 90000`, `256p = 512g` | `9.5` | **`51.17% ± 1.04% (z=+2.21, +8.1 Elo), +0.92 ± 1.52 pts`** from 1-line `late_eg_retry=True` fix! |
