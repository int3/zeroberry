# Zeroberry Rung 12 Report — Empirical Strength-Ceiling Decomposition, Exact Sparse-Readout Final Block & `Zeroberry v1.2` Validation

**Date:** 2026-12-22  
**Hardware:** 8× NVIDIA H100 80GB (224 CPUs)  
**Baseline:** `Zeroberry v1.1` (`R8-Champ-Z4a`, `51.32% ± 0.83%`, `+3.11σ`, `+9.2 Elo` vs. uncapped `MacondoZig v1.0.2 bestbot-infer` at `inferbudget=1000`, `4,096p = 8,192g` `TEST_SEED=42`) + `R10` (`Det-BnB`) + `R11-Fast` (`A0/A2/C1/B1`).  
**Advisors & Audits:** Joint **Fable + Astra 6.3 (`--effort high`)** design, pre-registered gate thresholds, strip-conv/INTELLECT-4 evaluations, and anti-eyeballing audits; **Opus (`--effort high`)** code & exactness audit of the sparse-readout final block.

---

## Executive Summary

Rung 12 combined a **rigorous pre-registered empirical ceiling decomposition** (preventing multi-node-day dead-end training runs) with a **zero-retraining exact Transformer inference optimization** and **full-game `2,048`-pair (`4,096`-game) validation of `Zeroberry v1.2`**:

1. **Empirical Strength-Ceiling Gates (`runs/r12-ceiling-diagnostic/`, `runs/r12-gates/`):** Starting from `R11-Fast`, we tested every remaining candidate strength lever under pre-registered gates (bar: `>= +0.80 pp` full-game / `>= 5.0 bps/decision` for depth) across `1,356` fresh disjoint `VAL` roots/positions:
   - **Midgame Stage-1 pruning (`CachedVLeaf` v2 / AIVAT):** Bypassing Stage 1 completely (`halve_m2 = 18`) flipped only `3/123 (2.4%)` roots (`pub_dWP = -0.10 ± 0.96 bps`) — **zero remaining Stage-1 pruning headroom**.
   - **Midgame search depth (`4-ply` vs. `2-ply`) & blind `AS13` (`Gate 1`, `n=155`, `R3 = R_adj = 1,536`):** `as_de_ply4` vs. `as_sym_de_ply2` flipped only `9/155 (5.81%)` (vs. `6/155 = 3.87%` same-config reseed floor); **`(ply4 - ply2)` judged by `4-ply` = `-0.27 ± 1.19 bps` (`z = -0.45`)**, `(ply2 - ply4)` judged by `2-ply` = `+1.74 ± 1.65 bps`. **Closed both `4-ply` midgame search and blind `AS13`.**
   - **Late + Midgame Information Ladder (`Gate 2` `bag 3..14`, `n=204`; `Gate 2B` `bag 15..75`, `n=256`):** Decomposed Part 1's full-rack clairvoyance (`+166` mid / `+435` late bps, ~85% unobservable bag draws!) into realized belief tiers (`no_belief` → `Belief v2` → `half_leave` [50% of kept tiles revealed] → exact `true_leave` oracle) weighted by exact Horvitz-Thompson natural occupancy (`0.539` dec/player-game in `bag 3..7`, `0.783` in `bag 8..14`, `5.645` in `bag 15..75`):
     - **Late (`bag 3..14`):** `half_leave` vs. `Belief v2` = **`-0.175 ± 0.58 pp`** (failed `+0.80 pp` gate); even full `true_leave` oracle = `+0.455 pp`.
     - **Midgame (`bag 15..75`):** `half_leave` vs. `Belief v2` = **`+0.416 ± 0.476 pp`** (`+7.37 ± 8.42 bps`, below `+0.80 pp`); full `true_leave` oracle = `+0.933 ± 0.591 pp` (`+16.52 ± 10.47 bps, z = +3.09`).
     - **Combined (`bag 3..75`):** `Belief v2` vs. `no_belief` = `+0.397 pp`, generous `half_leave` vs. `Belief v2` = **`+0.241 pp`**, full `true_leave` oracle = `+1.388 pp`.
   - **Endgame `MovegenBudget` (`Gate 3`, `n=512` `bag==0` positions, `2,000,000`-movegen reference `91.02%` exact):** `budget = 8,000` (`late_eg`) flipped WP sign on only **`4/512 (0.78%)`** (`0.64%` on proven-exact); `budget = 32,000` (`bag 1/2`) flipped **`3/512 (0.59%)`** (`0.43%` on proven-exact); `budget = 256,000` flipped **`0/512 (0.00%)`**. **Closed EG budget expansion.**
   - *Scientific caveat (Fable + Astra):* Every referee shares our leaf/continuation family (so shared blind value bias is invisible by construction), and finite-sample CIs on the full `true_leave` oracle do not form a hard mathematical upper bound. The exact defensible claim is: **no single tested lever in `{Stage-1 pruning, 4-ply depth, blind AS13, partial-leave belief, EG budget}` clears `+0.80 pp` under the current architecture and compute regime.**

2. **Exact Zero-Retraining Sparse-Readout Final Block (`zeroberry/models/afterstate.py`):**
   - `ZeroBerryASNet.forward()` only reads `1` CLS + `27` tile tokens + `<= 7` newly placed squares = **`35` of `253` tokens** out of the final Transformer block (`K/V` still span all `253` tokens; `Q/O/FFN` run on only `35` tokens, supporting `opp_rack` natively with zero leave-side assumptions and CPU fallback if synthetic `>7` placed squares are passed).
   - **Verified exact parity (Opus audited, `105/105` repo tests pass):** Across `6,146` real Scrabble positions (`v1.1` `4L160` & `10L256`), FP32 argmax parity is **`1,550/1,551` (`0.000 bps` max regret, `max|dWP| = 3.29e-5`)** on `4L160` and **`1,509/1,510` (`0.000 bps` max regret, `max|dWP| = 1.50e-5`)** on `10L256`; BF16 matches within pure BF16 accumulation rounding (sparse `np_pool` accumulates in FP32 vs. dense BF16 `bmm`).
   - **Measured H100 BF16 speedup (`B=512`, interleaved):** **`1.136×`** full `4L160` (`7.74 → 6.81 ms`), **`1.070×`** full `10L256` (`28.55 → 26.68 ms`), zero retraining.

3. **Pre-Registered `2,048`-Pair (`4,096`-Game) `Zeroberry v1.2` vs. Pinned `Zeroberry v1.1` Confirmation (`runs/r12-val-h2h-v12-vs-v11/`):**
   - `Zeroberry v1.2` (`R10 Det-BnB` + `R11-Fast A0/A2/C1/B1` + `R12` Exact Sparse-Readout Final Block) directly vs. exact pinned `Zeroberry v1.1` (`VAL_SEED=100000`, `offset 60000`, `peg_prefix=0`, zero peeking):
     - **Win Rate:** **`50.22% ± 0.74%` (`z = +0.58`)**
     - **Spread:** **`+1.63 ± 1.18 pts` (`z = +2.72`)**, **`bag == 0` lead = `+1.52 pts`**
   - *(Contention disclosure: Under 64-worker CPU contention, `v1.1`'s legacy wall-clock timers truncate earlier than `v1.2`'s deterministic `MovegenBudget`, so contended mean latency was `6.99 s` vs. `6.95 s` while `p50` dropped `2.67 → 1.82 s` [`1.47×`]. Uncontended single-worker steady-state H100 latency is reported in Section 4 below.)*

4. **Architecture & Rung 13 Prep (`Gate G0` + INTELLECT-4 Evaluation):**
   - **Gate G0 (`scripts/bench_strip_mixer_g0.py`, `runs/r12-g0-strip-bench/h100_g0.json`):** On H100 CUDA BF16 (`B=64..512`), both transpose-equivariant `15×15` full-line linear mixers (`0.69–0.86×`) and depthwise `k=29` strip convs (`0.50–0.85×`) are **slower** than fused global SDPA at `S=253`. The exact same script supports `--device mps` for a 20-second native Apple M4 Mac Mini check before spending GPU-hours on distillation.
   - **INTELLECT-4 Rung 13 Triage (Fable + Astra 6.3 unanimous):** Only **Idea 3 (Slope-Matched Compute Allocation / Paired-Dirichlet Late-Game VOI Stopping)** warrants a cheap offline prefix-replay kill-gate in Rung 13 (`~8–18%` mean H100 / `~10–22%` M4 latency ceiling if `20–40%` of `bag 3..14` time is recoverable); **Muon** is parked until the next justified from-scratch retrain; **Zero-Signal Filtering** is rejected as proposed (breaks supervised tail calibration load-bearing for `decided_wp_thresh = 0.99`; if Gen-13 CRN gen ever runs, use precision-adaptive world counts instead).

---

## 1. Empirical Ceiling Diagnostic & Pre-Registered Gates

### 1.1 Part 1: Initial Ceiling Diagnostic (`runs/r12-ceiling-diagnostic/ceiling.json`)

`128` independent `VAL` games (`VAL_SEED + 35000`, `229` roots: `123` midgame `bag 15..75`, `106` late `bag 3..14`), randomized variant order per root, starting from `R11-Fast` (`base`):

| Stratum | Variant | Flips (`%`) | `pub_dWP` (bps, 95% CI) | `true_dWP` (bps, 95% CI) | Mean Lat (s) |
|---|---|---:|---:|---:|---:|
| **Mid** (`n=123`) | `base` (`R11-Fast`) | — | `0.00` | `0.00` | `1.93` |
| **Mid** (`n=123`) | `ceil_s1_bypass` (`halve_m2=18, EOC=0`) | `3 (2.4%)` | **`-0.10 ± 0.96`** | `-3.62 ± 7.78` | `3.93` |
| **Mid** (`n=123`) | `ceil_s2_symde` (`as_sym_de_ply2, EOC=0`) | `12 (9.8%)` | `+3.64 ± 3.75` | `-11.67 ± 23.41` | `2.96` |
| **Mid** (`n=123`) | `ceil_4x_worlds` (`R2/R3=1536, EOC=0`) | `13 (10.6%)` | `+4.92 ± 4.04` | `-12.74 ± 27.18` | `6.16` |
| **Mid** (`n=123`) | `ceil_true_rack` (clairvoyance oracle) | `55 (44.7%)` | `-73.86 ± 25.66` | `+166.14 ± 72.27` | `1.33` |
| **Late** (`n=106`) | `base` (`R11-Fast`) | — | `0.00` | `0.00` | `31.69` |
| **Late** (`n=106`) | `ceil_4x_worlds` (`late_worlds_r2=512`) | `4 (3.8%)` | `+0.98 ± 6.56` | `-7.86 ± 15.41` | `41.44` |
| **Late** (`n=106`) | `ceil_true_rack` (clairvoyance oracle) | `38 (35.8%)` | `-127.69 ± 93.20` | `+434.92 ± 199.88` | `33.08` |

### 1.2 Gate 1: Midgame Stage-3 Depth Consistency (`runs/r12-gates/gate1_depth_consistency.json`)

`155` fresh independent `VAL` midgame roots (`VAL_SEED + 40000`), identical frozen Stage-1+2 finalists (`M3=3`, `adaptive_halve_z=0`), `R3 = R_adj = 1,536` CRN worlds:
- `ply4` (`as_de_ply4`) vs. `ply2` (`as_sym_de_ply2`) flips: **`9/155 (5.81%)`** vs. same-config reseed floor **`6/155 (3.87%)`**.
- **`(ply4 - ply2)` judged by `4-ply`:** **`-0.27 ± 1.19 bps` (`z = -0.45`)** (95% upper bound `+0.92 bps`).
- **`(ply2 - ply4)` judged by `2-ply`:** **`+1.74 ± 1.65 bps` (`z = +2.07`)** (within reseed abs noise floor `1.88 ± 2.06 bps`).
- **Pre-registered verdict (`>= 5.0 bps` bar):** Closed both midgame `4-ply` search and blind `AS13`.

### 1.3 Gates 2 & 2B: Stratified Late + Midgame Information Ladder (`gate2_late_info_ladder.json`, `gate2b_mid_info_ladder.json`)

Rao-Blackwellized adjudication conditioned on the opponent's exact retained leave `L_true` (marginalizing unobservable freshly drawn bag tiles to eliminate replenishment variance), Horvitz-Thompson weighted by exact measured qualifying (`k_keep >= 1`) decisions per player-game:

| Stratum (`VAL` offset) | `n` Roots | Dec / Player-Game | `no_belief` vs. `v2` (game pp) | **`half_leave` vs. `v2` (game pp)** | `true_leave` vs. `v2` (game pp) |
|---|---:|---:|---:|---:|---:|
| **`bag 3..7`** (`+45000`) | `99` | `0.539` | `+0.048 ± 0.313` | **`-0.054 ± 0.459`** | `+0.236 ± 0.532` |
| **`bag 8..14`** (`+45000`) | `105` | `0.783` | `-0.202 ± 0.388` | **`-0.120 ± 0.355`** | `+0.219 ± 0.286` |
| **Total Late (`bag 3..14`)** | `204` | `1.322` | `-0.153` | **`-0.175 ± 0.580`** *(FAIL `< +0.80`)* | `+0.455` |
| **Midgame (`bag 15..75`)** (`+50000`) | `256` | `5.645` | `-0.244 ± 0.684` | **`+0.416 ± 0.476`** *(FAIL `< +0.80`)* | `+0.933 ± 0.591` |
| **Combined (`bag 3..75`)** | `460` | `6.967` | `-0.397` | **`+0.241`** | `+1.388` |

### 1.4 Gate 3: `bag == 0` Endgame Solver Exactness Audit (`runs/r12-gates/gate3_eg_exactness.json`)

`512` fresh `VAL` `bag == 0` positions (`VAL_SEED + 48000`, `first_win=True`), verified against a `2,000,000`-movegen reference (`466/512 = 91.02%` proven exact):

| `MovegenBudget` | Role | Exact (`is_exact`) | WP Flips vs. `2M` (All `512`) | WP Flips on `2M`-Exact (`466`) | Mean Movegens |
|---:|---|---:|---:|---:|---:|
| `8,000` | `late_eg_solve` | `55.7%` | **`4/512 (0.78%)`** | `0.64%` | `4,181` |
| `32,000` | `bag 1/2` exact PEG | `68.0%` | **`3/512 (0.59%)`** | `0.43%` | `13,097` |
| `64,000` | Candidate | `72.3%` | `1/512 (0.20%)` | `0.00%` | `22,456` |
| `256,000` | Root `bag == 0` | `80.7%` | **`0/512 (0.00%)`** | `0.00%` | `65,113` |

---

## 2. Exact Zero-Retraining Sparse-Readout Final Block (`zeroberry/models/afterstate.py`)

Prompted by Astra 6.3's architecture audit and verified by Opus (`--effort high`), `ZeroBerryASNet.forward()` in eval mode computes `Q`, `O`, and `FFN` of the final Transformer block ONLY over the **`35` active readout tokens** (`1` CLS + `27` tile tokens + `<= 7` newly placed squares via `np_mask.topk(7)`), while `K/V` still span all `253` tokens.
- Supports `opp_rack` (`opp_pool_proj`) natively without leave-side assumptions, exposes explicit `sparse_last_block: bool | None = None`, and falls back to dense on CPU if synthetic inputs pass `> 7` newly placed squares.
- **6,146-position CUDA parity check (`v1.1` `4L160` & `10L256`):**
  - `4L160 FP32`: `1,550/1,551` argmax match (`1` exact `0.000 bps` tie, `max|dWP| = 3.29e-5`); `BF16`: `1,538/1,563` (`max_regret = 4.57 bps`, pure BF16 accumulation rounding).
  - `10L256 FP32`: `1,509/1,510` argmax match (`1` exact `0.000 bps` tie, `max|dWP| = 1.50e-5`); `BF16`: `1,506/1,522` (`max_regret = 9.72 bps`).
- **Interleaved H100 BF16 speedup (`B=512`):** `4L160`: `7.740 → 6.813 ms` (**`1.136×`**); `10L256`: `28.545 → 26.680 ms` (**`1.070×`**).

---

## 3. Gate G0: Strip Convs / `15×15` Row-Col Mixer H100 Hardware Benchmark (`runs/r12-g0-strip-bench/h100_g0.json`)

Interleaved H100 CUDA BF16 steady-state p50 latency (`scripts/bench_strip_mixer_g0.py`, `40` reps) on `4L160` and `4L192` trunks (`S=253`):

| Architecture (`4L160` trunk, BF16) | `B=64` | `B=128` | `B=256` | `B=512` | Speedup (`B=512`) |
|---|---:|---:|---:|---:|---:|
| `4L_global_dense` (incumbent) | `0.96 ms` | `1.44 ms` | `2.69 ms` | `6.11 ms` | `1.00×` |
| `4L_ffn_only_ceil` (attn deleted) | `0.41 ms` | `0.72 ms` | `1.37 ms` | `3.01 ms` | `2.03×` |
| `3L_global` (depth control) | `0.72 ms` | `1.08 ms` | `2.02 ms` | `4.59 ms` | `1.33×` |
| `4L_half_attn` (`a=d/2` control) | `0.95 ms` | `1.36 ms` | `2.50 ms` | `5.72 ms` | `1.07×` |
| `GMMG_rowcol15` (`M(X)=AX+XAᵀ`) | `1.22 ms` | `1.67 ms` | `3.13 ms` | `7.13 ms` | **`0.86×`** *(slower)* |
| `MMMM_rowcol15` | `1.32 ms` | `1.89 ms` | `3.57 ms` | `8.17 ms` | **`0.75×`** *(slower)* |
| `GMMG_strip_k29` (`1×29 + 29×1`) | `1.14 ms` | `1.90 ms` | `3.62 ms` | `8.71 ms` | **`0.70×`** *(slower)* |
| `MMMM_strip_k29` | `1.31 ms` | `2.35 ms` | `4.56 ms` | `11.26 ms` | **`0.54×`** *(slower)* |

*(Note: Full `as_embed_only` is `1.57–2.33 ms`, `25–48%` of `4L160` forward time. H100 CUDA does not predict Apple Silicon MPS/ANE; run `scripts/bench_strip_mixer_g0.py --device mps` natively on M4 Mac Mini before any G1 distillation.)*

---

## 4. `Zeroberry v1.2` Validation & Steady-State Latency

- **Pre-registered `2,048`-pair (`4,096`-game) `VAL` H2H (`runs/r12-val-h2h-v12-vs-v11/eval.json`, `VAL_SEED=100000`, `offset 60000`, `peg_prefix=0`, zero peeking):**
  - **`Zeroberry v1.2`** (`R10` deterministic `MovegenBudget` `8k/32k/32k/256k` + adaptive-`k_min` `bag 1/2` BnB + `R11-Fast A0/A2 K=64/C1 2.0 bps/B1 ok=2,lk=4` + `R12` exact `Q=35` sparse-readout final block) vs. exact pinned **`Zeroberry v1.1`** (`R8-Champ-Z4a`, legacy wall-clock timers):
    - **Win Rate:** **`50.22% ± 0.74% (z = +0.58)`**
    - **Spread:** **`+1.63 ± 1.18 pts (z = +2.72)`**, **`bag == 0` mean lead = `+1.52 pts`** (`bag0_lead_frac = 50.40%`)
    - *(Contended 64-worker latency: `p50` `2,672 → 1,820 ms` [`1.47×`], `mean` `6,953` vs. `6,993 ms` because `v1.1`'s legacy wall-clock timers truncate earlier under 64-worker CPU load whereas `v1.2`'s deterministic `MovegenBudget` always completes full search.)*
- **Uncontended H100 Steady-State (`8` threads, `1` worker/GPU, `8` full games = `~200` moves, `runs/r12-val-h2h-v12-vs-v11/profile_steady_8g_8t.json`) & Matched-Board Ablations:**
  - Across `8` full games: `v1.2` cuts **`p50` `1.151 → 0.810 s` (`1.42×`)**, **`mid` `1.333 → 1.066 s` (`1.25×` vs. `v1.1` / `1.27×` vs. `v1.1+R10`)**, and **`bag == 0` `0.480 → 0.187 s` (`2.57×`)**. *(Because `8` divergent games have only `~16` `bag 3..14` turns, `1–2` extra hard `bag 3..7` turns swung the uncontended `8`-game late mean.)*
  - On **exact matched late-game boards** (`8` threads, zero trajectory divergence):
    - `bag 4..12` (`bag 11, 8, 7, 10`): `v1.1 + R10` dense `68.97 s` → `v1.2` dense `52.48 s` (`1.31×`) → **`v1.2` sparse `Q=35` `50.61 s` (`1.36×` faster!)**.
    - `bag 2` (`seed 170001`): `v1.1 + R10` dense `11.96 s` → **`v1.2` sparse `Q=35` `9.37 s` (`1.28×` faster)**.
  - *(Note: All latencies above are H100 CUDA; native Apple M4 Mac Mini latency for `v1.2` — expected to benefit even more from `A2`'s `18.5×` Q fine-head FLOP cut and `Q=35` sparse readout — remains to be measured on M4 hardware.)*

---

## 5. Next Frontier (Rung 13)

1. **Optional `v1.2` Held-Out `TEST` Milestone vs. `bestbot-infer (inferbudget=1000)`:** Fresh untouched `TEST_SEED=42` `offset 60000` (`4,096` pairs = `8,192` games, `~19 h` wall-clock on 8×H100 bound by Macondo's `37.5 s/move` CPU) — deferred for Jez's explicit go-ahead given `~152 GPU-h` cost and the strong transitive chain (`v1.2 == v1.1` on `4,096` full VAL games + `v1.1` `51.32% ± 0.83%` vs. `inferbudget=1000` on `8,192` TEST games).
2. **Rung 13 #1 Candidate (INTELLECT-4 §3.4.2 transfer):** Offline prefix-replay kill-gate for **slope-matched paired-Dirichlet late-game (`bag 3..14`) VOI stopping & Stage 2/3 unified allocation** (`~8–18%` mean H100 / `~10–22%` M4 latency ceiling at constant strength).
3. **Native M4 Verification:** Run `scripts/bench_strip_mixer_g0.py --device mps` + native M4 timing of `Zeroberry v1.2` (`A2 CoarseQHead` + `C1 EOC` + `B1` + `Q=35` sparse-readout final block).
