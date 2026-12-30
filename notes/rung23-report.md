# Rung 23 — Production MIT Blood Endgame & PEG Integration, Deterministic Within-Family Parallelism, and Phase 3 `EG0`-Blood Hybrid

**Date:** 2026-12-27 | **Hardware:** 8× NVIDIA H100 80GB (224-vCPU Sapphire Rapids KVM) | **Baseline:** Frozen `Zeroberry v1.5` (`R18-v1.5`)

---

## Executive Summary

Rung 23 moved the clean-sheet MIT Blood `v0.0.24` endgame & multi-world PEG solver from offline Rung 22 benchmarks into production `zeroberry/search.py` and `zeroberry/eg0_inner.py`, measured every component against real `Zeroberry v1.5` games, solved the Rung 22 single-root 2-blank parallelism bottleneck, validated the Phase 3 `EG0`-Blood hybrid, diagnosed a critical `Bag == 1` budget/exactness divergence, passed a high-effort Opus code & anti-eyeballing audit, and confirmed full-game strength neutrality and wall-clock speedup on **1,536 untouched paired VAL games** (`512p + 256p`, `peg_prefix = 0`).

### Headline Results

| Confirmation Arm (vs. Frozen `Zeroberry v1.5`, `peg_prefix = 0`, 8T) | Pairs / Games | Paired WR ± 95% CI | Paired Spread ± 95% CI | Warm Time / Player-Game | `p95` Move Latency | Full-Game Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Exactness-Matched `blood_late` (`s1=250, s23=3000, lc=True`)** (`VAL +380k`) | `512p / 1,024g` | **`49.90% ± 0.64%`** (`z = -0.30`) | **`+0.25 ± 0.64`** (`z = +0.77`) | **`15.18 s`** vs `18.18 s` (`-3.00 s`) | **`6.36 s`** vs `9.07 s` (`1.43×`) | **`1.20×`** |
| **Max-Speed `blood_late` (`s1=250, s23=1000, lc=True`)** (`VAL +381k`) | `256p / 512g` | **`50.00% ± 1.12%`** (`z = +0.00`) | **`+0.62 ± 1.50`** (`z = +0.81`) | **`12.88 s`** vs `18.51 s` (`-5.63 s`) | **`4.69 s`** vs `9.12 s` (`1.95×`) | **`1.44×`** |

- **Zero soundness contradictions anywhere:** `0 / 2,148` WDL contradictions across harvested production leaves (R23A), `0 / 358` contradictions in live `Bag == 1` root autopsies vs. MAGPIE `256k` exact, and `0` unsound cells across `800` Phase 3 `EG0`-Blood hybrid families (R23C).
- **Deterministic within-family PEG parallelism (`zb_blood_solve_peg_family_mt`):** Bit-exact `1T == 4T == 8T == 16T` across all bounds and tie-breaks; crushed Rung 22's notorious 2-blank serial outlier `fam=52` by **`7.73×` @ 8T / `14.79×` @ 16T** (`16,023 ms → 1,083 ms` at `bud=64`; `24,516 ms → 1,876 ms` at `bud=256`).
- **Phase 3 `EG0`-Blood Hybrid (`R23C` on untouched `VAL_R21_CONFIRM`, `200 b1 + 200 b2`):** Clipping frozen `ZeroberryEG0Net` (`4L160` or `10L256`) strictly to Blood's proven `[cell_lo, cell_hi]` bounds drops regret to **`0.41%` (`bag == 1`, `21.4 ms`)** and **`0.42%` (`bag == 2`, `40.2 ms`)** at `bud = 16–64` — **half** the regret of Rung 21's pure-neural `EG10 1-ply` (`0.85%`), with **`EG0` more accurate on Blood's unsolved subset `S0`** (`MAE = 0.048–0.078`) than on solved tactical blowouts `S1` (`MAE = 0.084–0.117`).
- **Live `ALLETEN` Ply 22 (`mode="blood_eg0"` in `zeroberry/eg0_inner.py`):** `blood_eg0_b16_as10_12` flipped live `ALLETEN` Ply 22 to **`ex.AEELLNT` (#1 GTO) in `26.88 s`** — **`1.8×` faster** than Rung 21's `eg10_1ply` (`48.2 s`) and **`14.8×` faster** than Rung 20's exact C (`397.7 s`).

---

## 1. R23A (Gate G0) — Production `v1.5` Workload Census & Leaf Replay

Before wiring anything, we profiled `32` full games (`64` player-games, `806` turns) of exact frozen `Zeroberry v1.5` (`nt=8`, compiled CUDA) via `scripts/r23a_prod_census_and_replay.py` and harvested `2,148` real production `_solve_eg` leaves (`artifacts/tmp/r23a_prod_leaves.npz`).

### Closed Per-Player-Game Time Ledger (`17.48 s/pg` total)

| Phase | Turns / pg | Total Search Time | `_solve_eg` Time | Share of Game Time | Harvested Leaves | MAGPIE Exact % |
|---|---:|---:|---:|---:|---:|---:|
| `mid_ge15` | `8.97` | `4.57 s` (`+0.46 s` belief) | `0.00 s` | `0.0%` | `0` | — |
| **`late_8_14`** | `1.05` | `7.27 s` | **`5.81 s`** | **`33.2%`** (`80.0%` of phase) | `107,425` | `55.3%` |
| **`late_3_7`** | `0.58` | `3.62 s` | **`2.99 s`** | **`17.1%`** (`82.6%` of phase) | `79,136` | `50.0%` |
| `bag_2` | `0.16` | `0.68 s` | `0.61 s` | `3.5%` (`90.1%` of phase) | `4,561` | `64.3%` |
| `bag_1` | `0.25` | `0.47 s` | `0.39 s` | `2.2%` (`82.4%` of phase) | `2,386` | `57.6%` |
| `bag_0` | `1.59` | `0.33 s` | `0.33 s` | `1.9%` (`99.9%` of phase) | `100` | `81.0%` |
| **Total `_solve_eg`** | — | — | **`10.13 s`** | **`58.0%`** (**`87%` in `Late 3..14`**) | `193,608` | — |

**Key structural finding:** **`Late 3..14` `_solve_eg` alone is `50.3%` of total game wall-clock time** (`8.80 s / 17.48 s`), whereas `Bag 0..2` roots combined are only `7.6%` (`1.33 s / 17.48 s`).

### Offline Production Leaf Replay (`N = 512` per bucket, `8T`, `0` WDL contradictions)

| Production Bucket | MAGPIE `default` (Exact % / Time) | MAGPIE `v2_fast` | MIT Blood Matched/Fast Operating Points | Verdict |
|---|---|---|---|---|
| **`late_s1_b2000`** (`fw=True`) | `41.6%` / `1,163.8 ms` | `41.6%` / `927.1 ms` (`1.26×`) | `nolc b100`: `41.4%` / `126.5 ms` (`9.20×`) · **`nolc b250`: `44.5%` / `219.1 ms` (`5.31×`)** · `nolc b500`: `48.0%` / `338.0 ms` (`3.44×`) | **Blood wins `5.31×` AND `+2.9%` exact** |
| **`late_s23_b8000`** (`fw=True`) | `58.8%` / `1,713.8 ms` | `58.8%` / `1,493.0 ms` (`1.15×`) | **`lc b1000`: `55.5%` / `545.2 ms` (`3.14×`)** · `lc b2000`: `57.2%` / `985.4 ms` (`1.74×`) · **`lc b3000`: `59.2%` / `1,378.1 ms` (`1.24×`)** · `lc b4000`: `61.3%` / `1,804.2 ms` (`0.95×`) | **Blood wins `1.24×–3.14×`** |
| **`bag2_root_b32000`** (`fw=True`) | `63.5%` / `3,845.7 ms` | `63.5%` / `4,084.7 ms` (`0.94×`) | `lc b8000`: `64.1%` / `2,244.6 ms` (`1.71×`) · `lc b16000 (tt17)`: `67.6%` / `3,886.1 ms` (`0.99×`) | **Blood wins `1.71×` on leaves** |
| **`bag1_root_b32000`** (`fw=True`) | **`56.8%` / `4,561.4 ms`** | `56.8%` / `4,498.0 ms` (`1.01×`) | `lc b8000`: `49.2%` / `2,690.2 ms` (`1.70×`, `-7.6%` ex) · `lc b16000 (tt17)`: `53.1%` / `4,568.5 ms` · `lc b32000 (tt17)`: `57.6%` / `7,981.3 ms` (`0.57×`) | **MAGPIE `32k` wins deep `7v7` `bag == 1`** |
| **`bag0_root_b256k_sp`** (`fw=False`) | **`82.1%` / `2,962.4 ms`** | — | `MTD(f) b64000`: `75.8%` / `2,123.3 ms` | **MAGPIE `256k` wins `bag == 0` exact spread** |

**Exactness-matched derivation (zero eyeballing):**
- On `Late 3..14` Stage 1 (`late_s1_b2000`), the smallest Blood budget achieving exactness $\ge$ MAGPIE `2k` (`41.6%`) is **`b = 250` (`44.5%`, `5.31×` faster)**.
- On `Late 3..14` Stage 2/3 (`late_s23_b8000`), the smallest Blood budget achieving exactness $\ge$ MAGPIE `8k` (`58.8%`) is **`b = 3000` (`59.2%`, `1.24×` faster)**.

---

## 2. Deterministic Within-Family Parallel PEG (`zb_blood_solve_peg_family_mt`)

In Rung 22, `solve_peg_batch` parallelized *across* independent families, leaving single-root multi-world PEG (`bag ∈ {1, 2}`) serial and causing a 2-blank outlier (`fam=52`) to take `16.0 s` (`bud=64`) / `24.5 s` (`bud=256`).

We implemented `zb_blood_solve_peg_family_mt` in `solvers/blood_endgame/src/peg.blood` & `lib.blood`:
- **Step 1:** Parallel per-candidate `u64`-masked superset movegen across workers, merged deterministically into an immutable `shared_pool`.
- **Step 2:** Synchronized progressive tiers (`[16, 64, 256, 1024, max_cell_budget]`), with leader-first two-subwave pruning at deep tiers (`>= 256`), per-cell TT generation reset (`tt_gen += 1`) and cleared killers, and deterministic merge in exact `task_i` order.
- **Per-cell exact OUR-perspective bounds (`cell_lo`, `cell_hi ∈ {0, 1, 2}`)** exported cleanly over C-ABI for Phase 3 `EG0` clipping.
- **Verification:** `100.000%` bit-exact `1T == 4T == 8T == 16T` (`tests/test_blood_solver.py`); `fam=52` runtime dropped from **`16,023 ms (1T) → 2,073 ms (8T, 7.73×) → 1,083 ms (16T, 14.79×)`** at `bud=64`, and **`24,516 ms (1T) → 3,291 ms (8T, 7.45×) → 1,876 ms (16T, 13.07×)`** at `bud=256`.

---

## 3. R23C (Gate G3) — Phase 3 `EG0`-Blood Hybrid 4-Arm Ablation & Selection-Bias Audit

Evaluated on untouched `VAL_R21_CONFIRM` (`200` `bag == 1` + `200` `bag == 2` families, `scripts/r23c_phase3_hybrid_ablation.py`, `0` unsound cells):
- **D0:** Pure Blood PEG (midpoint `0.5*(lo+hi)` on unproven cells)
- **D1:** Blood PEG + frozen `EG0` clipped strictly to `[cell_lo, cell_hi]` on alive unproven cells
- **D2 / D3:** `EG0`-ordered candidate priority (`D2` without clipping, `D3` with clipping)

| Suite (`VAL_R21_CONFIRM`, `N=200`, `8T`) | Pure `AS10` | Pure `EG0 0-ply` | R21 `EG10 1-ply` | `D0` (`bud=16 / 64 / 256`) | **`D1` Clipped (`bud=16 / 64 / 256 / 1024`)** | `D1` Wall Time (`bud=16 / 64 / 256`) |
|---|---:|---:|---:|---:|---:|---:|
| `bag1_K8` (`EG4 480k`) | `1.562%` | `1.969%` | `1.34%` (K64) | `0.812% / 0.625% / 0.531%` | **`0.531% / 0.406% / 0.406% / 0.250%`** | `15.6 / 21.4 / 41.6 ms` |
| `bag2_K8` (`EG4 480k`) | `1.361%` | `1.403%` | `0.83%` | `1.799% / 1.833% / 1.257%` | **`0.417% / 0.438% / 0.375% / 0.347%`** | `40.2 / 73.3 / 158.2 ms` |
| `bag1_K64` (`EG10 480k`) | `2.156%` | `1.875%` | `1.34%` | `1.156% / 1.156% / 1.250%` | **`0.562% / 0.500% / 0.375%`** | `120.4 / 135.4 / 178.1 ms` |
| `bag2_K64` (`EG10 480k`) | `1.556%` | `1.493%` | `0.85%` | `3.028% / 3.139% / 2.368%` | **`0.583% / 0.438% / 0.389%`** | `210.9 / 301.9 / 535.5 ms` |

- **All gains come from `D1` clipping (`D3 - D1 = 0.000%` everywhere).** On `bag2_K8` (`bud=16`), `D1` beats `D0` by **`-1.38 ± 0.74%`** and pure `EG4` by **`-0.99 ± 0.57%`**. On `bag2_K64` (`bud=256`), `D1` beats `D0` by **`-1.98 ± 1.14%`** and pure `EG10` by **`-1.10 ± 0.47%`**.
- **Conditional selection-bias audit (Astra/Fable check):** `EG0` is actually **more accurate** on Blood's unsolved subset `S0` (`MAE = 0.047–0.079`, `BCE = 0.069–0.121` vs. midpoint `0.497 / 0.693`) than on Blood's solved subset `S1` (`MAE = 0.084–0.106`, `BCE = 0.142–0.196`), because Blood solves sharp 1–2 ply tactical blowouts where neural nets struggle while leaving smooth positional endgames to `EG0`.
- **Live `ALLETEN` Ply 22 (`zeroberry/eg0_inner.py` `mode="blood_eg0"`):** `blood_eg0_b16_as10_12` selected **`ex.AEELLNT` (#1 GTO) in `26.88 s`** (`1.8×` faster than R21's `eg10_1ply` `48.2 s`, `14.8×` faster than R20's exact C `397.7 s`; `runs/r23-blood-integration/alleten_ply22_blood_eg0.json`).

---

## 4. R23B (Gate G1–G2) — 96-Game Paired Decision Bank & `Bag == 1` Mechanism Autopsy

We ran an 8-GPU, 96-game (`208` searched turns, `VAL_SEED + 370,000..370,095`, randomized variant order, independent `R_eval=512` MAGPIE `32k` judge) decision bank (`runs/r23-blood-integration/r23b_decision_bank.json`):

| Phase (`N` searched turns) | `V0_magpie_def` | `V1_magpie_v2` | `V2_blood_b250_b1000` | `V3_blood_b250_b2000` | `V4_blood_p2_eg4` (`bud=2048`) |
|---|---|---|---|---|---|
| **`Late 3..14` (`N=180`)** | `9,423 ms` (`1.00×`) | `8,360 ms` (`1.13×`), `0` flips | **`4,129 ms` (`2.28×`)**, `13` flips, `-9.22 ± 9.65 bps` | **`5,375 ms` (`1.75×`)**, `10` flips, `-8.73 ± 9.77 bps` | *(identical to V3)* |
| `Late 8..14` (`N=109`) | `9,527 ms` (`1.00×`) | `8,771 ms` (`1.09×`), `0` flips | `4,311 ms` (`2.21×`), `-2.69 ± 8.10 bps` | `5,773 ms` (`1.65×`), **`-0.63 ± 7.21 bps`** | — |
| `Late 3..7` (`N=71`) | `9,264 ms` (`1.00×`) | `7,730 ms` (`1.20×`), `0` flips | `3,850 ms` (`2.41×`), `-19.26 ± 20.97 bps` | `4,764 ms` (`1.95×`), `-21.18 ± 21.95 bps` | — |
| **`Bag == 1` (`N=16`)** | `2,722 ms` (`1.00×`) | `2,699 ms` (`1.01×`), `0` flips | — | `2,200 ms` (`1.24×`), `3` flips, **`-378 bps` (worst `-3542`)** | `951 ms` (`2.86×`), `9` flips, **`-722 bps` (worst `-3613`)** |
| **`Bag == 2` (`N=12`)** | `6,864 ms` (`1.00×`) | `7,020 ms` (`0.98×`), `+28.6 bps` | — | `5,545 ms` (`1.24×`), `-128.5 bps` (worst `-1420`) | `10,575 ms` (`0.65×`, p95 `47.4s`), **`+0.35 ± 53.2 bps`** |

### Mechanism Autopsy of the `Bag == 1` Regressions (`sd=470029, 470016, 470001, 470021, 470083`)

Cell-by-cell auditing against MAGPIE `256k` exact across `358` live `Bag == 1` root cells confirmed **`0` WDL contradictions, `0` board/rack mismatches, and `0` PEG bound contradictions**. The regressions were 100% caused by **deep `7v7` budget/exactness asymmetry on `Bag == 1` roots**:
1. **`V3` (`Blood 8k` vs. `MAGPIE 32k`):** `v1.5` runs MAGPIE at `32,000` movegens with `bag12_eg_no_trunc_fw = False` (retaining depth-2+ truncated alpha-beta moves even on cap), achieving `56.8%` exact on `bag1_root` (`100%` on `sd=470029`). Blood `8k` (4× lower movegen budget, `no_trunc` fallback) only solved `49.2%` (`69/78` on `470029`), falling back to neural rollout on the `p = 0.3535` blank world where neural hallucinated a draw on a losing move (`-3542 bps`). To match MAGPIE `32k`'s exactness on deep `7v7` `bag1_root`, Blood needs `32k` (`7.98 s`, `0.57×` slower).
2. **`V4` (`Blood PEG bud=2048` + `EG4`):** On `all_legal ≈ 48` deep `7v7` `Bag == 1` positions, `bud = 2048` only proved `43%–55%` of cells (vs. MAGPIE `32k`'s `93%–100%`), leaving high-weight Bayesian belief worlds (`p = 0.25–0.35`) to `EG4`, where single tactical misses flipped the argmax (`-3170 / -3613 bps`; and on `sd=470001`, 1 unproven world dropped the true winning emptying move below `PASS`, `-1083 bps`).
3. **Clean Architectural Resolution — `eg_backend = "blood_late"`:** Route `Late 3..14` (`bag_ref >= 3`, **`50.3%`** of full-game time, `87%` of all endgame time, where `late_eg_no_trunc_fw = True` and Blood wins `1.24×–5.31×`) to MIT Blood, while keeping MAGPIE `32k/256k` on `Bag 0..2` roots (only `7.6%` of full-game time, eliminating 100% of deep `7v7` `Bag == 1` regression risk). Keep `eg_backend = "blood"` and `blood_peg_bag12 = True` available as explicit opt-in modes for pure-MIT benchmarking and deep analysis.

---

## 5. Opus High-Effort Audit & Fixes (`90d6fd3`)

Before launching full-game H2H confirmation, Opus (`--model opus --effort high`) audited the full Rung 23 diff (`48d0dda..HEAD`) and caught 1 High + 4 Medium/Low issues, all fixed and verified before H2H:
1. **High (`search.py:3893`):** Added `need_move_idx=True` on the primary `bag == 0` root `_solve_eg` call so `eg_backend="blood"` + `eg_first_win=True` can never return dummy move index `0`.
2. **Medium (`tests/test_r17_speed.py:197`):** Updated `_Stub._solve_eg` after `_solve_eg` became an instance method (verified `5/5` pass).
3. **Medium (`search.py:1787`):** Changed `blood_late` dispatch from `stats_bag == 0` to **`bag_ref >= 3`** so `bag2_honest_1tile` and uncounted interval-BnB re-evals (`stats_bag=0, bag_ref ∈ {1,2}`) stay strictly on MAGPIE under `blood_late`.
4. **Medium (`search.py:400`):** Added explicit `ValueError` rejecting `blood_peg_bag12` combined with `bag12_interval_bnb` or `late_eg_dual_fb`.
5. **Low (`search.py`, `eg0_inner.py`, `blood_solver.py`):** Excluded `inner_exact_bag12` from `_overlap_eg_gpu` (avoiding concurrent `PoolTasks` calls), forwarded `blood_kwg_path`/`blood_lib_path` into `BatchedEG0InnerEvaluator`, validated finite non-negative `w_probs` in `blood_solver.py`, and clarified the `best_emp_wp` comment in `_solve_bag2_exact`.

*(Noted for future work from Opus's audit: `solve_peg_family_mt` currently passes `tier_bud - cell_spent` across cold-TT tiers; giving each tier its full `tier_bud` with separate spend tracking would remove ~25% tier-restart work when `blood_peg_bag12` is used.)*

---

## 6. R23D — Full-Game Paired VAL H2H Confirmation (`1,536` Games)

All runs executed via `scripts/eval_search_h2h.py` on 8×H100 (`workers = 16`, `search_threads = 8`, `peg_prefix_bag = 0`, `VAL_SEED = 100,000`, warm timing excluding each worker's Pair 0 cold `torch.compile` JIT):

| Run | Pairs / Games | Seed Offset | Paired WR ± 95% CI (`z`) | Paired Spread ± 95% CI (`z`) | Pair Outcomes (`2-0 / 1.5 / 1-1 / 0.5 / 0-2`) | Warm Sec / PG (`p50` / `p95`) | `p95` Move Latency | Full-Game Speedup |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **Smoke: `blood_late (250/3000)` + `blood_eg0 (bud=16, s23_only)`** | `32p / 64g` | `+375,000` | `51.56% ± 3.06%` (`+1.00`) | `-0.25 ± 4.81` (`-0.10`) | — | `+684 ms/move` vs `blood_late` | — | Slower (analysis mode) |
| **Confirm A: `blood_late (s1=250, s23=3000)` vs `v1.5`** | **`512p / 1,024g`** | `+380,000` | **`49.90% ± 0.64%` (`-0.30`)** | **`+0.25 ± 0.64` (`+0.77`)** | `5 / 0 / 501 / 0 / 6` | **`15.18 s`** (`13.71 / 33.01`) vs `18.18 s` (`15.97 / 40.99`) | **`6.36 s`** vs `9.07 s` (`1.43×`) | **`1.20×`** (`-3.00 s/g`) |
| **Confirm B: `blood_late (s1=250, s23=1000)` vs `v1.5`** | **`256p / 512g`** | `+381,000` | **`50.00% ± 1.12%` (`+0.00`)** | **`+0.62 ± 1.50` (`+0.81`)** | `4 / 1 / 246 / 1 / 4` | **`12.88 s`** (`11.84 / 24.38`) vs `18.51 s` (`16.67 / 38.96`) | **`4.69 s`** vs `9.12 s` (`1.95×`) | **`1.44×`** (`-5.63 s/g`) |

**Takeaway:**
- **`blood_late (s1=250, s23=3000)`** is the **exactness-matched, zero-compromise** production default (`49.90% ± 0.64%` WR, `+0.25 ± 0.64` spread, `1.20×` full-game / `1.43×` `p95` move speedup).
- **`blood_late (s1=250, s23=1000)`** sits cleanly on the fast end of the Pareto frontier, delivering **`1.44×` full-game speedup (`-5.63 s/player-game`, `1.95×` faster `p95` move latency, `~2.8×` faster `Late 3..14` `_solve_eg`)** while holding **`50.00% ± 1.12%` WR (`+0.62 ± 1.50` spread)** across 512 games!
- **`mode="blood_eg0"`** (`zeroberry/eg0_inner.py`) is the **deep-analysis / human-position mode**, solving live `ALLETEN` Ply 22 to `#1 GTO` (`ex.AEELLNT`) in **`26.88 s`** (`14.8×` faster than exact C) while keeping real-time default games uncluttered.
- **Verification:** `blood check` clean, `blood lint` `0` findings, `blood test` `6/6` pass, full `.venv/bin/pytest -q` clean (`150 passed, 1 skipped`).
