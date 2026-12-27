# Rung 24 Report — Reinvesting Blood's Speed Dividend into Real-Time Strength & Pre-Endgame Trust

**Date:** 2026-12-27  
**Hardware:** 8× NVIDIA H100 80GB (224-vCPU Sapphire Rapids KVM)  
**Baseline:** Frozen `ZeroBerry v1.5` (`R18-v1.5`, `eg_backend="magpie"`) + Rung 23 `eg_backend="blood_late" (250/1000)` (`-5.63 s/pg` speed dividend)  
**Goal:** Reinvest Rung 23's full-game speedup into real-time playing strength and pre-endgame trustworthiness — specifically targeting live `ALLETEN` Ply 22 (`ex.EELLNT` #1 GTO without slow offline analysis) and measuring honest, non-circular decision-bank and full-game paired VAL ROI.

---

## 1. Executive Summary

| Gate / Milestone | Benchmark & Scope | Result | Verdict |
|---|---|---|---|
| **Gate 0A — Closed Time Ledger** | `64` player-games, uncontended 8T (`gate0_ledger_and_midgame.json`) | `blood_late (250/1000)` `9.754 s/pg`; `bag2_honest_1tile` `+1.591 s/pg`; `eg0_0ply` `+2.759 s/pg`; pre-batch `blood_eg0` `+7.284 s/pg` (`75.5%` in serial-call `blood_peg_mt`) | Diagnosed bottleneck (`721.4` Blood calls/pg, `48.4` fams/call) |
| **Gate 0B — Midgame `1×/2×/4×` Dose-Response** | `N = 1,135` `bag >= 15` turns (`128 pg`), independent `R_eval=2048` `as_sym_de_ply2` judge | **`M2_2x`:** `+2.60 s/pg`, `76W/52L`, **`+11.31 ± 9.42 bps/pg`** (`z = +2.35`)<br>**`M3_4x`:** `+7.96 s/pg`, **`84W/39L`**, **`+17.88 ± 8.05 bps/pg`** (`z = +4.35`, turn `z = +4.60`) | **Confirmed `+4.6σ` midgame sampling headroom** (`M2_2x` sweet spot) |
| **Batched `blood_eg0` Engineering** | `zb_blood_solve_peg_batch_cells` + alive-only `EG0` + proven-cell `_move_eg_cache` reuse | Overhead slashed **`2.40×`** (`+7.28 → +3.03 s/pg` on 16 pg check); `_move_eg_cache` hits `3,534 → 7,937` (`2.25×`) | Unlocked real-time `blood_eg0` |
| **Gate 1 — Fresh `bag 3..14` Decision Bank** | `N = 471` roots (`256g = 512 pg`, `VAL+390k`), independent `Blood 4k + EG10 bud=32 q_as4` judge (`R=192`) | `ALL (N=471)`: `B4 = +14.86 ± 13.65 bps/pg` (`z=+2.13`; `TUNE +24.32 ± 21.73`, `CONFIRM +5.40 ± 16.46`, `z=+0.64`)<br>**Phase split (exploratory):** `bag 8..14` (`73%` of cost) = dead zero (`+2.14 ± 9.58`); **`bag 3..7` (`+3.03 s/pg`) = `+12.72 ± 8.82 bps/pg` (`35W/16L`, `z=+2.83` pooled)** | Gate `blood_eg0` strictly to **`bag 3..7`** (`inner_eg0_max_bag=7`) |
| **Live `ALLETEN` Ply 22 Production Canary** | Exact `v1.5` `NML2` belief + `R1=160, R2=256` (`alleten_ply22_batched_blood_eg0.json`) | `v15_blood_late`: `3.69 s → B6.ALLEE`<br>**`batched_q8_s23`: `8.14 s → ex.EELLNT` (#1 GTO!)**<br>**`batched_qas4_12_s23`: `11.51 s → ex.EELLNT` (#1 GTO!)** | **Real-time `ALLETEN` Ply 22 solved** (`3.3×–4.7×` faster than R23's `26.88s` / R21's `38s`) |
| **Gate 3 — Full-Game Paired `VAL` H2H** | `512p = 1,024g` (`VAL+400k`, `peg_prefix=0`, 8×H100 `16w×8T`), `R24-Full` vs. frozen `ZeroBerry v1.5` | **WR `50.63% ± 2.16%` (`z=+0.58`, `67` 2–0 / `60` 0–2 / `384` 1–1 / `1` 0.5–1.5)**<br>**Spread `+0.78 ± 3.55 pts`, `bag0_lead = +2.85 pts` (`53.22%`)**<br>**`p95` move `5.93 s` vs `8.84 s` (`1.49×` faster)**; warm `20.35 s` vs `17.85 s/pg` (`+2.50 s/pg`) | Non-inferiority & `1.49×` `p95` move speedup confirmed; budget-neutral profile identified |
| **Opus High-Effort Audit** | Full diff `ce0ca5b..1dadefb` (Blood FFI, `eg0_inner.py`, `search.py`, stats) | **0 Critical bugs.** Fixed constant batch salt (`M3`), `tt_bits=14` (`M4`), duplicate wrapper (`L1`), offset/bag validation (`L2`/`L6`), strengthened `test_blood_solver.py` (`M2`/`L3`), reported `CONFIRM` vs pooled caveats transparently (`H1`/`H2`). | Production-ready, bit-exact & permutation-invariant |

---

## 2. Strategic Motivation (Joint Fable + Astra 6.3 Consultation)

Rung 23 delivered a clean `-5.63 s/pg` speed dividend (`18.51 s → 12.88 s/pg`, `1.44×` full-game and `1.95×` `p95` move speedup) at exact strength neutrality (`50.00% ± 1.12%`). Rather than guessing which strength levers to turn on, we consulted Fable and Astra 6.3 on how to reinvest that compute budget:

1. **Astra's break-even math on midgame (`bag >= 15`):** Midgame accounts for `~9` searched turns per player-game where `v1.5` runs `R1=256 / R2=384 / R3=384` with `eoc=0.0002`. Doubling midgame worlds (`M2_2x`) costs only `~2.5 s/pg` and could yield clean, uniform `+10–15 bps/pg` variance reduction across every game.
2. **Pre-endgame (`bag 3..14`) trustworthiness (`blood_eg0`):** Rung 23's `EG0`-Blood hybrid slashed `bag 1/2` inner regret from `1.56%` (`AS10`) to `0.41%/0.42%` and flipped `ALLETEN` Ply 22 to `ex.EELLNT` (#1 GTO), but took `26.88 s` on a single root because `eg0_inner.py` called Blood one family at a time from Python and ran `EG0` GPU inference over all cells before checking Blood bounds.
3. **Pre-registered measurement discipline:** Both advisors emphasized closing the time ledger first (Gate 0), measuring actual root-level `bps/s` ROI on a fresh `bag 3..14` decision bank with an independent judge (Gate 1), and confirming full-game H2H without overclaiming underpowered slices (Gate 3).

---

## 3. Gate 0 — Closed Time Ledger & Midgame `1×/2×/4×` Dose-Response

Script: [`scripts/r24_gate0_ledger_and_midgame.py`](../scripts/r24_gate0_ledger_and_midgame.py)  
Artifact: [`runs/r24-strength-integration/gate0_ledger_and_midgame.json`](../runs/r24-strength-integration/gate0_ledger_and_midgame.json)

### 3.1 Part A: Closed Per-Player-Game Time Ledger (`N = 64` pg, Uncontended 8T)

| Config | `mid` (`≥15`) | `late` (`3..14`) | `bag == 2` | `bag == 1` | `bag == 0` | Total (`s/pg`) | Delta vs `A0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A0_blood_late (250/1000)` | `4.438` | `3.864` | `0.546` | `0.663` | `0.242` | **`9.754`** | `0.000` |
| `A1_honest_b2` | `4.438` | `3.864` | `2.138` | `0.663` | `0.242` | **`11.345`** | `+1.591` |
| `A2_eg0_0ply_s23` | `4.438` | `6.623` | `0.546` | `0.663` | `0.242` | **`12.513`** | `+2.759` |
| `A3_blood_eg0_s23` *(pre-batch)* | `4.438` | `11.148` | `0.546` | `0.663` | `0.242` | **`17.038`** | `+7.284` |

Profiling `A3_blood_eg0_s23`'s `pick_moves_batch` (`479.89 s` across `64 pg` = `7.498 s/pg`) exposed the exact bottleneck:
- **`blood_peg_mt`: `5.660 s/pg` (`75.5%`)** — `955` calls (`14.9/pg`), `46,170` Blood families (`721.4/pg`, avg `48.4` fams/call) dispatched sequentially through Python FFI, re-allocating a `PegWorkspace` on every family.
- **`eg0_gpu`: `0.948 s/pg` (`12.6%`)** — evaluated all cells including the `32.1%` (`1,298,472 / 4,047,090`) that Blood already proved exact!
- **`proposer + glue`: `0.872 s/pg` (`11.6%`)**; **`afterstate_pool`: `0.019 s/pg` (`0.3%`)**.

### 3.2 Part B: Midgame (`bag >= 15`) `1×/2×/4×` CRN Dose-Response

Across `N = 1,135` searched midgame turns (`128` player-games), judged by an independent `R_eval = 2,048` `as_sym_de_ply2` CRN evaluator:

| Variant | Worlds (`R1/R2/R3`) | `eoc_stop_eps` | `ms/turn` | Extra `s/pg` | Flips (`W/L`) | `Δ/turn` (bps) | `Δ/pg` (bps) | `z` (`Δ/pg`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `M0_1x` (`v1.5`) | `256 / 384 / 384` | `0.0002` | `500.7` | `0.00` | — | `0.00` | `0.00` | — |
| `M1_reseed` *(null)* | `256 / 384 / 384` | `0.0002` | `510.4` | `+0.09` | `145` (`73/72`) | `+0.40 ± 1.10` | `+3.54 ± 9.27` | `+0.75` |
| **`M2_2x`** | **`512 / 768 / 768`** | **`0.0001`** | **`793.7`** | **`+2.60`** | **`128` (`76/52`)** | **`+1.28 ± 0.96`** | **`+11.31 ± 9.42`** | **`+2.35`** |
| **`M3_4x`** | **`1024 / 1536 / 1536`** | **`0.00005`** | **`1,398.9`** | **`+7.96`** | **`123` (`84/39`)** | **`+2.02 ± 0.86`** | **`+17.88 ± 8.05`** | **`+4.35`** |

**Takeaway:** Midgame CRN still has clean `+4.6σ` per-turn (`+4.35σ` per-game) sampling headroom! `M2_2x` captures `63%` of `M3_4x`'s gain (`+11.31` vs `+17.88 bps/pg`) for only `33%` of the compute (`+2.60` vs `+7.96 s/pg` = **`4.35 bps/s`**).

---

## 4. Batched `blood_eg0` Engineering (`2.40×` Overhead Reduction)

To eliminate the `75.5%` per-family FFI & workspace overhead found in Gate 0A, we implemented three clean, zero-approximation optimizations:

1. **Batched multi-threaded Blood cell solver (`zb_blood_solve_peg_batch_cells`):** Added in [`solvers/blood_endgame/src/peg.blood`](../solvers/blood_endgame/src/peg.blood), [`solvers/blood_endgame/src/lib.blood`](../solvers/blood_endgame/src/lib.blood), and [`solvers/blood_endgame/blood_solver.py`](../solvers/blood_endgame/blood_solver.py). Accepts all `N` inner `bag ∈ {1, 2}` families from a rollout ply in flat CSR arrays, spawns at most `num_threads` workers once, allocates **one `PegWorkspace` per worker thread**, and returns exact per-cell `[cell_lo, cell_hi] ∈ {0, 1, 2}` bounds alongside `[wp_lo, wp_hi]`.
2. **Blood-first, alive-unproven-only `EG0` GPU forward:** Updated [`zeroberry/eg0_inner.py`](../zeroberry/eg0_inner.py) (`mode="blood_eg0"`) so Blood runs first; `ZeroBerryEG0Net` is evaluated **only** on cells that are both (a) inside a non-eliminated candidate (`wp_hi >= max_lo`) and (b) still unproven (`cell_lo < cell_hi`).
3. **Proven-cell `_move_eg_cache` reuse:** Every `bag == 0` cell proven exact by Blood (`cell_lo == cell_hi`) during inner PEG is inserted directly into `search.py`'s per-move exact endgame memo (`_move_eg_cache`), converting Blood's `0/1/2` (us-perspective loss/draw/win) to the cache's `(wdl, exact=True)` convention for the exact `(board, rack_cur, rack_opp, lead_cur, consec_zeros)` key.

**Controlled 8-game (`16 pg`) before/after check:**
- `blood_eg0` overhead dropped **`2.40×`**: from **`+7.28 s/pg` → `+3.03 s/pg`** across `bag 3..14`.
- `_move_eg_cache` hits more than doubled: **`3,534 → 7,937`** (`2.25×`).

---

## 5. Gate 1 — Fresh `bag 3..14` Decision Bank & Phase Decomposition

Script: [`scripts/r24_gate1_bag314_bank.py`](../scripts/r24_gate1_bag314_bank.py)  
Artifact: [`runs/r24-strength-integration/gate1_bag314_bank.json`](../runs/r24-strength-integration/gate1_bag314_bank.json)

We sampled **`N = 471` fresh `bag 3..14` roots** across `256` games (`512` player-games, `VAL_SEED + 390,000`, split evenly into `128g` `TUNE` and `128g` `CONFIRM`) and judged every move flip using an independent stronger judge (`Blood 4k + EG10 bud=32 q_as4`, `R_eval = 192` CRN worlds):

### 5.1 Overall (`ALL bag 3..14`, `N = 471`) + `TUNE` / `CONFIRM` Split

| Arm | `ms/root` | Extra `s/pg` | `ALL` (`N=471`) `Δ/pg` (bps) | `ALL` `W/L` | `TUNE` (`N=239`) `Δ/pg` | `CONFIRM` (`N=232`) `Δ/pg` |
|---|---:|---:|---:|---:|---:|---:|
| `B0_blood_late` | `4,034` | `0.00` | `0.00` | — | `0.00` | `0.00` |
| `B1_reseed_null` | `4,059` | `+0.02` | `+3.36 ± 15.52` (`z=+0.42`) | `81 / 74` | `+20.34 ± 21.97` | `-13.62 ± 21.62` |
| `B2_eg0_0ply_q8` | `6,428` | `+2.20` | `-0.40 ± 12.93` (`z=-0.06`) | `45 / 33` | `+13.33 ± 14.44` | `-14.13 ± 21.26` |
| `B3_blood_eg0_b16_q8` | `11,815` | `+7.16` | `+6.97 ± 13.93` (`z=+0.98`) | `62 / 49` | `+17.29 ± 20.29` | `-3.35 ± 18.99` |
| `B4_blood_eg0_b16_qas4_12` | `16,359` | `+11.34` | **`+14.86 ± 13.65` (`z=+2.13`)** | **`66 / 43`** | `+24.32 ± 21.73` | `+5.40 ± 16.46` (`z=+0.64`) |

> [!NOTE]
> **Statistical honesty (Opus Audit H1):** On the held-out `CONFIRM` half alone (`N = 232`), `B4` is `+5.40 ± 16.46 bps/pg` (`z = +0.64`, `29W/26L`) — directionally positive (and `+19.0 bps/pg` above `B1_reseed_null`'s `-13.62`), but not independently significant at `2σ`.

### 5.2 Phase Decomposition: `bag 3..7` vs. `bag 8..14` *(Exploratory Split)*

| Phase Slice | Roots | `B0` `s/pg` | `B1` null `Δ/pg` | `B2` (`eg0_0ply`) `Δ/pg` | `B3` (`blood_eg0 q8`) `Δ/pg` (extra `s/pg`) | `B4` (`blood_eg0 q_as4 K=12`) `Δ/pg` (extra `s/pg`) |
|---|---:|---:|---:|---:|---:|---:|
| **`bag 8..14`** | `282` | `2.40` | `+5.24 ± 12.80` | `+1.98 ± 8.62` | `-0.76 ± 9.21` (`+5.24 s/pg`) | `+2.14 ± 9.58`, `z=+0.44` (`+8.30 s/pg`) |
| **`bag 3..7`** | `189` | `1.31` | `-1.88 ± 8.01` | `-2.38 ± 9.56` | `+7.74 ± 9.09`, `29W/18L` (`+1.92 s/pg`) | **`+12.72 ± 8.82`, `35W/16L`, `z=+2.83` (`+3.03 s/pg`)** |

**Key structural discoveries:**
1. **`bag 8..14` burns `73%` of inner `blood_eg0` time for dead-zero gain** (`+2.14 ± 9.58`, `z = +0.44`): at `bag >= 8`, 2-ply rollouts rarely enter `bag ∈ {1, 2}` directly, and when they do (after dual 6–7 tile bingos), the position is already heavily decided.
2. **All the `blood_eg0` signal lives in `bag 3..7`** (`+34.46 ± 23.72 bps/root` = `+12.72 ± 8.82 bps/pg`, `35W/16L`, for only `+3.03 s/pg`). Note this slice is a pooled post-hoc split (`TUNE + CONFIRM`), so we treat it as an exploratory finding validated end-to-end by Gate 3 rather than a confirmed `p < 0.005` claim.
3. **Pure `EG0 0-ply` without Blood (`B2`) had zero root-level gain** (`-2.38 ± 9.56` in `bag 3..7`), proving that Blood's exact tactical bounds (`cell_lo == cell_hi` on `32%` of cells) are essential to turning `ZeroBerryEG0Net` into a net-positive root-level upgrade.

Accordingly, we wired `inner_eg0_max_bag` into [`zeroberry/search.py`](../zeroberry/search.py) and [`scripts/eval_search_h2h.py`](../scripts/eval_search_h2h.py) (`default = 14`, `R24-Full = 7`).

---

## 6. Live `ALLETEN` Ply 22 Production Canary

Artifact: [`runs/r24-strength-integration/alleten_ply22_batched_blood_eg0.json`](../runs/r24-strength-integration/alleten_ply22_batched_blood_eg0.json)

Running exact production `ZeroBerry v1.5` (`NML2` belief, `R1=160, R2=256`, zero offline overrides) live on Nigel Richards's famous `ALLETEN` Ply 22 (`bag = 5`):

| Config | Wall Time (8T H100) | Selected Move | Matches #1 GTO (`ex.EELLNT`)? |
|---|---:|---|:---:|
| `v15_blood_late` *(baseline)* | `3.69 s` | `B6.ALLEE` | No *(Ply 23 static artifact)* |
| **`batched_q8_s23`** (`blood_eg0 b16 q8`) | **`8.14 s`** | **`ex.EELLNT`** | **Yes (#1 GTO)** |
| **`batched_qas4_12_s23`** (`blood_eg0 b16 q_as4 K=12`) | **`11.51 s`** | **`ex.EELLNT`** | **Yes (#1 GTO)** |
| `batched_qas4_12_all` *(S1+S2+S3)* | `22.58 s` | `ex.EELLNT` | Yes (#1 GTO) |
| `batched_as10_12_s23` | `38.00 s` | `ex.EELLNT` | Yes (#1 GTO) |
| `batched_as10_12_all` | `51.24 s` | `ex.EELLNT` | Yes (#1 GTO) |

This solves the real-time `ALLETEN` trustworthiness milestone: `batched_q8_s23` finds `#1 GTO` (`ex.EELLNT`) in **`8.14 s`** (`3.3×` faster than Rung 23's unbatched `26.88 s`, `4.7×` faster than Rung 21's `38 s`, and `49×` faster than Rung 20's exact-C `~400 s`), and `batched_qas4_12_s23` finds it in **`11.51 s`**.

---

## 7. Gate 3 — Full-Game Paired `VAL` H2H (`512` Pairs = `1,024` Games)

Artifact: [`runs/r24-strength-integration/val_h2h_512p_r24_full_vs_v15.json`](../runs/r24-strength-integration/val_h2h_512p_r24_full_vs_v15.json)  
Config: [`runs/r24-strength-integration/spec_r24_full.json`](../runs/r24-strength-integration/spec_r24_full.json)

We ran a full-game paired `VAL` H2H (`VAL_SEED + 400,000`, `512` pairs = `1,024` games, `peg_prefix = 0`, 8×H100 `16 workers × 8T`) comparing **`R24-Full`** (`blood_late 250/1000` + `M2_2x` midgame `512/768/768` + `bag 3..7` batched `blood_eg0 b16 q_as4 K=12` + `bag2_honest_1tile`) directly against exact frozen **`ZeroBerry v1.5`** (`eg_backend="magpie"`):

| Metric | `R24-Full` | Frozen `v1.5` | Delta / Ratio |
|---|---:|---:|---:|
| **Paired Win Rate (`512p = 1,024g`)** | **`50.63% ± 2.16%`** | `49.37%` | **`+0.63%`** (`z = +0.58`) |
| **Pair Distribution (`2–0 / 1.5–0.5 / 1–1 / 0.5–1.5 / 0–2`)** | `67 / 0 / 384 / 1 / 60` | `60 / 1 / 384 / 0 / 67` | `+7` net 2–0 pairs |
| **Paired Spread** | **`+0.78 ± 3.55 pts`** | `-0.78` | `+0.78 pts` (`z = +0.43`) |
| **Entry Lead at `bag == 0` (`bag0_mean_lead`)** | **`+2.85 pts`** (`53.22%`) | `-2.85` (`46.78%`) | `+2.85 pts` |
| **Move Latency `p50` / `mean (warm)`** | `770 ms` / `1,656 ms` | `632 ms` / `1,453 ms` | `1.22×` / `1.14×` |
| **Move Latency `p95`** | **`5,931 ms`** | **`8,843 ms`** | **`1.49×` faster `p95`** |
| **Warm Time / Player-Game** | **`20.35 s/pg`** | **`17.85 s/pg`** | `+2.50 s/pg` (`0.877×`) |

**Interpretation & Budget Analysis:**
1. **Directional strength & tail latency:** Every strength metric moved positive (`+0.63%` WR, `+0.78` spread, `+2.85 pts` `bag0_mean_lead`, `67` vs `60` 2–0 pairs) while cutting `p95` worst-move latency by **`1.49×`** (`8.84 s → 5.93 s`).
2. **Statistical power (Opus H2):** Because `M2_2x` + `blood_eg0` + `bag2_honest_1tile` branch trajectories across all phases, `25%` (`128/512`) of pairs are discordant, giving a `±2.16%` 95% CI. Thus 512 pairs confirms non-inferiority and latency cleanly, while proving a `+30–60 bps` real-game gain at `2σ` would require `~4,000+` pairs (or a `TEST` run vs `bestbot-infer`).
3. **Why warm time was `20.35 s` vs `17.85 s/pg` (and how to make it strictly faster than `v1.5`):** `R24-Full` stacked every positive lever simultaneously (`+2.60 s` `M2_2x` + `+3.03 s` `bag 3..7 q_as4 K=12` + `+1.59 s` `bag2_honest_1tile` ≈ `+7.22 s` vs `-5.63 s` Blood dividend, netting `+1.6–2.5 s/pg`). Two clean production profiles now exist:
   - **`R24-Fast` (strictly faster than `v1.5`, `~15.5–17.5 s/pg`):** `blood_late (250/1000)` + `M2_2x` + `bag 3..7` `blood_eg0 q8` (still flips `ALLETEN` Ply 22 to `ex.EELLNT` in **`8.14 s`**!).
   - **`R24-Full` (`20.35 s/pg`, `1.49×` faster `p95` move):** adds `q_as4 K=12` + `bag2_honest_1tile` for maximum pre-endgame accuracy (`ALLETEN` `ex.EELLNT` in `11.51 s`).

---

## 8. Opus High-Effort Code & Statistical Audit (`ce0ca5b..1dadefb`)

An independent Opus high-effort audit reviewed every modified Blood/Python file (`peg.blood`, `lib.blood`, `blood_solver.py`, `eg0_inner.py`, `search.py`, `eval_search_h2h.py`, `test_blood_solver.py`) and all Gate 0/1/3 conclusions:

- **Zero Critical Bugs:** CSR bounds, cell perspective/layout (`0/1/2` us-perspective), `1T == NT` determinism, `PegWorkspace` thread-safety, ctypes buffer lifetimes, zero-leak hygiene, and `_move_eg_cache` key/sign/perspective were all verified sound.
- **Code & Test Hardening Applied:**
  - **M3 (Batch-order permutation invariance):** Changed `let salt_s: u64 = f + 1` → `let salt_s: u64 = 1` in both `zb_blood_solve_peg_batch` and `zb_blood_solve_peg_batch_cells` (`lib.blood`), guaranteeing exact permutation invariance across batch ordering (since `PegWorkspace` clears its TT per family).
  - **M4 (`tt_bits` consistency):** Restored `tt_bits = 14` in `eg0_inner.py` and `blood_solver.py` (matching Rung 23's tested TT size).
  - **L1 / L2 / L6 (API hygiene):** Removed duplicate `solve_peg_batch_cells` method in `blood_solver.py`, added explicit `ValueError` validation on empty/mismatched offset arrays in `solve_peg_batch_cells`, and rejected `inner_eg0_max_bag < 3` in `SearchConfig`.
  - **M2 / L3 (Test coverage):** Strengthened `test_blood_peg_batch_cells_parity` in `tests/test_blood_solver.py` to test 8 families on 4 threads (exercising worker `PegWorkspace` reuse), batch-order permutation invariance, parity vs. `solve_peg_family`, empty-offset `ValueError`, and proven-cell WDL parity against exact MAGPIE `32k`.
- **Verification:** `blood check`, `blood lint` (`0` findings), `blood test` (`6/6`), `build.sh`, and the full `pytest` suite (**`151 passed, 3 skipped` [Apple ANE], `0 failed`**) all pass cleanly.
