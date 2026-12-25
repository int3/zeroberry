# Rung 17 Report — Strength-Neutral Engine Speed Pass (`2.02×` Mean, `2.57×` p95, `3.76×` Late 3..7)

**Date:** 2026-12-25  
**Base Commit:** `a514f70` (`Zeroberry v1.4` frozen)  
**Goal:** Cut end-to-end move latency across Belief, Midgame, and Late-Game search without regressing playing strength or introducing ad-hoc heuristics.

---

## 1. Executive Summary

Profiling frozen `Zeroberry v1.4` across 24 VAL games (`VAL_SEED + 110_000..110_023`, 590 moves) revealed that latency was dominated by four exact engineering bottlenecks and two structural late-game search inefficiencies:

1. **Tier-1 Exact / Semantics-Preserving Fixes (`A1–A4`):**
   - **`A1` Skip discarded `v5` DP sampling (`zeroberry/models/belief.py`, `zeroberry/rack_infer.py`):** `ZeroPriorLaggedBMAPolicy` was running `sample_multiset_dp_numpy(1024)` (`188.7 ms`, 91% of total belief time!) only to discard the drawn racks whenever BMA succeeded. Skipping sampling unless BMA falls back cuts Belief from **`208.1 ms → 27.3 ms` (`7.62×` faster)**.
   - **`A2 + A2b` Fix PyTorch 2.11 / cuDNN 9.19 Inductor dynamic-shape stalls (`zeroberry/models/policy.py`, `zeroberry/models/afterstate.py`):** `cudnn_sdp=True` + shrinking `n_live` (`256→255→…→1`) caused `1.1–7.3 s` compile/kernel stalls per unique batch size (`late_gpu = 7.68 s/mv` in `Late 8..14`, `5.93 s/mv` in `Late 3..7`). Disabling `cudnn_sdp` on CUDA and adding a bit-exact power-of-2 batch-bucket wrapper `(1, 8, 16, 32, 64, 128, 256, 512, 1024)` around compiled CUDA forwards cut `late_gpu` **`6–7×`**, `Bag 1..2 s1_root` **`9.3×`**, and `Mid >= 15 cached_vleaf` **`7.4×`**.
   - **`A3` Single-thread TT reset (`csrc/magpie_rl.c`):** Added `mrl_tt_reset_single_thread(slot->tt)` to skip the unused 262k-entry ABDADA `tt->nproc` atomic loop when `threads=1, max_workers=0`.
   - **`A4` Per-move exact `bag==0` EG memoization (`zeroberry/search.py`):** Exact deduplication of identical `bag==0` states within and across stages of `choose_move` when `no_trunc_fw=True` and `eg_movegen_budget > 0` (`17,710` exact hits across 24 games; bit-exact verified on real C `VecGameEnv`).
2. **Tier-2 Principled Statistical Levers (Opt-in `SearchConfig` flags, default neutral):**
   - **Discarded Stage-1 screen budget (`late_s1_eg_retry=False, late_s1_eg_movegen_budget=2000`):** Offline trace analysis (`50` late moves) showed `88.5%` of first-try EG movegens and `82.1%` of retry movegens were spent on capped solves whose results were discarded (`no_trunc_fw=True`), while `budget=2000` retained `82.1%` of exact solves at `29.0%` cost. Strictly gated to `s1_is_discarded_screen` (`s1_will_run_s2 and (use_peg_v2_late or not s1_allow_late_as)`) so Stage 2/3 and pooled Stage-1 worlds keep full `8000` + `retry=True`.
   - **Late-game cumulative-EOC pruning (`late_eoc=True, eoc_prune_cands=True, late_eoc_chunk_worlds=64`):** Telescoping cumulative EOC pruning (`spent_eoc + sum(eoc_dropped) <= eoc_stop_eps`) with Kish-ESS weighted `rem_scale` and `stop_on_top1_only=True` on Stage 2.2 so Stage 2.2 never starves Stage 2.3 of pooled `#1 vs #2` worlds.
3. **Verification:**
   - **Disjoint Paired Late-Game Decision Bank (`runs/r17-speed-decision-bank/fixed_combo_report.json`):** `128` games (`275` searched `Late 3..14` moves, `R_eval=512` at `32k` EG budget): **`1.465×` faster** on top of Tier-1 (`1.703×` `Bag 3..7`, `1.324×` `Bag 8..14`), **`ΔWP = +3.52 ± 11.11 bps/turn`** (`13W/10L`).
   - **Apples-to-apples 24-game profile (`runs/r17-speed-decision-bank/r17_final_profile.json`):** Interactive `nt=8` mean `2,391 ms → 1,182 ms` (**`2.02×`**), `p50 723 ms → 438 ms` (**`1.65×`**), `p95 16.99 s → 6.61 s` (**`2.57×`**), `max 65.45 s → 23.07 s` (**`2.84×`**), `Late 3..7 14.99 s → 3.99 s` (**`3.76×`**).
   - **Full-Game Paired VAL H2H (`runs/r17-val-h2h-r17-vs-v14/eval.json`):** `512` pairs (`1,024` full games, `VAL_SEED = 100_000, pair_offset = 150_000, peg_prefix = 0`): **`50.10% ± 0.73%` (`z = +0.26`)**, spread **`+0.17 ± 1.08 pts` (`z = +0.31`)** — dead-even with zero strength regression.

---

## 2. Baseline vs. Final Speed Profile (Same 24 VAL Games)

Seed range: `VAL_SEED + 110_000..110_023` (24 full games; baseline `590` moves, final `608` moves).

### Interactive Mode (`search_threads = 8`)

| Phase / Metric | Frozen `v1.4` | Rung 17 (`A1–A4` + `R17_2k_eoc64`) | Speedup |
|---|---:|---:|---:|
| **Overall move mean (incl. Belief)** | `2,391 ms` | **`1,182 ms`** | **`2.02×`** |
| **Overall move p50** | `723 ms` | **`438 ms`** | **`1.65×`** |
| **Overall move p95** | `16.99 s` | **`6.61 s`** | **`2.57×`** |
| **Overall move max** | `65.45 s` | **`23.07 s`** | **`2.84×`** |
| **Belief inference (mean)** | `208.1 ms` | **`27.3 ms`** | **`7.62×`** |
| `Mid >= 15` search mean | `667.9 ms` | **`505.9 ms`** | **`1.32×`** |
| `Late 8..14` search mean | `10,554 ms` | **`5,639 ms`** | **`1.87×`** |
| `Late 8..14` `late_gpu` | `7,680 ms` | **`981 ms`** | **`7.83×`** |
| **`Late 3..7` search mean** | `14,989 ms` | **`3,989 ms`** | **`3.76×`** |
| **`Late 3..7` search p95** | `36.86 s` | **`9.23 s`** | **`3.99×`** |
| `Late 3..7` `late_gpu` | `5,927 ms` | **`541 ms`** | **`10.95×`** |
| `Bag 1..2` `s1_root` | `825 ms` | **`89 ms`** | **`9.30×`** |
| `Bag 0` search mean | `215.0 ms` | **`191.0 ms`** | `1.13×` |

### Batch-Eval Mode (`search_threads = 2`)

| Phase / Metric | Frozen `v1.4` | Rung 17 (`A1–A4` + `R17_2k_eoc64`) | Speedup |
|---|---:|---:|---:|
| **Overall move mean (incl. Belief)** | `5,383 ms` | **`3,237 ms`** | **`1.66×`** |
| **Overall move p50** | `1,006 ms` | **`718 ms`** | **`1.40×`** |
| **Overall move p95** | `45.27 s` | **`21.57 s`** | **`2.10×`** |
| **Overall move max** | `144.68 s` | **`72.52 s`** | **`2.00×`** |
| `Mid >= 15` search mean | `1,175 ms` | **`945 ms`** | **`1.24×`** |
| `Late 8..14` search mean | `22,560 ms` | **`17,728 ms`** | **`1.27×`** |
| **`Late 3..7` search mean** | `42,026 ms` | **`12,970 ms`** | **`3.24×`** |

Exact counters across the 24 games (`nt=8` / `nt=2`): `17,710` / `17,711` exact `bag==0` EG cache hits; `581,792` EOC worlds saved.

---

## 3. Tier-2 Ablations, Caught Bugs, and Disjoint Confirmation

All decision banks ran via `scripts/r17_speed_decision_bank.py` (`nt=2`), scoring every move flip on `R_eval=512` fresh independent worlds at `4×` EG budget (`32,000` movegens + retry).

### Phase 1: Isolated Ablations (`128` games, `272` searched `Late 3..14` moves, `VAL_SEED + 120_000..120_127`)

| Arm | `All 3..14` Speedup (vs T1) | `All 3..14` Flips (W/L) | `All 3..14` ΔWP (bps/turn) | `Bag 3..7` ΔWP (bps/turn) | `Bag 8..14` ΔWP (bps/turn) | Worst Flip | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `B1_eoc_prune` | `1.042×` | `14 (6W/7L)` | `+0.95 ± 2.61` | `-1.86 ± 2.35` | `+2.71 ± 3.96` | `-137` | Refine chunking |
| `B2_s1_noretry` | `1.187×` | `11 (7W/4L)` | `+0.79 ± 3.83` | `+0.47 ± 0.91` | `+0.99 ± 6.23` | `-371` | **Keep** |
| `B3_all_noretry` | `1.383×` | `30 (16W/13L)` | `+0.79 ± 6.83` | `-6.05 ± 9.56` (`3W/8L`) | `+5.09 ± 9.32` | `-371` | **Reject** (hurts Stage 2/3) |
| `B4_s1_bud4k` | `1.176×` | `5 (3W/2L)` | `+0.04 ± 1.78` | `-0.84 ± 4.38` | `+0.58 ± 0.94` | `-137` | **Keep** (test `2k` too) |
| `B5_bud4k` | `1.409×` | `19 (7W/11L)` | `-1.33 ± 9.49` | `+10.32 ± 16.02` | `-8.65 ± 11.64` | **`-811`** | **Reject** (Stage 2/3 blunder) |
| `B7_combo_fast` | `1.813×` | `42 (18W/23L)` | `-1.18 ± 11.26` | `+0.74 ± 18.67` | `-2.39 ± 14.13` | **`-811`** | **Reject** |

**Key lesson:** Never weaken Stage 2/3 EG solves (`late_eg_movegen_budget=8000`, `late_eg_retry=True`). Only discarded Stage-1 screening can safely use a lighter EG budget.

### Phase 2a → 2b: Caught `Bag 8..14` Interaction Bugs & Disjoint Confirmation

On Combo Bank #1 (`combo_report.json`, `233` moves), combining Stage-1 light EG + `late_eoc` with `chunk=64` was strong in `Bag 3..7` (`C3`: `1.742×`, `4W/0L`, `+6.38 bps/turn`) but regressed in `Bag 8..14` (`3W/13L`, `-13.24` / `-9.25 bps/turn`). Root-cause diagnosis revealed two exact bugs:

1. **Unintended Stage-1 pooling weakening:** When `M <= 8` in `Bag 8..14`, `pool_s1_into_s2=True` directly pooled Stage-1's 64 worlds into Stage 2. Applying `late_s1_eg_*` there degraded 64 of the final decision worlds. **Fix:** gate `late_s1_eg_*` strictly to `s1_is_discarded_screen = s1_will_run_s2 and (use_peg_v2_late or not s1_allow_late_as)`.
2. **Stage-2.2 EOC starving Stage-2.3:** With `ref_rank=3`, Stage 2.2 stopped at `64` worlds as soon as `#3` separated from `#4`, robbing Stage 2.3 of `96` pooled worlds needed to separate `#1` vs `#2`. **Fix:** pass `stop_on_top1_only=True` in Stage 2.2 so EOC only early-stops when `#1` alone clears `eoc_stop_eps` over every other move.

Re-testing on a fresh disjoint Confirmation Bank (`fixed_combo_report.json`, `128` games, `275` moves, `VAL_SEED + 140_000..140_127`):

| Arm | `All 3..14` Speedup | `Bag 3..7` Speedup | `Bag 8..14` Speedup | `All 3..14` ΔWP (bps/turn) | `Bag 8..14` ΔWP (bps/turn) | `Bag 8..14` Worst |
|---|---:|---:|---:|---:|---:|---:|
| `R17_4k_eoc64` | `1.359×` | `1.530×` | `1.252×` | `+4.90 ± 10.76` (`13W/9L`) | `+8.72 ± 13.58` (`7W/7L`) | `-195.3` |
| **`R17_2k_eoc64`** | **`1.465×`** | **`1.703×`** | **`1.324×`** | **`+3.52 ± 11.11` (`13W/10L`)** | **`+8.72 ± 13.58` (`7W/7L`)** | **`-195.3`** |

Across both disjoint `Bag 3..7` banks (`n = 208` moves), `R17_2k_eoc64` went `10W/3L`.

---

## 4. Code Audit, Unit Tests, and Full-Game Paired VAL H2H

- **Opus high-effort spot-check:** Zero critical bugs; all 6 medium + relevant minor findings resolved (`n1_cur = wp_r1.shape[1]` adaptive halving in Stage 1, `s1_will_run_s2` guard, `w_rem_sum <= 0` clean stop in Kish-ESS `rem_scale`, `_move_eg_cache` `any_trunc_chunk`/`ply0_trunc_move_chunk` guard, accurate `_last_eoc_eval_worlds` accounting, `np.nan` / tier `0` for pruned Stage-1 rows).
- **Unit tests (`tests/test_r17_speed.py`, `tests/test_rack_infer.py`):** `14/14` passed covering CUDA batch bucketing, weighted `rem_scale` identity, telescoping EOC pruning + incumbent preservation, `stop_on_top1_only`, and bit-exact real-C `_move_eg_cache` parity.
- **Full-Game Paired VAL H2H (`runs/r17-val-h2h-r17-vs-v14/eval.json`):**
  - `512` pairs (`1,024` full games), `VAL_SEED = 100_000`, `pair_offset = 150_000`, `peg_prefix = 0`, `32` concurrent workers across 8×H100 (`nt=4`).
  - **Win rate:** **`50.10% ± 0.73%` (`z = +0.26`)**
  - **Spread:** **`+0.17 ± 1.08 pts` (`z = +0.31`)**, `bag0_mean_lead = -0.24`
  - **Mean move time (both sides with Tier-1 `A1–A4`):** `2,575 ms` (`R17_2k_eoc64`) vs. `3,247 ms` (`v1.4` + Tier-1) — an extra **`1.26×`** full-game speedup on top of Tier-1.

---

## 5. Ship Status & Frozen Manifest Policy

- Tier-1 exact fixes (`A1–A4`) are active by default everywhere (`belief.py`, `rack_infer.py`, `policy.py`, `afterstate.py`, `magpie_rl.c`, `search.py`).
- Tier-2 statistical levers (`search_late_s1_eg_retry`, `search_late_s1_eg_movegen_budget`, `search_late_eoc`, `search_eoc_prune_cands`, `search_late_eoc_chunk_worlds`) are wired cleanly through `SearchConfig`, `eval_search_h2h.py`, `eval_vs_macondo.py`, `serve_zeroberry_custom_bot.py`, and `web_server.py`, defaulting to neutral `v1.4` values so the published `v1.4` manifest stays frozen until a new release (`v1.5`) is cut.
