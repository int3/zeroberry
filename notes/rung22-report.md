# Rung 22 Report: Clean-Sheet MIT Blood Endgame & Pre-Endgame Solver

**Date:** 2026-12-27 | **Hardware:** 8× NVIDIA H100 80GB node (224-vCPU Sapphire Rapids KVM host) | **Language/Toolchain:** Blood `v0.0.24` (`x86-64-v3`, zero `std.Unsafe`, zero heap allocs in hot loop)

---

## Executive Summary

Following the joint Fable + Astra 6.3 clean-sheet design ([blood-solver-architecture.md](blood-solver-architecture.md)), Rung 22 built an independent, MIT-licensed Scrabble endgame (`bag == 0`) and multi-world pre-endgame (`bag ∈ {1, 2}`) solver in **Blood `v0.0.24`** (`solvers/blood_endgame/`) designed around Zeroberry's actual workload rather than porting MAGPIE's single-position exact-spread search stack.

**Headline Results (Same-Session Batched Benchmarks, 100.00% Parity, Opus High-Effort Audited):**
1. **Phase 0 Telemetry (256 Unfiltered Zeroberry `bag == 0` Roots + 200 `bag ∈ {1, 2}` Families):**
   - Blood `v0` wall-time split was **97.65% movegen**: `49.32%` `compute_cross_sets` + `48.33%` GADDAG walk (`1.61%` sort, `0.50%` TT, `0.25%` apply/undo).
   - **Line-state recurrence** across plies was **`90.50%`** (`2,104,901 / 2,325,810` line evaluations).
   - **Sibling-world move sharing** across post-move boards was **`4.71×`** on `bag == 1` (`avg W = 6.7`) and **`12.13×`** on `bag == 2` (`avg W = 27.3`).
2. **Phase 1 — Threshold-Native WDL Kernel (`prove_ge`) Strictly Dominates MAGPIE (`mrl_vec_solve_endgame_v2` & Default) on Both 1T and 16T (256 Real Zeroberry `bag == 0` Roots, Same-Session Single-Batch C Calls, 3 Repeats):**
   - **`~57.5%` exact:** Blood `bud=50` (`57.8%`) **`189.4 ms` 1T / `15.6 ms` 16T** vs MAGPIE `v2_fast` `bud=500` (`57.4%`) `641.1 ms` / `49.0 ms` (**`3.38×` / `3.14×` faster**) and MAGPIE `default` `1,299.3 ms` / `102.0 ms` (**`6.86×` / `6.54×` faster**).
   - **`~65–68%` exact:** Blood `bud=500` (`67.6%`) **`960.9 ms` 1T / `70.9 ms` 16T** vs MAGPIE `v2_fast` `bud=2000` (`65.2%`) `1,464.1 ms` / `110.7 ms` (**`1.52×` / `1.56×` faster + `+2.4%` exact**).
   - **`~72%` exact:** Blood `bud=2000` (`72.7%`) **`2,439.7 ms` 1T / `245.5 ms` 16T** vs MAGPIE `v2_fast` `bud=8000` (`71.5%`) `3,662.9 ms` / `256.1 ms` (**`1.50×` / `1.04×` faster + `+1.2%` exact**).
   - **`77.0%` exact:** Blood `bud=8000` (`77.0%`, `lc=1`) **`5,661.9 ms` 1T / `529.0 ms` 16T** vs MAGPIE `v2_fast` `bud=32000` (`77.0%`) `9,893.8 ms` / `695.3 ms` (**`1.75×` / `1.31×` faster**).
   - **Exact Spread via MTD(f):** `183/183` exact spreads in **`8.42 ms` (8T) / `41.19 ms` (1T)** (`5,404` total movegens vs `~126k` in Blood `v0` — **`23.3×` tree reduction**), with verified optimal `best_move` (`score(bm) - V(child) == V(root)`).
3. **Phase 2 — Shared-Board Multi-World PEG Solver (`u64`-Masked Superset Movegen + Sibling Refutation + Exact `[L_a, U_a]` Star-Minimax Elimination):**
   - **100 `bag == 1` families (`5,472` cells):** At matched `~20%` certified exact argmax, Blood `bud=64` (`19.0%` certified, `2,034` exact cells) took **`6.70 s` 1T / `468.4 ms` 16T (`4.68 ms/fam`, `14.31×` 16-core scaling)** vs MAGPIE `v2` + BnB `bud=2000` (`20.0%` certified, `1,909–1,976` exact cells) at `46.26 s` 1T / `11.53 s` 16T (**`6.90×` faster 1T / `24.6×` faster 16T**, `33×` fewer movegens). Blood `bud=1024` hit **`29.0%` certified exact argmax** in `3.52 s` 16T (`3.27×` faster than MAGPIE `bud=2000`).
   - **100 `bag == 2` families (`21,128` cells):**
     - **All 100 families (including 2-blank outlier `fam=52`):** Blood `bud=64` 1T took **`44.35 s`** (`7,342` exact cells, `1,843` sibling refutations) vs MAGPIE `bud=500` 1T `131.37 s` (`5,313` exact cells) — **`2.96×` faster 1T**. At 16T, Blood `bud=1024` took **`25.62 s`** (`9.0%` certified exact argmax, `0.78%` regret, `9,781` exact cells) vs MAGPIE `bud=2000` `36.14 s` (`6.0%` certified, `1.01%` regret, `7,863` exact cells) — **`1.41×` faster + `1.5×` more exact proofs**.
     - **Outlier-separated (99 non-2-blank families, 16T):** Single 2-blank `fam=52` (`??ABHNU`) alone took `16.0 s` on 1 core (accounting for 82% of 16T `bud=64` wall time). On the remaining 99 `bag == 2` families, Blood `bud=64` took **`2.93 s` (`29.6 ms/fam`)** vs MAGPIE `bud=500` `15.60 s` (**`5.33×` faster + `+40%` more exact cells**); Blood `bud=256` took **`5.34 s` (`54.0 ms/fam`)** vs MAGPIE `bud=2000` `31.51 s` (**`5.90×` faster**); Blood `bud=1024` took **`15.33 s` (`9.09%` certified)** vs MAGPIE `bud=2000` `31.51 s` (`6.06%` certified, **`2.06×` faster**).
4. **Verification, Packaging & Opus Audit:**
   - **100.00% Parity across all 5 gates:** `250/250` movegen (`273,525` moves), `256 × ≤50` incremental cross-sets + 128-bit line hashes, `183/183` MTD(f) spreads, `100%` WDL parity & `0` unsound bounds on `256` `bag == 0` roots (plus MAGPIE `bud=2M` verifying extra Blood-exact roots `[53, 103]`), `400/400` boards (`6,650` worlds) `u64` superset 1-to-1 movegen parity, and `0` unsound candidates across `200` `bag ∈ {1, 2}` families.
   - Zero `std.Unsafe`, `ok: check`, `ok: 0 lint findings`, `6/6` Blood release tests (including `@budget(max_heap_allocs: 0)` and multi-ply lazy cross-sets sync/pop), clean Python wrapper [blood_solver.py](../solvers/blood_endgame/blood_solver.py) + [test_blood_solver.py](../tests/test_blood_solver.py), and all 5 Opus high-effort audit must-fixes resolved.

---

## 1. Phase 0: Frozen Workload Trace & Telemetry

Frozen trace saved to `artifacts/tmp/r22_zb_trace.json.gz` (summary in [phase0_profile.json](../runs/r22-blood-solver/phase0_profile.json)):
- **`bag0_roots` (256 unfiltered real Zeroberry `bag == 0` positions):** harvested from disjoint `Q11` self-play (`seed >= 50_000_000`) — `128` immediate `bag == 0` entry turns + `128` mid/late endgame turns, retaining real `cur_lead` (`|lead|` p50 `23.0`, p95 `99.5`), blanks (`55/256`), and zero MAGPIE time-cap filtering.
- **`b1_families` (100) & `b2_families` (100):** top-`K=8` `AS10` bag-emptying candidates from untouched `r21_val_confirm_bank.jsonl.gz` with exact unordered worlds (`W ∈ [5, 8]` for `b1`, `W ∈ [12, 36]` for `b2`) and `w_probs`.

### Blood `v0` Time Split & Recurrence (`256 bag0_roots`, `bud=500`, 1T)

| Component | Time (µs) | Share | Notes |
|---|---:|---:|---|
| `compute_cross_sets` | `1,722,646` | **`49.32%`** | Full 450-square recompute on every movegen |
| `generate_line` (GADDAG) | `1,688,060` | **`48.33%`** | Full 30-line walk (`avg_moves_per_mg = 24`) |
| `sort_moves_desc` | `56,126` | `1.61%` | Quicksort + insertion sort |
| TT lookup/store + Zobrist | `17,463` | `0.50%` | — |
| `apply_move` + `unapply_move` | `8,601` | `0.25%` | — |
| **Line-state recurrence** | `2,104,901 / 2,325,810` | **`90.50%`** | Exact `(dir, line, side, tiles, csets, cscores)` hit rate |

### Sibling-World Overlap (30 `b1` + 30 `b2` Families)

| Family | Avg Worlds `W` | Per-World Moves | Unique Moves | Sharing Factor | Unanimous Loss | Unanimous Win | Mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bag == 1` | `6.7` | `191,546` | `40,710` | **`4.71×`** | `39.6%` | `40.4%` | `20.0%` |
| `bag == 2` | `27.3` | `959,579` | `79,091` | **`12.13×`** | `42.1%` | `27.1%` | `30.8%` |

---

## 2. Phase 1 Architecture & Same-Session Pareto Results

### Implemented Components (`solvers/blood_endgame/src/`)
- **`cross_sets.blood`:** Incremental cross-set & cross-score updates + 128-bit per-line fingerprints (`compute_single_h/v`, `cs_apply_move`, `cs_unapply_move`) with fixed undo stacks (`CS_UNDO_CAP = 4096`).
- **`line_cache.blood`:** Per-root Line Play-Table Cache (`4096` slots, `65536`-move pool, generation-salted O(1) reset) with branchless 2-word SWAR nibble rack containment: `(((cur | 0x8888_8888_8888_8888) - req) & 0x8888_8888_8888_8888) == 0x8888_8888_8888_8888`. Lazy allocation (0 bytes when disabled); skips root-rack insertion when `root_rack` holds a blank or `cur_cnt < 2` (unablated structural guardrails — zero effect on exactness).
- **`kwg.blood` & `movegen.blood`:** `O(1)` sorted-KWG separator lookup (`kwg_sep_arc`), early-exit `kwg_find_word`, `rem` bitmask early termination in sibling loops, Case 1 DAWG forward left-prefix walk (`tiles[a-1] != 0`), and Case 2 GADDAG right-occupied-word suffix walk (`tiles[a-1] == 0 && tiles[a+1] != 0`, cutting 2-blank `fam=52` raw movegen from `19.38 ms → 11.90 ms` and full `b1` PEG wall time nearly in half).
- **`wdl_solver.blood`:**
  - Score-invariant threshold-proof primitive `prove_ge(pos, theta, budget) -> ProofBounds { lo, hi }` maintaining the ironclad invariant `lo <= V(pos) <= hi` across terminals, 6th-pass shortcuts, budget caps, truncation, and ply limits.
  - Lead-independent 32-byte 2-bound TT (`TT2Entry`: `key, lo, hi, gen, packed_witness`) with monotone min/max bound merging and witness preservation (only overwrites witness when `lo` improves).
  - TT-witness-first + 2 per-ply sibling-refutation killer witnesses strictly verified against the live board & DAWG (`decode_and_verify_witness`), skipping movegen on cut nodes.
  - **Lazy cross-set materialization (`cs_ensure_synced` / `cs_lazy_pop`):** defers `cs_apply_move` via a `CsSyncFrame` stack until a node actually invokes movegen (avoiding cross-set updates on the ~97% of nodes resolved via TT/killer cutoffs, more than doubling search speed).
  - `classify_wdl_pos` (1 win probe at `1 - lead`, 2nd draw probe at `-lead` only when fail-soft bounds leave draw undecided) and `solve_spread_mtdf_pos` (MTD(f) over the same `prove_ge` primitive, tracking the last proven fail-high move as `best_move`).

### Same-Session Apples-to-Apples Pareto Frontier (`256 bag0_roots`, 1 Batched C Call, Median of 3 Repeats)

*(Full JSON in [phase1_bench.json](../runs/r22-blood-solver/phase1_bench.json). Note: Blood and MAGPIE count movegens differently due to Blood's pre-movegen witness/killer cutoffs, so **Exact-Proof % vs Wall-Clock ms** is the only fair apples-to-apples metric.)*

| Exact-Proof Tier | MAGPIE `default` (1T / 16T) | MAGPIE `v2_fast` (1T / 16T) | Blood Phase 1 (1T / 16T) | Blood vs `v2_fast` | Blood vs `default` |
|---|---|---|---|---|---|
| **`57.4% → 57.8%`** | `1,299.3 / 102.0 ms` (`57.4%`) | `641.1 / 49.0 ms` (`57.4%`) | **`189.4 / 15.6 ms`** (`bud=50 nolc`, `57.8%`) | **`3.38× / 3.14×`** | **`6.86× / 6.54×`** |
| **`65.2% → 67.6%`** | `1,964.8 / 151.8 ms` (`65.2%`) | `1,464.1 / 110.7 ms` (`65.2%`) | **`960.9 / 70.9 ms`** (`bud=500`, `67.6%`) | **`1.52× / 1.56×`** (`+2.4%` ex) | **`2.04× / 2.14×`** |
| **`71.5% → 72.7%`** | `3,842.9 / 276.4 ms` (`71.5%`) | `3,662.9 / 256.1 ms` (`71.5%`) | **`2,439.7 / 245.5 ms`** (`bud=2000 lc`, `72.7%`) | **`1.50× / 1.04×`** (`+1.2%` ex) | **`1.58× / 1.13×`** |
| **`77.0% → 77.0%`** | `— / 671.6 ms` (`77.7%`) | `9,893.8 / 695.3 ms` (`77.0%`) | **`5,661.9 / 529.0 ms`** (`bud=8000 lc`, `77.0%`) | **`1.75× / 1.31×`** | `— / 1.27×` |

- **Line-cache ablation (`lc=1` vs `lc=0`):** Neutral/slightly slower (`+7%`) at `bud=50` due to root line-hash setup, then wins cleanly on deeper searches: **`1.06×`** at `bud=2000` (`2,440` vs `2,592 ms`) and **`1.15×`** at `bud=8000` (`5,662` vs `6,524 ms`).
- **Extra roots Blood proved exact at `bud=8000` where MAGPIE `bud=256k` hadn't finished (`[8, 53, 68, 103]`):** Tested against MAGPIE `bud=2,000,000` — roots `53` and `103` proved exact in MAGPIE and matched Blood (`wdl=0`, `100%` match); roots `8` and `68` still hadn't finished in MAGPIE at `2M` movegens (best guess `wdl=0` agreed with Blood).

---

## 3. Phase 2 Architecture & Head-to-Head Results

### Implemented Components (`solvers/blood_endgame/src/peg.blood`, `lib.blood`)
- **`u64`-Masked Superset Movegen (`generate_superset_moves`):** Builds `has_count[27][8] -> u64` over all `W ≤ 36` unordered worlds and performs ONE GADDAG + DAWG traversal per candidate post-move board, emitting sorted `SharedMove { m, legal_worlds: u64 }`. Verified `100.000%` 1-to-1 move-order & content parity across `400/400` boards (`6,650` worlds).
- **Zero ply-0 movegen + Sibling-World Refutation Sharing (`refuters[ci][0..4]`):** Ply-0 opponent moves come straight from `SharedMove` masked by `1u64 << w`, testing sibling refutation witnesses first (`320–397` hits on `b1`, `1,843–2,835` hits on `b2`).
- **Exact `[L_a, U_a]` Star-Minimax Elimination & Root-Group TT:** Progressive unablated budget tiers `[16, 64, 256, 1024, max_cell_budget]` share ONE `tt_gen` and ONE `family_salt` across all candidates and worlds of a family; includes a 0-movegen going-out sweep (guarded by `consec < 6`), 3-valued partial-bound updates, exact recomputation to prevent FP drift, explicit `fallback_cands` counter on `shared_pool` overflow, and longest-first public-metadata batch scheduling (`(max_blk << 16) + nw * nc`).
  - *Note on unablated structural parameters:* The tier schedule `[16, 64, 256, 1024]`, midpoint argmax tie-break for uncertified families (which affects uncertified regret only, never certified argmax), and batch priority key are clean structural defaults that were not individually ablated.

### Head-to-Head vs MAGPIE `v2` + Star-Minimax BnB (`100 b1` + `100 b2`, Full JSON in [phase2_bench.json](../runs/r22-blood-solver/phase2_bench.json))

| Suite | Engine | 1T Wall | 16T Wall (`ms/fam`) | 16T Scaling | Cert Exact Argmax | Exact Cells | Mean Regret |
|---|---|---:|---:|---:|---:|---:|---:|
| **`100 b1`** (`5,472` cells) | MAGPIE `v2` + BnB `bud=500` | `23,955 ms` | `5,825 ms` (`58.3`) | `4.11×` | `9.0%` | `1,529` | `1.000%` |
| **`100 b1`** (`5,472` cells) | MAGPIE `v2` + BnB `bud=2000` | `46,256 ms` | `11,527 ms` (`115.3`) | `4.01×` | `20.0%` | `1,976` | `0.375%` |
| **`100 b1`** (`5,472` cells) | **Blood Phase 2 `bud=64`** | **`6,705 ms`** | **`468.4 ms` (`4.68`)** | **`14.31×`** | **`19.0%`** | **`2,034`** | `0.500%` |
| **`100 b1`** (`5,472` cells) | **Blood Phase 2 `bud=256`** | `17,074 ms` | **`1,249.7 ms` (`12.50`)** | `13.66×` | **`21.0%`** | **`2,174`** | `0.625%` |
| **`100 b1`** (`5,472` cells) | **Blood Phase 2 `bud=1024`** | `45,664 ms` | **`3,521.2 ms` (`35.21`)** | `12.97×` | **`29.0%`** | **`2,484`** | `0.500%` |
| **`100 b2`** (`21,128` cells, all) | MAGPIE `v2` + BnB `bud=500` | `131,368 ms` | `20,101 ms` (`201.0`) | `6.54×` | `0.0%` | `5,317` | `1.292%` |
| **`100 b2`** (`21,128` cells, all) | MAGPIE `v2` + BnB `bud=2000` | — | `36,142 ms` (`361.4`) | — | `6.0%` | `7,863` | `1.014%` |
| **`100 b2`** (`21,128` cells, all) | **Blood Phase 2 `bud=64`** | **`44,354 ms`** | **`16,012 ms` (`160.1`)** | `2.77×` *(fam52 tail)* | `1.0%` | **`7,342`** | `1.458%` |
| **`100 b2`** (`21,128` cells, all) | **Blood Phase 2 `bud=1024`** | — | **`25,616 ms` (`256.2`)** | — | **`9.0%`** | **`9,781`** | **`0.778%`** |
| **`99 b2`** *(excl. 2-blk `fam52`)* | MAGPIE `v2` + BnB `bud=500` | — | `15,605 ms` (`157.6`) | — | `0.0%` | `5,184` | `1.305%` |
| **`99 b2`** *(excl. 2-blk `fam52`)* | MAGPIE `v2` + BnB `bud=2000` | — | `31,508 ms` (`318.3`) | — | `6.06%` | `7,723` | `1.024%` |
| **`99 b2`** *(excl. 2-blk `fam52`)* | **Blood Phase 2 `bud=64`** | — | **`2,929 ms` (`29.6`)** | — | `1.01%` | **`7,245`** | — |
| **`99 b2`** *(excl. 2-blk `fam52`)* | **Blood Phase 2 `bud=256`** | — | **`5,341 ms` (`54.0`)** | — | `2.02%` | **`8,101`** | — |
| **`99 b2`** *(excl. 2-blk `fam52`)* | **Blood Phase 2 `bud=1024`** | — | **`15,327 ms` (`154.8`)** | — | **`9.09%`** | **`9,646`** | — |

### Parallel Scaling Diagnosis
1. **Why Blood jumped from `10.6×` → `14.3×` on `b1` (16T):** Arrival-order work-stealing suffered from late heavy-tailed blank families (`p50=88 ms`, `max=775 ms`). Sorting families longest-first by public metadata (`(max_blk << 16) + nw * nc`) pushed `b1` 16-core scaling to **`14.31×` (`89.4%` efficiency)**.
2. **Why `b2` 16T hit a `16.0 s` floor on all 100 families:** Single family `fam=52` (`??ABHNU`, both blanks kept in our 5-tile leave across all 8 candidates × 29 worlds) took `16.0 s` on one core because all 232 cells ran serially inside one worker. Excluding that 1 family, the other 99 `b2` families finish in **`2.93 s` (`29.6 ms/fam`)** at `bud=64` (`5.33×` faster than MAGPIE `bud=500`). For single-family latency on rare 2-blank roots, parallelizing across candidates/worlds within a single family (nested work-stealing) is a clean future Phase 3 extension.

---

## 4. Opus High-Effort Audit & Fixes Landed

An adversarial Opus high-effort audit (3 agents inspecting every `.blood` file, Python wrapper, tests, and JSONs) verified **zero bound-soundness bugs, zero search-logic bugs, and clean MIT provenance**, and surfaced 5 concrete must-fix items — all fixed and verified before finalizing:
1. **MTD(f) `best_move` & TT witness overwrite:** Fixed `tt_store_merge` to only overwrite an existing valid witness when `lo` improves, and tracked the last proven fail-high move in `solve_spread_mtdf_pos` (with a warm-TT fallback probe if MTD(f) converged via fail-lows). Added `score(best_move) - V(child) == V(root)` assertion in `tests/test_blood_solver.py`.
2. **Same-session batched benchmark parity vs MAGPIE:** Replaced Phase 0's 256-call 1T MAGPIE loop with same-session, single-batched-C-call, 3-repeat timings for BOTH MAGPIE `v2_fast` and MAGPIE `default`, compared strictly on the Exact-Proof % vs Wall-Clock ms Pareto curve, and verified Blood's extra exact roots vs MAGPIE `bud=2M`.
3. **Strict C-ABI input validation & KWG sort check:** Added full slice-length, monotonicity, rack-count (`≤ 7`), board-tile (`≤ 26`), `bag_size ∈ {1, 2}`, world-tile subset, and `consec_zeros >= 6` guards in `lib.blood`/`peg.blood`, plus one-time KWG sorted-sibling validation in `BloodEndgameSolver.__init__`.
4. **Test coverage gaps:** Added multi-ply lazy cross-set sync/pop unit test in `lib.blood`, C-ABI invalid-input tests, move-set parity vs MAGPIE, `n_exact >= 6` non-vacuity guard, all-candidate superset movegen checks, strict exact PEG equality checks, and a 64-candidate `shared_pool` overflow test in `tests/test_blood_solver.py`.
5. **Visible `fallback_cands` counter:** Replaced `_pad3` in `PegFamilyResult` (preserving exact 56-byte C-ABI layout) with `fallback_cands: u32` exposed through `BloodEndgameSolver`.

---

## 5. Next Frontier (Phase 3)
- Wire `ZeroberryEG0Net` priors into Phase 2 cell scheduling + selective exact verification + interval-censored label generation for the `361`-bin `Δ` head, gated strictly at matched wall-clock latency against Rung 21's `eg4`/`eg10` 1-ply baselines.
- Optional within-family parallelism for rare 2-blank single-root analysis (`fam=52`-style positions) and wiring Blood as an opt-in MIT drop-in endgame/PEG backend inside `zeroberry/search.py`.
