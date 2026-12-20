# Phase 2 — Stage 0 Diagnostic & Causal Localization Summary

**Scope:** Strictly `TRAIN` + `VAL` (`VAL_SEED = 100_000`); `TEST_SEED = 42` completely untouched.  
**Artifacts:** `stage0a_noise_and_ladder.json`, `stage0b_prize_sizing.json`, `stage0c_paired_patching.json`, `stage0d_full_h24_decomp.json`, `stage0_localization_summary.png`.

![Stage 0 Localization Summary](stage0_localization_summary.png)

## Key Stage 0 Findings

1. **H0 (Neural Noise) is dead — virtually 100% of the unexplained residual is real shared computation:**
   - Across 3 independent `v1.0` checkpoints (`AS-a`, `AS-b`, `AS-c`) on exact-score VAL Slice A (`n = 21,711`): single-checkpoint reliability is **`98.6%`** on total `y`, **`97.9%`** on `r_16` (`a` vs `b/c` mean `R² = 0.9843`), **`97.5%`** on `r_129`, and **`93.0%–96.5%`** even on Chunk 2 (`y_beyond_opp`, the residual *after* subtracting all 129 primitives + `opp_reply`!).
2. **H2 (Banned 225-Square Coordinate Table) is negligible:**
   - Adding a 450-dim `(row, col)` placed/exposed-square table over the 129 primitives adds only `+2.5%` `R²` (`0.4474 → 0.4723`) and `+0.1%` once `opp_reply` is included (`0.7834 → 0.7844`).
3. **Stage 0B + 0D Shock — Slice A (same-tile placement) is `< 0.5–0.8 pp` of the `+8.27 pp` prize; `~90%+` lives in DIFFERENT-TILE / DIFFERENT-LEAVE decisions:**
   - **Stage 0B (`VAL_SEED = 100k`, 2,000p = 4,000g):** Fixing the tile multiset to HastyBot's #1 move and letting `ZeroBerry AS-a+TTA` pick the optimal placement yields only **`49.86% ± 1.06% (+0.45 pts)`** (`zb_same_leave_pm2`: `49.51% ± 1.01%, +0.81 pts`; positive control unrestricted top-16 on the exact same harness: `57.80% ± 3.65%, +14.44 pts`).
   - **Stage 0D (20,000 VAL midgame H24 positions, 6,374 `ZB != Cyborg-16` disagreements):**
     - **`38.4%`** of remaining WP regret: **`unexplained_diff_leave_board`** (`n = 2,120`, `mean ΔWP = +1.23 pp`, `mean ΔSp = +2.30 pts` — different kept leaves, NOT exchange, NOT `Δopp ≥ 3pt`, NOT static `L_zb ≥ 2pt`, NOT variance!)
     - **`30.4%`** of remaining WP regret: **`opp_reply_driven (≥ 3pt)`** (`n = 1,142`, `mean ΔWP = +1.81 pp`, `mean ΔSp = +3.59 pts`)
     - **`10.3%`** of remaining WP regret: **`pure_wp_variance`** (`n = 1,567`, sacrificing `-4.94 pts` spread for `+0.45 pp` WP)
     - **`9.1%`** `same_leave_placement`, **`6.3%`** `exchange_vs_place`, **`5.5%`** `static_leave_lzb`.
4. **Stage 0C — Razor-Sharp 2-Phase Circuit & Layer-6 Phase Transition Inside `ZeroBerry-AS`:**
   - **Input channels (`VAL`, `n = 1,024`, exact transpose replication):** `91.2%` of total `y` (`92.2%` large-flip reversal) enters via lexical cross-sets (`base_cs`: `+0.803`, `playable_cs`: `+0.179` on `y` but **`+0.374`** on Chunk 2 `y_beyond_opp`); board tile identity itself is only `+0.058`.
   - **Layers 0 → 5 (Spatial-Lexical Routing into the 27 Tile Tokens):** On exact-score Slice A, initial `cls_tok` and `tile_tok` diffs are literally `0.000000`. Cross-set changes enter via `~12` `changed_cs_empty` squares (`L0–L1: 0.77` on `y`, `0.97` on `y_beyond_opp`), propagate across `same_rowcol_other` (`0.14–0.17`) and **nonlocal `remote_other` squares (`0.17–0.26`, 5× matched random!)** in `L2–L5`, and route directly into the **27 `tile_tokens`** (`0.000` at L0 → `0.341` on `y` / `0.496` on `y_beyond_opp` at L5).
   - **Sharp Phase Transition at Layer 6:** Every board square collapses to `~0.00` (`0.000–0.028`), while **`ro_leave_pool` (the leave-weighted average of the 27 contextualized tile tokens!) carries `71.2%` of Chunk 2 (`y_beyond_opp`) vs. only `25.3%` of Chunk 1 (`q_opp`)**!
   - **Low-Rank Upstream Representation (passes Fable's Go/No-Go gate!):** At `L5` (before L6 compression), `k = 8` PCA dims of `Δleave_pool` already explain `0.589` out of `0.724` (`81%` of full linear); at `L7/L9`, **just `k = 4` PCA dims of `Δleave_pool`** explain **`0.697` out of `0.806` (`86.5%` of full linear)** of `y_beyond_opp` out-of-sample on VAL!

## Go / No-Go Verdict for Stage 1 & Stage 2

**CLEAR GO — WITH A HUGE STRATEGIC PIVOT!**
- **Do NOT waste Stage 1/2 purely on Slice A (`< 0.8 pp` prize).**
- Instead, focus directly on the **exact mechanism Stage 0C + 0D just pinpointed**:
  1. **The 27 Contextualized Tile Tokens (`tile_out[l]` at Layers 5–7, `leave_pool = Σ_{l ∈ leave} tile_out[l]`):** They compute **dynamic, board-conditioned per-letter values** (driven by cross-sets + nonlocal board geometry!) that carry **`71%` of the beyond-1-ply signal** in `4–8` low-rank dimensions AND directly govern the **`38.4%` `unexplained_diff_leave_board` prize**!
  2. **Stage 1 (Fast Lexical Oracle + Direct Inspection of `tile_out[l]` & `unexplained_diff_leave_board`):**
     - **(1A) Direct inspection of `tile_out[l]` (`L5` & `L7`) + TopK sparse bottleneck on `leave_pool` & `cls` (`L5–L6`)** trained on BOTH exact-score Slice A AND the `unexplained_diff_leave_board` H24 flips! Because `tile_out` is indexed by **exact letter `A..Z, ?`**, we can literally inspect *which board geometries make `ZeroBerry` re-price `S`, `?`, `E`, `Q`, `V`, `J/X/Z`, vowels, or consonants differently from `KLV2`*, AND patch individual `tile_out[l]` tokens causally!
     - **(1B) MAGPIE Legal-Reply Oracle Ladder** on `unexplained_diff_leave_board` + `opp_reply_driven` pairs (1-tile, 2-tile, 3+-tile parallel/through/bingo replies + **own-leave follow-up move-gen!**) so we immediately separate "amortized 1–2-ply move generation" from genuinely compact **alien** board×leave or multi-turn principles!
