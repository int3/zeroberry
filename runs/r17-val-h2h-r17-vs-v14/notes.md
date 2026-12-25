# r17-val-h2h-r17-vs-v14 — Full-Game Paired VAL H2H (`R17_2k_eoc64` vs Frozen `v1.4`)

- **Hypothesis:** `R17_2k_eoc64` (`late_s1_eg_retry=False, late_s1_eg_movegen_budget=2000, late_eoc=True, eoc_prune_cands=True, late_eoc_chunk_worlds=64`) is strength-neutral vs. frozen `v1.4` search settings over full games (`peg_prefix_bag=0`) while preserving its Tier-2 speedup on top of Tier-1 exact fixes (`A1–A4`).
- **Setup:** `scripts/eval_search_h2h.py`, `VAL_SEED = 100_000`, `pair_offset = 150_000` (disjoint from all R17 profiling/decision banks), `512` pairs (`1,024` full games), `32` concurrent workers across 8×H100 (`nt=4` per worker). Both sides share the exact Tier-1 fixes (`A1–A4`) and frozen `v1.4` weights; only the 5 opt-in R17 Tier-2 flags differ.
- **Result (`eval.json`, `2,496s` wall = `5.55 GPU-h`):**
  - **Win rate:** **`50.10% ± 0.73%`** (`z = +0.26`) — dead-even, zero strength regression.
  - **Spread:** **`+0.17 ± 1.08 pts`** (`z = +0.31`), `bag0_mean_lead = -0.24`, `bag0_lead_frac = 49.71%`.
  - **Latency (32-way concurrent):** Agent A (`R17_2k_eoc64`) `870 ms p50 / 2,575 ms mean` vs. Agent B (`v1.4` + Tier-1) `913 ms p50 / 3,247 ms mean` (**extra `1.26×` full-game mean speedup** on top of Tier-1).
- **Verdict:** **PASSED.** Combined with the exact Tier-1 fixes (`A1–A4`), Rung 17 delivers `2.02×` interactive mean / `2.57×` `p95` / `3.76×` `Late 3..7` / `7.62×` Belief speedup with verified full-game paired parity (`50.10% ± 0.73%`). Keep Tier-2 flags opt-in (frozen `v1.4` manifest untouched) until deciding whether to bundle with Rung 18 in `v1.5`.
