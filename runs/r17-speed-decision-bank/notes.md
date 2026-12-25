# r17-speed-decision-bank — Rung 17 Late-Game Speed Ablations & Confirmation

- **Hypothesis:** After exact Tier-1 fixes (`A1–A4`: skip discarded `v5` DP draw, CUDA power-of-2 batch bucketing + `cudnn_sdp=False`, C single-thread TT reset, per-move exact `bag==0` EG memoization), weak Stage-1 EG screening (`late_s1_eg_retry=False, late_s1_eg_movegen_budget=2000`) plus telescoping cumulative-EOC candidate pruning (`late_eoc=True, eoc_prune_cands=True, late_eoc_chunk_worlds=64`) will cut `Late 3..14` latency by `~1.4–1.7×` on top of Tier-1 with zero WP regression.
- **Method:** Disjoint `VAL` paired CRN decision banks scored on `R_eval=512` fresh independent worlds at `4×` EG budget (`32,000` movegens + retry), `nt=2`:
  - Phase 1 isolated ablations (`report.json`): `128` games (`VAL_SEED + 120_000..120_127`), `272` searched `Late 3..14` moves.
  - Phase 2a unfixed combo (`combo_report.json`): `128` games, `233` moves — exposed two `Bag 8..14` bugs (`3W/13L, -13.24 bps/turn`): (1) Stage-1 overrides fired when `M <= 8` (`pool_s1_into_s2=True`), weakening 64 pooled decision worlds; (2) Stage-2.2 EOC with `ref_rank=3` early-stopped at 64 worlds, robbing Stage-2.3 of 96 pooled `#1 vs #2` worlds.
  - Phase 2b fixed disjoint confirmation (`fixed_combo_report.json`): `128` disjoint games (`VAL_SEED + 140_000..140_127`), `275` moves, gating Stage-1 overrides strictly to `s1_is_discarded_screen` and setting `stop_on_top1_only=True` on Stage 2.2.
- **Results (Phase 2b fixed confirmation, on top of Tier-1 exact `14.15s` mean at `nt=2`):**
  - `R17_2k_eoc64`: **`1.465×` faster** overall (`1.703×` `Bag 3..7`, `1.324×` `Bag 8..14`), `25/275` flips (`13W/10L`), **`ΔWP = +3.52 ± 11.11 bps/turn`** (`Bag 8..14` flipped from `-13.24` → **`+8.72 ± 13.58 bps/turn`, `7W/7L`, worst `-195 bps`**; across both disjoint `Bag 3..7` banks `n=208`: `10W/3L`).
  - `R17_4k_eoc64`: `1.359×` faster (`1.530×` `Bag 3..7`, `1.252×` `Bag 8..14`), `23/275` flips (`13W/9L`), `+4.90 ± 10.76 bps/turn`.
  - **Rejected:** `B3_all_noretry` (`Bag 3..7`: `3W/8L`, `-6.05 bps/turn`), `B5_bud4k` / `B7_combo_fast` (`Bag 8..14`: `-811 bps` blunder), `late_s1_eoc` `chunk=16` (`0.97×` slower in `Bag 8..14`).
- **Apples-to-apples 24-game profile (`r17_final_profile.json`, `VAL_SEED + 110_000..110_023`):**
  - `nt=8` interactive: overall mean `2,391ms → 1,182ms` (**`2.02×`**), `p50 723ms → 438ms` (**`1.65×`**), `p95 16.99s → 6.61s` (**`2.57×`**), `max 65.45s → 23.07s` (**`2.84×`**), `Belief 208.1ms → 27.3ms` (**`7.62×`**), `Late 3..7 14.99s → 3.99s` (**`3.76×`**, `p95 36.9s → 9.2s`), `Late 8..14 10.55s → 5.64s` (**`1.87×`**).
  - `nt=2` batch: overall mean `5,383ms → 3,237ms` (**`1.66×`**), `p95 45.27s → 21.57s` (**`2.10×`**), `Late 3..7 42.03s → 12.97s` (**`3.24×`**).
- **Verdict:** Promoted `R17_2k_eoc64` to full-game 512-pair VAL H2H vs. frozen `v1.4` (`r17-val-h2h-r17-vs-v14`).
