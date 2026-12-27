# Rung 24 — Real-Time Strength Reinvestment & Pre-Endgame Trust

- **Hypothesis:** Reinvesting Rung 23's `-5.63 s/pg` MIT Blood speed dividend into midgame CRN depth (`M2_2x`), batched `blood_eg0` inner solving (`zb_blood_solve_peg_batch_cells` + alive-only `EG0` + proven-cell `_move_eg_cache` reuse) gated to `bag 3..7`, and `bag2_honest_1tile` improves real-time strength and solves live `ALLETEN` Ply 22 (`ex.EELLNT`) at real-time speed.
- **Key Results:**
  - **Gate 0A (Ledger, `64 pg`, 8T):** `blood_late` `9.754 s/pg`, `bag2_honest_1tile` `+1.591 s/pg`, `eg0_0ply` `+2.759 s/pg`, pre-batch `blood_eg0` `+7.284 s/pg` (`75.5%` in serial-call `blood_peg_mt`).
  - **Gate 0B (Midgame `1×/2×/4×`, `1,135` turns / `128 pg`, `R=2048` judge):** Clean `+4.6σ` headroom: `M2_2x` (`+2.60 s/pg`) **`+11.31 ± 9.42 bps/pg`** (`76W/52L`, `z=+2.35`); `M3_4x` (`+7.96 s/pg`) **`+17.88 ± 8.05 bps/pg`** (`84W/39L`, `z=+4.35`).
  - **Batched `blood_eg0`:** Cut overhead `2.40×` (`+7.28 → +3.03 s/pg`) and doubled `_move_eg_cache` hits (`3,534 → 7,937`).
  - **Gate 1 (`N = 471` `bag 3..14` roots, `256g`, `Blood 4k + EG10 bud=32 q_as4` judge):** `ALL` `B4 = +14.86 ± 13.65 bps/pg` (`z=+2.13`; `TUNE +24.32`, `CONFIRM +5.40 ± 16.46`). Exploratory phase split: `bag 8..14` (`73%` cost) = dead zero (`+2.14 ± 9.58`); **`bag 3..7` (`+3.03 s/pg`) = `+12.72 ± 8.82 bps/pg` (`35W/16L`, `z=+2.83` pooled)**. Pure `eg0_0ply` = `-2.38 ± 9.56`.
  - **Live `ALLETEN` Ply 22 (exact `v1.5` `NML2`):** `v15_blood_late` `3.69s → B6.ALLEE`; **`batched_q8_s23` `8.14s → ex.EELLNT`** (#1 GTO); **`batched_qas4_12_s23` `11.51s → ex.EELLNT`** (#1 GTO).
  - **Gate 3 (`512p = 1,024g` full-game VAL H2H vs frozen `v1.5`, `offset 400k`):** **`50.63% ± 2.16%` (`z=+0.58`, `67` 2–0 / `60` 0–2 / `384` 1–1), Spread `+0.78 ± 3.55`, `bag0_lead +2.85`**, **`1.49×` faster `p95` move (`5.93s` vs `8.84s`)**, warm `20.35s` vs `17.85s/pg` (`+2.50s/pg`).
- **Audit:** Opus high-effort audit found 0 Critical bugs; applied constant batch salt (`M3`), `tt_bits=14` (`M4`), API validation (`L1`/`L2`/`L6`), and strengthened `test_blood_solver.py` (`M2`/`L3`).
- **Full Report:** `notes/rung24-report.md`
