# Rung 23 — Production MIT Blood Endgame & PEG Integration

- **Hypothesis:** Swapping `Zeroberry v1.5`'s `Late 3..14` first-win `bag == 0` endgame solves (`50.3%` of full-game wall time) to the clean-sheet MIT Blood solver (`eg_backend="blood_late"`), adding deterministic within-family parallel PEG (`zb_blood_solve_peg_family_mt`), and pairing Blood PEG with frozen `ZeroberryEG0Net` (`mode="blood_eg0"`) delivers a strength-neutral full-game speedup and faster deep-analysis pre-endgame solving.
- **Key Results:**
  - **R23A Census & Replay (`32g / 2,148` leaves, `0` contradictions):** `_solve_eg` is `58.0%` of game time (`50.3%` in `Late 3..14`, `2.2%` `Bag 1`, `3.5%` `Bag 2`, `1.9%` `Bag 0`). Blood beats MAGPIE on `late_s1` (`b250`: `44.5%` vs `41.6%`, `5.31×`) and `late_s23` (`b1000`: `3.14×`; `b3000`: `59.2%` vs `58.8%`, `1.24×`), while MAGPIE `32k/256k` wins deep `7v7` `Bag == 1` (`56.8%` in `4.56 s` vs Blood `32k` `7.98 s`) and `Bag == 0` exact spread.
  - **Within-Family Parallel PEG:** Bit-exact `1T == 16T`; `fam=52` 2-blank outlier `16.0 s → 1.08 s` (`14.79×` @ 16T, `bud=64`).
  - **R23C Phase 3 Hybrid (`VAL_R21_CONFIRM`, `400` fams, `0` unsound):** Clipped `EG0` (`D1`) drops regret to `0.41%` (`b1`, `21.4 ms`) and `0.42%` (`b2`, `40.2 ms`); live `ALLETEN` Ply 22 flips to `ex.AEELLNT` (#1 GTO) in `26.88 s` (`14.8×` faster than exact C).
  - **R23B Autopsy:** Caught `-3542 / -3613 bps` `Bag == 1` regressions under `V3`/`V4` — 100% caused by deep `7v7` `8k`/`2k` vs MAGPIE `32k` exactness gap (`0` Blood bugs) → resolved via `eg_backend="blood_late"` (`bag_ref >= 3`).
  - **Full-Game Paired VAL H2H (Opus-audited `90d6fd3`, `peg_prefix=0`, 8×H100):**
    - `blood_late (250/3000)` (`512p = 1,024g`): **`49.90% ± 0.64%` (`z=-0.30`), `+0.25 ± 0.64`**, **`1.20×`** full-game (`15.18s` vs `18.18s`), **`1.43×`** `p95` move (`6.36s` vs `9.07s`).
    - `blood_late (250/1000)` (`256p = 512g`): **`50.00% ± 1.12%` (`z=+0.00`), `+0.62 ± 1.50`**, **`1.44×`** full-game (`12.88s` vs `18.51s`), **`1.95×`** `p95` move (`4.69s` vs `9.12s`).
- **Full Report:** `notes/rung23-report.md`
