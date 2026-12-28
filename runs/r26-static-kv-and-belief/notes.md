# Rung 26 — `Static-All-KV` Audit (Track A) & Firewalled Midgame Belief Scoping (Track B)

**Hypothesis:**
- Track A: Scoping Spark's zero-retraining `Static-All-KV @ L=6` to `bag >= 15` eliminates `bag <= 7` tail outliers and delivers a strength-neutral speed win for `v1.6.1`.
- Track B: Measuring `Uniform`, `v15_nml2`, `bma_unclip_qsp`, and `Exact Pre-Draw Leave` on non-sealed Human DEV + authentic `MacondoZig bestbot-infer` separates NML2 clipping cost, finite-particle noise, and real-opponent exact-leave headroom to decide Rung 27 go/no-go.

**Results:**
- **Track A (REJECTED for `v1.6.1`; kept opt-in `default=None`):**
  - Gate 0 (`780t / 13,946` cands): FP32 `L=9` parity `0.000000 pp`; **50/50 top-50 errors (`≤9.23 pp`) are strictly in `bag <= 7`**; `mid >= 15` `L=6` RMSE `0.053–0.086 pp (max 0.35)`; H100 `bf16` compiled `1.47×` at `B=768`, `0.97×` at `B=18`.
  - Gate 1 (`128p = 512g`, `4,482` roots): `A1` leaf-only `0.29%` flips (`-0.307s/pg`, `BOTH 3/0`); `A3` S0+leaf `0.49%` flips (`-0.324s/pg`, `BOTH 8/3`, `CONFIRM 5/1`).
  - Gate 2 (`256p = 512g` VAL H2H `A3` vs `v1.6` dense): **`1.004×`** warm full-game speedup (`21.34s` vs `21.42s/g`), `WR = 49.02% ± 1.01% (z=-1.90)`, `Spread = -1.25 ± 1.63` (`231/256` identical; `1-6` on 7 decisive pairs, sign-test `p=0.125`; 5/6 real diffs at `ply 0..2` from `s0_static_kv_cutoff=6`). Also bypasses CoreML ANE on M4.
- **Track B (SPLIT VERDICT → <1h `R27.0` diagnostic first):**
  - B0 Human DEV (`727` mid turns, `70g`, `0/69` sealed): `NML2 +0.8226 (CVaR5 -0.688)` vs `unclip_qsp +1.0236 (-3.220)`, `Δ = +0.2010 [+0.142, +0.260]`.
  - B0 Macondo (`1,670` mid turns, `256g`, `infer_ran=1748`): `NML2 +1.1408 (-0.620)` vs `unclip_qsp +1.5614 (-1.469)`, `Δ = +0.4205 [+0.400, +0.441]`.
  - B1 Macondo (`128p = 256g`, `2,169` roots vs `v15_nml2`):
    - `B0_uniform`: `-25.2 ± 50.1` (`AS4+B`) / `-22.3 ± 31.9` (`HASTY`), `BOTH 49/57`.
    - `B2_bma_unclip_qsp`: `-6.0 ± 29.4` / `-17.6 ± 25.9` (`CONFIRM -20.6 ± 42.8 / -33.8 ± 38.3`, `16/22`) — no detectable decision gain (MDE ~40 bps).
    - `B3_exact_leave`: **`+194.3 ± 58.8 (+6.48σ)`** / **`+150.8 ± 49.5 (+5.97σ)`**, `BOTH 162/59` (`CONFIRM +195.2 / +154.9`, `77/26`).

**Diagnosed Cause & Next Step:**
- Track A fails on Amdahl economics (`CachedVLeaf` untouched + endgame/CPU overhead → `1.004×` H100; ANE bypass on M4).
- Track B is not a paradox: with leave entropy `H ≈ 9–12b`, `+0.42b` predicts only `+6–9 bps` (below B1's `40 bps` MDE), `NML2` already preserves odds on favored leaves while guaranteeing a `-1.0b` floor, and B0 (`N=2048`) vs B1 (`N=128`) mixes particle resolution.
- Unanimous Fable + Astra 6.3 next step: run <1h `R27.0` in centered candidate-gap MSE space (`N=128` vs `N=2048` + post-draw rack bits + reveal ladder) to decide belief vs AS/value scaling. See `notes/rung26-report.md`.
