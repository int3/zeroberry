# Rung 28 Report — Pre-Endgame Attribution & Confirmation (Track 1), Pure-MIT Blood Deep-`7v7` Upgrades (Track 2), & Final `4,096`-Pair Held-Out `TEST` Confirmation (Track 3)

**Date:** 2026-12-28 – 2026-12-29 | **Hardware:** 8× NVIDIA H100 80GB (`224`-vCPU Sapphire Rapids KVM) | **Baseline:** Frozen `Zeroberry v1.6` (`R24-Full`, `artifacts/weights/v1.6/nwl23`)

*(Units: `bps/pg` denotes win-probability basis points per game, `10,000 × ΔWP`, summed across all roots in a game with agreements contributing exact `0`; `pp` denotes percentage points.)*

---

## Executive Summary

Rung 28 executed three coordinated tracks on top of frozen `Zeroberry v1.6` (`R24-Full`):

1. **Track 1 — Pre-Endgame (`bag 3..14`) Search Attribution (`R28.0`) & Pre-Registered 512-Game Confirmation (`R28.1`):**
   - Before spending any GPU-hours on neural distillation, we ran a joint Fable + Astra 6.3 causal search-intervention experiment (`R28.0`: `144` fresh disjoint `VAL` games, `452` unselected `bag 3..14` roots, game-clustered CIs, dual partially-correlated judges `J_strong` and `J_alt` at `R_J = 256`, plus split-half clean-$R^2$ / learnability / inner-`Q4` audit).
   - In `R28.0`, root candidate funnel widening (`Q_all`: `+0.14 ± 12.09 bps/pg`, `Wide_cut`: `+1.90 ± 14.76 bps/pg`), extended `bag 8..14` `blood_eg0` (`R_EG8_14`: `-0.14 ± 18.05 bps/pg`, `4.50×` slower), and wider `Q12` with `AS4` (`R_Q12_AS4`: `-2.98 / -21.04 bps/pg`) showed no detectable gain and were retired. `R_AS10` / `R_Q12_AS10` exhibited judge-family sign reversal in `bag 3..7` (`+25.2 / +33.4` on sibling-family `AS12-b` `J_strong` vs `-1.1 / -7.1` on baseline-family `AS4` `J_alt`), and `AS12-ens3+TTA` plateaued at `0.552` clean $R^2$ vs `0.551` for `AS12-a`. Both Fable and Astra 6.3 unanimously recommended **0 GPU-hours on neural distillation** and instead pre-registering a fresh 512-game confirmation of the two surviving zero-training levers (`Tau_0` decomposed + `Budget_2x_eoc`).
   - On the fresh, disjoint, pre-registered **`R28.1`** bank (`512` games, `1,647` unselected `bag 3..14` roots, `VAL_SEED=100_000, pair_offset=700_000`, running on the upgraded Track 2 Blood solver), **`Tau_0` (`TEP`) failed to replicate and pointed negative on both judges** (`J_strong = -19.09 ± 16.38 bps/pg`, one-sided promotion `p_1 = 0.9878`; `J_alt = -17.22 ± 15.43`), rejecting `tau = 0` relative to self-play calibrated `tau = [0.0098, 0.0176, 0.0341, 0.0861]`. `Budget_2x_eoc` (`+11.7 s/g`) failed the pre-registered promotion gate (`J_strong = -0.12 ± 18.47 bps/pg, p_1 = 0.5075`; `J_alt = +17.40 ± 15.23` on same-family `AS4`, not worth `+11.7 s/g`). **All `v1.6` neural weights and search hyperparameters were retained unchanged.**
2. **Track 2 — Pure-MIT Blood `bag 0..1` Deep-`7v7` Move Ordering, Persistent `MTD(f)-bi`, & Cold-TT PEG Fix (`fdad7af`, Opus High-Effort Audited):**
   - Fixed the `solve_peg_family_mt` cold-TT tier budget carryover bug (`R23` Opus finding #4: separated `cell_tried_bud` from cumulative `cell_spent`), adding **`+13.23 pp` exact cells (`+378` cells)** at `-13.0%` wall time (`4,665` vs `5,361 ms`) with bit-exact `1T == 8T` determinism.
   - Added going-out-first killer ordering (fixing a `1,381×` non-going-out killer blowup on `sd=470016`), single-letter perpendicular cross-word verification (`verify_single_h/v`), rule-derived + history move ordering, and persistent-root `MTD(f)-bi` (`solvers/blood_endgame/src/{cross_sets,lib,peg,wdl_solver}.blood`).
   - Resolved all 4 HIGH + 4 MEDIUM/LOW Opus high-effort audit findings (`best_move` certification on fail-low `lo` updates, `init_root_moves` fallback to `prove_ge`, direct merged-bound return in `prove_ge_peg_ply0`, witness `tiles_played` / blank-bingo unit test, and removing a 3.6 KB `s.history` by-value copy).
   - **Beats MAGPIE `2k/8k/32k` on all four WDL buckets** (`+3.1` to `+14.5 pp` exact at `1.49×–6.30×` faster CPU along the budget curve; at deployed `blood_late` budgets vs R23 Blood baseline, `late_s1 b250` rose `+6.45 pp` `44.53% → 50.98%` and `late_s23 b1000` rose `+8.79 pp` `55.47% → 64.26%`, beating MAGPIE `2k/8k` by `+9.4 pp @ 3.96×` and `+5.5 pp @ 3.29×` CPU). On `bag == 0` exact-spread, results are split by benchmark (`bag0_root_b256k_sp N=95`: `b64k` `80.00%` vs MAGPIE `82.11%` at `2.12×` faster CPU and `b256k` `83.16%` at `1.82×` slower; live `Bag == 0 N=114, 1T`: `b64k` `86.0%` vs `82.5%` (`+4` positions) at `3.42×` faster). Zero contradictions across all verified MAGPIE-exact cells (`0/2,143` replay leaves `--verify-moves`, `0/301` PEG cells, `0/869` live `Bag 0..2` cells), bit-exact finite-budget `1T == 8T`, `8/8` Blood tests, `0` lint findings, `153 passed` pytest. Retained `eg_backend="blood_late"` default for `v1.6`.
3. **Track 3 — Pre-Registered `4,096`-Pair (`8,192`-Game) Held-Out `TEST_SEED = 42` Confirmation (`pair_offset = 95000..99095`, `0` Peeking, `0` Early Stopping):**
   - Frozen `Zeroberry v1.6 + Track 2 Blood` vs. `MacondoZig v1.0.2 bestbot-infer (inferbudget=200, no time caps: movetime=0, infertime=0)`:
     - **Win Rate:** **`50.89% ± 0.81%`** (`95% CI [50.08%, 51.70%]`, `z = +2.16`, two-sided `p = 0.0305`, `+6.2` Elo `[+0.6, +11.8]`) — statistically significant victory on an untouched held-out `TEST` block (`0/68,344` inference time-limit truncations).
     - **Spread:** **`-0.12 ± 1.38 pts` (`z = -0.17`, median `+2.0 pts`)** (`420.15` vs `420.27`).
     - **No detectable `TEST` win-rate gain over `v1.4` / `v1.5`:** `v1.4` (`51.39% ± 0.82%`), `v1.5` (`51.62% ± 0.84%`), `v1.6+Blood` (`50.89% ± 0.81%`); `v1.6+Blood − v1.5` is `-0.73% ± 1.17%` (`z = -1.22`) and spread `-1.61 ± 2.02 pts` (`z = -1.57`). Post-hoc cross-release lineage average across all three disjoint `4,096p` blocks (`24,576` games, Cochran `Q ≈ 1.6, df = 2, p ≈ 0.45`, low power): `51.30% ± 0.48%` (`z = +5.34`); post-hoc NML2 lineage average (`v1.5` + `v1.6+Blood`, `16,384` games): `51.25% ± 0.58%` (`z = +4.21`).
     - **Latency (cross-run, confounded by `v1.5→v1.6` changes and co-scheduled cluster load):** Agent `5,660.3 ms/mv` mean / `2,066.2 ms` p50 / `20,956.7 ms` p95 vs. Macondo `14,031.9 ms` mean / `13,283.6 ms` p50 / `24,520.4 ms` p95 (`2.48×` faster mean, `6.43×` faster p50, `1.17×` faster p95 than Macondo). Relative to `v1.5`'s `85k` run (`5.94s / 1.63s / 41.90s`; Macondo `14.70s`), `v1.6+Blood` cut `p95` in half (`2.00×` faster) and trimmed mean latency slightly while `p50` rose `+27%` (`1.63s → 2.07s`) from `M2_2x`.

---

## 1. Track 1 — Pre-Endgame (`bag 3..14`) Attribution (`R28.0`) & Pre-Registered Confirmation (`R28.1`)

### 1.1 `R28.0` Gate 0: Causal Search Interventions & Teacher Variance Audit

**Setup (`scripts/r28_gate0_pre_endgame_audit.py`, `runs/r28-gate0-pre-endgame-audit/r28_gate0_report.json`):**
- `144` fresh disjoint full `v1.6` self-play games (`VAL_SEED=100_000, pair_offset=600_000`, per-seat `NML2` lagged belief tracking) yielding `452` unselected `bag 3..14` roots (`181` in `bag 3..7`, `271` in `bag 8..14`). All CIs are game-clustered (`N = 144` games).
- Nine single-mechanism search interventions paired on identical roots, posteriors, and search stream `S` (using existing `v1.6` / `search.py` thresholds `prune=0.40/0.25`, `S0_32/40` as diagnostic probes rather than tuned values).
- Dual partially-correlated adjudication on all changed decisions (`R_J = 256` stratified worlds per judge):
  - **`J_strong`**: `AS12-10L-b` (`extra_as_models[0]`, `Q12`) + `blood_eg0` (`bag <= 14`) + Blood `4000` (sibling-family to `R_AS10`/`R_Q12_AS10`).
  - **`J_alt`**: frozen `AS-4L160` (`Q4`) + `blood_eg0` (`bag <= 14`) + Blood `4000` (same-family to baseline `v1.6` inner rollouts).

| Arm (`ALL_3_14`, `n=452`, `144g`) | Chg % | RT× | `J_strong` (bps/pg) | `z` | `J_alt` (bps/pg) | `z` | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| `B_rep` (indep. seed noise floor) | 22.79 | 1.01 | `-33.75 ± 50.35` | `-1.31` | `-19.80 ± 47.21` | `-0.82` | Noise floor |
| `Q_all` (`bag 8..14` all-legal S0) | 2.43 | 1.02 | `+0.14 ± 12.09` | `+0.02` | `-7.87 ± 15.05` | `-1.02` | Retired (null) |
| `Wide_cut` (`exit=0, prune=0.40, S0_32/40`) | 4.20 | 1.10 | `+1.90 ± 14.76` | `+0.25` | `-2.71 ± 9.73` | `-0.55` | Retired (null) |
| `R_EG8_14` (`inner_eg0_max_bag=14`) | 7.08 | 2.24 | `-0.14 ± 18.05` | `-0.01` | `+6.78 ± 17.68` | `+0.75` | Retired (`4.50×` on `8..14`) |
| `R_Q12_AS4` (`Q12` + `AS4`) | 9.51 | 1.02 | `-2.98 ± 38.75` | `-0.15` | `-21.04 ± 31.45` | `-1.31` | Retired |
| `R_AS10` (`AS12-a` + `Q4`) | 15.93 | 1.25 | `+28.62 ± 42.80` | `+1.31` | `+6.09 ± 24.49` | `+0.49` | Hold (judge sign flip in `3..7`: `+25.2` vs `-1.1`) |
| `R_Q12_AS10` (`AS12-a` + `Q12`) | 18.58 | 1.35 | `+45.03 ± 49.64` | `+1.78` | `+7.58 ± 37.71` | `+0.39` | Hold (judge sign flip in `3..7`: `+33.4` vs `-7.1`) |
| `Tau_0` (`late_prior_tau_wp=0.0`, 3-factor) | 6.42 | 1.01 | `+28.21 ± 29.42` | `+1.88` | `+9.90 ± 24.28` | `+0.80` | Advance to `R28.1` (decompose!) |
| `Budget_2x` (`2×` worlds, `late_eoc=False`) | 11.06 | 1.89 | `+33.50 ± 43.53` | `+1.51` | `+38.51 ± 36.39` | `+2.07` | Advance EOC variant to `R28.1` |

**Split-Half Clean-$R^2$ & Learnability Probe (`TOP8_S0`, `R = 128 = 64 + 64`, `J_strong`):**
*(Half-means `x, y` are centered within each root over shared CRN worlds, removing common-mode root/world variance so half-noise is smaller than marginal `wSD/√64`.)*
- **`bag 3..7` (`n=141`):** marginal `wSD = 2,340 bps`, CRN `pairSD = 2,849 bps`, clean `sigSD = 526.8 bps`, `rel_64 = 0.865`, `rel_128 = 0.928`.
  - Clean $R^2$ / RMSE / `J1→J2` top-1 regret: `Q11-S` `0.486 / 378 / +136.3`, `AS-4L160` `0.406 / 406 / +151.3`, `AS12-a` `0.551 / 353 / +102.5`, `AS12-ens3+TTA` `0.552 / 353 / +115.8`.
  - Learnability probe: `AS12-a` explains `24.6%` (`slope=0.919`) of `AS4`'s clean terminal residual; `AS12-ens3+TTA` adds essentially nothing over `AS12-a` (`0.552` vs `0.551`).
- **`bag 8..14` (`n=144`):** marginal `wSD = 2,763 bps`, CRN `pairSD = 3,402 bps`, clean `sigSD = 373.8 bps`, `rel_64 = 0.632`, `rel_128 = 0.775`.
  - Clean $R^2$ / RMSE / `J1→J2` regret: `AS-4L160` `0.625 / 229 / +11.5`, `AS12-a` `0.669 / 215 / +3.3`, `AS12-ens3+TTA` `0.673 / 214 / -11.9` (`AS12-ens3+TTA` already outperforms `R=64` rollouts).

**Unanimous Advisor Verdict (Fable + Astra 6.3):** Close neural distillation for Rung 28 (`0` GPU-hours); decompose `Tau_0` (`T`, `E`, `P`, `EP`, `TEP`) and test `Budget_2x_eoc` + stack on a fresh disjoint `512`-game pre-registered bank (`R28.1`).

### 1.2 `R28.1` Gate 1: Pre-Registered 512-Game Fresh Confirmation Bank

**Setup (`scripts/r28_gate1_confirm_bank.py`, `runs/r28-gate1-late-confirm-512g/r28_gate1_report.json`):**
- `512` fresh disjoint `VAL` games (`VAL_SEED=100_000, pair_offset=700_000`, `1,647` unselected `bag 3..14` roots: `665` in `bag 3..7`, `982` in `bag 8..14`), running on the upgraded Track 2 Blood solver (`iter10_audit_clean`). Note two differences from `R28.0`: `R28.1` used Track 2 Blood (not R23 Blood) and evaluated `Budget_2x_eoc` (`late_eoc=True`, to fit runtime budget) rather than `late_eoc=False`.
- Pre-registered one-sided promotion rule: positive on BOTH `J_strong` and `J_alt`, cluster sign-flip one-sided `p_1 < 0.05` on `J_strong`, leave-one-game-out (`LOGO`) strictly positive.

| Arm (`ALL_3_14`, `n=1,647`, `512g`) | Chg % | `+ / -` | Δms/g | RT× | `J_strong` (bps/pg) | `z` | `p_1` | LOGO | `J_alt` (bps/pg) | `z` | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `T_pure` (`tau=0` only) | 9.59 | 62/84 | `-1,570` | 0.95 | `-12.23 ± 17.01` | `-1.41` | 0.9169 | `[-15.1,-9.4]` | `-8.32 ± 17.02` | `-0.96` | Failed gate |
| `E_only` (`early_exit=0` only) | 0.18 | 2/1 | `+18` | 1.00 | `+0.08 ± 0.33` | `+0.45` | 0.3738 | `[-0.1,+0.1]` | `-0.11 ± 0.81` | `-0.28` | Failed gate |
| `P_only` (`prune=0.25` only) | 0.97 | 7/6 | `+1,117` | 1.04 | `-0.99 ± 7.10` | `-0.27` | 0.6078 | `[-2.6,+1.5]` | `-1.28 ± 4.64` | `-0.54` | Failed gate |
| `EP_only` (`exit=0, prune=0.25`) | 1.15 | 8/8 | `+1,500` | 1.05 | `-0.11 ± 8.03` | `-0.03` | 0.5149 | `[-1.9,+2.4]` | `-0.94 ± 5.28` | `-0.35` | Failed gate |
| `TEP` (`Tau_0` bundle) | 8.99 | 56/82 | `+74` | 1.00 | **`-19.09 ± 16.38`** | `-2.28` | 0.9878 | `[-21.0,-16.6]` | **`-17.22 ± 15.43`** | `-2.19` | **Failed gate (negative)** |
| `Budget_2x_eoc` (`2×` caps, EOC on) | 11.17 | 90/80 | `+11,706` | 1.37 | `-0.12 ± 18.47` | `-0.01` | 0.5075 | `[-2.1,+3.7]` | `+17.40 ± 15.23` | `+2.24` | **Failed gate (judges disagree; `+11.7s/g`)** |
| `Stack_TEP_B2x` | 14.45 | 104/109 | `+11,590` | 1.37 | `-11.83 ± 21.06` | `-1.10` | 0.8604 | `[-15.6,-8.1]` | `+15.58 ± 16.75` | `+1.82` | Failed gate |

**Takeaway:** `Tau_0` (`TEP`) failed to replicate under `R28.1` and pointed negative on both judges (driven primarily by `T_pure`, rejecting `tau = 0` relative to calibrated `tau` without claiming calibrated `tau` is globally optimal; note post-hoc two-sided `z = -2.28 / -2.19` is not multiplicity-corrected). `Budget_2x_eoc` failed the pre-registered rule (`J_strong` CI `[-18.6, +18.4]` spans `J_alt`'s `+17.4`, judges disagree, and `+11.7 s/g` is prohibitive). Frozen `v1.6` search hyperparameters were retained unchanged.

---

## 2. Track 2 — Pure-MIT Blood `bag 0..1` Deep-`7v7` Move Ordering & Cold-TT PEG Fix (`fdad7af`)

**Changed files:** `solvers/blood_endgame/src/{cross_sets,lib,peg,wdl_solver}.blood`, `scripts/r28_track2_bench.py`, `runs/r28-track2-blood/`.

### Key Technical Changes (Opus High-Effort Audited — all H1–H4 & M1–M4 resolved)
1. **Cold-TT tier budget carryover fix (`peg.blood`, R23 Opus finding #4):** Separated `cell_tried_bud` (with `u64::MAX` sentinel for unlimited) from cumulative `cell_spent` so every cold-TT tier receives its full `tier_bud`; `tt_store_merge` / `tt_store_exact_bounds` return merged `ProofBounds` directly without reading back from `s.tt[...]`.
2. **Going-out-first killer ordering (`wdl_solver.blood`):** Only TT witness and 1-ply going-out killers (`tiles_played == my_cnt`, O(1) leaf check) run before movegen; non-going-out sibling killers are deferred until after the 1-ply going-out scan (eliminating a `1,381×` blowup on `sd=470016 slot=5`: `157,448 → 114` movegens).
3. **Fast verification & move ordering (`cross_sets.blood`, `wdl_solver.blood`):** Single-letter perpendicular cross-word verifiers `verify_single_h/v` (1 DAWG walk vs 26-letter scan), 5-ns board/rack pre-check, `m.score + 2 * move_played_pts(m) + (history >> 6)` ordering (speed-only heuristic — never affects exactness; `2` and `>> 6` were validated on R23A replay rather than exhaustively swept; passes `h_raw: u32` instead of copying the 3.6 KB `s.history` array by value), and `best_fail_move` TT witness retention.
4. **Persistent-root `MTD(f)-bi` (`wdl_solver.blood`):** Generates root moves once with persistent exact `[root_lo[i], root_hi[i]]`, promotes PV on both fail-high and fail-low, certifies `best_move` by scanning `root_lo[i] >= lo` (Opus H1), falls back cleanly to `prove_ge`-based MTD if `n_root > ROOT_MOVES_CAP` (Opus H2), and uses uncapped power-of-2 galloping + midpoint bisection.

### Parity, Determinism & Benchmark Results (`iter10_audit_clean`, `8T`)
- **Zero contradictions against MAGPIE exact across every tested cell:**
  - `0` WDL/spread/move contradictions across `2,143` R23A replay leaves (`--verify-moves` legal + optimal check on every exact-spread move).
  - `0 / 301` contradictions on MAGPIE-`64k`-exact cells across `24` Bag 1/2 PEG families (`2,856` total cells).
  - `0 / 869` contradictions on MAGPIE-`256k`-exact live `Bag 0..2` cells (including `515` cells on the 5 R23 `Bag == 1` regression seeds `470029, 470016, 470001, 470021, 470083` + `35` fresh VAL games `495000..495034`, plus `114` live `Bag == 0` roots).
- **Bit-exact finite-budget `1T == 8T` determinism** verified across `classify_wdl_batch`, `solve_spread_mtdf_batch`, and `solve_peg_family_mt`; `8/8` Blood unit tests, `0` lint findings, `153 passed, 3 skipped` pytest.

| Bucket (`N`) | MAGPIE Baseline (`Exact % / CPU ms`) | New MIT Blood (`Budget: Exact % / CPU ms`) | Comparison vs MAGPIE (CPU) |
|---|---|---|---|
| `late_s1_b2000` (`512`) | `2k`: `41.60%` / `8,546 ms` | `b100`: **`46.09%`** / `1,356 ms` · `b250`: **`50.98%`** / `2,156 ms` | **`+4.5 pp` @ `6.30×` / `+9.4 pp` @ `3.96×`** *(+6.45 pp vs R23 Blood `b250`)* |
| `late_s23_b8000` (`512`) | `8k`: `58.79%` / `13,676 ms` | `b1000`: **`64.26%`** / `4,152 ms` · `b3000`: **`68.75%`** / `8,445 ms` | **`+5.5 pp` @ `3.29×` / `+10.0 pp` @ `1.62×`** *(+8.79 pp vs R23 Blood `b1000`)* |
| `bag2_root_b32000` (`512`) | `32k`: `63.48%` / `30,414 ms` | `b4k`: **`73.63%`** / `7,994 ms` · `b8k`: **`75.39%`** / `11,774 ms` · `b16k`: **`77.93%`** / `18,212 ms` | **`+10.2 pp` @ `3.80×` / `+14.5 pp` @ `1.67×`** |
| `bag1_root_b32000` (`512`) | `32k`: `56.84%` / `35,703 ms` | `b4k`: **`59.96%`** / `9,493 ms` · `b8k`: **`62.89%`** / `14,890 ms` · `b16k`: **`66.21%`** / `24,040 ms` | **`+3.1 pp` @ `3.76×` / `+9.4 pp` @ `1.49×`** |
| `bag0_root_b256k_sp` (`95`) | `256k`: `82.11%` (`78`) / `19,003 ms` | `b64k`: `80.00%` (`76`) / `8,984 ms` · `b128k`: `81.05%` (`77`) / `17,477 ms` · `b256k`: `83.16%` (`79`) / `34,658 ms` | `b64k`: `-2.1 pp` @ `2.12×` faster; `b256k`: `+1.1 pp` @ `1.82×` slower |
| Live `Bag == 0` (`114`, `1T`) | `256k`: `82.5%` (`94`) / `231.9 ms` | `MTD(f)-bi b64k`: `86.0%` (`98`) / **`67.7 ms`** | `+3.5 pp` (`+4/114`, small sample) at **`3.42×` faster** |
| `PEG MT 8T` (`2,856` cells) | R23 `b2048`: `47.69%` / `5,361 ms` | `b2048`: **`60.92%` (`+378` cells)** / `4,665 ms` (`8/24` cert) | **`+13.23 pp` exact, `-13.0%` wall** |

*Deployment choice:* Retained `eg_backend="blood_late"` (`v1.6` manifest default: `b250`/`b1000` chosen on R23 VAL benchmarks) for Track 3 TEST so every `late_s1`/`late_s23` leaf captures the `+6.45 pp / +8.79 pp` exactness gain over R23 Blood (`+9.4 pp @ 3.96×` and `+5.5 pp @ 3.29×` vs MAGPIE `2k/8k` CPU) while avoiding the `_solve_eg` `best_idx=-1` unresolved-world asymmetry on `Bag == 2`. (In an interrupted partial `480`-pair GPU `peg-prefix-bag=4` H2H check, `eg_backend="blood", blood_bag12_budget=16000, blood_tt_bits=17` was behaviorally near-identical to `blood_late` with `2W-0L-478T`, exact sign-test `p = 0.50`, uninformative on strength; switching default to pure-MIT `"blood"` remains straightforward once `_solve_eg` passes a best move on unresolved Blood cells.)

---

## 3. Track 3 — Pre-Registered `4,096`-Pair (`8,192`-Game) Held-Out `TEST` Confirmation

**Pre-registration (`342a9b0`, committed BEFORE launch):** `runs/r28-test-v16-blood-vs-bestbot-infer-95k/preregistration.json`
- **Champion:** Frozen `Zeroberry v1.6` (`artifacts/weights/v1.6/nwl23/manifest.json`, `sha256: 8ef3abf9...`) + R28 Track 2 Blood (`libblood_endgame.so`, `sha256: 400c5a17...`).
- **Opponent:** `MacondoZig v1.0.2 bestbot-infer (inferbudget=200, no time caps: movetime=0, infertime=0)`.
- **Split & Protocol:** Untouched `TEST_SEED = 42`, `pair_offset = 95000..99095`, `4,096` pairs = `8,192` games (`0` peeking, `0` early stopping, two-sided `α = 0.05` on paired win rate, `32,787.5 s` wall time across 8×H100 / 64 workers).
- **Observed Opponent Integrity (`eval.json`):** `trunc = 0 / 68,344` inference-active turns (out of `87,367` sim + `1,600` PEG + `13,231` endgame turns), `mean_sims = 170.6`, `mean_bits = 1.294`.

| Release (Disjoint `TEST_SEED = 42` Block) | Pairs (`Games`) | Win Rate (`± CI95`) | `z` (`p_2`) | Elo | Spread (`± CI95`) | Exploratory `close<=10` (`n`) | Exploratory `bag0` Lead | Agent `mean / p50 / p95` | Macondo `mean / p50 / p95` | `trunc` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `v1.3` (`R15`, `71024..72047`) | 1,024 (`2,048`) | `50.49% ± 1.70%` | `+0.56` (`0.573`) | `+3.4` | `-0.61 ± 2.91` | `49.76%` (`209`) | `+1.47` | — | — | `0` |
| `v1.4` (`R16`, `75000..79095`) | 4,096 (`8,192`) | `51.39% ± 0.82%` | `+3.33` (`0.00088`) | `+9.6` | `+1.48 ± 1.41` | `52.81%` (`802`) | `+2.55` | — | — | `0/68,450` |
| `v1.5` (`R18`, `85000..89095`, NML2) | 4,096 (`8,192`) | `51.62% ± 0.84%` | `+3.78` (`0.00016`) | `+11.2` | `+1.49 ± 1.47` | `54.46%` (`774`) | `+2.51` | `5.94s / 1.63s / 41.90s` | `14.70s / 13.48s / 25.01s` | `0/68,209` |
| **`v1.6+Blood` (`R28`, `95000..99095`, NML2)** | **4,096 (`8,192`)** | **`50.89% ± 0.81%`** | **`+2.16` (`0.0305`)** | **`+6.2`** | **`-0.12 ± 1.38`** | **`55.24%` (`802`)** | **`+2.75`** | **`5.66s / 2.07s / 20.96s`** | **`14.03s / 13.28s / 24.52s`** | **`0/68,344`** |
| *Post-hoc lineage avg: `v1.5` + `v1.6+Blood`* | *8,192 (`16,384`)* | *`51.25% ± 0.58%`* | *`+4.21` (`2.6e-5`)* | *`+8.7`* | *`+0.68 ± 1.01`* | *`54.85%` (`1,576`)* | *`+2.63`* | — | — | *`0/136,553`* |
| *Post-hoc lineage avg: `v1.4` + `v1.5` + `v1.6+Blood`* | *12,288 (`24,576`)* | *`51.30% ± 0.48%`* | *`+5.34` (`9.3e-8`)* | *`+9.0`* | *`+0.95 ± 0.82`* | *`54.16%` (`2,378`)* | *`+2.60`* | — | — | *`0/205,003`* |

### Honest Statistical Interpretation
1. **`v1.6+Blood` beats `bestbot-infer` on an untouched `TEST` block:** **`50.89% ± 0.81%`** (`95% CI [50.08%, 51.70%]`, `z = +2.16`, two-sided `p = 0.0305`, `+6.2` Elo `[+0.6, +11.8]`), with `0 / 68,344` inference truncations.
2. **No detectable `TEST` win-rate improvement since `v1.4`:** Across `v1.4` (`51.39%`), `v1.5` (`51.62%`), and `v1.6+Blood` (`50.89%`), `v1.6+Blood − v1.5` is `-0.73% ± 1.17%` (`z = -1.22`) and spread shifted `-1.61 ± 2.02 pts` (`z = -1.57`; non-close WR shifted from `~51.3%` to `~50.4%`). The post-hoc cross-release lineage pools above summarize the three-release average (heterogeneity Cochran `Q ≈ 1.6, df = 2, p ≈ 0.45`, low power) rather than providing a sharper estimate of `v1.6+Blood` alone.
3. **Exploratory diagnostics (`close <= 10`, `bag == 0` lead):** `close <= 10` WR (`55.24%`, `n = 802`, binomial CI `~±3.4 pp`, `~0.2σ` above `v1.5`'s `54.46%`) and `bag == 0` mean lead (`+2.75 pts`, vs `+2.51` / `+2.55`, within `~±1.3 pt` sampling noise) are endogenous, outcome-correlated diagnostics and statistically indistinguishable from `v1.5`.
4. **Latency improved on tail/mean (confounded cross-run):** `v1.6+Blood` ran `2.48×` faster mean, `6.43×` faster `p50`, and `1.17×` faster `p95` than `MacondoZig` (`5.66s / 2.07s / 20.96s` vs `14.03s / 13.28s / 24.52s`). Compared against `v1.5`'s `85k` run (`5.94s / 1.63s / 41.90s`; Macondo `14.70s`), `p95` halved (`2.00×` faster) and mean dropped slightly while `p50` rose `+27%` (`1.63s → 2.07s`) due to `v1.6`'s `M2_2x` midgame search; because `v1.5 → v1.6+Blood` bundles multiple changes and co-scheduled cluster load drifted slightly (`Macondo 14.70s → 14.03s`), the latency shift is a confounded cross-run comparison rather than an isolated Track 2 ablation.

### 3.1 Post-`TEST` Paired Same-Seed Regression Check (`v1.6 + R28 Blood` vs. Frozen `v1.5`)

To directly rule out a real regression behind the `-0.73% ± 1.17%` (`z = -1.22`) independent-block `TEST` gap, we ran two disjoint paired same-seed `VAL` H2H matches (`runs/r28-regression-check/`):
- **Late/endgame isolation (`2,048p = 4,096g`, `peg-prefix-bag = 7`, `VAL_SEED=100_000, offset=800000`):** **`50.65% ± 0.36%` (`z = +3.56, p = 0.000372`)** — `45` decisive wins (`39` 2–0, `6` 1.5–0.5) vs `16` decisive losses (`15` 0–2, `1` 0.5–1.5), Spread `+0.03 ± 0.39`, `bag0_lead = +0.71 pts` (`v1.6+Blood` is definitively stronger in `bag <= 7 → bag == 0`).
- **Full game (`1,024p = 2,048g`, `peg-prefix-bag = 0`, `offset=810000`):** **`49.98% ± 1.54%` (`z = -0.03`, `134` wins / `757` splits / `133` losses)**, Spread **`+0.98 ± 2.48 pts` (`z = +0.77`)**, `bag0_lead = +2.43 pts`.
- **Pooled full-game paired `VAL` H2H vs. `v1.5` (`R24 512p` + `R28 1,024p` = `1,536p = 3,072g`):** **`50.20% ± 1.25%` (`z = +0.31`)**, Spread **`+0.91 ± 2.03 pts` (`z = +0.88`)** — cleanly ruling out any real regression.

---

## 4. Open `v2.0` Research Frontier

With midgame (`bag >= 15`) search/neural/single-turn-belief tuning closed (`R25`–`R27`) and pre-endgame (`bag 3..14`) neural/config tuning closed (`R28`), the sole remaining large unexploited strength frontier under strictly zero-prior self-play is:

- **Multi-turn history-conditioned rack inference:** Bridging the `~150–195 bps/pg` exact-leave oracle gap measured across `R25` (`+165.1 ± 40.5 bps/pg` AS4+B / `+117.7 ± 33.9` HASTY), `R26` (`+194.3 ± 58.8` / `+150.8 ± 49.5`), and `R27.0` (`+148.1 ± 54.8`), where single-turn `NML2` loses `66%` of kept-leave bits to tile replenishment (`H_leave = 10.38b → H_rack = 17.08b`; `NML2` retains only `2.2%` of `H_rack`). Capturing a meaningful share of this ceiling requires sequential multi-turn posterior tracking (rather than single-turn leave reweighting or history-free marginal priors, which `R27.0` and `R27.3` showed cannot move decision regret).
- **Optional engineering finish:** Passing a best move from Blood on unresolved `Bag 1/2` cells inside `_solve_eg` so `eg_backend="blood"` can replace `eg_backend="blood_late"` and eliminate the final `~4%` of game time spent in MAGPIE's endgame solver.
