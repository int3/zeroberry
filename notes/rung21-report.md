# Rung 21 Report — Open-Hands `ZeroBerryEG0Net` (0/1-Ply), MAGPIE C-Wrapper Speedups, and Clean-Room MIT Blood Endgame Solver

**Goal:** Stronger *real-time* pre-endgame play (`bag ∈ {1..14}`) without 5-minute deep analysis, plus an apples-to-apples evaluation of **Blood (`anomalyco/blood` `v0.0.24`)** as a clean-room MIT language for a custom ZeroBerry endgame solver.

---

## 1. Track A — Open-Hands `ZeroBerryEG0Net` (World + Score-Threshold Factoring & 1-Ply Lookahead)

### Motivation (From Rung 20)
In Rung 20, distilling exact `bag ∈ {1, 2}` win probability into a single blind forward pass stalled at `~4.5%` inner regret (`85.9%` unsolved) because one forward pass had to simultaneously integrate 8/36 hidden draws, threshold at `current_lead`, and implicitly run `bag == 0` minimax. Meanwhile, running MAGPIE's exact C endgame solver inside `bag 3..14` rollouts (`inner_exact_bag12`) gained `+25.77 ± 20.33 bps/pg` on `755` `bag 3..14` roots and flipped `ALLETEN` Ply 22 to an exchange, but cost **`85.4 s/root`** (`397.7 s` on `ALLETEN` Ply 22).

### Architecture (`zeroberry/models/eg0.py`)
`ZeroBerryEG0Net` factors **both** hidden-world marginalization and the score threshold out of neural evaluation:
- Evaluates a single open-hands `bag == 0` state `(board, mover_rack, opp_rack, consec, turn)` from the side-to-move's perspective, with symmetric full 52-bit playable cross-sets for both racks (warm-startable from `ZeroBerryASNet` `4L160` / `10L256`).
- In `mode="delta"`, the network is **strictly score-lead invariant** (verified bit-exact by unit test in `tests/test_eg0.py`) and predicts a `361`-bin categorical distribution over the exact minimax future spread swing `Δ ∈ [-180, +180]`.
- Exact win probability at any score lead is computed externally: `WP_mover(d) = P(d + Δ > 0) + 0.5·P(d + Δ == 0)`, averaged externally over all exact hypergeometric `bag == 1` (`≤8`) or `bag == 2` (`≤36`) worlds.

### Gate 0 — Matched 5-Arm Kill-Gate (`120k` Exact States, Fresh `VAL_R21` `200 b1 + 200 b2`)
Trained with strict `game_seed`-grouped `90/10` split, 50% board-transpose augmentation, EMA `0.995`, pure neutral cross-entropy (`runs/r21-pre-endgame/gate0_eval.json`):

1. **Held-out `bag == 0` cell diagnostics (`N = 9,841`, pivotal `|final spread| ≤ 20` = `14.2%`):**
   - `v1.5_as4_blind`: `74.88%` pivotal acc (`0.5320` BCE)
   - `blind_as4_wdl` (matched-data blind control): `75.37%` (`0.5402` BCE) — confirms matched data alone gives zero pivotal gain
   - `eg0_as4_wdl` (open-hands world factoring): `78.44%` (`0.4880` BCE)
   - `eg0_as4_delta` (+ score-threshold factoring): `80.16%` (`0.4493` BCE, `13.54`-pt `Δ` MAE)
   - `eg0_as10_delta` (10L capacity): `80.73%` (`0.4372` BCE, `12.77`-pt `Δ` MAE)
2. **Read-only `ALLETEN` Ply 23 (`200` racks after `B6.ALLEE`, `77` `8K` tactical killer racks):**
   - `v1.5_Q11`: `2.6%` Top-1 (`26.0%` Top-8, median rank `24.0`)
   - `blind_as4_wdl`: `5.2%` Top-1 (`48.1%` Top-8, median rank `10.0`)
   - `eg0_as10_delta` (0-ply): `64.9%` Top-1 (`90.9%` Top-8, median rank `1.0`)
   - `eg0_as4_delta` + **1-ply lookahead**: **`84.4%` Top-1 (`98.7%` Top-8, median rank `1.0`)**
3. **General `VAL_R21` (`200 b1 + 200 b2`):**
   - **0-ply stalled** near `v1.5_AS10` on the full ~22-move union (`2.62%` vs `2.56%` at `bag == 1`; `1.74%` vs `2.00%` at `bag == 2`), because 0-ply cannot mentally check combinatorial 1-turn going-out/tactical replies.
   - **1-ply exact opponent-reply minimax** (checking exact going-out plays + top-8 raw-score replies + `PASS`, zero `Q11` proposer cost!) slashed regret dramatically: on `K=8` realistic inner candidates (`N=100+100`), `eg4_1ply_sc_K8` cut `bag == 1` regret **`3.31% → 1.12%`** (`69.8 ms`) and `bag == 2` regret **`2.08% → 1.14%`** (`29.4 ms`, `17×` faster than `c_solver_b2000 + eg4`'s `510.9 ms` at `0.49%`).

### Option 1 — Outer-Root `bag 3..14` Substitution & Live `ALLETEN` Ply 22 (`zeroberry/eg0_inner.py`)
We integrated GPU-batched `BatchedEG0InnerEvaluator` into `OnlineASSearchPolicy` (`zeroberry/search.py`, opt-in, Opus-audited) and tested our Gate 0 `EG4` model directly inside real outer search:
- **755-Root `bag 3..14` Bank (`runs/r21-pre-endgame/gate1a_root_bank.json`, matched to Rung 20 Gate 2B):**
  - `v1.5` prod: `1.70 s` mean (`3.28 s` p95)
  - `eg4_0ply_q8`: **`2.33 s`** (`+0.63 s`, `36.6×` faster than exact C), **`+14.65 ± 18.97 bps/pg`** (`+0.146%` WP/game)
  - `eg4_1ply_q8` (top-3 contenders refined): **`4.58 s`** (`18.6×` faster than exact C), **`+20.07 ± 21.62 bps/pg`** (**`+0.201%` WP/game — 78% of Rung 20's `+25.77` exact C gain**, `35–20` on `bag 3..7`, `63–43` combined)
  - `c_fast_b500 + eg4_q8`: `8.41 s`, `+0.13 ± 18.61 bps/pg` (at `bud=500`, C only solves the easy 35% of cells and leaves the hard 65% to 0-ply `EG4`, losing to 100%-coverage 1-ply `EG4` at nearly 2× the cost)
- **Live Read-Only `ALLETEN` Ply 22 (`NML2` belief, `R1=64, R2=128`, `runs/r21-pre-endgame/alleten_ply22_live.json`):**
  - Proposer recall check showed `Q11` top-8 only surfaces `8K.(YE)TI` on `26%` of `8K` racks (`0%` in raw-score top-12 — it is a low-scoring blocking play), whereas `AS4` all-legal surfaces `60%` in top-12 and `AS10` all-legal surfaces `91%` in top-12 (`100%` in top-32).
  - With `AS4`/`AS10` inner proposers, **both** `c_fast_b500 + eg4_as4_12` (`22.7 s`, `ex.AEELLNT 80.48%` #1, `+3.92%` ahead of #2) and pure neural `eg4_1ply_as10_12` (`31.0 s`, `ex.AEELLNT 78.88%` #1) knocked `B6.ALLEE` completely out of the top 4 (**13×–18× faster** than Rung 20's `397.7 s`).

### 2×2 Deployment-Matched Scaling Confirmation (`480k` States, Untouched `VAL_R21_CONFIRM` `200 b1 + 200 b2`)
We generated `480,000` fresh exact `bag == 0` states (`seed >= 40M`, `50%` `ply_in_eg == 0` + `50%` searched 1-ply opponent-reply children, fixing Gate 0's `chosen[:3]` exploration drop) and evaluated Astra 6.3's clean 2×2 ablation on a brand-new untouched `400`-state `VAL_R21_CONFIRM` bank (`seed >= 45M`, `runs/r21-pre-endgame/confirm_2x2_eval.json`):

| Model (score+PASS 1-ply, `k_opp=8`) | `bag == 1` Full Union | `bag == 2` Full Union | `bag == 1` `K=8` | `bag == 2` `K=8` |
|---|---:|---:|---:|---:|
| `v1.5_Q11` | `2.22%` (`88.5%` T1) | `2.24%` (`75.5%` T1) | `1.69%` | `1.65%` |
| `v1.5_AS4` | `2.47%` (`87.5%` T1) | `2.40%` (`75.0%` T1) | `1.69%` | `1.84%` |
| `v1.5_AS10` (`3×` 7.2M ens) | `2.16%` (`89.0%` T1) | `1.56%` (`79.5%` T1) | `1.56%` | `1.36%` |
| `eg4_120k_orig_1ply` (Gate 0) | `1.56%` (`91.5%` T1) | `1.13%` (`84.5%` T1) | `1.16%` | `0.92%` |
| `eg4_120k_deploy_1ply` (dist ctrl) | `1.38%` (`92.5%` T1) | `1.16%` (`84.5%` T1) | `1.28%` | `0.86%` |
| `eg4_480k_deploy_1ply` (4× scale) | `1.62%` (`91.0%` T1) | `1.06%` (`83.5%` T1) | **`1.03%`** | **`0.83%`** |
| **`eg10_480k_deploy_1ply` (10L + 4×)** | **`1.34%` (`92.5%` T1)** | **`0.85%` (`86.0%` T1)** | `1.09%` | **`0.83%` (`87.5%` T1)** |

- **`eg10_480k_deploy_1ply` broke the sub-1% pure-neural barrier at `bag == 2` (`0.85%` full union, `0.83%` `K=8`)**, significantly beating `v1.5_AS10` (`-0.70% ± 0.55%`) and `v1.5_Q11` (`-1.38% ± 0.71%`), and `9–3` W/L over `eg4_120k_orig_1ply`.
- On live `ALLETEN` Ply 22 (`runs/r21-pre-endgame/alleten_ply22_scaled.json`), `eg10_480k_1ply_as10_12` (`48.2 s`) cleanly knocked `B6.ALLEE` out of the top 4 and picked `ex.ELLNT` (with `ex.AEELLNT`, `ex.LLNT`, `ex.ELLNT` dominating the top 4).

---

## 2. Option 2 — MAGPIE C-Wrapper Speedups (`csrc/magpie_rl.c`, `zeroberry/env.py`)

Added backward-compatible `mrl_vec_solve_endgame_v2` exposing zero-prior MAGPIE search controls (validated in `tests/test_eg0.py` + Opus audit):
- `skip_word_pruning=True` (avoids rebuilding a pruned GADDAG from the 190k lexicon on every cell — **41% of `bud=500` wall time!**),
- `first_win_fallback_moves=-1` (skips the 12-playout depth-0 greedy sweep),
- `small_tt=True` (`256 KiB` `2^14` L2-resident TT instead of `memset`-ing `4 MiB` per cell),
- `initial_window=(alpha, beta)` (absolute final-spread window, with `ValueError` guards against contradictory flags).
- **Measured speedup on `256` `bag == 0` cells (8 C threads, 100.00% WDL parity):**
  - `bud = 500`: `1.28 → 0.73 ms/cell` (**1.75× faster**, `35.5%` exact)
  - `bud = 2000`: `1.83 → 1.39 ms/cell` (**1.32× faster**, `45.3%` exact)
  - `bud = 8000`: `3.53 → 3.41 ms/cell` (`51.6%` exact)

---

## 3. Track B — Independent MIT Blood (`v0.0.24`) Endgame Solver (`solvers/blood_endgame/`)

Built a standalone, independent, MIT-licensed Scrabble `bag == 0` endgame solver in **Blood `v0.0.24`** (`--opt 3 --emit cdylib --emit-header`, no MAGPIE code copied or translated) without search heuristics first, and benchmarked it apples-to-apples against identical hand-written Clang `-O3` C11 (`ref_c_solver.c`) and Stock MAGPIE (Opus-audited details in `solvers/blood_endgame/BENCHMARK.md`):
- **100.00% exact parity vs MAGPIE:** `250/250` move generation (`273,525/273,525` moves, 0 discrepancies) and `183/183` exact minimax spreads (`1v1..7v1`, blanks, passes, 6-zeros, ties); **bit-for-bit identical** node/movegen counts (`402,926` / `64,252`) to `ref_c_solver.c`.
- **Blood vs C11 codegen:** **`1.010×`** on Suite A (`1959.9 ms` vs `1939.6 ms`, `1.014×` Suite B, `1.038×` on a 10.4M-node stress check; `1.011×` pure movegen under `x86-64-v3`; `1.19×` under `-march=native --lto thin`), with **0 heap allocations / 0 buffer copies** in the search loop (`@budget` verified) and **`89.9%` of bounds checks proved away statically** before LLVM (`blood profile --prove`).
- **Comparison vs Stock MAGPIE:** On the 182-position Suite B (excluding 1 outlier that takes 69% of bare alpha-beta movegens), MAGPIE is **`4.64×` faster (`4.53×` fewer movegens)**; including that outlier on Suite A (183 positions, filtered by MAGPIE's 0.05s cap), MAGPIE is **`13.93×` faster (`14.10×` fewer movegens)** — confirming the gap is search heuristics (PVS/negascout, aspiration windows, TT/PV ordering, best-reply shortcuts, incremental movegen), not C vs Blood.
- **Multi-threaded scaling (zero `std.Unsafe`, reproducible `benchmark.py` 256-pos suite):** `std.tasks.PoolTasks` + `Atomic<u64>` work-stealing scales to **`15.55×` @ 16T (`97.2%` efficiency)** and **`26.73×` @ 32T (`83.5%`, `876k mg/s`)** with 100% deterministic node counts (dipping to `23.3×` @ 64T on the short ~100 ms burst due to 480 MiB fresh worker allocation; ad-hoc saturated bursts reached ~31.6× @ 32T).
