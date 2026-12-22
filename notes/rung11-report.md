# Rung 11 Report — Zero-Regression Consumer & H100 Speedups + Rung 12 Strength Diagnostics

**Date:** 2026-12-21 – 2026-12-22
**Hardware:** 8× NVIDIA H100 80GB (`NWL23`, strictly zero-prior)
**Baseline:** Frozen `Zeroberry v1.1` (`R8-Champ-Z4a`, `int3/zeroberry@v1.1`) + Rung 10 deterministic `MovegenBudget` (`8k / 32k / 32k / 256k`) & adaptive-`k_min` `bag 1/2` BnB (`52143f4`).

---

## Executive Summary

Following a joint Fable + Astra 6.3 strategic review, we split our post-Rung 10 roadmap into **Rung 11 (behavior-preserving / non-inferior speed levers + zero-training strength diagnostics)** followed by **Rung 12 (strength improvements guided by measured ceilings)**.

Rung 11 delivered four cleanly isolated, Pareto-calibrated speedups (`A0`, `A2`, `C1`, `B1`) that stack into **`R11-Fast`**:

- **Pre-registered `512`-pair (`1,024` full-game, `peg_prefix=0`) paired `VAL` H2H (`offset 20000`, `runs/r11-val-h2h-fast-vs-v11/eval.json`):**
  - **Win Rate:** **`49.85% ± 1.43%`** (`z = -0.20`)
  - **Spread:** **`+0.80 ± 2.35 pts`** (`z = +0.67`), **Bag-0 Mean Lead:** **`+0.89 pts`**
  - **H100 Move Latency (32w cluster load, vs. `B` already carrying `A0 + CUDA overlap`):** **`p50` `1,840 ms → 1,108 ms` (`1.66×` incremental)**, `mean` `5,941 ms → 5,315 ms`.
- **Single-game steady-state H100 profile (`6` full games):**
  - `A0 + CUDA overlap` baseline: `mean = 8.70 s`, `p50 = 1.67 s`, `mid = 2.02 s`, `late = 25.72 s`
  - `R11-Fast` (`combo_fast`): **`mean = 4.78 s` (`1.82×`), `p50 = 0.83 s` (`2.01×`), `mid = 0.94 s` (`2.15×`), `late = 16.08 s` (`1.60×`)**
  - On **Apple M4 Mini**, `A2` cuts fine `ZeroBerry-Q` move-head FLOPs by **`18.5×`** across `87%` of `Q` calls (`Q` was `42.2%` of M4 wall time), `C1` cuts `40.9%` of midgame Stage-2 worlds + `25.3%` of Stage-3 worlds, and `B1` halves `AS-4L160` rollout evaluations in both Stage 3 and late game.

---

## Pillar 1 — `A0`: Exact Deterministic `ZeroBerry-Q` Algebra & CUDA EG/GPU Overlap

- **Deterministic sparse valid-tile gather on CUDA (`zeroberry/models/qnet.py`):** Extended MPS's sparse valid-tile gather (`~27%` of `[T, win_len]` slots are valid tiles) to CUDA eager inference (`not torch.compiler.is_compiling()`), replacing floating-point atomic `index_add_` with collision-free per-slot addition over `local_k ∈ {0..6}` (each Scrabble move places `≤ 7` tiles -> unique `move_id` per slot -> **100% bit-deterministic**, zero FP32 `cumsum` cancellation, FP32 accumulation).
- **Direct `B == 1` leave projection (`zeroberry/models/qnet.py`):** Uses `leave_f @ tile_ctx[0]` instead of `tile_ctx.index_select(0, env_idx)` on single-board calls, avoiding `[T, 27, 32]` copies on root/M4 single-board inference.
- **Parity & Speed:** FP32 max diff vs. CPU dense gather is **`3.58e-7`** (WP) / **`3.43e-5`** (spread) at `B=8` and **`2.38e-7`** at `B=1`. End-to-end `_score_csr_tensors_with_probs` (`B=256`, `302,912` CSR moves, BF16 eager) dropped **`25.42 ms → 17.18 ms`** (`1.48×` total `Q`, `~1.9×` CSR scoring).
- **CUDA EG/GPU Overlap (`zeroberry/search.py`):** Enabled `_overlap_eg_gpu = True` on CUDA (overlapping pure-C `solve_endgame` threads on `bag == 0` worlds with GPU neural rollouts on disjoint `bag > 0` worlds). Verified **100% bit-identical** on CUDA (`3.23×` faster on a `bag == 4` turn).

---

## Pillar 2 — `A2`: Frozen-Trunk `CoarseQHead` (`ce_top1_nlv8`, 13.4K Params)

`ZeroBerry-Q`'s CSR move head (`145k` FLOPs/move) accounted for `42.2%` of Apple M4 latency (`29.1 s`) and `15.1%` on H100. We added a tiny frozen-trunk coarse pre-filter (`CoarseQHead`, `13,383` params) consuming `Q11-S`'s already-encoded `(cls_h, sq_q, tile_ctx)` via a 2-channel rank-16 bilinear `(square, tile, blank)` scalar LUT `[B, 225, 54, 2]`, an `n_lv`-dim contextual+static leave projection, and 9 move scalars into a `[20 → 32 → 1]` MLP with FP32 final logit + 2-bucket segmented top-`K` (`select_coarse_topk`, `≤ 2× T` memory even on `24k`-move blank boards), followed by **exact frozen `Q11-S`** on the `B × K` survivors.

### Guardrails (Zero-Prior, Opt-In Isolation & Opus Spot-Check Fixes)
- **Strictly opt-in (`use_coarse_filter: bool = False`):** Activated ONLY at inner-rollout call sites in `zeroberry/search.py`; root `B=1`, `rack_infer.py`, `belief.py`, `belief_rerank.py`, and `crn_sim.py` are 100% untouched.
- **In-distribution `bag >= 1` guard:** Falls back to exact `Q11-S` on `bag == 0` fallback worlds (never out-of-distribution).
- **Pass force-retention & parent-trunk pairing:** Legal `pass` (`move_type == 2`, 1 slot/board) is always retained; pruned moves are masked to `-1e9` on both `rank_t` and `sp_pts_t`; checkpoints stamp and verify `q_trunk_sha256` on load (`231dd962751ef5a6` for `v1.1` `Q11-S`).
- **Exact permutation invariance:** Verified on BOTH scores and survivor sets in `tests/test_qnet_and_replay.py`.

### Controlled 6-Arm Loss & `n_lv` Sweep (`32,482` Train / `4,121` Disjoint Val Boards from `1,536 / 192` `TRAIN` Games)

| Arm (`13.0–13.4K` params) | `K=32` top-1 miss / `L_Q` / exch (`n=112`) | `K=48` top-1 miss / `L_Q` / exch | **`K=64` top-1 miss / `L_Q` / exch** | `K=64` `AS-4L` `k=4` / `k=8` miss |
|---|---|---|---|---|
| `ce_top1_nlv4` | `0.53%` / `0.35 bps` / `2.68%` | `0.41%` / `0.22 bps` / `1.79%` | `0.32%` / `0.14 bps` / `0.89%` | `0.11%` / `0.94%` |
| **`ce_top1_nlv8`** *(winner)* | **`0.41%` / `0.26 bps` / `0.00%`** | **`0.22%` / `0.07 bps` / `0.00%`** | **`0.07%` / `0.04 bps` / `0.00%`** | **`0.08%` / `0.54%`** |
| `prefix_wp_nlv4` | `0.95%` / `0.78 bps` / `5.36%` | `0.44%` / `0.54 bps` / `0.00%` | `0.39%` / `0.50 bps` / `0.00%` | `0.21%` / `2.14%` |
| `prefix_wp_nlv8` | `0.73%` / `0.26 bps` / `1.79%` | `0.36%` / `0.08 bps` / `0.00%` | `0.27%` / `0.05 bps` / `0.00%` | `0.03%` / `1.20%` |
| `prefix_wp_norm_nlv4` | `1.19%` / `0.77 bps` / `0.89%` | `0.80%` / `0.09 bps` / `0.00%` | `0.61%` / `0.04 bps` / `0.00%` | `0.05%` / `3.48%` |
| `prefix_wp_norm_nlv8` | `1.33%` / `0.61 bps` / `1.79%` | `0.90%` / `0.52 bps` / `0.00%` | `0.80%` / `0.48 bps` / `0.00%` | `0.08%` / `3.48%` |

- Pure zero-hyperparameter hard-argmax CE with `n_lv = 8` (`ce_top1_nlv8`) achieved **`99.93%` exact `Q11-S` #1 hit (`3` misses in `4,121` boards), `112/112` (`100.00%`) exchange hits, and `0.04 bps` `L_Q_wp` at `K=64`**, cutting full eager `_score_csr_tensors_with_probs` from `25.42 ms → 14.43 ms` (`1.76×` total `Q` on H100, `18.5×` fewer fine-head FLOPs on M4).

---

## Pillar 3 — `C1` (Midgame EB EOC Racing) & `B1` (`opp_as_k=2`, `late_rollout_as_k=4`)

### Offline Shadow Racing (`160` `TRAIN` games, `1,452` searched turns, 50/50 tune/confirm split; `runs/r11-wave1-shadow-racing/`)
- **SWOR Empirical-Bernstein (`s2_mid`):** Saved only `0.1% / 1.4% / 3.6%` at `α = 1e-3 / 1e-2 / 5e-2` (worst-case `[0,1]` range bound is `~10×` looser than CRN paired differences). **Rejected.**
- **Empirical-Bayes Expected-Opportunity-Cost (EOC) whole-stage exit (`looks = [96, 192, 288, 384]`):**
  - `s2_mid`: `eps=1.0 bps` saves **`36.7%`** worlds (`0.05 bps` confirm regret); **`eps=2.0 bps` saves `40.9%` (`0.08 bps` regret, `0.92%` flips)**.
  - `s3_mid`: `eps=1.0 bps` saves **`20.7%`** (`0.03 bps` regret); **`eps=2.0 bps` saves `25.3%` (`0.35 bps` regret)**.
  - `s2_late` (`bag 3..14`): `1.10..4.03 bps` regret even at `eps=0.5 bps` due to binary `{0,1}` endgame tails. **Explicitly disabled on late game.**
- Implemented in `OnlineASSearchPolicy._eval_worlds_with_eoc` (pre-sampled RNG/leaves, exact pooled finite-population variance scale, `se_floor_wp` / `0.01/R` floor, disabled under `use_spread` or `use_draw_cv`).

### High-Precision CRN Root-Decision Bank (`128` Independent `VAL` Games, `227` Independent Roots; `runs/r11-decision-bank/bank.json`)

| Variant | Midgame (`n=121` roots, `bag 15..75`) flips / `dWP` (bps) | Late (`n=106` roots, `bag 3..14`) flips / `dWP` (bps) |
|---|---|---|
| `a2_k32` (`CoarseQHead K=32`) | `0.0% (0)` / **`+0.00 ± 0.00`** | `8.5% (9)` / `-0.90 ± 8.09` |
| `a2_k48` (`CoarseQHead K=48`) | `0.0% (0)` / **`+0.00 ± 0.00`** | `4.7% (5)` / `-3.12 ± 7.88` |
| **`a2_k64` (`CoarseQHead K=64`)** | **`0.0% (0)` / `+0.00 ± 0.00`** | **`2.8% (3)` / `-0.66 ± 7.09`** |
| `c1_1bps` (`EOC = 1.0 bps`) | `0.8% (1)` / `+0.15 ± 0.30` | *(identical to base)* |
| **`c1_2bps` (`EOC = 2.0 bps`)** | **`1.7% (2)` / `+0.07 ± 0.34`** | *(identical to base)* |
| **`b1a_lk4` (`late_rollout_as_k = 4`)** | *(identical to base)* | **`8.5% (9)` / `+3.50 ± 14.72`** |
| **`b1b_ok2` (`opp_as_k = 2`)** | **`2.5% (3)` / `-0.27 ± 0.78`** | *(identical to base)* |
| `combo_safe` (`K=48, EOC=1 bps, ok=2`) | `4.1% (5)` / `-0.20 ± 0.85` | `4.7% (5)` / `-3.12 ± 7.88` |
| `combo_fast` (`K=32, EOC=2 bps, ok=2, lk=4`) | `4.1% (5)` / `-0.20 ± 0.85` | `13.2% (14)` / `+15.29 ± 15.52` |

*(Note: `base` always ran first per root in `bank.json`, biasing bank timing toward warmup; unbiased steady-state latency was measured in the 6-game isolated profile and the 512-pair H2H above.)*
- **`6L192` Stage-2 leaf rejected:** `v1.1` already runs `search_leaf_fast_single=True` (1 of 3 `10L` models, RMSE `0.246% WP / 0.382 pts` vs. 3-model teacher), whereas `6L192` had `4.5×` worse RMSE (`1.104% WP / 1.679 pts`).

---

## Pillar 4 — Wave 1 Strength Diagnostics (Guiding Rung 12)

Evaluated on `256` fresh `TRAIN` games (`6,345` turns, `sanity=5301/5301`; `runs/r11-wave1-diagnostics/diagnostics.json`):
1. **`#1` AIVAT Draw-Luck Variance Feasibility (`CachedVLeaf-10L`):** Exact zero-mean (`WP mean=-0.00020 se=0.00084`, `SP mean=-0.179 se=0.171`). `m=16` matches `m=128`: `R²(SP)=32.5%` (`1.48×`), `R²(WP)=28.4%` (`1.40×`), `beta* ≈ 1.02–1.09`, with `24.9%` out-of-`[0,1]` WP excursions (requiring linear unclipped loss / Brier or MSE).
2. **`#2A` POV Calibration Audit (+ 1-min Selector × Evaluator Follow-Up):** All `AS-10L` models carry a genuine **`+3.15% WP / +6.6 pts`** mover-optimism bias in midgame (`bag >= 15`, `sym p_t + p_{t+1} - 1 = +6.4%`) even when evaluated on independent `Q-only` moves (and `+1.89%` on random top-8 Q moves), originating from 2-ply CRN distillation targets vs. weaker inner replies; `CachedVLeaf-10L` (trained on pure zero-sum terminal outcomes) is substantially better calibrated (`+1.27%` on `Q-only`, `-1.11%` on random top-8).
3. **`#2B` `ZeroBerry-Q` Top-24 Blind-Spot Survey (`128` games, split-world unbiased):** `AS#1` outside `Q` top-24 occurs on only `0.1%` (`bag >= 35`), `1.1%` (`15..34`), and `1.8%` (`8..14`) of turns, with unbiased missed WP `≤ +0.46 bps/turn` (negative on `bag >= 35` and `8..14`). **Killed.**
4. **`#3` Sim-Residual Covariance (R10 `16,363`-row corpus):** Off-diagonal / diagonal ratio `0.47–0.63` matches independent candidate-0 differencing (`0.50`). **Killed.**

---

## Verification & Next Step (Rung 12)

- **Unit Tests:** `58/58` core tests pass (plus new `CoarseQHead` permutation-invariance, opt-in isolation, pass-retention, `bag == 0` guard, skewed blank-board top-`K`, and `EOC` RNG-parity tests).
- **Opus Spot-Check:** All High/Medium code findings resolved (deterministic `local_k` CUDA segment sum, `bag >= 1` coarse guard, single LUT precompute, parent `q_trunk_sha256` verification, exact pooled EOC SE + floor + `use_draw_cv` guard).
- **Next (Rung 12):** Run the 128-game ceiling diagnostic (`scripts/r12_ceiling_diagnostic.py`) comparing Stage-1 bypass, Stage-2 `as_sym_de_ply2`, `4×` worlds, and true-rack belief ceiling before committing Rung 12 training compute.
