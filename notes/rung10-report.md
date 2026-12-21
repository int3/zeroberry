# Zeroberry Rung 10 Report — Deterministic `MovegenBudget`, Continuous $\tau(b)$ Verdict & Exact `bag 1/2` Branch-and-Bound

**Date:** 2026-12-21  
**Hardware:** 8× NVIDIA H100 80GB (224 CPUs)  
**Baseline:** `Zeroberry v1.1` (`R8-Champ-Z4a`, `9f1f070` / `76277e9`), following the pre-registered `4,096`-pair held-out `TEST` victory over uncapped `MacondoZig v1.0.2 bestbot-infer (inferbudget=1000)` (`51.32% ± 0.83%`, `+3.11σ`, `p = 0.00188`, `+9.2 Elo`; `6059c7a`).  
**Advisors & Audits:** Joint **Fable + Astra 6.3** design & anti-eyeballing pre-launch review; **Opus** post-implementation C/Python/statistics audit.

---

## Executive Summary

Rung 10 closed out Zeroberry's three remaining search-engineering and statistical loose ends without adding any unablated heuristics or new neural checkpoints:

1. **Deterministic Endgame `MovegenBudget` (Pillar 1):**
   - Audited all 4 legacy wall-clock endgame timers across `96` real `v1.1` `TRAIN` games (`542,527` `late_eg_solve` calls; `runs/r10-endgame-budget-audit/audit.json`): `late_eg_solve` (`10/30 ms`) hit its wall-clock cap **`49.9%`** of the time on H100 (`50.1%` exact).
   - Fixed an upstream MAGPIE bug (`endgame_solve_inline` never propagated `gen_get_movegen_budget()` to `solver->movegen_budget`, leaving `solver_steps_depth_by_two` wrongly `true`), exposed MAGPIE's true `proved_exact` (`root_pure`) flag as `is_exact`, and added Opus's root `bag == 0` `first_win` proven-loss guard (`lead_now + fw_sp >= 0`).
   - Replaced all 4 wall-clock timers with principled, hardware-invariant `MovegenBudget` defaults calibrated directly from `F⁻¹(p_legacy)` with `0.00%` `d<1` aborts and `wdl_err <= legacy`: **`late_eg = 8,000`**, **`bag1 = 32,000`**, **`bag2 = 32,000`**, **`root bag0 = 256,000`** (`2.1×` faster than `1000/3000 ms` with `0.0%` move disagreement). Verified bit-identical `4t == 1t` determinism across threads (`tests/test_endgame_solver.py`).
2. **Definitive Continuous $\tau(b)$ Study (Pillar 2):**
   - Collected `16,363` production-matched split-half rows across `632` independent `TRAIN` games (`R_half = 128`, deterministic `MovegenBudget`, paired Belief ON vs OFF, paired Stage 2 vs Stage 3; `runs/r10-continuous-tau/cv_report.json`) and evaluated all top models on an independent **`200`-game (`3,396`-turn) `VAL` disagreement-only decision-regret bank** (`R_ref = 256`; `runs/r10-continuous-tau/decision_bank.json`).
   - **Verdict: Keep the frozen 4 self-play buckets (`M2_frozen`: `[0.0098, 0.0176, 0.0341, 0.0861]`).** No pure-1D continuous $\tau(b)$ beats the 4 buckets in 5-fold game-grouped CV or decision regret because `bag = 7|8` (`4.8×` $\tau^2$ jump from `late_peg_all_legal`) and `bag = 14|15` (`terminal+EG` vs `2-ply AS`) are discrete search-regime discontinuities, and `34|35` already captures ~99% of the smooth midgame decay to the `~0.009` floor. Bernoulli $p_0$-scaling ($\tau(b,p_0) = c(b)\sqrt{4p_0(1-p_0)}$) won squared split-half CV (`-0.370 [-0.643, -0.110]* × 1e-4`) but trended negative on real move flips (`-0.78` to `-1.02 bps/turn`).
3. **Exact `bag == 1/2` Adaptive-`k_min` Branch-and-Bound + Combined `VAL` Proof (Pillar 3):**
   - Combined `76277e9`'s multi-candidate Anchor Wave 0 and `_run_late_playout_loop` CPU/GPU overlap with zero-magic-constant adaptive-`k_min` Phase-2 full-width batching (`np.searchsorted(cum_p, target)`), `inc_perfect` tie-break pruning, and `[0, 1]` FP32 softmax clipping (`2.00×` speedup on `bag == 1` with `38.6%` worlds pruned; `1.04×` on `bag == 2` with `24.2%` pruned; `30/30` exact move agreement in isolated tests).
   - **Pre-registered `1,024`-pair (`2,048`-game) paired `VAL` H2H (`runs/r10-val-h2h-det-bnb/eval.json`, `--peg-prefix-bag 14`):** `R10-Det-BnB` vs. `v1.1-Legacy-Timers` finished **`WR = 49.88% ± 0.44%` (`z = -0.55`), `Spread = -0.04 ± 0.48 pts` (`z = -0.16`)**, confirming complete strength neutrality under sub-`±0.5%` CI.

---

## 1. Pillar 1 — Legacy Timer Cap-Hit Audit & `MovegenBudget` Calibration

### 1.1 Measured Legacy Wall-Clock Behavior on H100 (`96` real `v1.1` `TRAIN` games)

Harvested from `seed 1_200_000..1_200_095` via [scripts/r10_audit_endgame_budgets.py](../scripts/r10_audit_endgame_budgets.py) (`runs/r10-endgame-budget-audit/audit.json`):

| Solver Role | Legacy Timer | Calls Observed | Exact Rate (`is_exact`) | Cap-Hit Rate | Legacy Movegens (mean / p50 / p95 / max) |
|---|---|---:|---:|---:|---|
| `late_eg_solve` (`bag 3..14`) | `10 / 30 ms` | `542,527` | `50.1%` | **`49.9%`** | `3,696 / 3,571 / 9,027 / 28,066` |
| `bag == 1` exact PEG | `30 / 100 ms` | `8,694` | `57.7%` | **`42.3%`** | `11,229 / 11,481 / 29,212 / 71,908` |
| `bag == 2` exact PEG | `50 / 150 ms` | `16,617` | `64.3%` | **`35.7%`** | `14,862 / 14,240 / 43,395 / 119,995` |
| Root `bag == 0` (spread) | `1000 / 3000 ms` | `273` | `83.2%` | **`16.8%`** | `114,824 / 1,284 / 734,476 / 1,568,494` |

### 1.2 Principled `MovegenBudget` Selection (`F⁻¹(p_legacy)`, `0.00%` `d<1`, `wdl_err <= legacy`)

Replayed sampled CGPs across `1M–4M` reference solves and a full `MovegenBudget` sweep (`500 .. 2,000,000`). The prefix property (`exact(B)` matching `ref_exact & (ref_mg <= B)`) held at **`99.6–100.0%`** across all 4 roles:

| Role | `F⁻¹(p_legacy)` | Selected `MovegenBudget` | Exact Rate (New vs. Legacy) | `d < 1` Aborts | WDL Err (New vs. Legacy) | Speed / Movegens vs. Legacy |
|---|---:|---:|---:|---:|---:|---|
| `late_eg_solve` (`n=768`) | `8,331` | **`8,000`** | `50.1%` vs. `46.1%` | `0.00%` *(4k had 3.26%)* | `0.96%` vs. `1.44%` | `28.7 ms` vs. `26.7 ms` (`mg 4,601` vs. `3,696`) |
| `bag == 1` (`n=384`) | `34,833` | **`32,000`** | `57.4%` vs. `57.7%` | `0.00%` | `0.00%` vs. `0.00%` | `sp_mae 2.66` vs. `2.81` |
| `bag == 2` (`n=384`) | `26,473` | **`32,000`** | `64.6%` vs. `63.1%` | `0.00%` | `0.00%` vs. `0.00%` | **`65.8 ms` vs. `72.9 ms`** (`mg 13,135` vs. `14,862`) |
| Root `bag == 0` (`n=273`) | `228,728` | **`256,000`** | `83.5%` vs. `83.2%` | `0.00%` | `0.00%` (`0.0%` move disagree) | **`202 ms` vs. `421 ms` (`2.1×` faster!)** |

### 1.3 C / MAGPIE & Search Correctness Fixes

- **Patch ([csrc/patches/magpie_endgame_inline_movegen_budget.patch](../csrc/patches/magpie_endgame_inline_movegen_budget.patch)):**
  1. Sets `solver->movegen_budget = gen_get_movegen_budget()` inside `endgame_solve_inline` (and clears it to `NULL` on exit), fixing upstream MAGPIE's `solver_steps_depth_by_two` bug under `MovegenBudget`.
  2. Exposes `atomic_int proved_exact` (`root_pure == true`) via `endgame_ctx_get_is_exact(const EndgameCtx *)`.
- **C/Python ABI (`csrc/magpie_rl.h`, `csrc/magpie_rl.c`, `zeroberry/_lib.py`, `zeroberry/env.py`):** Added `mrl_vec_solve_endgame_ex` with `movegen_budget`, `out_eff_plies`, `out_is_exact`, `out_movegens_spent`, `out_nodes_searched`. `VecGameEnv.solve_endgame` raises `ValueError` if positive `movegen_budget` is mixed with wall-clock time limits.
- **Root `bag == 0` `first_win` fixes (`zeroberry/search.py`):** Skip redundant `first_win` re-solve when the spread solve already proved `is_exact`; when re-solving with `first_win`, adopt an exact `fw` move only if `lead_now + fw_sp >= 0` (preventing an arbitrary proven-loss fail-low move from overwriting a deeper spread-maximizing move).

---

## 2. Pillar 2 — Definitive Continuous $\tau(b)$ Study

### 2.1 Corpus & Design ([scripts/r10_continuous_tau_collect.py](../scripts/r10_continuous_tau_collect.py), [scripts/r10_continuous_tau_analyze.py](../scripts/r10_continuous_tau_analyze.py))

Collected `16,363` split-half candidate-delta rows across `632` independent `TRAIN` games (`seed 1_500_000..1_500_639`, strictly 1 sampled turn per game per structural stratum, `R_half = 128`, pure WP, deterministic `MovegenBudget` `8k/32k/32k/256k`, independent `Belief v2` particle draws per half):
- Primary Stage-2 Belief-ON corpus: **`6,609` rows across `595` games**
- Paired Stage-2 Belief-OFF corpus (identical positions & CRN seeds): **`8,101` rows**
- Paired Stage-3 (`as_sym_de_ply2`) Belief-ON corpus on `bag >= 15`: **`1,653` rows**

### 2.2 Fine-Binned Empirical $\tau(b)$, Belief ON/OFF, and Stage 2 vs. Stage 3

| Bag Bin | Rows (`Games`) | Empirical $\hat\tau(b)$ (`95%` Game-Clustered CI) | Structural Regime |
|---|---:|---|---|
| `3..4` | `439` (`90`) | `0.1037 [0.0804, 0.1287]` | Regime A: all-legal PEG (`bag <= 7`) + terminal/EG |
| `5..7` | `946` (`190`) | `0.0835 [0.0692, 0.0984]` | *(**4.8× jump in $\tau^2$ at `7\|8`** from `late_peg_all_legal`)* |
| `8..10` | `553` (`123`) | `0.0383 [0.0308, 0.0453]` | Regime B: top-24 AS + terminal/EG (`bag <= 14`) |
| `11..14` | `813` (`182`) | `0.0299 [0.0225, 0.0366]` | *(switch at `14\|15` from terminal+EG to 2-ply neural leaf)* |
| `15..21` | `640` (`142`) | `0.0202 [0.0158, 0.0245]` | Regime C: top-24 AS + 2-ply neural leaves |
| `22..34` | `1,142` (`255`) | `0.0131 [0.0111, 0.0153]` | Smooth decay toward early-game floor |
| `35..50` | `721` (`158`) | `0.0128 [0.0107, 0.0148]` | Approaching floor |
| `51..68` | `675` (`147`) | `0.0087 [0.0070, 0.0105]` | Asymptotic floor (~`0.009`) |
| `69..86` | `680` (`148`) | `0.0091 [0.0074, 0.0106]` | Asymptotic floor (~`0.009`) |

- **Paired Belief ON vs. OFF:** Belief ON significantly increases $\tau^2$ on `bag 3..7` (`0.0904 vs 0.0821`, `Δτ² = +1.42e-3 [+0.37e-3, +2.57e-3]`) and `bag 35..86` (`0.0104 vs 0.0090`, `Δτ² = +2.65e-5 [+0.60e-5, +4.61e-5]`), confirming Belief v2 injects real opponent-rack signal invisible to static AS.
- **Paired Stage 3 vs. Stage 2 (`bag >= 15`):** Identical to 4 decimal places (`bag 15..34`: `0.0175 vs 0.0175`, `Δτ² = +2.0e-7`; `bag 35..86`: `0.0089 vs 0.0089`, `Δτ² = -1.5e-6`). Sharing one $\tau$ across Stage 2 and Stage 3 is exact.
- **Variance-floor ablation (`M2_4buckets` OOF):** At `R_half = 128` (and shipped `R = 256/384`), `0.01/R` dominates `se_floor_wp² = 2.5e-5` (crossover `R = 400`, so `se_floor_wp` is inert), while removing `0.01/R` significantly hurts held-out predictive loss (`+0.004 [+0.002, +0.007] × 1e-4`).

### 2.3 5-Fold Game-Grouped CV vs. Independent `VAL` Decision-Regret Bank

Evaluated 20 models on 5-fold game-grouped CV (`runs/r10-continuous-tau/cv_report.json`, predictive shrinkage loss vs. `M2_4buckets`) and evaluated the 8 key models across **`200` fresh independent `VAL` games (`3,396` production Stage-1→2→3 searched turns, `seed 500_000..500_199`)** via [scripts/r10_tau_decision_bank.py](../scripts/r10_tau_decision_bank.py) (`R_ref = 256` deeper independent CRN referee: 4-ply `as_ply4` on `bag >= 15`, `16k`-budget terminal+EG on `bag <= 14`):

| Model | 5-Fold CV `ΔLoss` vs. `M2_4buckets` (`1e-4`) | `ΔVarMSE` (`1e-6`) | `VAL` Disagreements vs. `M2_frozen` (`n=3,396`) | `VAL` Decision Regret vs. `M2_frozen` (`bps / turn`, `95%` CI) |
|---|---:|---:|---:|---:|
| **`M2_frozen`** (`v1.1` `[0.0098, 0.0176, 0.0341, 0.0861]`) | `+0.032 [-0.013, +0.086]` | `-0.29` | baseline (`0.00%`) | **`0.00` (baseline)** |
| `M2_4buckets` (R10 refit 4-bucket) | `0.000` | `0.00` | `24` (`0.71%`) | `-0.35 [-1.01, +0.25]` |
| `M0_scalar` (single constant) | `+3.036 [+1.881, +4.355]*` | `+9.78*` | — | — |
| `M1_3regimes` (3 regimes, no `34\|35` split) | `+0.023 [+0.003, +0.044]*` | `+0.00` | — | — |
| `M3_3reg_pl` (3-regime floored power law) | `+0.017 [-0.055, +0.102]` | `+0.22` | `37` (`1.09%`) | `-0.38 [-0.96, +0.16]` |
| `M4_3reg_spline` (3-regime log-spline, inner-CV $\lambda$) | `+0.083 [-0.050, +0.260]` | `+0.67` | `38` (`1.12%`) | `-0.55 [-1.07, -0.07]*` |
| `M5_3reg_iso` (3-regime isotonic, 0 hyperparams) | `+0.074 [-0.078, +0.266]` | `+0.35` | `63` (`1.86%`) | `+0.03 [-0.67, +0.74]` |
| `M7_sqrtp0x_M2_4buckets` ($\times\sqrt{4p_0(1-p_0)}$) | `-0.307 [-0.618, +0.005]` | `-9.76*` | `80` (`2.36%`) | `-0.95 [-2.30, +0.22]` |
| `M7_sqrtp0x_M4_3reg_spline` | `-0.327 [-0.614, -0.038]*` | `-8.59*` | `105` (`3.09%`) | `-1.02 [-2.34, +0.20]` |
| `M7_sqrtp0x_M5_3reg_iso` (exact weighted PAV) | **`-0.370 [-0.643, -0.110]*`** | **`-8.57*`** | `94` (`2.77%`) | `-0.78 [-2.00, +0.31]` |

*(Nested-CV continuous exponent $\gamma \in [0, 2]$ for $[4p_0(1-p_0)]^\gamma$ selected $\gamma \in [0.75, 1.0]$ on every fold and matched `M7_sqrtp0x_M5_3reg_iso` at `-0.370 [-0.630, -0.119]* × 1e-4`; direct paired CV of `M7_sqrtp0x_M5_3reg_iso` vs. `M7_sqrtp0x_M2_4buckets` was `-0.064 [-0.215, +0.081] × 1e-4`, showing ~83% of the CV gain came from the $p_0$ link rather than isotonic vs. 4 buckets.)*

**Why `M7_sqrtp0x` won split-half squared CV yet lost on move decisions:**
- Split-half squared loss $\mathbb{E}[(\hat d_A - d_B)^2]$ rewards fitting reproducible 2-ply rollout bias $\beta$ common to halves A and B, and is dominated by large-magnitude residuals at `p0 ≈ 0.50`.
- To preserve marginal variance, `M7_sqrtp0x` inflates $\tau$ by `1.3–1.8×` in close games (`0.20 <= p0 <= 0.80`) and shrinks $\tau$ in lopsided games (`< 0.20` or `> 0.80`). In the decision bank (`M7_sqrtp0x_M2_4buckets` vs. `M2_frozen`), it lost on **both** halves: **`-0.58%` per flip** on close games (`36` flips, under-shrinking biased 2-ply rollouts vs. the stronger `10L×3+TTA` AS prior) and **`-0.26%` per flip** on lopsided games (`44` flips, over-shrinking rescue plays against the `0.01/R` floor). Because rollout variance $s^2 = \operatorname{Var}(w_k - w_0)/R$ already scales naturally with $p_0(1-p_0)$, keeping $\tau$ constant in $p_0$ sits right on the decision optimum.

---

## 3. Pillar 3 — Exact `bag == 1/2` Adaptive-`k_min` Branch-and-Bound & Paired `VAL` Neutrality Proof

- **Algorithm (`zeroberry/search.py`):** Merged `76277e9`'s multi-candidate Anchor Wave 0 and `_run_late_playout_loop` CPU/GPU overlap with **adaptive-`k_min` Phase-2 full-width batching**: for each live candidate `m`, compute the exact minimum number of next draws `k_need(m)` needed for `ub` to drop below `inc_lb` via `np.searchsorted(cum_p, target)`, pack all live candidates up to `S = sim_batch_size`, prune in bulk (including `inc_perfect` tie-break pruning), and clip `[0, 1]` on FP32 fallback leaves. Zero magic `k_per` constants.
- **Isolated GPU benchmark (`15 + 15` production `v1.1` positions, `4` threads, `MovegenBudget 32k`):**
  - `bag == 1`: **`15/15` exact move agreement**, `62.87 s → 31.50 s` (**`2.00×` faster**), `640 / 1,658` (`38.6%`) worlds pruned.
  - `bag == 2`: **`15/15` exact move agreement**, `126.25 s → 121.77 s` (**`1.04×` faster**), `1,769 / 7,307` (`24.2%`) worlds pruned.
- **Combined Pre-Registered Paired `VAL` H2H (`runs/r10-val-h2h-det-bnb/eval.json`, `VAL_SEED = 100_000`, `1,024` pairs = `2,048` games, `--peg-prefix-bag 14`):**
  - Side A (`R10-Det-BnB`: deterministic `MovegenBudget 8k/32k/32k/256k` + adaptive-`k_min` BnB + `first_win` proven-loss guard + `M2_frozen`) vs. Side B (`v1.1-Legacy-Timers`: `10/30ms`, `30/100ms`, `50/150ms`, `1000/3000ms`, BnB OFF):
  - **Win Rate:** **`49.88% ± 0.44%`** (`z = -0.55`)
  - **Spread:** **`-0.04 ± 0.48 pts`** (`z = -0.16`), `bag0_mean_lead = -0.07 pts` (`50.37%`)
  - **Late-game (`bag <= 14`) latency:** `p50 461 ms` vs. `456 ms`, `mean 14,637 ms` vs. `13,939 ms` (`+5%` on `bag <= 14`, i.e. `~+1.5%` full-game, buying 100% cross-hardware determinism).
- **Defaults updated:** `scripts/eval_vs_macondo.py`, `scripts/serve_zeroberry_custom_bot.py`, and `scripts/calibrate_search_tau.py` now default to deterministic `MovegenBudget` (`256k / 8k / 32k / 32k`) and `search_bag12_bnb=True` (pass `0` / `--no-search-bag12-bnb` for legacy timers).
