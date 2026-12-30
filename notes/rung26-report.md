# Rung 26 Report — `v1.6` Freeze, `Static-All-KV` Audit (Track A) & Firewalled Real-Opponent Midgame Belief Scoping (Track B)

**Date:** 2026-12-28
**Hardware:** 8× NVIDIA H100 80GB (`224` vCPU Xeon 8480+ KVM)
**Parent baseline:** Frozen `v1.6` (`R24-Full`: `blood_late 250/1000` + midgame `M2_2x` + batched `bag 3..7` `blood_eg0` + `bag2_honest_1tile`, `artifacts/weights/v1.6/nwl23`, `runs/r24-strength-integration/manifest_v16.json`, `50.63% ± 2.16%` VAL H2H vs `v1.5`, live `ALLETEN` Ply 22 `#1 GTO` in `11.51 s`). Held-out `TEST_SEED = 42` vs `bestbot-infer` was explicitly skipped for `v1.6` per user decision.

---

## Executive Summary

Following unanimous Fable + Astra 6.3 advice after packaging frozen `v1.6` (`4c8eeb5`), Rung 26 executed two strictly firewalled tracks with zero `TEST_SEED = 42` and zero sealed-human-test exposure:

1. **Track A (`Static-All-KV @ L=6` zero-retraining speed pass for `Zeroberry-AS` `10L256`) — KEPT OPT-IN (`default=None`), DO NOT SHIP `v1.6.1`:**
   - Gate 0 (`780` turns, `13,946` cands) achieved bit-exact FP32 parity at `L=9` (`0.000000 pp`), solved the Spark outlier mystery (**50/50 top-50 errors up to `9.23 pp` are strictly in `bag <= 7`**; `mid >= 15` `L=6` RMSE `0.053–0.086 pp`, max `0.27–0.35 pp`), and measured `1.47×` compiled H100 `bf16` kernel speedup at `B=768` (`0.97×` at `B=18`).
   - Gate 1 (`128p = 512g`, `4,482` midgame roots) passed inside Fable's `7.4 bps/pg` margin (`A1` leaf-only `0.29%` flips, `-0.307 s/pg`, `BOTH = 3/0`; `A3` Stage-0+leaf `0.49%` flips, `-0.324 s/pg`, `BOTH = 8/3`).
   - Gate 2 (`256p = 512g` full-game paired VAL H2H, `A3` vs frozen `v1.6` dense) delivered only **`1.004×`** warm full-game speedup on H100 (`21.34s` vs `21.42s/g`, `-0.08 s/g`, because Stage 1 uses `CachedVLeaf` via untouched `forward_with_tokens` and endgame/CPU movegen dominate H100 full games), while bypassing CoreML ANE on Apple Silicon M4. Paired H2H was `49.02% ± 1.01% (z = -1.90)`, `Spread = -1.25 ± 1.63` (`231/256` pairs identical, `1 win / 6 losses` on decisive pairs, exact two-sided sign test `p = 0.125`, consistent with sparse divergence noise rather than proven regression; post-hoc replay found 5/6 real diffs occurred at `ply 0..2, bag 79..86` from `s0_static_kv_cutoff=6`).
   - **Decision (unanimous Fable + Astra 6.3 + Opus):** Reject on the **`1.004×` H100 full-game economics + M4 ANE incompatibility**. Keep `Static-All-KV` cleanly wired and opt-in (`default=None`), with the Opus-audited leaf-bag guard (`obs.bag_size[live].min() >= leaf_static_kv_min_bag`) and `_StaticKVView` cache fix.

2. **Track B (Firewalled Real-Opponent Midgame Belief Scoping on Frozen `v1.6` Dense Leaves) — SPLIT VERDICT → RUN 1-HOUR `R27.0` DIAGNOSTIC FIRST:**
   - **B0 Leave Bits (`N=2048` exact normalized JK bits over Uniform):** Unclipping Shtarkov `NML2` to `bma_unclip_qsp` (`P_BMA_spread(lag_v5(eps=0))`) gains **`+0.2010 bits [+0.142, +0.260]`** on non-sealed TWL/OTCWL Human DEV (`727` midgame turns, `70` games, `0/69` sealed touched; `+1.0236` vs `+0.8226` bits) and **`+0.4205 bits [+0.400, +0.441]`** on authentic `MacondoZig bestbot-infer (inferbudget=200)` (`1,670` midgame turns, `256` games; `+1.5614` vs `+1.1408` bits), while sacrificing `NML2`'s `-1.0 bit` floor (`CVaR5`: `-0.62 → -1.47` Macondo; `-0.69 → -3.22` human).
   - **B1 Decision Value vs `MacondoZig bestbot-infer` (`128p = 256` ZB games, `2,169` ZB midgame roots, exact pre-draw-leave redraw judge, `64p TUNE / 64p CONFIRM`):**
     - **`B3_exact_leave` vs `v15_nml2`:** **`+194.3 ± 58.8 bps/pg (+6.48σ)`** on `AS4+B` and **`+150.8 ± 49.5 bps/pg (+5.97σ)`** on the cleaner opponent-disjoint `HASTY` judge (`BOTH = 162/59`; `CONFIRM: +195.2 ± 85.5 / +154.9 ± 72.6`, `BOTH = 77/26`). Confirms substantial `≥150 bps/pg` additive per-root exact-leave headroom at Macondo-reached midgame positions (note: additive proxy, not directly equal to realized full-game WR).
     - **`B0_uniform` vs `v15_nml2`:** `-25.2 ± 50.1` (`AS4+B`) / `-22.3 ± 31.9` (`HASTY`), `BOTH = 49/57` — deployed `v15_nml2` has a modest positive point estimate (`~+22–25 bps/pg`, CI includes 0) over pure Uniform.
     - **`B2_bma_unclip_qsp` vs `v15_nml2`:** **`-6.0 ± 29.4 bps/pg (z = -0.40)`** (`AS4+B`) / **`-17.6 ± 25.9 bps/pg (z = -1.33)`** (`HASTY`), `BOTH = 40/45` (`CONFIRM: -20.6 ± 42.8 / -33.8 ± 38.3`, `16/22`) — **no detectable decision gain** despite `+0.4205 bits` at `N=2048` (MDE ≈ `40 bps/pg` at 80% power).
   - **Why B0 bits vs B1 decision value is NOT a paradox (Fable + Astra 6.3 + Opus):**
     1. *Entropy denominator & power:* With midgame leave entropy `H ≈ 9–12 bits`, `NML2` (`+1.14b`) resolves ~11% (~`+22–25 bps` proportional prediction, matching observed `+25/+22`) and `unclip_qsp` (`+1.56b`) resolves ~15% (only `+6–9 bps` incremental prediction, well below B1's ~`40 bps` MDE).
     2. *NML2 odds preservation + tail protection:* `NML2(l) = max(U(l), P(l))/Z` preserves exact pairwise odds `N(l₁)/N(l₂) = P(l₁)/P(l₂)` on all leaves favored over uniform while capping worst-case loss at `-1.0 bit`; unclipping removes that floor (`CVaR5` `-0.62 → -1.47` Macondo / `-0.69 → -3.22` human).
     3. *Resolution & objective mismatch:* B0 scored at `N=2048` exact-normalized while B1 deployed `N=128` particles (sharper posterior → lower ESS), and leave log-loss rewards action-independent quality that cancels in move gap `g_ab(L) = E[V(a) - V(b) | x, L]` and dilutes through tile replenishment.
   - **Rung 27 Verdict (unanimous Fable + Astra 6.3):** Do **NOT** launch neural-belief training yet and do **NOT** pivot blindly. Run one tightly scoped **<1h Rung 27 Gate 0 (`R27.0`) diagnostic** in **centered action-value / candidate-gap MSE space** (reusing per-particle `Q[a, i]` across nested `N=128` vs `N=2048` blocks + exact `C(7,k) <= 35` post-draw rack bits + reveal ladder). If `N=2048` unclipped BMA still fails to clear our MDE on candidate-gap prediction / internal regret, close this belief likelihood family and pivot Rung 27 to **neural value (`Zeroberry-AS`) scaling & distillation**.

---

## Track A — `Static-All-KV @ L=6` Full Results

### Gate 0 — Accuracy Autopsy & H100 Kernel Benchmark (`runs/r26-static-kv-and-belief/track_a_gate0_autopsy.json`)
- **Dataset:** `780` turns (`13,946` afterstate candidates; `9,918` in `mid >= 15`, `4,028` in `bag <= 14`) on fresh disjoint `VAL_SEED + 460_000`.
- **FP32 exact parity:** `L=9 streamed` vs `sparse_last_block`: `max = 0.000000 pp` across `as_a`, `as_b`, `as_c`. `L=6 streamed` vs `L=6 fused`: `max <= 0.0058 pp`.
- **Outlier root cause:** **50/50 top-50 largest errors** on both `as_a` (`max 7.11 pp`) and `as_b` (`max 9.23 pp`) occurred strictly in **`bag <= 7`**.
- **Midgame (`bag >= 15`, `9,918` cands) structural knee at `L=6`:**
  - `as_a`: `L4 = 1.068 → L5 = 0.288 → L6 = 0.0863 pp (max 0.35 pp) → L7 = 0.062 → L8 = 0.043 pp` (`L6→L9` cosine `0.9985`).
  - `as_b`: `L6 = 0.0819 pp (max 0.33 pp)` (cosine `0.9979`); `as_c`: `L6 = 0.0530 pp (max 0.27 pp)` (cosine `0.9994`).
- **H100 `bf16` `torch.compile` latency (`streamed_L6` vs `sparse_last_block`):** `1.47×` at `B=768` (`20.99 → 14.25 ms`, zero extra VRAM `1846M` vs `1847M`), `1.31×` at `B=512`, `1.24×` at `B=256`, `1.18×` at `B=128`, `0.97×` at `B=18`.

### Gate 1 — Midgame Decision Bank (`runs/r26-static-kv-and-belief/track_a_gate1_bank.json`)
- **Setup:** `128` pairs (`512` player-games, `4,482` full `p=1.0` midgame roots, `VAL_SEED + 470_000`, `64p TUNE / 64p CONFIRM`, exact pre-draw-leave redraw judge).
- **In-search shadow log (`62` real batches):** `rmse = 0.0926 pp`, `p99 = 0.2932 pp`, `max = 0.3122 pp`.

| Arm | Flips (`/4,482`) | `Δs/pg` (mid) | `AS4+B` (`bps/pg`) | `HASTY` (`bps/pg`) | `BOTH W/L` | `CONFIRM BOTH` |
|---|---:|---:|---:|---:|---:|---:|
| `A0_reseed_ctrl` *(seed noise floor)* | `437 (9.75%)` | `+0.041` | `+7.44 ± 27.10` | `-7.50 ± 18.55` | `101/101` | `65/56` |
| `A1_skv_L6_str` *(leaf-only, `bag>=15`)* | **`13 (0.29%)`** | `-0.307` (`1.034×`) | `+3.40 ± 6.61` | `+0.71 ± 2.21` | **`3/0`** | `2/0` |
| `A2_skv_L7_str` *(fallback)* | `5 (0.11%)` | `-0.232` (`1.026×`) | `+1.98 ± 3.04` | `-0.48 ± 0.97` | `1/0` | `0/0` |
| `A3_s0_and_leaf_L6` *(S0 + leaf, `bag>=15`)* | `22 (0.49%)` | `-0.324` (`1.036×`) | `+2.86 ± 7.37` | `+0.61 ± 4.08` | `8/3` | `5/1` |

### Gate 2 — Full-Game Paired `VAL` H2H (`runs/r26-static-kv-and-belief/track_a_gate2_val_h2h_256p_skv_l6_vs_v16.json`)
- **Setup:** `256` pairs = `512` games (`VAL_SEED + 480_000`, `peg_prefix=0`, `1,734.8s`, `A3_s0_and_leaf_L6` vs frozen `v1.6` dense).
- **Result:** `WR = 49.02% ± 1.01% (z = -1.90)`, `Spread = -1.25 ± 1.63 (z = -1.50)`, `bag0_mean_lead = -1.28`.
- **Pair distribution:** `231/256` pairs bit-identical (`spread == 0`); `25` pairs diverged; `7` decisive pairs (`1` win, `6` losses, exact two-sided sign test `p = 0.125`).
- **Warm full-game latency on H100:** `21.34 s/g` vs `21.42 s/g` (**`1.004×`**, `-0.08 s/g`; `p50 698 ms` vs `731 ms`).
- **Why rejected:** Amdahl's law (Stage 1 `CachedVLeaf` uses untouched `forward_with_tokens`, representing ~57% of midgame leaf evals, and late/endgame C+Blood dominate H100 full games) leaves only `1.004×` full-game H100 speedup, and `Static-All-KV` bypasses CoreML ANE on Apple Silicon M4. Code remains cleanly integrated and opt-in (`default=None`) with the leaf-bag guard (`obs.bag_size[live].min() >= leaf_static_kv_min_bag`) and Opus-audited `_StaticKVView` fixes.

---

## Track B — Firewalled Real-Opponent Midgame Belief Scoping

Pinned strictly to frozen `v1.6` dense leaves (`artifacts/weights/v1.6/nwl23`). Zero `TEST_SEED = 42` games and `0/69` sealed human test games touched.

### Part B0 — Exact Normalized `N=2048` JK Leave Bits over Uniform (`0.000 bits`)

**1. Non-Sealed Human DEV (`75` TWL98/06 + OTCWL files from `elbbarcs`, `70` scored, `0/69` sealed touched; `runs/r26-static-kv-and-belief/track_b0_human_dev_bits.json`):**

| Stratum | `n_turns / n_games` | `v15_nml2` (JK / CVaR5) | `bma_unclip_qsp` (JK / CVaR5) | `Δ(unclip_qsp - NML2)` [95% CI] | `bma_unclip_qwp` | `v13_def_qwp` |
|---|---:|---:|---:|---:|---:|---:|
| `all (bag >= 1)` | `917 / 70` | `+0.7434` (`-0.692`) | `+0.9114` (`-3.327`) | `+0.1680 [+0.1162, +0.2218]` | `+0.8516` | `+0.8785` |
| `bag 1..14` | `190 / 60` | `+0.4400` (`-0.702`) | `+0.4819` (`-3.542`) | `+0.0419 [-0.1083, +0.1783]` | `+0.2780` | `+0.4555` |
| **`mid >= 15`** | **`727 / 70`** | **`+0.8226` (`-0.688`)** | **`+1.0236` (`-3.220`)** | **`+0.2010 [+0.1420, +0.2597]`** | `+1.0015` | `+0.9891` |
| `bag 15..28` | `146 / 58` | `+0.6793` (`-0.663`) | `+0.7822` (`-3.307`) | `+0.1029 [-0.0707, +0.2487]` | `+0.7162` | `+0.8123` |
| `bag 29..49` | `226 / 64` | `+0.8135` (`-0.723`) | `+1.0350` (`-2.957`) | `+0.2215 [+0.1029, +0.3233]` | `+0.9899` | `+0.9781` |
| `bag 50+` | `355 / 66` | `+0.8874` (`-0.669`) | `+1.1157` (`-3.229`) | `+0.2282 [+0.1460, +0.3025]` | `+1.1263` | `+1.0689` |

**2. Authentic Uncapped `MacondoZig bestbot-infer (inferbudget=200)` (`128p = 256g`, `VAL_SEED + 495_000`, `infer_ran = 1,748`, `infer_movetime_trunc = 0`; `runs/r26-static-kv-and-belief/track_b1_macondo_scoping.json`):**

| Stratum | `n_turns / n_games` | `v15_nml2` (JK / CVaR5) | `bma_unclip_qsp` (JK / CVaR5) | `Δ(unclip_qsp - NML2)` [95% CI] | `bma_unclip_qwp` | `v13_def_qwp` |
|---|---:|---:|---:|---:|---:|---:|
| **`mid >= 15`** | **`1,670 / 256`** | **`+1.1408` (`-0.620`)** | **`+1.5614` (`-1.469`)** | **`+0.4205 [+0.3997, +0.4413]`** | `+1.5999` | `+1.4016` |
| `bag 15..28` | `382 / 221` | `+0.9144` (`-0.658`) | `+1.2524` (`-1.985`) | `+0.3380 [+0.2828, +0.3861]` | `+1.2681` | `+1.1388` |
| `bag 29..49` | `497 / 250` | `+1.2201` (`-0.620`) | `+1.6618` (`-1.142`) | `+0.4417 [+0.4080, +0.4718]` | `+1.7367` | `+1.5236` |
| `bag 50+` | `791 / 256` | `+1.2004` (`-0.588`) | `+1.6475` (`-1.225`) | `+0.4471 [+0.4213, +0.4708]` | `+1.6742` | `+1.4519` |

*(Note: B0 scores `1,670` Macondo placements with `k_keep >= 1`, whereas B1 evaluates all `2,169` ZB midgame roots including exchanges, passes, and `k_keep == 0` bingos.)*

### Part B1 — Midgame Decision Value at Macondo-Reached Positions (`2,169` ZB Roots, `256` Games)
Baseline = deployed `B1_v15_nml2`. Exact pre-draw-leave redraw judge with strictly disjoint search vs judge seeds, clustered by seed pair (`128` pairs = `64p TUNE / 64p CONFIRM`). Note that `AS4+B` shares `eng.rollout_as` with search (`B3`-favorable); `HASTY` is the cleaner opponent-disjoint judge.

| Arm vs `B1_v15_nml2` | Split | Flips | `AS4+B` (`bps/pg`, `z`, `W/L`) | `HASTY` (`bps/pg`, `z`, `W/L`) | `BOTH W/L` |
|---|---|---:|---:|---:|---:|
| **`B0_uniform`** | **ALL (`2,169`)** | `213 (9.8%)` | `-25.2 ± 50.1` (`z=-0.99`, `94/107`) | `-22.3 ± 31.9` (`z=-1.37`, `103/107`) | `49/57` |
| `B0_uniform` | `CONFIRM (1,080)` | `103 (9.5%)` | `-24.7 ± 57.8` (`z=-0.84`, `45/54`) | `-13.2 ± 42.6` (`z=-0.61`, `49/52`) | `23/28` |
| **`B2_bma_unclip_qsp`** | **ALL (`2,169`)** | `144 (6.6%)` | `-6.0 ± 29.4` (`z=-0.40`, `69/70`) | `-17.6 ± 25.9` (`z=-1.33`, `65/75`) | `40/45` |
| `B2_bma_unclip_qsp` | `TUNE (1,089)` | `78 (7.2%)` | `+8.5 ± 40.4` (`z=+0.42`, `38/35`) | `-1.3 ± 34.6` (`z=-0.07`, `39/38`) | `24/23` |
| `B2_bma_unclip_qsp` | `CONFIRM (1,080)` | `66 (6.1%)` | `-20.6 ± 42.8` (`z=-0.94`, `31/35`) | `-33.8 ± 38.3` (`z=-1.73`, `26/37`) | `16/22` |
| **`B3_exact_leave`** | **ALL (`2,169`)** | `392 (18.1%)` | **`+194.3 ± 58.8` (`z=+6.48`, `234/143`)** | **`+150.8 ± 49.5` (`z=+5.97`, `248/133`)** | **`162/59`** |
| `B3_exact_leave` | `TUNE (1,089)` | `195 (17.9%)` | `+193.5 ± 81.3` (`z=+4.67`, `115/70`) | `+146.8 ± 67.9` (`z=+4.24`, `125/65`) | `85/33` |
| `B3_exact_leave` | `CONFIRM (1,080)` | `197 (18.2%)` | **`+195.2 ± 85.5` (`z=+4.47`, `119/73`)** | **`+154.9 ± 72.6` (`z=+4.18`, `123/68`)** | **`77/26`** |
| `B3_exact_leave` | `bag 15..28 CONFIRM` | `41 (17.7%)` | `+75.2 ± 57.9` (`z=+2.54`, `25/15`) | `+69.3 ± 51.4` (`z=+2.64`, `27/12`) | `19/7` |
| `B3_exact_leave` | `bag 29+ CONFIRM` | `156 (18.4%)` | `+119.9 ± 63.4` (`z=+3.71`, `94/58`) | `+85.5 ± 57.8` (`z=+2.90`, `96/56`) | `58/19` |

---

## Code Audit & Fixes (Opus High-Effort Review)

Opus high-effort audit found **zero correctness bugs invalidating any Rung 26 number**, and surfaced clean engineering fixes applied before commit:
1. Removed `.eval()` on `_StaticKVView` (`zeroberry/models/afterstate.py`) so pre-built fused K/V buffers are never wiped via `base_m.train(False) → invalidate_eval_caches()`.
2. Added `static_kv_cutoff == 0` force-off sentinel and per-call `static_kv_mode` validation in `ZeroberryASNet.forward`, plus leaf-bag guard (`obs.bag_size[live].min() >= leaf_static_kv_min_bag`) across all 3 leaf call sites in `zeroberry/search.py`, plus `best_move_values` signature fix and expanded unit coverage in `tests/test_afterstate.py`.
3. Hardened `scripts/r26_track_b0_human_dev.py` (subset count assert + per-player GCG key reset on skipped turns) and `scripts/r26_track_b1_macondo_ceiling.py` (`ply` logging in B0 records + `infer_skipped_other` aggregation + docstring sync).

---

## Next Step — Locked Rung 27 Gate 0 (`R27.0`, <1h on 8×H100)

Unanimous Fable + Astra 6.3 design to cleanly resolve belief vs neural-value priority without eyeballing:
- On fresh disjoint VAL Macondo roots (frozen `v1.6`), evaluate per-particle root action-value matrix `Q[a, i]` once with CRN + split-half replicates across nested **`N=128` vs `N=2048`** particle blocks (16×128).
- Score `Uniform`, `NML2`, `Unclipped BMA`, a **calibrated reveal ladder** (`j = 1..k-1` true leave tiles revealed), and `Exact Leave` in **debiased centered advantage / candidate-gap MSE space** `‖A_P - A_exact‖²` + **internal regret** + **exact post-draw rack bits** (`C(7, k) <= 35` physical subsets) + **leave entropy `H` denominator**.
- **Go/No-Go:** Only pursue a learned/richer midgame belief model if `N=2048` / Bayes-oracle headroom clears our confirm MDE cleanly above the reveal-ladder baseline; otherwise close this belief family and pivot Rung 27 to **neural value (`Zeroberry-AS`) scaling & distillation**.
