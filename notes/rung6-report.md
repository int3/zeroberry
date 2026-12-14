# ZeroBerry Rung 6 Report — AS-Leaf Flywheel, Scaling Study, Exact `bag==2` PEG & Parity with Uncapped `Macondo v1.0.2 bestbot-infer`

**Dates:** 2026-12-13 – 2026-12-14  
**Hardware:** 8× NVIDIA H100 80GB SXM + 224 Intel Xeon 8480+ cores  
**External Opponents:** Official released **`Macondo v1.0.2`** (`macondo-zig` SIU 0.3) running:
- `macondo-tf` (`9.6M` supervised Transformer via local KServe v2 `onnxruntime-gpu`),
- uncapped **`BestBot`** (`kind="auto"`, Macondo's built-in `go auto` 5–14 ply schedule, top-100, Stop99 `cap=1000, bestcap=10000`, PEG + exact endgame, `inferbudget=0`), and
- uncapped **`bestbot-infer`** (`SIMMING_INFER_BOT`: identical `BestBot` + `inferbudget=200`, César del Solar's strongest Macondo v1.0.2 engine; reported by the author on Woogles Discord as ~`51%` vs `BestBot`). *(Note: in JSON outputs under `kind="auto"`, `macondo_spec.sim_depth=2` and `model="macondo-tf"` are unused dataclass defaults; `macondo-zig` runs `go auto`.)*

**Zero-Prior & Anti-Leakage Invariant:** 100% strictly zero-prior across all networks, search, PEG, and rack inference (`sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`, zero KLV2, zero static-equity prefiltering, zero hidden-rack leakage verified by automated hidden-rack invariance regression tests in `tests/test_search.py` and `tests/test_rack_infer.py`). Held-out `TEST_SEED = 42` was touched **once per frozen configuration** (7 final evaluation runs across our frozen compact and ensemble tiers).

---

## 1. Headline Held-Out `TEST_SEED = 42` Results (Frozen Champions)

**Frozen Rung 6 Champion Checkpoints** (backed up at `dropbox:ZeroBerry/h100_checkpoints/`):
- **`ZeroBerry-Q` (`Q8-S`, `1.78M` params):** `artifacts/checkpoints/h100-r6-gen8-q-1.78M-warm/ckpt_best.pt`
- **`ZeroBerry-AS` Single Compact (`AS7-M`, `4.50M` params):** `artifacts/checkpoints/h100-r6-gen7-as-4.50M-warm/ckpt_best.pt`
- **`ZeroBerry-AS` 3-Model Ensemble (`ens3`):** `AS7-M` (`4.50M`) + `AS8-M` (`4.50M`, `h100-r6-gen8-as-4.50M-warm`) + `AS7-10L` (`7.14M`, `h100-r6-gen7-as-7.14M-10L256-ext`) with exact Scrabble board-transpose symmetry (`--tta-transpose`). *(Note: `eval_vs_macondo.py` JSON summaries record the primary `as_checkpoint` path; exact CLI flags including `--as-extra-checkpoints`, `--tta-transpose`, and search settings are preserved in Section 4 and `runs/index.jsonl`.)*

### Table 1A — Held-Out `TEST_SEED = 42` vs Classic HastyBot & Greedy (Zero Search, Zero Endgame Solver)

| Agent | Params | Pairs (Games) | Win Rate vs HastyBot | Mean Spread vs HastyBot | vs Greedy (10k pairs) | Rung 5 → Rung 6 Gain |
|---|---:|---:|---:|---:|---:|---:|
| `ZeroBerry-Q` (`Q8-S`, single-pass) | `1.78M` | `10,000` (`20,000`) | **`56.46% ± 0.56%`** | **`+10.16 ± 0.97`** | `72.21% (+50.03)` | **`+0.54 pp`** (`55.92% → 56.46%`) |
| `ZeroBerry-AS` (`AS7-M`, single compact, `K=24`) | `4.50M` (+`1.78M`) | `10,000` (`20,000`) | **`57.60% ± 0.56%`** | **`+11.35 ± 0.97`** | `73.06% (+51.10)` | **`+0.83 pp, +1.38 pts`** (`56.77% → 57.60%`) |

*(Raw JSONs: `runs/h100-r6-final-test/test_q8s_vs_hasty_10k.json`, `test_as7m_k24_vs_hasty_10k.json`.)*

### Table 1B — Held-Out `TEST_SEED = 42` Pareto Curve vs **`macondo-tf`** (`9.6M`, GPU KServe v2)

| ZeroBerry Tier (Strictly Zero-Prior) | Same-Run Latency (32w/64w) | Pairs (Games) | Win Rate vs `macondo-tf` | Spread vs `macondo-tf` | `median_sp` | `WR\|lead@bag0` |
|---|---|---:|---:|---:|---:|---:|
| **Tier 0b (Compact Single `AS7-M`, `4.50M`, zero midgame search)** | **`14.5 ms` p50 / `19.6 ms` mean** *(vs `19.7 / 20.0 ms`)* | `4,000` (`8,000`) | **`51.61% ± 0.85%`** (`+3.72σ`) | **`+6.61 ± 1.46`** (`+8.85σ`) | `+4.0` | `90.8%` |
| **Tier 0b (`ens3 + TTA`, zero midgame search)** | `40.8 ms` p50 / `43.4 ms` mean *(vs `27.6 / 27.7 ms`)* | `4,000` (`8,000`) | **`52.01% ± 0.85%`** (`+4.65σ`) | **`+7.88 ± 1.45`** (`+10.62σ`) | `+5.0` | `91.1%` |
| **Rung 6 Champion Search** (`as_ply2_k1` 256w + `ens3+TTA` + `PEG v2`) | `1,485 ms` p50 / `3,706 ms` mean *(64w)* | `1,000` (`2,000`) | **`55.17% ± 1.69%`** (`+5.99σ`) | **`+9.61 ± 2.97`** (`+6.35σ`) | **`+10.0`** | **`94.4%`** |

*(Raw JSONs: `runs/h100-r6-final-test/test_tier0b_as7m_vs_macondo_tf_4k.json`, `test_tier0b_ens3tta_vs_macondo_tf_4k.json`, `test_champ_search_vs_macondo_tf_1k.json`. Compared to Rung 5 held-out TEST: Tier 0b spread jumped `+4.80 → +6.61` single / `+7.88` ensemble, and Search jumped `54.02% (+6.78) → 55.17% (+9.61)`.)*

### Table 1C — Rung 6 Champion vs Uncapped **`Macondo v1.0.2 BestBot`** & **`bestbot-infer`** (`threads=1`, 128w)

| Opponent | Split | Pairs (Games) | ZeroBerry Win Rate | Mean Spread | `close(<=10)` | `WR\|lead` / `WR\|trail` | Same-Run Latency (ZeroBerry vs Macondo 1c) |
|---|---|---:|---:|---:|---:|---:|---|
| Uncapped **`BestBot`** (`inferbudget=0`) | **`TEST_SEED = 42`** | `1,024` (`2,048`) | **`50.22% ± 1.70%`** (`+0.25σ`) | `-1.04 ± 2.95` (`median +1.0`) | `56.4%` (`210`g) | `89.6%` / `13.1%` | **`1.70s` p50 / `5.90s` mean** vs `7.28s` p50 / `10.11s` mean (**`4.3×` faster p50**) |
| Uncapped **`bestbot-infer`** (`inferbudget=200`) | `VAL_SEED = 100_000` | `1,024` (`2,048`) | `50.22% ± 1.65%` (`+0.26σ`) | `+0.36 ± 2.94` | `54.3%` (`196`g) | `90.0%` / `11.2%` | **`1.66s` p50 / `5.97s` mean** vs `23.53s` p50 / `21.79s` mean (`14.2×` p50 / `3.65×` mean) |
| Uncapped **`bestbot-infer`** (`inferbudget=200`) | **`TEST_SEED = 42`** | `1,024` (`2,048`) | **`49.73% ± 1.68%`** (`-0.31σ`) | **`+0.04 ± 2.80`** | `53.5%` (`201`g) | `89.8%` / `11.8%` | **`1.64s` p50 / `5.74s` mean** vs `23.55s` p50 / `21.87s` mean (**`14.3×` p50 / `3.81×` mean**) |
| Uncapped **`bestbot-infer`** (`inferbudget=200`) | Combined Disjoint (`VAL + TEST`) *(reference)* | `2,048` (`4,096`) | `49.98% ± 1.18%` (`-0.04σ`) | `+0.20 ± 2.03` (`+0.19σ`) | `53.9%` (`397`g, `±4.9pp`) | `89.9%` / `11.5%` | **`14.3×` p50 (TEST) / `3.73×` avg mean** *(zero rack inference on ZeroBerry)* |

*(Raw JSONs: `runs/h100-r6-final-test/test_champ_vs_bestbot_1024p.json`, `runs/h100-r6-gen8-eval/val_champ_ens3tta_pegv2_vs_bestbot_infer_1024p.json`, `runs/h100-r6-final-test/test_champ_vs_bestbot_infer_1024p.json`. Because `VAL_SEED=100_000` guided Rung 6 promotion decisions such as PEG v2, **`TEST_SEED=42` alone (`49.73% ± 1.68%`, `+0.04 ± 2.80 pts`)** is the strictly held-out measurement; the pooled `VAL+TEST` row is shown as reference.)*

**Honest Scientific Verdict:**
- On held-out `TEST_SEED = 42`, strictly zero-prior `ZeroBerry` (with zero KLV2, zero static equity, and zero opponent-rack inference) is **statistically indistinguishable from 50% parity** against both uncapped `Macondo v1.0.2 BestBot` (`50.22% ± 1.70%`, `2,048` games) and uncapped **`bestbot-infer`** (`49.73% ± 1.68%`, `+0.04 ± 2.80 pts`, `2,048` games; `49.98% ± 1.18%` / 95% CI `[48.8%, 51.2%]` across `4,096` combined VAL+TEST games), while running **`14.3×` faster p50 (`1.64s` vs `23.55s`)** and **`3.8×` faster mean (`5.74s` vs `21.87s`)** on TEST (`3.7×` mean combined). Close-game (`<= 10` pt) win rate was `53.5%` on TEST (`53.9% ± 4.9 pp` combined, not statistically significant at `z ≈ 1.6`).
- **We did NOT yet achieve a statistically significant win over `bestbot-infer`.** Across nine controlled VAL ablations below, single-pass capacity scaling, 4-ply rollouts, hybrid spread/WP switching, and single-turn rack inference all produced null or negative online gains — consistent with our 2-ply CRN training/search operator plateauing near parity against 5-to-14-ply `bestbot-infer`.

---

## 2. Controlled Parameter & Depth Scaling Study

To test whether scaling model width or depth improves strength, we trained a matrix on the exact same **`2.0M` Gen-7 `K=16, R=32` AS-leaf CRN states** (`32.0M` labeled moves, `as_broad` from `Q top-48`) + phase-weighted `4.0M` exact-EG outcomes, including **zero-init depth extension** (`--extend-layers`, verified `0.00e+00` step-0 identity):

| Run ID | Model | Params | Init / Recipe | VAL vs Hasty (2k p) | Spread vs Hasty | VAL vs Greedy | H2H vs Parent (`eval.json`) | Zero-Search vs `macondo-tf` (4k VAL) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `h100-r6-gen7-q-1.78M-warm` (`Q7-S`) | `Q` `4L d=192` | **`1.78M`** | Warm from R5 Q | **`57.36%`** | `+11.16` | **`73.10%`** | `50.95%` vs R5 Q | — |
| `h100-r6-gen7-q-4.45M-6L256` (`Q7-M`) | `Q` `6L d=256` | `4.45M` | Scratch (16 ep)* | `56.96%` | `+11.12` | `72.13%` | `48.85%` vs `Q7-S` | — |
| `h100-r6-gen7-q-4.45M-curr` | `Q` `6L d=256` | `4.45M` | 6M Gen5→6→7 curr* | `55.34%` | `+9.03` | `71.76%` | `48.00%` vs `Q7-S` | — |
| `h100-r6-gen7-q-3.28M-8L192-ext` (`Q7-8L`) | `Q` `8L d=192` | `3.28M` | Zero-init `4L→8L` | `56.94%` | `+11.01` | `73.06%` | `49.80%` vs `Q7-S` | — |
| `h100-r6-gen7-as-4.50M-warm` (`AS7-M`) | `AS` `6L d=256` | **`4.50M`** | Warm from R5 AS6 | **`58.53%`** | `+11.91` | **`74.01%`** | `50.08%` vs R5 AS6 | **`52.62% (+6.10)`** |
| `h100-r6-gen7-as-7.14M-10L256-ext` (`AS7-10L`) | `AS` `10L d=256` | `7.14M` | Zero-init `6L→10L` | `58.11%` | **`+12.50`** | `73.59%` | `49.56%` vs `AS7-M` | `52.13% (+5.54)` |
| `h100-r6-gen8-q-1.78M-warm` (`Q8-S`) | `Q` `4L d=192` | **`1.78M`** | Gen-8 warm (`4M` fresh EG) | `57.36%` | `+11.77` | `73.01%` | `50.16% (+0.47)` vs `Q7-S` | — |
| `h100-r6-gen8-as-4.50M-warm` (`AS8-M`) | `AS` `6L d=256` | `4.50M` | Gen-8 warm (`4M` fresh EG) | `58.20%` | `+12.17` | `73.88% (+53.28)` | `50.49%` vs `AS7-M` | `52.07% (+5.89)` |
| **`ens3` (`AS7-M + AS8-M + AS7-10L`)** | `3× AS` | `16.1M` | Equal avg | — | — | — | — | `52.85% (+7.03)` |
| **`ens3 + --tta-transpose`** | `3× AS × 2` | `16.1M` | Avg + transpose sym | — | — | — | — | **`52.92% (+7.50, +10.17σ)`** |

*(\*Note: `Q7-M` and `Q7-M-curr` were trained from scratch while `Q7-S` was warm-started, so width scaling on Q is confounded by initialization; `Q7-8L` and `AS7-10L` used controlled zero-init depth extensions starting from exact identity on `Q7-S` and `AS7-M`. Spread values `+0.47` and `+53.28` are from `runs/h100-r6-gen8-q-1.78M-warm/eval.json` and `runs/h100-r6-gen8-as-4.50M-warm/eval.json`.)*

**Scaling Takeaway (and Apple Silicon Implications):**
- Neither controlled zero-init depth extension (`Q7-8L` `3.28M`, `AS7-10L` `7.14M`) nor from-scratch width scaling (`Q7-M` `4.45M`) improved win rate over our warm-started `1.78M Q` / `4.50M AS` baselines on `2.0M` CRN states (though `AS7-10L` raised spread vs Hasty to `+12.50` and added ensemble diversity).
- Among tested single-model architectures, the **compact `1.78M Q + 4.50M AS` (`6.28M` total, `12.5 MB` bf16)** offers the best speed/strength tradeoff — beating `9.6M` `macondo-tf` **`51.61% ± 0.85% (+6.61 pts, +8.85σ)`** on held-out `TEST_SEED=42` with zero midgame search at `14.5 ms` p50 — and is practical to port natively to an M4 Max MacBook Pro.
- Gen-6 → Gen-7 (upgrading the offline CRN leaf from `Q` to double-estimator `AS`) gave a directional `+1.13 pp` VAL jump vs `macondo-tf` (`51.49%` in `runs/h100-r5-gen6-eval/tier0b_gen6_as_vs_macondo_tf_4k.json` → `52.62%`, `~1.8σ`), whereas repeating the identical 2-ply `R=32` operator in Gen-8 yielded `52.07%` — consistent with the 2-ply CRN teacher/data operator being the binding bottleneck rather than model parameter count.

---

## 3. Mechanistic Diagnostics, Audit Fixes & Controlled Ablations

### 3.1 Astra Reward-Hacking Audit Remediation (`b58b303`)
- Separated `starting_player=0` and `starting_player=1` legs cleanly in `zeroberry/eval.py` and `zeroberry/crn_sim.py`.
- Explicitly rejected `preserve_opp_leave=True` inside `evaluate_crn_2ply_paired`.
- Replaced deal-seed-hashed search RNG with independent salted RNG streams in `scripts/eval_vs_macondo.py`.
- Added automated **hidden-rack & bag-order invariance regression tests** (`tests/test_search.py::test_hidden_rack_and_bag_invariance` and `tests/test_rack_infer.py::test_rack_inference_hidden_rack_invariance`), verifying bit-identical observations, posteriors, and search decisions when only hidden opponent tiles vary. All **64/64 CPU unit tests** pass.

### 3.2 Phase-by-Phase X-Ray vs `bestbot-infer` (`runs/h100-r6-gen8-eval/xray_vs_bestbot_infer_64p.json`)
Profiling `128` paired games (`64` pairs) of `ens3 + as_ply2_k1 + exact bag1/2` (no rack infer) against uncapped `bestbot-infer` (`49.61%`, `-0.09` spread) revealed:
- **Midgame coverage:** ZeroBerry entered `bag <= 7` at `+0.54 pts/game`, with `Q top-24` containing `98.7–99.2%` and `AS top-10` containing `96.7–98.9%` of `bestbot-infer`'s midgame moves (`bag >= 25`).
- **Pre-endgame (`bag 2..7`) candidate truncation:** `AS top-10` coverage of `bestbot-infer`'s moves dropped to **`75.2%`** (`Q top-24` = `88.5%`, `AS #1` = `28.3%`), and at `bag == 1`, `Q top-24` missed `10.0%`. In `bag 2..7`, `bestbot-infer` scored lower per turn (`24.78` vs `29.03 pts/turn`), ZeroBerry faced `bag == 1` `1.8×` more often (`0.29` vs `0.16` turns/game), and `bag_emptier == 0` (ZeroBerry emptying the bag) occurred in `74` games vs `54` for `bestbot-infer` (`bag_emptier == 1`).

### 3.3 Exact `bag == 2` Enumeration & Unbiased 2-Stage PEG v2
- Added **`mrl_vec_fork_bag2_exact_csr`** (`csrc/magpie_rl.c`) using MAGPIE's PRNG-free `bag_set_to_tiles` for exact deterministic draw ordering, paired with `_solve_bag2_exact` (`zeroberry/search.py`, deduplicating `<= 36` unordered pairs for bag-emptying moves and enumerating exact ordered pairs for 1-tile/PASS moves with zero strategy fusion; Opus-audited).
- Fixed a major performance bug where `is_late` lacked a `tried_eg` 1-shot guard (previously re-invoking `solve_endgame` up to 20× on unproved `bag == 0` trees) and capped `OnlineASSearchPolicy.sim_batch_size` at `512` (`as_batch_size = 256`), cutting peak VRAM at 128 workers from `81 GiB` (OOM) to `33–37 GiB / 81.5 GiB` per H100.
- Built **PEG v2** (`--search-late-peg-v2`): adds strictly zero-prior per-`tiles_played` candidate coverage (`include_per_tp_k=2` in `score_top_k`: top-2 by Q WP + top-2 by score for every `tiles_played` in `1..7` + `PASS`), exact `bag == 1` (`M = 48`), exact `bag == 2` (`M = 24`), and unbiased 2-stage `bag 3..7` CRN racing (screen `M = 32` on `R1 = 64` with `tau = 0.08`, then confirm top-6 — always retaining AS #1 — on **`R2 = 256` fresh independent** exact-EG worlds without Stage-1 pooling).

### 3.4 Strictly Zero-Prior Bayesian Rack Inference & Calibration (`runs/h100-r6-gen8-eval/rack_infer_calibration.json`)
Implemented `ZeroPriorRackInferrer` (`zeroberry/rack_infer.py`) with exact hypergeometric importance weighting `∏_i 1 / C(l_i + p_i, p_i)` (Opus-audited), `ZeroBerry-AS` top-12 likelihood, multi-turn SMC propagation, and importance-weighted unique worlds with Kish `ESS` variance (`--search-infer-iw`).
- **Offline Calibration (`518–523` held-out VAL self-play turns across 60 games, `0` unmatched particles; note turn counts vary slightly across configs due to trajectory/tie differences):**
  - `prior_exact` (`521`t): `L1 = 4.7788`, `L2 = 1.6031`, `bl_Brier = 0.0531`, `S_Brier = 0.1711`, `ESS = 56.8`.
  - `q_b35_m15` (`522`t): lowered L1/L2 (`4.6655 / 1.5643`) but worsened blank (`0.0597`) and S (`0.1731`) Brier scores.
  - **`as_k12_b30_m15` (`518`t, `AS7-M` top-12):** improved L1 (`4.6384`), L2 (`1.5551`), and **S-Brier (`0.1587`, `-7.3%`)** while keeping blank Brier essentially flat (`0.0534` vs `0.0531`) at `ESS = 48.8`.
  - `smc_as_*` (`N = 64` multi-turn): degraded L2 (`1.608–1.628`) and dropped ESS (`30–35`) due to particle impoverishment → dropped.
- **Online Gameplay Falsification (`H2H`, `1,024` VAL pairs = `2,048` games):** Even with `N = 256` unique importance-weighted `AS` particles (`bag <= 28`, zero resampling collapse, exact Kish `ESS`), gameplay scored `49.39% ± 1.63% (-0.22 pts)` vs uniform → **kept OFF in the frozen champion** (retained cleanly in the codebase for future multi-turn behavioral-policy research).

### 3.5 Controlled Search Ablation Ledger (`VAL_SEED = 100_000`)

| Experiment | Pairs (Games) | Challenger vs Baseline | Win Rate | Spread | Mechanistic Finding |
|---|---:|---|---:|---:|---|
| Phase 1 `P1-0` vs `P1-1` (`macondo-tf`) | `2,000` (`4,000`) | Pure double-estimator `as_ply2_k1` vs `q_ply2` | `55.27%` vs `55.31%` | `+10.53` vs `+9.48` *(each CI `±2.1`)* | Directional `+1.05 pts` spread (`loss_margin 78.3 → 75.8`, within CI). |
| Phase 1 `P1-2` (`macondo-tf`) | `2,000` (`4,000`) | Wide `768w` 3-stage `q_ply2` vs `256w` | `55.00%` vs `55.31%` | `+9.72` vs `+9.48` | `256` worlds already saturated by 2-ply policy/leaf bias. |
| H2H-1 (`--peg-prefix-bag 7`) | `1,024` (`2,048`) | Unshrunk `tau=0` `M=14` PEG vs old PEG | `49.95% ± 0.57%` | `+0.05 ± 0.83` | Small-R winner's curse from `tau=0` + `M=14` (`bag0_lead = -0.78`). |
| **H2H-4 (`--peg-prefix-bag 7`)** | **`2,048` (`4,096`)** | **PEG v2 (`per-tp + bag1/2 + fresh 6×256`) vs old PEG** | **`50.26% ± 0.49%`** (`+1.02σ`) | `-0.20 ± 0.52` | Directional WR lift (`+1.02σ`, within noise) trading `-1.13` raw `bag0_lead` for parity; promoted on theoretical exactness (`bag==1/2`) + unbiased confirmation. |
| H2H-2 (full game) | `1,024` (`2,048`) | `as_full_ply4` (`M2=4, R2=128` unpooled, `max` over `K=4`) vs `as_ply2_k1` (`256w`) | `48.17% ± 1.72%` (`-2.08σ`) | **`-5.66 ± 2.95` (`-3.76σ`)** | Unpooled Stage 2 + 4-ply draw variance + `max`-over-`K` optimism bias hurt decisively. |
| Test B (full game) | `512` (`1,024`) | Pooled pure double-estimator `as_ply4` (`320w`) vs `as_ply2_k1` (`256w`) | `50.05% ± 2.37%` | `+0.79 ± 3.97` | Removing `max`-over-`K` & pooling fixed the `-5.66 pt` crash, but `2.26×` slower mean (`2.44×` p50) at equal WR. |
| H2H-3 (full game) | `512` (`1,024`) | Stacked unpooled `as_opp_de_ply2` + `N=64` AS-infer vs Gen-7 base | `49.37% ± 2.35%` | `-2.24 ± 3.99` | Confounded multi-change arm (unpooled Stage 2 + `N=64` resampling); rejected. |
| H2H-5 (full game) | `1,024` (`2,048`) | `search_hybrid_bag=21` (spread early / WP late) vs pure WP | `50.05% ± 1.64%` | `-1.00 ± 2.74` | Null (`z = +0.06`, spread within CI) → kept pure WP. |
| Test A (full game) | `1,024` (`2,048`) | Importance-weighted `N=256` AS rack infer (`bag<=28`) vs uniform | `49.39% ± 1.63%` | `-0.22 ± 2.71` | Single-turn AS rack inference null online → kept OFF. |

---

## 4. Reproducibility & Rung 7 Roadmap (Breaking Past 50% Parity vs `bestbot-infer`)

- **Run all 64 CPU unit tests:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q`
- **Reproduce Compact Single-Model Tier 0b (`51.61% ± 0.85%, +6.61 pts` vs `macondo-tf` at `14.5 ms` p50, zero midgame search):**
  ```bash
  .venv/bin/python scripts/eval_vs_macondo.py \
    --agent artifacts/checkpoints/h100-r6-gen8-q-1.78M-warm/ckpt_best.pt \
    --as-checkpoint artifacts/checkpoints/h100-r6-gen7-as-4.50M-warm/ckpt_best.pt \
    --as-top-k 24 --rank-mode wp \
    --endgame-solver --eg-soft-ms 50 --eg-hard-ms 150 --eg-close-fw-margin 35 --eg-margin 150 \
    --macondo-bot macondo-tf --split test --pairs 4000 --workers 32 --gpus 0,1,2,3,4,5,6,7
  ```
- **Reproduce Rung 6 Champion vs Uncapped `bestbot-infer` (`49.73% ± 1.68%` TEST / `50.22% ± 1.65%` VAL / `49.98% ± 1.18%, +0.20 pts` across `4,096` games):**
  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/eval_vs_macondo.py \
    --agent artifacts/checkpoints/h100-r6-gen8-q-1.78M-warm/ckpt_best.pt \
    --as-checkpoint artifacts/checkpoints/h100-r6-gen7-as-4.50M-warm/ckpt_best.pt \
    --as-extra-checkpoints \
      artifacts/checkpoints/h100-r6-gen8-as-4.50M-warm/ckpt_best.pt \
      artifacts/checkpoints/h100-r6-gen7-as-7.14M-10L256-ext/ckpt_best.pt \
    --tta-transpose --as-top-k 24 --rank-mode wp \
    --endgame-solver --eg-soft-ms 100 --eg-hard-ms 300 --eg-close-fw-margin 35 --eg-margin 150 \
    --search --search-m 10 --search-r1 64 --search-halve-m2 4 --search-r2 192 \
    --search-stage1-leaf-mode as_ply2_k1 --search-leaf-mode as_ply2_k1 --search-opp-as-k 1 \
    --search-adaptive-halve-z 2.5 \
    --search-late-bag 7 --search-late-peg-v2 --search-late-search-m 32 \
    --search-late-halve-m2 6 --search-late-worlds-r2 256 --search-late-stage1-tau-wp 0.08 \
    --search-late-eg-solve --search-late-eg-soft-ms 12 --search-late-eg-hard-ms 35 \
    --search-exact-bag1 --search-bag1-m 48 --search-bag1-eg-soft-ms 25 --search-bag1-eg-hard-ms 80 \
    --search-exact-bag2 --search-bag2-m 24 --search-bag2-eg-soft-ms 20 --search-bag2-eg-hard-ms 60 \
    --search-tau-wp 0.045 --search-early-gap 0.12 --search-prune-gap 0.10 --search-threads 1 \
    --macondo-bot bestbot-infer --macondo-infer-budget 200 \
    --split test --pairs 1024 --workers 128 --gpus 0,1,2,3,4,5,6,7
  ```
- **Rung 7 Frontier (Breaking Past 50% Parity vs `bestbot-infer`):**
  1. **Search-Distilled Self-Play Teacher (Breaking the 2-Ply CRN Ceiling):** Distill `ZeroBerry-Q` and `ZeroBerry-AS` on `OnlineASSearch` (`256`-world + exact-EG PEG v2) search targets rather than `R=32` 2-ply CRN rollouts so static models learn PEG parity and deeper midgame foresight.
  2. **Learned Behavioral Opponent-Action Policy + Large-`N` Sequential Belief (`P(a_opp | s, R_opp)`):** Train a calibrated behavioral policy head directly on ZeroBerry's own search trajectories (replacing `softmax(beta * Q/AS)`) with `N >= 512` sequential SMC particles so opponent-rack inference transfers cleanly to searching opponents like `bestbot-infer`.
  3. **Native M4 Max MacBook Pro Port:** Benchmark the compact `1.78M Q8-S + 4.50M AS7-M` (`12.5 MB` bf16) checkpoints natively on Apple Silicon MPS/CoreML head-to-head against 12-core `BestBot` under matched wall-clock budgets.
