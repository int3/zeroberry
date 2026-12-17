# Zeroberry Rung 5 Report — Beating `macondo-tf` and Matching Uncapped `BestBot` (Strictly Zero-Prior)

**Dates:** 2026-12-12 – 2026-12-13  
**Hardware:** 8× NVIDIA H100 80GB SXM + 224 Intel Xeon 8480+ cores  
**External Opponents:** Macondo `v1.0.2` (`macondo-zig` SIU 0.3) running `macondo-tf` (`9.6M` supervised Transformer on GPU via local KServe v2 `onnxruntime-gpu`) and uncapped **`BestBot`** (`SIMMING_BOT`: 5-ply midgame / up to 14-ply late / top-100 / Stop99 `cap=1000, bestcap=10000` / PEG + exact endgame)  
**Zero-Prior Invariant:** 100% strictly zero-prior across all models and search — zero KLV2 leave tables, zero static-equity candidate prefiltering (`sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`), zero hand-crafted strategy heuristics, permutation-invariant move scoring verified by unit tests. Only pure game rules (post-move after-states, exact `bag == 0` minimax solver with `static_leaf_playouts=false`, exact `bag == 1` hypergeometric enumeration) and learned self-play networks.

---

## 1. Headline Held-Out `TEST_SEED = 42` Results (Frozen Champions, Touched Once)

**Frozen Champion Checkpoints** (backed up at `dropbox:ZeroBerry/h100_checkpoints/`):
- **`Zeroberry-Q` (`1.78M` params):** `artifacts/checkpoints/h100-r5-q-outcome-asdistill/ckpt_best.pt`
- **`Zeroberry-AS` (`4.50M` params):** `artifacts/checkpoints/h100-r5-gen6-as-6L256-warm/ckpt_best.pt`

### Table 1A — Held-Out `TEST_SEED = 42` vs Classic HastyBot (Zero Search, Zero Endgame Solver)

| Agent | Params | Pairs (Games) | Win Rate vs HastyBot | Mean Spread | vs Greedy (10k pairs) | Throughput (1×H100) |
|---|---:|---:|---:|---:|---:|---:|
| `Zeroberry-Q` (`h100-r5-q-outcome-asdistill`) | `1.78M` | `10,000` (`20,000`) | **`55.92% ± 0.55%`** | `+9.92 ± 0.95` | `71.86% (+49.15)` | `421.1 g/s` |
| `Zeroberry-AS` (`h100-r5-gen6-as-6L256-warm`, `K=12`) | `4.50M` (+`1.78M` prop) | `10,000` (`20,000`) | **`56.77% ± 0.56%`** | `+9.97 ± 0.96` | `72.12% (+50.35)` | `113.0 g/s` |

*(Raw JSONs: `runs/h100-r5-final-test/test_q_outcal_vs_hasty_10k.json`, `test_g6as_k12_vs_hasty_10k.json`.)*

### Table 1B — Held-Out `TEST_SEED = 42` Pareto Curve vs **`macondo-tf`** (`9.6M`, GPU KServe v2)

| Zeroberry Tier (Strictly Zero-Prior) | Uncontended Latency (1 GPU) | Pairs (Games) | Win Rate vs `macondo-tf` | Spread vs `macondo-tf` | `close(<=10)` | `WR\|lead@bag0` |
|---|---|---:|---:|---:|---:|---:|
| **Tier 0a:** `Zeroberry-Q` (`1.78M`) + pure-rules `bag==0` *(single-pass, 5.4× smaller, 2.7× faster)* | `6.8 ms` p50 / `9.0 ms` mean *(32w)* | `4,000` (`8,000`) | `50.14% ± 0.86%` (`+0.33σ`) | **`+3.37 ± 1.47` (`+4.49σ`)** | `49.0%` | `90.8%` |
| **Tier 0b:** `Zeroberry-AS` (`4.5M`, `K=12`) + pure-rules `bag==0` *(zero midgame search, 25% faster)* | `14.4 ms` p50 / `16.5 ms` mean *(32w)* | `4,000` (`8,000`) | **`51.46% ± 0.86%` (`+3.32σ`)** | **`+4.80 ± 1.46` (`+6.45σ`)** | `50.5%` | `91.8%` |
| **Tier 1:** `q_ply2` (`M=6, R1=32, lc=16`) + hybrid `bag==0` + exact `bag==1` PEG | `56.5 ms` p50 / `90.9 ms` mean *(1w VAL)*; `125.5 / 152.1 ms` *(32w TEST)* | `2,000` (`4,000`) | **`52.16% ± 1.21%` (`+3.49σ`)** | **`+2.66 ± 2.15` (`+2.42σ`)** | **`61.2%`** | `92.9%` |
| **Tier 2 (Arm 4):** `q_ply2` (`M=10, 64→192`) + hybrid `bag==0` + exact `bag==1` PEG | `336 ms` p50 / `681 ms` mean *(1w VAL)*; `497 / 911 ms` *(32w TEST)* | `1,000` (`2,000`) | **`54.02% ± 1.72%` (`+4.59σ`)** | **`+6.78 ± 3.02` (`+4.39σ`)** | **`62.8%`** | **`93.8%`** |

*(Calibration check on `VAL_SEED=100_000`, 2,000p: `macondo-tf` beat Classic HastyBot `58.79% ± 1.26% (+10.62 pts)`, matching its published `58.42%` — see `runs/h100-r5-macondo-baselines/`. Tier 1 uncontended latency from `runs/h100-r5-tier1-v2/lat_tier1_m6r32_lc16_bag1.json`; Tier 2 uncontended latency from `runs/h100-r5-arm4-bestbot/lat_arm4_highR_qply2_uncontended.json`. Note that Tier 1 vs Tier 0b improves WR by `+0.70 pp` within overlapping CIs while lowering spread from `+4.80` to `+2.66`.)*

### Table 1C — Tier 2 (Arm 4) vs **Uncapped Macondo `BestBot`** (`SIMMING_BOT`, `threads=1`)

| Split | Pairs (Games) | Zeroberry Win Rate | Mean Spread | `median_sp` | `close(<=10)` | `bag0_lead` | Same-Run Contended Time (Zeroberry vs `BestBot` 1c) |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline zero-search AS (no EG, `VAL`, `runs/h100-r5-macondo-baselines/as_wp_vs_bestbot_128p.json`) | `128` (`256`) | `44.14% ± 5.26%` | `-4.13 ± 9.34` | — | — | — | `8.7 ms` vs `7.1s` p50 / `9.9s` mean |
| **Tier 2 Arm 4 (`VAL_SEED = 100_000`)** | `256` (`512`) | **`51.07% ± 3.35%`** (`+0.63σ`) | `+2.03 ± 5.93` | `+2.0` | `54.4%` | `53.7% (+6.7pt)` | **`522 ms` p50 / `1,283 ms` mean** vs `5,835 ms` p50 / `8,403 ms` mean |
| **Tier 2 Arm 4 (`TEST_SEED = 42`, held-out)** | **`512` (`1,024`)** | **`50.54% ± 2.41%`** (`+0.44σ`) | `-1.12 ± 4.06` | `+1.0` | **`59.9%` (96g)** | `50.1% (+0.9pt)` | **`503 ms` p50 / `1,212 ms` mean** vs `5,787 ms` p50 / `8,250 ms` mean |
| **Combined disjoint (`VAL + TEST`)** | **`768` (`1,536`)** | **`50.72% ± 1.96%`** *(parity)* | `-0.07 ± 3.35` | — | `58.2%` | `51.3%` *(weighted)* | **Same-run 64w: `11.5×` faster p50, `6.8×` faster mean** |

**Honest Compute / Hardware Accounting:**
- **Statistical interpretation:** Both `TEST_SEED=42` (`50.54% ± 2.41%`, `z=+0.44`, spread `-1.12`) and combined (`50.72% ± 1.96%`, spread `-0.07`) are **statistically indistinguishable from 50% parity** with uncapped `BestBot` (`threads=1`) — a `+6.4 pp` jump from our zero-search baseline (`44.14%`).
- **Same-run contended comparison (`64` workers on 8×H100 + 224 Xeon cores):** Zeroberry ran at **`503 ms` p50 / `1,212 ms` mean** vs 1-core `BestBot` at **`5,787 ms` p50 / `8,250 ms` mean** (**`11.5×` faster p50, `6.8×` faster mean** under identical runner conditions).
- **Uncontended single-stream comparison (reference only, separate runs):** On 1×H100 + 8 Xeon cores against `macondo-tf` (12p, `lat_arm4_highR_qply2_uncontended.json`), Arm 4 ran at **`336 ms` p50 / `681 ms` mean**. In a separate 8-pair (16-game) uncontended timing run against **8-thread `BestBot`** (`--macondo-threads 8`, `runs/h100-r5-bestbot-v2/lat_g6_tier2_vs_bestbot_8threads.json`), 8-thread `BestBot` averaged **`889 ms` p50 / `2,197 ms` mean** (note: 16 games is a timing measurement only, not a strength benchmark; all strength tables above are against `threads=1` `BestBot`).
- **Compute estimate:** `Zeroberry-Q` (`1.78M`, 3.5 MB bf16) and `Zeroberry-AS` (`4.50M`, 9.0 MB bf16) require only an estimated `~1.3 TFLOPs` of neural math per Tier-2 move; most H100 wall time is CPU C move generation, PCIe H2D transfers, and CPU endgame solving. Consumer hardware timing (e.g. M4 Max MacBook Pro) is an unmeasured back-of-the-envelope projection until benchmarked natively on Apple Silicon.

---

## 2. Key Technical Breakthroughs & Mechanistic Findings

### 2.1 External Engine Harness & Latency Fix
- Built `scripts/serve_triton_onnx.py` (multi-GPU KServe v2 binary-tensor HTTP server over `onnxruntime-gpu`) and `zeroberry/macondo_bridge.py` (persistent `macondo-zig` SIU 0.3 client + `mlbot.zig` `rank()` parity).
- Fixed a 40 ms Linux TCP delayed-ACK bug (`disable_nagle_algorithm = True` / `TCP_NODELAY`), cutting `macondo-tf` p50 latency 4.8× (`53 ms → 11.1 ms`) so our external baseline runs at full speed.

### 2.2 Pure-Rules Exact `bag == 0` Solver & Exact `bag == 1` Hypergeometric PEG
- Wrapped MAGPIE's exact alpha-beta solver into `mrl_vec_solve_endgame` (`csrc/magpie_rl.c`) with `static_leaf_playouts = false` (strictly zero-prior, zero KLV2, fixed seed `0x5EED1234`, `eff_plies = min(24, n0+n1+5)`). Verified `0.00 pt` self-play error on 12 real endgames (`tests/test_endgame_solver.py`).
- Adding pure-rules `bag == 0` alone turned `Zeroberry-AS` (`49.43%`) into a **zero-midgame-search winner** over `macondo-tf` (`50.87%` VAL → **`51.46% ± 0.86% (+3.32σ)`** on held-out `TEST_SEED=42` after Gen-6).
- Implemented **`mrl_vec_fork_bag1_exact_csr`** (`csrc/magpie_rl.c`) + `OnlineASSearchPolicy._solve_bag1_exact` (`zeroberry/search.py`): at `bag == 1`, enumerates all `<= 8` distinct unseen tile letters weighted by exact hypergeometric multiplicity `n_j / 8` × top-`M` AS candidates + PASS, solving every resulting perfect-information `bag == 0` endgame in parallel via `first_win`.
- **Hybrid `bag == 0` solver (`--eg-close-fw-margin 35`):** On Arm 3 (500p VAL), unconditional `--eg-first-win` dropped spread by `-5.38 pts` (`+3.53 → -1.85`, `win/loss_margin = 74.0 / 84.7`) by stopping on any `+1` win or arbitrary loss, while raising `close(<=10)` from `50.6% → 62.8%`. Running exact-spread first and falling back to `first_win` *only* on unresolved close endgames (`|lead| <= 35`) preserved symmetric `78.4 / 81.2` (VAL Arm 4) and `80.2 / 79.5` (TEST Tier 2) margins while keeping `62.8%–65.9%` close-game win rates.

### 2.3 Real-Outcome WDL Calibration & Gen-6 `K=12` CRN Flywheel
- **Diagnosed spread-to-win conversion gap:** Rung 4 models bootstrapped WDL off Q's own WDL head for 5 generations (`0.54 pp/pt` on Q vs `0.83 pp/pt` on `macondo-tf`).
- Generated **`4.0M` fresh Gen-5 real-outcome after-states** (`scripts/launch_outcome_selfplay.sh`, 1,000,000 games with `top-24` exploration + exact-spread `bag == 0` solving).
- Co-training **`Zeroberry-Q` (`h100-r5-q-outcome-asdistill`)** on Arm-A-relabeled CRN + `4.0M` exact-EG replay lifted single-pass Q from `55.43%` (Rung 4 TEST) to **`55.92%` (`TEST_SEED=42`, 10k pairs; `56.76%` 2k VAL)**; against `macondo-tf` + EG (`9.0 ms/mv`) it scored `51.21% / +4.97 pts` on VAL (`runs/h100-r5-outcome-eval/`) and `50.14% ± 0.86%` WR (parity on WR, **`+3.37 ± 1.47 pts / +4.49σ` spread**) on `TEST_SEED=42`.
- Generated **`2.0M` Gen-6 `K=12` WP-CRN states (`24.0M` labeled after-states)** using `WORKERS_PER_GPU=4` (32 workers, `502 states/s`). Training **`h100-r5-gen6-as-6L256-warm`** with **phase-weighted real-outcome replay** (`0.25` at `bag >= 28` ramping to `1.0` at `bag <= 8`) recovered `+0.71 pts` of midgame spread over unweighted Arm A on 4k VAL (`+3.90 → +4.61`, `runs/h100-r5-outcome-ab/` & `runs/h100-r5-gen6-eval/`) and reached **`51.46% ± 0.86% (+3.32σ), +4.80 pts`** zero midgame search on `TEST_SEED=42`.
- **Unseen/leave playable cross-set feature (`--use-playable-cs`):** Implemented 66 strictly rule-derived channels (`opp_playable_cs`, dead-hook flags, unseen/leave fit counts & max scores) in `ZeroBerryASNet` with occupied-square masking and zero-init warm-start (`tests/test_afterstate.py`). Both a 0.75-epoch zero-init warm-start (`50.81%` vs Arm A `51.19%`, `pcs_rms=0.0067`) and a 4-epoch from-scratch run (`56.19%` vs 21-epoch warm-start `57.96%`) were under-trained relative to our deeply pretrained warm-start lineage; the feature remains cleanly wired for longer future scratch runs.

### 2.4 Online GPU CRN Search Ablations (8-Arm Matched-Seed Study on `VAL_SEED=100_000`)

Arms 1–8 were evaluated on the same 500 paired seeds (`1,000` games) vs `macondo-tf` using `h100-r5-q-outcome-asdistill` + `h100-r5-gen6-as-6L256-warm` (Arms 1–6 at `f753daf`, Arms 7–8 at `6359297`; the earlier `as_ply1` row is from a separate 2,000-pair VAL run in `runs/h100-r5-search-v1/`):

| Arm | Search Configuration | Win Rate | Spread | `median_sp` | `bag0_lead` | `WR\|lead` | `close(<=10)` |
|---|---|---:|---:|---:|---:|---:|---:|
| *(v1)* | `as_ply1` (odd-ply opponent-perspective leaf, 2k VAL) | `50.10%` | `-1.59` | — | — | — | — |
| Arm 1 | `q_ply4` (`M=8, 32→96`, WP) + exact-eg | `52.45%` | `+3.53` | `+6.0` | `48.3% (-2.5)` | `92.6%` | `50.6%` |
| Arm 2 | Adaptive `q_ply2→q_ply4` (`M=10, 32→128`, WP) + exact-eg | `53.00%` | `+3.72` | `+10.0` | `50.3% (-1.7)` | `92.6%` | `46.4%` |
| Arm 3 | `q_ply4` + `--eg-first-win` + `bag1` + `stick` | `52.20%` | `-1.85` | `+3.0` | `48.1% (-2.9)` | `93.1%` | `62.8%` |
| Arm 6 | Adaptive `q_ply2→q_ply4` (`hybrid21` midgame spread) | `54.10%` | `+9.87` | `+8.0` | `49.9% (+4.6)` | `91.2%` | `56.6%` |
| Arm 5 | `q_ply2` (`M=10, 64→192`, `hybrid21` midgame spread) | `55.10%` | **`+12.57`** | `+10.0` | `50.2% (+4.1)` | `95.4%` | `61.9%` |
| Arm 7 | `q_ply2→as_ply2` (`M=10, 64 → M2=3, 96`, `opp_as_k=4`) | `51.75%` | `+5.19` | `+4.0` | `46.9% (-3.6)` | `93.4%` | `62.6%` |
| Arm 8 | Mega `q_ply2` (`prop_k=24, M=12, 96→256`) | `56.25%` | `+9.18` | `+11.0` | `51.4% (+3.0)` | `93.7%` | `63.4%` |
| **Arm 4** | **`q_ply2` (`prop_k=16, M=10, 64→192`, pure WP) + hybrid-eg + `bag1`** | **`57.90% ± 2.35% (+6.58σ)`** | **`+11.22 ± 4.22`** | **`+15.0`** | **`53.0% (+6.2)`** | **`96.0%`** | **`65.9%`** |

*(Selection-bias note: Arm 4 was the highest-scoring of 8 arms on these 500 VAL pairs; on the 1,000 held-out `TEST_SEED=42` pairs, Arm 4 scored **`54.02% ± 1.72% (+4.59σ)` / `+6.78 ± 3.02 pts`**, confirming genuine, large gains over zero-search while accounting for VAL selection optimism.)*

**Key empirical observations & working hypotheses:**
1. **Even-ply vs odd-ply leaf evaluation:** Evaluating leaves from the opponent's perspective (`as_ply1`) ignores our retained rack/leave and collapsed bingos (`15.85% → 14.04%`, `50.10%` vs `macondo-tf`). Even-ply leaves (`q_ply2`) preserve leave & bingo equity.
2. **High-`R` 2-ply (`q_ply2`) vs 4-ply (`q_ply4`):** Arm 4 (`57.90%`) outperformed Arm 1 (`52.45%`) by `+5.45 pp` (and Arm 5 beat Arm 6 by `+1.00 pp` under identical hybrid-eg + `bag1`), though Arm 4 vs Arm 1 also changed `M/R`, hybrid-eg, and `bag1`. Working hypothesis: concentrating all 256 shared worlds at 2-ply avoids compounding 3 extra random tile draws and multi-ply rollout drift.
3. **Pure WP (`Arm 4`, `57.90%`) vs midgame spread (`Arm 5`, `55.10%`):** Directional `+2.80 pp` (`~1.6σ`) WR advantage for pure WP despite `-1.35 pts` lower mean spread (`+11.22` vs `+12.57`).
4. **Proposal width (`Arm 4` `K=16` vs `Arm 8` `K=24`):** Directional `-1.65 pp` (`~1.0σ`) dip at `K=24` (with `M=12, 96→256`) at ~2× the runtime, making Arm 4 strictly preferable on the speed/strength frontier.

### 2.5 Retrospective `bag == 0` Oracle Decomposition vs `BestBot`
On 48 Arm 4 vs `BestBot` games (`artifacts/tmp/diag_bag0_oracle.py`), solving every first `bag == 0` state with a 1.5s/3.5s oracle (`V0`) revealed:
- **Exact 50.0% / 50.0% bag-emptying split** (`Zeroberry` vs `BestBot`).
- **`bag == 0` execution:** **0 WDL flips** (`Oracle WR = 52.08%`, `Actual WR = 52.08%`), only `1.08 pts` spread regret (`Zeroberry`) vs `0.06 pts` (`BestBot`).
- **Pre-endgame entry (`V0 - S0`):** `-26.21 pts` when Zeroberry empties the bag vs `+23.04 pts` when BestBot empties the bag (`-1.58 pts` net PEG deficit, with `74.0%` of `bag == 1` worlds solved exactly at `30/100 ms`).

---

## 3. Reproducibility & Next Frontier (Rung 6+)

- **Run all 54 unit tests:** `CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q`
- **Reproduce Tier 0b (`51.46%` vs `macondo-tf`, zero midgame search):**
  ```bash
  .venv/bin/python scripts/eval_vs_macondo.py \
    --agent artifacts/checkpoints/h100-r5-q-outcome-asdistill/ckpt_best.pt \
    --as-checkpoint artifacts/checkpoints/h100-r5-gen6-as-6L256-warm/ckpt_best.pt \
    --as-top-k 12 --rank-mode wp --endgame-solver --eg-soft-ms 25 --eg-hard-ms 60 --eg-margin 100 \
    --macondo-bot macondo-tf --split test --pairs 4000 --workers 32 --gpus 0,1,2,3,4,5,6,7
  ```
- **Reproduce Tier 2 Arm 4 (`54.02%` vs `macondo-tf`; `50.54%` on 1,024 held-out games vs uncapped `BestBot`):**
  ```bash
  .venv/bin/python scripts/eval_vs_macondo.py \
    --agent artifacts/checkpoints/h100-r5-q-outcome-asdistill/ckpt_best.pt \
    --as-checkpoint artifacts/checkpoints/h100-r5-gen6-as-6L256-warm/ckpt_best.pt \
    --as-top-k 16 --rank-mode wp --endgame-solver --eg-soft-ms 100 --eg-hard-ms 300 --eg-close-fw-margin 35 --eg-margin 150 \
    --search --search-m 10 --search-r1 64 --search-halve-m2 3 --search-r2 192 \
    --search-leaf-mode q_ply2 --search-adaptive-halve-z 2.5 \
    --search-late-bag 7 --search-late-eg-solve --search-late-eg-soft-ms 8 --search-late-eg-hard-ms 25 \
    --search-exact-bag1 --search-bag1-m 10 --search-bag1-eg-soft-ms 30 --search-bag1-eg-hard-ms 100 \
    --search-tau-wp 0.045 --search-early-gap 0.12 --search-prune-gap 0.10 --search-threads 2 \
    --macondo-bot bestbot --split test --pairs 512 --workers 64 --gpus 0,1,2,3,4,5,6,7
  ```
- **Highest-ROI Rung 6 opportunities to push past `55%+` vs uncapped `BestBot`:**
  1. **Zero-prior learned opponent-rack belief `P(R_opp | H_t, x_t)`** (replacing uniform CRN resampling with history-conditioned rack inference — matching/beating `BestBot`'s rack-inference mode).
  2. **Exact `bag == 2` enumeration** (extending `mrl_vec_fork_bag1_exact_csr` to 2-in-the-bag `<= 36` unordered pairs) to close the remaining `-1.58 pt` PEG entry deficit.
  3. **M4 Max MacBook Pro native benchmark** (running the exact backed-up checkpoints on Apple Silicon MPS/CoreML head-to-head against 12-core `BestBot` on the same laptop).
