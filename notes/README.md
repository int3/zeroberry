# Zeroberry — Chronological Record & Notes Index

A single chronological map of everything completed in Zeroberry, per-rung benchmark tables, where each report lives, and what comes next. For the exact 1-line-per-run ledger of every training run, ablation, and evaluation, see [runs/index.jsonl](../runs/index.jsonl).

---

## Chronological Timeline

| Phase | Dates | Hardware | Starting → Ending Strength (`TEST_SEED=42`) | Key Breakthroughs & Mechanism | Deep Dive |
|---|---|---|---|---|---|
| **Rung 0: C Core & Harness** | 2026-12-09 | DGX Spark (GB10) | Greedy baseline: `33.20% (-41.32 pts)` vs HastyBot | Zero-copy C ABI (`libmagpie_rl.so`) over pinned MAGPIE `b94dae9` (`NWL23`); `26.5k games/s` pure C; CSR ragged move buffers; disjoint `TEST`/`VAL`/`TRAIN` seed locks; 100% zero-prior guardrails. | [rung0-report.md](rung0-report.md) |
| **Rung 1: Outcome-Only Self-Play** | 2026-12-09 – 12-10 | DGX Spark (GB10) | `33.20%` → **`47.86% ± 0.56% (-6.26 pts)`** (`64.33%` vs Greedy) | Encode-once `1.78M` Pre-LN Transformer `ZeroBerryQNet` + residual spread + `EMA(0.998)` over Gen 0→4 terminal WDL/spread replay. Plateaued ~2 pp below HastyBot due to noisy terminal coin-flip credit assignment. | [rung1-brief.md](rung1-brief.md) |
| **Rung 2 & 2b: Spatial Aux & Probes** | 2026-12-10 | DGX Spark (GB10) | `47.86%` → **`49.40% ± 0.56% (-1.34 pts)`** (Rung 2b VAL: `50.38% / -1.09`) | 4 per-square spatial auxiliary heads (`my_placed`, `opp_reply`, conditional on win) gave `+0.97 pp / +3.55 pts` strict A/B. Linear probes showed emergent KLV2 (`R²=0.843`) and bingo foresight without any priors. Disagreement mining exposed pre-endgame (`bag=1..5`) as #1 blind spot. | [beating-hastybot-log.md](beating-hastybot-log.md) |
| **Rung 3: Zero-Prior CRN Distillation** | 2026-12-10 – 12-11 | DGX Spark (GB10) | `49.40%` → **`53.16% ± 0.57% (+6.56 ± 0.97 pts)`** (`+10.9σ`, `69.88%` vs Greedy) | First decisive win over Classic HastyBot (strictly zero-prior, single pass). C-backed common-random-numbers (`mrl_vec_fork_crn_csr`) 2-ply/4-ply neural rollout teacher (`K=6, R=12`) + multi-move distillation (`Gen 1`: `52.64%`, `Gen 2`: `53.16%`, `leave-pres` VAL: `53.39%`). | [beating-hastybot-log.md](beating-hastybot-log.md), [h100-scaling-readiness.md](h100-scaling-readiness.md) |
| **Pre-H100 Strategic Audit** | 2026-12-11 | — | — | Independent Astra 6.3 review diagnosed why pre-move trunk scaling stalled (`Q` head has to infer post-move cross-checks & board geometry from pre-move tokens) and prioritized: (1) teacher/regret audit, (2) square-tile multiplicative interaction, (3) post-move after-state evaluator (`Zeroberry-AS`), (4) exact `bag==0` solver, (5) public history + belief & draw-luck variance reduction. | [astra-6.3-audit.md](astra-6.3-audit.md) |
| **Rung 4: 8×H100 Sprint (`Zeroberry-AS` + Flywheel)** | 2026-12-12 | 8× NVIDIA H100 80GB | Track 1 `Zeroberry-Q`: **`55.43% ± 0.55% (+10.05)`** (`425 g/s`)<br>Track 2 `Zeroberry-AS`: **`57.16% ± 0.55% (+11.35)`** (`113 g/s`) | 4.3× H100 CRN speedup + `WORKERS_PER_GPU=2` (`600 states/s`); 8-arm teacher audit (`K=4, R=64` hit `58.75% / +16.80` wrapping Gen 2); Gen 3–5 (`6.0M` CRN states); validated `--sq-tile-interaction` (`+3.8σ` H2H); built strictly zero-prior post-move **`Zeroberry-AS`** (`6L d=256`, `4.50M`, scales `+1.15 pp` where pre-move `4.30M` was flat) + noiseless AS→Q distillation flywheel (`+2.27 pp` single-pass jump, `+10.1σ` H2H vs Spark Gen 2). | [h100-sprint-report.md](h100-sprint-report.md), [../H100_RUNBOOK.md](../H100_RUNBOOK.md) |
| **Rung 5: External Engines, Pure-Rules PEG & GPU CRN Search** | 2026-12-12 – 12-13 | 8× NVIDIA H100 80GB | **vs `macondo-tf`:** Tier 0b **`51.46% ± 0.86% (+4.80)`** (`+3.32σ`, 8k g); Search **`54.02% ± 1.72% (+6.78)`** (`+4.59σ`, 2k g)<br>**vs Uncapped `BestBot` (`1c`, 1k g):** **`50.54% ± 2.41%`** *(parity)* | Macondo `v1.0.2` H2H harness + `TCP_NODELAY` KServe v2 server; `4M` exact-EG real-outcome calibration (`Zeroberry-Q` `55.92%` TEST vs Hasty); Gen-6 `2M × K=12` WP-CRN + phase-weighted replay; pure-rules `bag==0` hybrid solver + exact `bag==1` hypergeometric PEG (`mrl_vec_fork_bag1_exact_csr`); 8-arm search ablation finding high-`R` 2-ply CRN (`q_ply2`, 256 worlds) beat 4-ply. | [rung5-report.md](rung5-report.md), [r5-advisor-synthesis.md](r5-advisor-synthesis.md) |
| **Rung 6: AS-Leaf Flywheel, Scaling Study, Exact `bag==2` PEG & `bestbot-infer` Parity** | 2026-12-13 – 12-14 | 8× NVIDIA H100 80GB | **vs HastyBot (10k p):** `Q8-S` **`56.46% (+10.16)`**, `AS7-M` **`57.60% (+11.35)`**<br>**vs `macondo-tf`:** single **`51.61%`**, `ens3+TTA` **`52.01%`**, Search **`55.17%`**<br>**vs Uncapped `BestBot` (2k g):** **`50.22% ± 1.70%`**<br>**vs Uncapped `bestbot-infer` (4k g VAL+TEST):** **`49.98% ± 1.18%, +0.20 pts`** *(parity, zero rack infer)* | Gen-7/8 AS-leaf CRN (`4.0M` states) + `4.0M` fresh exact-EG outcomes; controlled scaling study; Astra audit fixes + hidden-rack invariance tests; exact `bag==2` enumeration (`mrl_vec_fork_bag2_exact_csr`) + unbiased 2-stage PEG v2; zero-prior rack inference calibrated offline and falsified online (`49.39%` vs uniform); phase X-ray & 9 controlled search ablations. | [rung6-report.md](rung6-report.md) |
| **Rung 7 (`v1.0` Release): `Zeroberry-Belief v2`, Bitter-Lesson Search & Decisive Win over Uncapped `bestbot-infer`** | 2026-12-14 – 12-17 | 8× NVIDIA H100 80GB | **vs Uncapped `bestbot-infer` (`offset 20000`, `4,096p = 8,192g`, `trunc=0/68,486`):** **`51.61% ± 0.83% (+3.78σ, p=0.00015), +1.65 ± 1.42 pts (+2.28σ)`** *(`2.4×` faster mean, `5.1×` faster p50)*<br>**vs `macondo-tf` (zero EG, 8k g):** **`51.69% ± 0.83% (+3.98σ), +3.87 ± 1.46 pts`**<br>**vs HastyBot / Greedy (20k g, single primary):** **`58.27% (+13.48)`** / **`73.37% (+52.72)`** | Gen-9→12 4-ply CRN + `10L` `playable_cs` scaling (`Zeroberry-AS` `7.15M`); `Zeroberry-Belief v2` (`M=4` DP mixture + `Component 1` emergent soft archetype, decoupled `Q10-S` observer, `1024` without-replacement samples); Stage-3 `as_sym_de_ply2` disjoint leaf; self-play split-half calibrated $\hat\tau(b) = (0.0098, 0.0176, 0.0341, 0.0861)$; bitter-lesson all-legal PEG on `bag <= 7`; full codebase & benchmark audits; public `v1.0` release on `int3/zeroberry` (GitHub + HF). | [rung7-report.md](rung7-report.md), [rung7-audits-and-design.md](rung7-audits-and-design.md), [future-improvements-audit.md](future-improvements-audit.md) |
| **Rung 8: Consumer-Hardware Efficiency (`R8-Champ-Z4a`, `< 30 s` Apple M4 Compute)** | 2026-12-18 – 12-20 | 8× NVIDIA H100 80GB *(M4 calibrated)* | **vs Uncapped `bestbot-infer` (`offset 35000`, `4,096p = 8,192g`, `trunc=0/68,453`):** **`51.57% ± 0.81% (+3.78σ, p=0.000158, +10.9 Elo), +1.66 ± 1.42 pts (+2.30σ)`** *(at `22.2s` mean / `19.8s` p50 conservative M4 est. = **`3.1×`/`4.5×` faster than `v1.0`**)*<br>**vs `inferbudget=1000` (`512p` paired CV, `trunc=0`):** raw `52.34% ± 2.22%`, paired `Δ = -0.73% ± 1.85%`, CV `50.84% ± 1.91%`<br>**Compact Single-Pass `4L+6L+TTA` (`3.8M`, `~40ms` M4) vs `macondo-tf` (8k g):** **`50.02% ± 0.84% (+2.75 pts)`** | Board-cached Stage-1 `ZeroBerryCachedVLeaf-10L` (`3.5 MB`, `R1=256`, zero Stage-1 pooling / winner's curse) → fresh unbiased Stage 2 (`R2=384`, `Q11-S + AS12-10L`) + decoupled `4L160` (`5.2 MB`) Stage-3/late rollout selection (`rollout_as_policy`) + `adaptive_halve_z=2.0`; compact `4L160`/`6L192` single-pass Pareto tier; falsified `Z2_astra` `M/R` cuts (`48.95%` on `2,048p`), `Belief v4` (`-0.56%` paired vs `v2`), and unfloored `tau_curve`; fixed `bag==2` FP cancellation crash (`ae34fb9`). | [rung8-report.md](rung8-report.md), [tau-modeling-audit.md](tau-modeling-audit.md) |
| **Rung 9: `inferbudget=1000` Victory, Search-Error Audit & `v1.1` Release** | 2026-12-20 – 12-21 | 8× NVIDIA H100 80GB *(+ M4 Mini)* | **vs Uncapped `bestbot-infer` (`inferbudget=1000`, `offset 50000`, `4,096p = 8,192g`, `trunc=0/68,526`):** **`51.32% ± 0.83% (+3.11σ, p=0.00188, +9.2 Elo), +1.59 ± 1.39 pts (+2.24σ)`**<br>*(native Apple M4 Mini: **`13.7 s` mean / `10.0 s` p50**)* | Published `int3/zeroberry@v1.1` (`139.51 MB`, `+8.77 MB` aux) + `2.5×` MPS `ZeroBerry-Q` optimization; settled `inferbudget=1000` on untouched `TEST` (`4.7×`/`7.1×` faster than Macondo on cluster); audited `3,680` bank positions (`Bank v1–v3`, `Kill-Gates A–C`) + 5-arm neutral `CachedVLeaf` ablation (`V001-opp1` `CE 0.38404` vs `0.38562`); updated `train_cached_vleaf.py` defaults to `(0, 0, 1.0)` & removed `(b+2)^4` tau weights. | [rung9-report.md](rung9-report.md), [apple-silicon-bench.md](apple-silicon-bench.md) |

---

## Detailed Per-Rung Results (Single-Pass, Strictly Zero-Prior, Zero Search)

All evaluations use paired seeds (`scripts/eval_paired.py`) against Classic HastyBot (KLV2 static equity, without PAT/pegadjust/poolshift) on `NWL23`. `TEST_SEED=42` (`10,000` pairs = `20,000` games) is strictly held out for milestone evaluations only.

| Milestone | Params | VAL Confirm (10k pairs) vs HastyBot | Held-Out `TEST_SEED=42` (10k pairs) vs HastyBot | Key Lever |
|---|---|---|---|---|
| Greedy Baseline (`r0`) | — | `33.68% (-40.65)` | `33.20% (-41.32)` | Raw immediate score |
| Rung 1 Gen 2 (`r1-gen2-res-slide`) | `1.78M` | `47.60% (-6.27)` | `47.86% (-6.26)` | Encode-once `ZeroBerryQNet` + residual spread |
| Rung 1 Gen 3+EMA (`r1-ab-ema-5ep`) | `1.78M` | `48.66% (-4.10)` | — | `5` epochs + `EMA(0.998)` |
| Rung 2a (`r2-01-spatial-aux`) | `1.78M` | `49.18% (-2.40)` | `49.40% (-1.34)` | 4 per-square spatial auxiliary heads |
| Rung 2b (`r2b-all54m-trans-oppreply`) | `1.78M` | `50.38% (-1.09)` | — | `5.4M` diverse shards + transpose aug + `opp_reply_score` aux + `hybrid bag>21` |
| Rung 3 Gen 1 (`r3-01-crn-distill`) | `1.78M` | `52.45% (+4.25)` | **`52.64% ± 0.57% (+5.04 ± 0.97)`** | `100k` zero-prior 2-ply CRN (`K=6, R=12`) multi-move distillation |
| Rung 3 Gen 2 (`r3-gen2-1.78M`) | `1.78M` | `52.98% (+5.65)` | **`53.16% ± 0.57% (+6.56 ± 0.97)`** | `120k` Gen-2 CRN w/ 4-ply for `bag <= 7` (`69.88%` vs Greedy, `+3.5σ` vs Gen 1) |
| Rung 3 Gen 2 Leave-Pres (`r3-gen2-1.78M-leavepres`) | `1.78M` | `53.39% (+6.37)` | — | Leave-preserving offline CRN (`preserve_opp_leave=1`; `70.19%` vs Greedy) |
| Rung 4 Gen 5 Single-Pass (`h100-r4-gen5-1.78M-asdistill`) | `1.78M` | **`56.16% (+10.13)`** | **`55.43% ± 0.55% (+10.05 ± 0.95)`** | 8×H100 Gen 3–5 (`6M` CRN states) + sq-tile interaction + noiseless AS→Q distill (`72.35%` vs Greedy) |
| Rung 4 Gen 5 After-State (`h100-r4-gen5-as-6L256`, top-12) | `4.50M` (+ `1.78M` prop) | **`57.12% (+11.32)`** | **`57.16% ± 0.55% (+11.35 ± 0.95)`** | Zero-prior `Zeroberry-AS` post-move Transformer (`72.25%` vs Greedy) |
| Rung 5 Outcome-Cal Single-Pass (`h100-r5-q-outcome-asdistill`) | `1.78M` | **`56.76% (+10.50)`** *(2k VAL)* | **`55.92% ± 0.55% (+9.92 ± 0.95)`** | Co-trained on `4.0M` exact-EG real-outcome games |
| Rung 5 Gen 6 After-State (`h100-r5-gen6-as-6L256-warm`, top-12) | `4.50M` (+ `1.78M` prop) | **`57.96% (+11.40)`** *(2k VAL)* | **`56.77% ± 0.56% (+9.97 ± 0.96)`** | `2.0M × K=12` WP-CRN + phase-weighted exact-EG replay |
| Rung 6 Gen 8 Single-Pass (`h100-r6-gen8-q-1.78M-warm`) | `1.78M` | **`57.36% (+11.77)`** *(2k VAL)* | **`56.46% ± 0.56% (+10.16 ± 0.97)`** | AS-leaf CRN (`K=16`) + `4.0M` fresh Gen-7 exact-EG outcomes (`72.21%` vs Greedy) |
| Rung 6 Gen 7 After-State (`h100-r6-gen7-as-4.50M-warm`, top-24) | `4.50M` (+ `1.78M` prop) | **`58.53% (+11.91)`** *(2k VAL)* | **`57.60% ± 0.56% (+11.35 ± 0.97)`** | `2.0M × K=16` AS-leaf CRN + phase-weighted replay (`73.06%` vs Greedy) |
| **Rung 7 `v1.0` Primary (`AS12-10L-midfocus + Q11-S + TTA`, top-24)** | **`7.15M`** (+ `1.78M` prop) | **`57.88% (+12.82)`** *(2k VAL, no TTA)* | **`58.27% ± 0.55% (+13.48 ± 0.96)`** | Gen 9–12 4-ply CRN + `10L` `playable_cs` (`73.37% ± 0.54%, +52.72` vs Greedy) |

---

## External Engine Progression (`TEST_SEED = 42`, Strictly Zero-Prior)

| Rung / Tier | Same-Run Latency | Opponent | Pairs (Games) | Win Rate | Spread |
|---|---|---|---:|---:|---:|
| **Rung 5 Tier 0b (`AS6-M`, zero midgame search)** | `16.5 ms` p50 | `macondo-tf` (`9.6M`) | `4,000` (`8,000`) | `51.46% ± 0.86%` (`+3.32σ`) | `+4.80 ± 1.49` |
| **Rung 6 Tier 0b (`AS7-M`, zero midgame search)** | `14.5 ms` p50 | `macondo-tf` (`9.6M`) | `4,000` (`8,000`) | `51.61% ± 0.85%` (`+3.72σ`) | `+6.61 ± 1.46` |
| **Rung 6 Tier 0b (`ens3 + TTA`, zero midgame search; Zeroberry EG ON vs `macondo-tf` EG OFF)** | `40.8 ms` p50 | `macondo-tf` (`9.6M`, zero EG) | `4,000` (`8,000`) | `52.01% ± 0.85%` (`+4.65σ`) | `+7.88 ± 1.45` |
| **Rung 6 Champion Search** | `1.49s` p50 *(64w)* | `macondo-tf` (`9.6M`) | `1,000` (`2,000`) | `55.17% ± 1.69%` (`+5.99σ`) | `+9.61 ± 2.97` |
| **Rung 6 Champion Search** *(zero rack infer)* | `1.70s` p50 / `5.90s` mean *(128w)* | `BestBot` (`v1.0.2`, default 180s move cap) | `1,024` (`2,048`) | `50.22% ± 1.70%` *(parity)* | `-1.04 ± 2.95` |
| **Rung 6 Champion Search** *(zero rack infer)* | `1.64s` p50 / `5.74s` mean *(128w)* | `bestbot-infer` (`v1.0.2`, pre-`0c5cbe9` 20s infer / 180s move defaults) | `1,024` (`2,048`) | `49.73% ± 1.68%` *(parity)* | `+0.04 ± 2.80` |
| **Rung 7 Gen-11 + Belief v2** *(pre-bitter-lesson)* | `4.05s` p50 / `8.20s` mean *(128w)* | `bestbot-infer` (`0` infer truncs, `600s` move ceiling) | `2,048` (`4,096`) | `50.89% ± 1.15%` (`+1.51σ`) | `+2.11 ± 2.07` (`+2.00σ`) |
| **Rung 7 `v1.0` Single-Pass (`ens3 + TTA`, BOTH zero EG)** | `43.1 ms` p50 / `54.6 ms` mean *(vs `58.0 / 77.8 ms`)* | `macondo-tf` (`9.6M`, zero EG) | `4,000` (`8,000`) | **`51.69% ± 0.83%`** (`+3.98σ`) | **`+3.87 ± 1.46`** (`+5.19σ`) |
| **Rung 7 `v1.0` Champion (`R7-Champ-BitterLesson`)** | **`8.17s` p50 / `16.93s` mean** *(vs `41.63s / 40.90s`, 192w)* | **`bestbot-infer` (`0/68,486` truncs, `600s` move ceiling)** | **`4,096` (`8,192`)** | **`51.61% ± 0.83%`** (**`+3.78σ`**, `p=0.00015`) | **`+1.65 ± 1.42`** (`+2.28σ`) |
| **Rung 8 Compact Single-Pass (`4L160+6L192+TTA`, `3.8M`, zero EG)** | `~40 ms` M4 *(est., `10×` faster than `v1.0`)* | `macondo-tf` (`9.6M`, zero EG) | `4,000` (`8,000`) | `50.02% ± 0.84%` | `+2.75 ± 1.48` (`+3.64σ`) |
| **Rung 8 `< 30 s` M4 Champion (`R8-Champ-Z4a`, `+8.7 MB`)** | **`3.08s` p50 / `7.54s` mean** *(64w H100; **`19.8s / 22.2s` est. M4** = `4.5×/3.1×` faster than `v1.0`)* | **`bestbot-infer` (`0/68,453` truncs, `inferbudget=200`)** | **`4,096` (`8,192`)** | **`51.57% ± 0.81%`** (**`+3.78σ`**, `p=0.000158`) | **`+1.66 ± 1.42`** (`+2.30σ`) |
| **Rung 8 `R8-Champ-Z4a` (`inferbudget=1000` Paired CV)** | `3.23s` p50 / `9.04s` mean *(vs `22.4s / 36.5s` Macondo)* | `bestbot-infer` (`0/8,591` truncs, `inferbudget=1000`) | `512` (`1,024`) | `52.34% ± 2.22%` *(CV `50.84% ± 1.91%`)* | `+2.96 ± 3.90` *(CV `+1.80 ± 3.35`)* |
| **Rung 9 `v1.1` Pre-Registered `inferbudget=1000` (`offset 50000`)** | **`3.21s` p50 / `8.02s` mean** *(vs `22.87s / 37.48s` Macondo, 64w; **`10.0s / 13.7s` native M4**)* | **`bestbot-infer` (`0/68,526` truncs, `inferbudget=1000`)** | **`4,096` (`8,192`)** | **`51.32% ± 0.83%`** (**`+3.11σ`**, `p=0.00188`) | **`+1.59 ± 1.39`** (`+2.24σ`) |

---

## Repository Documentation Map

- **[../README.md](../README.md)** — Project overview, headline `v1.0` benchmarks, setup & benchmark quickstart, and licensing.
- **[../AGENTS.md](../AGENTS.md)** — Repo layout, training workflow, disjoint seed discipline, zero-prior invariants, and advisor workflow.
- **[../BRIEF.md](../BRIEF.md)** — Current project status and next-frontier summary.
- **[../TODO.md](../TODO.md)** — Short living task checklist (<100 lines).
- **[../runs/index.jsonl](../runs/index.jsonl)** — Canonical append-only ledger of all training/eval runs.
- **Reports & Audits (chronological):**
  1. [rung0-report.md](rung0-report.md) — Rung 0 C ABI, tensor layouts, and pure-C throughput benchmarks.
  2. [rung1-brief.md](rung1-brief.md) — Archived Rung 1 overnight build & training brief.
  3. [beating-hastybot-log.md](beating-hastybot-log.md) — Rung 2 → Rung 3 experimental log on DGX Spark.
  4. [h100-scaling-readiness.md](h100-scaling-readiness.md) — Phase-2 Spark de-risking report prior to 8×H100 sprint.
  5. [astra-6.3-audit.md](astra-6.3-audit.md) — Pre-H100 external architecture & RL audit by Astra 6.3.
  6. [../H100_RUNBOOK.md](../H100_RUNBOOK.md) — Rung 4 8×H100 sprint runbook.
  7. [h100-sprint-report.md](h100-sprint-report.md) — Rung 4 8×H100 sprint report & held-out `TEST_SEED=42` results.
  8. [r5-advisor-synthesis.md](r5-advisor-synthesis.md) — Joint Fable + Astra 6.3 strategic synthesis for Rung 5.
  9. [rung5-report.md](rung5-report.md) — Rung 5 final report: held-out `TEST_SEED=42` Pareto curves vs `macondo-tf` & uncapped `BestBot`.
  10. [rung6-report.md](rung6-report.md) — Rung 6 final report: Gen-7/8 AS-leaf flywheel, scaling study, exact `bag==2` + PEG v2, and parity with uncapped `bestbot-infer`.
  11. [rung7-audits-and-design.md](rung7-audits-and-design.md) — Rung 7 Fable + Astra 6.3 audit log (benchmark hardening, bitter-lesson audit, full-codebase bug audit, efficiency audit, and TEST pre-registration).
  12. [rung7-report.md](rung7-report.md) — Rung 7 (`v1.0`) final report: `Zeroberry-Belief v2`, Gen 9–12 `10L` scaling, self-play calibrated $\hat\tau(b)$, bitter-lesson all-legal PEG, and decisive `4,096`-pair held-out `TEST` victory over uncapped `bestbot-infer`.
  13. [apple-silicon-bench.md](apple-silicon-bench.md) — Apple M4 Mac Mini (16 GB) single-stream consumer latency benchmarks vs. `macondo-tf` and `bestbot-infer`, stage-by-stage profiling, PyTorch MPS tuning, and MLX evaluation.
  14. [future-improvements-audit.md](future-improvements-audit.md) — Post-`v1.0` joint Fable + Astra 6.3 strategic roadmap for Rung 8+ strength, belief, efficiency, and interpretability.
  15. [tau-modeling-audit.md](tau-modeling-audit.md) — Joint Fable + Astra 6.3 audit of empirical-Bayes $\tau(b)$ calibration (floor, weighting, WP-vs-spread unit mismatch, shared rollout bias) and revisit protocol.
  16. [rung8-report.md](rung8-report.md) — Rung 8 final report: board-cached `ZeroBerryCachedVLeaf-10L`, decoupled `4L160` rollout selection, `R8-Champ-Z4a` (`51.57% ± 0.81%, +3.78σ` on `8,192` held-out `TEST` games at `~20–22 s` Apple M4 compute), consumer Pareto frontier, and paired CV `inferbudget=1000` study.
  17. [rung9-report.md](rung9-report.md) — Rung 9 final report: non-circular terminal+EG search-error decomposition (`3,392` positions across Bank v1/v2/v3 + Kill-Gates A/B/C), neutral `CachedVLeaf-10L` ablation (`V001-opp1`), and 1-move counterfactual belief information-theoretic ceiling.

---

## Durable Lessons & Dead Ends (Do Not Repeat)

1. **Pre-move trunk scaling saturates; post-move after-state scales cleanly.** Scaling `ZeroBerryQNet` from `1.78M` (`4L d=192`) to `4.30M` (`6L d=256`) was flat (`54.93%` vs `55.07%`), because a pre-move trunk must infer exact post-move cross-checks from pre-move tokens. Post-move `Zeroberry-AS` scaled cleanly from `4L192 → 6L256 → 10L256` (`58.27%` single-pass vs HastyBot).
2. **Online `argmax` CRN needs sufficient `R` per candidate** (successive halving avoids winner's curse).
3. **Never hand-pick search shrinkage scalars.** Hand-picked `eff_tau_s2 = 0.02` on `bag 3..7` was `4.3×` too tight (causing an `80%` static prior weight); measuring unbiased split-half $\hat\tau(b)$ directly from self-play gave `[0.0098, 0.0176, 0.0341, 0.0861]`.
4. **Always pair each belief network with its exact training observer (`--belief-observer-q`)** and sample without replacement from uniform-weight pools (`1024` samples). Self-play top-24 rerankers (`Belief v3`) looked `+1.51` bits better offline yet dipped `-3.39 ± 3.97 pts` (`z = -1.67`, `50.00%` WR) in H2H-3a — hypothesized to reflect overconfident exclusion under opponent-policy mismatch (see [future-improvements-audit.md](future-improvements-audit.md)).
5. **Outcome-only fine-tuning of a CRN-distilled `AS` trunk hurts search.** Pure outcome fine-tuning (`V_leaf` v1) improved oracle-rack VAL WDL CE by `-0.023` nats (`0.42236 → 0.39901`) but drifted the trunk away from `R=48` CRN leave sharpness (`50.24% ± 2.16% / -0.52` H2H). Any future `opp_rack`-aware leaf should freeze the CRN trunk with a zero-init logit residual.
