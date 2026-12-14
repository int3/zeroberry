# ZeroBerry — Chronological Record & Notes Index

A single chronological map of everything completed in ZeroBerry, where each report lives, and what comes next. For the exact 1-line-per-run ledger of every training run, ablation, and evaluation, see [runs/index.jsonl](../runs/index.jsonl).

---

## Chronological Timeline

| Phase | Dates | Hardware | Starting → Ending Strength (`TEST_SEED=42`, 10k pairs vs Classic HastyBot) | Key Breakthroughs & Mechanism | Deep Dive |
|---|---|---|---|---|---|
| **Rung 0: C Core & Harness** | 2026-12-09 | DGX Spark (GB10) | Greedy baseline: `33.20% (-41.32 pts)` | Zero-copy C ABI (`libmagpie_rl.so`) over pinned MAGPIE `b94dae9` (`NWL23`); `26.5k games/s` pure C; CSR ragged move buffers; disjoint `TEST`/`VAL`/`TRAIN` seed locks; 100% zero-prior guardrails. | [rung0-report.md](rung0-report.md) |
| **Rung 1: Outcome-Only Self-Play** | 2026-12-09 – 12-10 | DGX Spark (GB10) | `33.20%` → **`47.86% ± 0.56% (-6.26 pts)`** (`64.33%` vs Greedy) | Encode-once `1.78M` Pre-LN Transformer `ZeroBerryQNet` + residual spread + `EMA(0.998)` over Gen 0→4 terminal WDL/spread replay. Plateaued ~2 pp below HastyBot due to noisy terminal coin-flip credit assignment. | [rung1-brief.md](rung1-brief.md) |
| **Rung 2 & 2b: Spatial Aux & Probes** | 2026-12-10 | DGX Spark (GB10) | `47.86%` → **`49.40% ± 0.56% (-1.34 pts)`** (Rung 2b VAL: `50.38% / -1.09`) | 4 per-square spatial auxiliary heads (`my_placed`, `opp_reply`, conditional on win) gave `+0.97 pp / +3.55 pts` strict A/B. Linear probes showed emergent KLV2 (`R²=0.843`) and bingo foresight without any priors. Disagreement mining exposed pre-endgame (`bag=1..5`) as #1 blind spot. | [beating-hastybot-log.md](beating-hastybot-log.md) |
| **Rung 3: Zero-Prior CRN Distillation** | 2026-12-10 – 12-11 | DGX Spark (GB10) | `49.40%` → **`53.16% ± 0.57% (+6.56 ± 0.97 pts)`** (`+10.9σ`, `69.88%` vs Greedy) | First decisive win over Classic HastyBot (strictly zero-prior, single pass). C-backed common-random-numbers (`mrl_vec_fork_crn_csr`) 2-ply/4-ply neural rollout teacher (`K=6, R=12`) + multi-move distillation (`Gen 1`: `52.64%`, `Gen 2`: `53.16%`, `leave-pres` VAL: `53.39%`). | [beating-hastybot-log.md](beating-hastybot-log.md), [h100-scaling-readiness.md](h100-scaling-readiness.md) |
| **Pre-H100 Strategic Audit** | 2026-12-11 | — | — | Independent Astra 6.3 review diagnosed why pre-move trunk scaling stalled (`Q` head has to infer post-move cross-checks & board geometry from pre-move tokens) and prioritized: (1) teacher/regret audit, (2) square-tile multiplicative interaction, (3) post-move after-state evaluator (`ZeroBerry-AS`), (4) exact `bag==0` solver, (5) public history + belief & draw-luck variance reduction. | [astra-6.3-audit.md](astra-6.3-audit.md) |
| **Rung 4: 8×H100 Sprint (`ZeroBerry-AS` + Flywheel)** | 2026-12-12 | 8× NVIDIA H100 80GB | Track 1 `ZeroBerry-Q`: **`55.43% ± 0.55% (+10.05)`** (`425 g/s`)<br>Track 2 `ZeroBerry-AS`: **`57.16% ± 0.55% (+11.35)`** (`113 g/s`) | 4.3× H100 CRN speedup + `WORKERS_PER_GPU=2` (`600 states/s`); 8-arm teacher audit (`K=4, R=64` hit `58.75% / +16.80` wrapping Gen 2); Gen 3–5 (`6.0M` CRN states); validated `--sq-tile-interaction` (`+3.8σ` H2H); built strictly zero-prior post-move **`ZeroBerry-AS`** (`6L d=256`, `4.50M`, scales `+1.15 pp` where pre-move `4.30M` was flat) + noiseless AS→Q distillation flywheel (`+2.27 pp` single-pass jump, `+10.1σ` H2H vs Spark Gen 2). | [h100-sprint-report.md](h100-sprint-report.md), [../H100_RUNBOOK.md](../H100_RUNBOOK.md) |
| **Rung 5: External Engines, Pure-Rules PEG & GPU CRN Search** | 2026-12-12 – 12-13 | 8× NVIDIA H100 80GB | **vs `macondo-tf` (`TEST_SEED=42`):**<br>Tier 0b (zero midgame search, `16.5ms`): **`51.46% ± 0.86% (+4.80)`** (`+3.32σ`, 8k g)<br>Tier 2 Arm 4 (`336ms` 1w p50): **`54.02% ± 1.72% (+6.78)`** (`+4.59σ`, 2k g)<br>**vs Uncapped `BestBot` (`1c`, `TEST_SEED=42`, 512p = 1,024g):** **`50.54% ± 2.41%`** *(parity; `51.07%` VAL 512g; `11.5×` faster p50 / `6.8×` faster mean same-run)* | Macondo `v1.0.2` H2H harness + `TCP_NODELAY` KServe v2 server; `4M` exact-EG real-outcome calibration (`ZeroBerry-Q` `55.92%` TEST vs Hasty); Gen-6 `2M × K=12` WP-CRN + phase-weighted replay; pure-rules `bag==0` hybrid solver + exact `bag==1` hypergeometric PEG (`mrl_vec_fork_bag1_exact_csr`); 8-arm search ablation finding high-`R` 2-ply CRN (`q_ply2`, 256 worlds) beat 4-ply (`57.90%` VAL / `54.02%` TEST vs `macondo-tf`). | [rung5-report.md](rung5-report.md), [r5-advisor-synthesis.md](r5-advisor-synthesis.md) |
| **Rung 6: AS-Leaf Flywheel, Scaling Study, Exact `bag==2` PEG & `bestbot-infer` Parity** | 2026-12-13 – 12-14 | 8× NVIDIA H100 80GB | **vs Classic HastyBot (`TEST_SEED=42`, 10k p):** `Q8-S` (`1.78M`) **`56.46% (+10.16)`**, `AS7-M` (`4.50M`) **`57.60% (+11.35)`**<br>**vs `macondo-tf` (`TEST_SEED=42`):** Tier 0b single `AS7-M` **`51.61% (+6.61, +8.85σ)`** (`14.5ms`); `ens3+TTA` **`52.01% (+7.88, +10.62σ)`**; Rung 6 Search **`55.17% ± 1.69% (+9.61, +5.99σ)`**<br>**vs Uncapped `BestBot` (`TEST_SEED=42`, 2k g):** **`50.22% ± 1.70%`** (`4.3×` faster p50)<br>**vs Uncapped `bestbot-infer` (`VAL+TEST`, 4,096g):** **`49.98% ± 1.18%, +0.20 ± 2.03 pts`** *(parity, `14.3×` faster p50, zero rack infer!)* | Gen-7/8 AS-leaf CRN (`4.0M` states) + `4.0M` fresh exact-EG outcomes; controlled scaling study proving compact `1.78M Q + 4.50M AS` is optimal vs `3.28M 8L` / `4.45M 6L` / `7.14M 10L`; Astra audit fixes + hidden-rack invariance tests (`64/64`); exact `bag==2` enumeration (`mrl_vec_fork_bag2_exact_csr`) + unbiased 2-stage PEG v2 (`+0.26 pp` on `4,096`g); zero-prior rack inference calibrated offline (`AS` top-12 `-7.2%` S-Brier) and falsified online (`49.39%` vs uniform); phase X-ray & 9 controlled search ablations. | [rung6-report.md](rung6-report.md) |

---

## Repository Documentation Map

- **[../README.md](../README.md)** — Project overview, headline `TEST_SEED=42` results table, layout, and quickstart.
- **[../AGENTS.md](../AGENTS.md)** — Operating rules, disjoint seed discipline, zero-prior invariants, and model-advisor workflow.
- **[../BRIEF.md](../BRIEF.md)** — Active current-phase brief (Rung 5 Weekend Sprint).
- **[../TODO.md](../TODO.md)** — Short living task checklist (<100 lines).
- **[../runs/index.jsonl](../runs/index.jsonl)** — Canonical append-only ledger of all training/eval runs (with per-run `config.yaml`, `metrics.jsonl`, `eval.json`, `notes.md` in `runs/<run_id>/`).
- **[roadmap.md](roadmap.md)** — Detailed Rung 5 Weekend Plan (external benchmarks, search, systems, algorithmic upgrades).
- **Historical reports (chronological):**
  1. [rung0-report.md](rung0-report.md) — Rung 0 C ABI, tensor layouts, and pure-C throughput benchmarks.
  2. [rung1-brief.md](rung1-brief.md) — Archived Rung 1 overnight build & training brief.
  3. [beating-hastybot-log.md](beating-hastybot-log.md) — Rung 2 → Rung 3 experimental log on DGX Spark.
  4. [h100-scaling-readiness.md](h100-scaling-readiness.md) — Phase-2 Spark de-risking report prior to renting 8×H100.
  5. [astra-6.3-audit.md](astra-6.3-audit.md) — Pre-H100 external architecture & RL audit by Astra 6.3.
  6. [../H100_RUNBOOK.md](../H100_RUNBOOK.md) — Completed Rung 4 8×H100 sprint runbook.
  7. [h100-sprint-report.md](h100-sprint-report.md) — Rung 4 8×H100 sprint report & held-out `TEST_SEED=42` results.
  8. [r5-advisor-synthesis.md](r5-advisor-synthesis.md) — Joint Fable + Astra 6.3 strategic synthesis for Rung 5.
  9. [rung5-report.md](rung5-report.md) — Rung 5 final report: held-out `TEST_SEED=42` Pareto curves vs `macondo-tf` & uncapped `BestBot`, 8-arm search ablation, and `bag==0` oracle decomposition.
  10. [rung6-report.md](rung6-report.md) — Rung 6 final report: Gen-7/8 AS-leaf flywheel, controlled parameter/depth scaling study, exact `bag==2` + PEG v2, Bayesian rack-inference calibration & falsification, and held-out `TEST_SEED=42` parity with uncapped `Macondo v1.0.2 bestbot-infer`.

---

## Durable Lessons & Dead Ends (Do Not Repeat)

1. **Pre-move trunk scaling saturates; post-move after-state scales cleanly.** Scaling `ZeroBerryQNet` from `1.78M` (`4L d=192`) to `4.30M` (`6L d=256`) was flat (`54.93%` vs `55.07%`, H2H `50.27%`), because a pre-move trunk cannot compute exact post-move cross-checks for every candidate move. Giving the network the exact deterministic post-move board/cross-checks (`ZeroBerry-AS`) unlocked `+1.15 pp / +2.77 pts` from `4L192 → 6L256` and reached `57.16%` with zero search.
2. **Online `argmax` CRN needs sufficient `R` per candidate.** `K=16, R=8` collapsed to `47.66% (-9.70)` vs HastyBot due to winner's curse (`diff_SE ≈ 8.1 pts` vs `22.4 pt` within-world diff std). Always allocate rollouts adaptively (screen wide, focus `R=32–64+` on top contenders).
3. **Training data freshness & warm-starting matter for large AS models.** Training `8L d=384` (`12.85M`) `ZeroBerry-AS` from scratch for 5 epochs on mixed Gen 3+Gen 4 data underperformed (`55.30%`) compared to warm-started `6L d=256` (`56.87%` / `57.12%`).
4. **Transpose TTA at eval time was flat on `ZeroBerry-AS`** (`56.29% / +9.86` vs `56.06% / +10.09` at 2× cost) — spend inference compute on search or more candidates instead.
5. **Move-perimeter pooling on pre-move `Q`** gave `+0.26 pts` at `1.85×` slower inference — superseded by `--sq-tile-interaction` (`+3.8σ` WR H2H at `+0.3%` params) and `ZeroBerry-AS`.
