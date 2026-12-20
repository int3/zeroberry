# TODO

Living queue for `zeroberry`. Keep this file short (<100 lines); full chronological history lives in [notes/README.md](notes/README.md) and [runs/index.jsonl](runs/index.jsonl).

## Completed Milestones (Rung 0 – Rung 8)

- [x] **Rung 0 (C Core & Harness):** Zero-copy `libmagpie_rl.so` over MAGPIE `b94dae9` (`26.5k g/s`), CSR moves, disjoint `TEST`/`VAL`/`TRAIN` seeds, Greedy baseline `33.20% (-41.32)` on `TEST_SEED=42` ([notes/rung0-report.md](notes/rung0-report.md)).
- [x] **Rung 1 (Outcome-Only Self-Play):** `1.78M` `ZeroBerryQNet` + EMA + FastAPI/Plotly `:8000` dashboard → `47.86% ± 0.56% (-6.26)` vs HastyBot on `TEST_SEED=42` ([notes/rung1-brief.md](notes/rung1-brief.md)).
- [x] **Rung 2 & 2b (Spatial Aux & Concept Probes):** 4 spatial aux heads + emergence probes (`KLV2 R²=0.843`) + disagreement mining → `49.40% ± 0.56% (-1.34)` on `TEST_SEED=42` ([notes/beating-hastybot-log.md](notes/beating-hastybot-log.md)).
- [x] **Rung 3 (Zero-Prior CRN Distillation — Beating HastyBot):** C-backed 2-ply/4-ply CRN teacher + multi-move distillation → **`53.16% ± 0.57% (+6.56)`** (`+10.9σ`, `69.88%` vs Greedy) on `TEST_SEED=42` ([notes/h100-scaling-readiness.md](notes/h100-scaling-readiness.md)).
- [x] **Rung 4 (8×H100 Sprint: `Zeroberry-AS` + Flywheel):** Gen 3–5 (`6.0M` CRN states), `--sq-tile-interaction`, post-move `Zeroberry-AS`, AS→Q distillation → `TEST_SEED=42` `Zeroberry-Q` **`55.43% (+10.05)`**, `Zeroberry-AS` **`57.16% (+11.35)`** ([notes/h100-sprint-report.md](notes/h100-sprint-report.md)).
- [x] **Rung 5 (External Engines, Exact `bag==0`/`bag==1` & GPU CRN Search):** Macondo `v1.0.2` H2H harness + `TCP_NODELAY` KServe v2 server; `4M` exact-EG outcomes + Gen-6 `K=12` CRN; pure-rules `bag==0` & `bag==1` solvers → `TEST_SEED=42` beats `macondo-tf` **`51.46%`** zero-search / **`54.02%`** search and matches uncapped `BestBot` (`50.54% ± 2.41%`, 1,024g) ([notes/rung5-report.md](notes/rung5-report.md)).
- [x] **Rung 6 (AS-Leaf Flywheel, Scaling Study, Exact `bag==2` PEG v2 & `bestbot-infer` Parity):** Gen-7/8 AS-leaf CRN (`4.0M` states), exact `bag==2`, PEG v2 → `TEST_SEED=42` `AS7-M` **`57.60% (+11.35)`** vs HastyBot; **`52.01%`** zero-search / **`55.17%`** search vs `macondo-tf`; parity with uncapped `BestBot` (`50.22%`) and `bestbot-infer` (`49.98%` across 4,096g VAL+TEST) ([notes/rung6-report.md](notes/rung6-report.md)).
- [x] **Rung 7 (`v1.0` Release — Decisive Victory over Uncapped `bestbot-infer`):** Pre-registered `TEST` (`offset 20000`, `4,096p = 8,192g`, `trunc=0`): **`51.61% ± 0.83% (+3.78σ, p=0.000154), +1.65 ± 1.42 pts`** vs uncapped `bestbot-infer`; single-pass `51.69%` vs `macondo-tf`, `58.27%` vs HastyBot; public MIT/GPL-3.0 release on `int3/zeroberry` (GitHub + HF) ([notes/rung7-report.md](notes/rung7-report.md)).
- [x] **Rung 8 (Consumer-Hardware Efficiency — `< 30 s` Modelled Apple M4 Compute):** Full report in [notes/rung8-report.md](notes/rung8-report.md).
  - [x] Built board-cached Stage-1 `ZeroBerryCachedVLeaf-10L` (`3.5 MB`) + decoupled `rollout_as_policy` (`4L160`, `5.2 MB`) + `adaptive_halve_z=2.0`, cutting conservative modelled Apple M4 latency **`3.1×` mean (`69.6 s → 22.2 s`) / `4.5×` p50 (`89.7 s → 19.8 s`)**.
  - [x] Pre-registered held-out `TEST_SEED=42` (`offset 35000`, `4,096p = 8,192g`, `trunc=0/68,453`): **`R8-Champ-Z4a`** scored **`51.57% ± 0.81% (+3.78σ, p=0.000158, +10.9 Elo), +1.66 ± 1.42 pts (+2.30σ)`** vs uncapped `bestbot-infer` (`-0.04 ± 1.17 pp` unpaired vs `v1.0`).
  - [x] `512p` (`1,024g`) paired CV check vs `bestbot-infer (inferbudget=1000)` (`trunc=0`): raw `52.34% ± 2.22%`, paired `Δ = -0.73% ± 1.85%`, unbiased CV `50.84% ± 1.91%`.
  - [x] Distilled compact single-pass Pareto tier (`4L160+6L192+TTA` `50.02% / +2.75 pts` vs `macondo-tf` at `~40 ms` M4); falsified `Z2_astra`, `Belief v4`, and unfloored `tau_curve`; fixed `bag==2` FP cancellation crash (`ae34fb9`); documented $\tau(b)$ audit ([notes/tau-modeling-audit.md](notes/tau-modeling-audit.md)).

## Next — Rung 9 Queue

- [ ] **Native Apple M4 Verification:** Measure `R8-Champ-Z4a` natively on M4 Mac Mini (8–32 games) to confirm real silicon latency vs. `22.2 s / 19.8 s` model; upload `+8.7 MB` `R8-Champ-Z4a` auxiliary weights (`v1.1` / fast-search preset) if verified.
- [ ] **Rung 9A — Belief-Aware EB Shrinkage Anchor (`CachedVLeaf-10L`):** Implement residual anchor $\mu_b = \mu_{\text{AS}} + \mathbb{E}_b[V_{\text{leaf}}] - \mathbb{E}_u[V_{\text{leaf}}]$ + Belief-ON split-half $\tau(b)$ calibration + VAL screen vs. `bestbot-infer`.
- [ ] **Rung 9B — Raw Public-History Probe & `Belief v2 @ scale=0.92`:** Held-out feature probe for Instant-mode root `AS` (raw public history vs. Belief marginals) + isolated `Belief v2 @ scale=0.92` ablation.
- [ ] **Formal `bestbot-infer (inferbudget=1000)` Milestone:** Push Rung 9 champion to decisive `> 50%` held-out `TEST` win against `inferbudget=1000` (with `infertime=600s`, `trunc=0`).
- [ ] **$\tau(b)$ Modeling Revisit & Concept-Emergence Study:** Execute [notes/tau-modeling-audit.md](notes/tau-modeling-audit.md) CV protocol and longitudinal Rung 1→8 concept-emergence probes.
