# TODO

Living queue for `zeroberry`. Keep this file short (<100 lines); full chronological history lives in [notes/README.md](notes/README.md) and [runs/index.jsonl](runs/index.jsonl).

## Completed Milestones (Rung 0 – Rung 6)

- [x] **Rung 0 (C Core & Harness):** Zero-copy `libmagpie_rl.so` over MAGPIE `b94dae9` (`26.5k g/s`), CSR moves, disjoint `TEST`/`VAL`/`TRAIN` seeds, Greedy baseline `33.20% (-41.32)` on `TEST_SEED=42` ([notes/rung0-report.md](notes/rung0-report.md)).
- [x] **Rung 1 (Outcome-Only Self-Play):** `1.78M` `ZeroBerryQNet` + EMA + FastAPI/Plotly `:8000` dashboard → `47.86% ± 0.56% (-6.26)` vs HastyBot on `TEST_SEED=42` ([notes/rung1-brief.md](notes/rung1-brief.md)).
- [x] **Rung 2 & 2b (Spatial Aux & Concept Probes):** 4 spatial aux heads + emergence probes (`KLV2 R²=0.843`) + disagreement mining → `49.40% ± 0.56% (-1.34)` on `TEST_SEED=42` ([notes/beating-hastybot-log.md](notes/beating-hastybot-log.md)).
- [x] **Rung 3 (Zero-Prior CRN Distillation — Beating HastyBot):** C-backed 2-ply/4-ply CRN teacher + multi-move distillation → **`53.16% ± 0.57% (+6.56)`** (`+10.9σ`, `69.88%` vs Greedy) on `TEST_SEED=42` ([notes/h100-scaling-readiness.md](notes/h100-scaling-readiness.md)).
- [x] **Rung 4 (8×H100 Sprint: `ZeroBerry-AS` + Flywheel):** Gen 3–5 (`6.0M` CRN states), `--sq-tile-interaction`, post-move `ZeroBerry-AS`, AS→Q distillation → `TEST_SEED=42` `ZeroBerry-Q` **`55.43% (+10.05)`**, `ZeroBerry-AS` **`57.16% (+11.35)`** ([notes/h100-sprint-report.md](notes/h100-sprint-report.md)).
- [x] **Rung 5 (External Engines, Exact `bag==0`/`bag==1` & GPU CRN Search):** Macondo `v1.0.2` H2H harness + `TCP_NODELAY` KServe v2 server; `4M` exact-EG outcomes + Gen-6 `K=12` CRN; pure-rules `bag==0` & `bag==1` solvers → `TEST_SEED=42` beats `macondo-tf` **`51.46%`** zero-search / **`54.02%`** search and matches uncapped `BestBot` (`50.54% ± 2.41%`, 1,024g) ([notes/rung5-report.md](notes/rung5-report.md)).
- [x] **Rung 6 (AS-Leaf Flywheel, Scaling Study, Exact `bag==2` PEG v2 & `bestbot-infer` Parity):** Full report in [notes/rung6-report.md](notes/rung6-report.md).
  - [x] Remediated Astra reward-hacking audit (`b58b303`) + hidden-rack invariance tests (`64/64` CPU unit tests passing).
  - [x] Gen-7 & Gen-8 AS-leaf CRN flywheel (`4.0M` states, `K=16`) + `4.0M` fresh exact-EG outcomes → `TEST_SEED=42` `Q8-S` **`56.46% (+10.16)`**, single compact `AS7-M` **`57.60% (+11.35)`** vs HastyBot; `51.61% (+6.61)` single / `52.01% (+7.88)` `ens3+TTA` zero-search vs `macondo-tf`.
  - [x] Controlled parameter & depth scaling study (`1.78M/3.28M/4.45M` Q, `4.50M/7.14M` AS) confirming compact `6.28M` total (`12.5 MB` bf16) is optimal for single-model speed/strength and M4 Max portability.
  - [x] Implemented exact pure-rules `bag == 2` enumeration (`mrl_vec_fork_bag2_exact_csr` + `_solve_bag2_exact`) + unbiased 2-stage PEG v2 (`50.26% ± 0.49%` on `4,096`g `--peg-prefix-bag 7`), plus `ZeroPriorRackInferrer` (calibrated offline `-7.3%` S-Brier via `AS` top-12, falsified online `49.39%` vs uniform → kept OFF).
  - [x] Held-out `TEST_SEED=42` suite: **`55.17% ± 1.69% (+9.61, +5.99σ)`** vs `macondo-tf` (`2,000`g); **`50.22% ± 1.70%`** vs uncapped `BestBot` (`2,048`g, `4.3×` faster p50); **`49.73% ± 1.68%` TEST / `50.22% ± 1.65%` VAL / `49.98% ± 1.18% (+0.20 pts)` combined across `4,096` games** vs uncapped `bestbot-infer` (`inferbudget=200`, **`14.3×` faster p50**, zero rack inference!).
  - [x] Backed up all Rung 6 checkpoints to `dropbox:ZeroBerry/h100_checkpoints/`.

## Next — Rung 7 / Parking Lot

- [ ] Search-distilled self-play teacher (distilling `OnlineASSearch` 256-world + exact-EG PEG v2 targets to break the 2-ply CRN ceiling vs `bestbot-infer`).
- [ ] Learned behavioral opponent-action policy `P(a_opp | s, R_opp)` trained on search trajectories + large-`N` (`>= 512`) sequential SMC rack belief.
- [ ] Port compact `1.78M Q8-S + 4.50M AS7-M` (`12.5 MB` bf16) natively to an M4 Max MacBook Pro (MPS/CoreML) and benchmark head-to-head against 12-core `BestBot`.
- [ ] Re-run concept-emergence probes & disagreement mining on Rung 6 champions.
- [ ] Public interactive writeup & playable browser demo.
