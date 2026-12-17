# TODO

Living queue for `zeroberry`. Keep this file short (<100 lines); full chronological history lives in [notes/README.md](notes/README.md) and [runs/index.jsonl](runs/index.jsonl).

## Completed Milestones (Rung 0 – Rung 7 / `v1.0`)

- [x] **Rung 0 (C Core & Harness):** Zero-copy `libmagpie_rl.so` over MAGPIE `b94dae9` (`26.5k g/s`), CSR moves, disjoint `TEST`/`VAL`/`TRAIN` seeds, Greedy baseline `33.20% (-41.32)` on `TEST_SEED=42` ([notes/rung0-report.md](notes/rung0-report.md)).
- [x] **Rung 1 (Outcome-Only Self-Play):** `1.78M` `ZeroBerryQNet` + EMA + FastAPI/Plotly `:8000` dashboard → `47.86% ± 0.56% (-6.26)` vs HastyBot on `TEST_SEED=42` ([notes/rung1-brief.md](notes/rung1-brief.md)).
- [x] **Rung 2 & 2b (Spatial Aux & Concept Probes):** 4 spatial aux heads + emergence probes (`KLV2 R²=0.843`) + disagreement mining → `49.40% ± 0.56% (-1.34)` on `TEST_SEED=42` ([notes/beating-hastybot-log.md](notes/beating-hastybot-log.md)).
- [x] **Rung 3 (Zero-Prior CRN Distillation — Beating HastyBot):** C-backed 2-ply/4-ply CRN teacher + multi-move distillation → **`53.16% ± 0.57% (+6.56)`** (`+10.9σ`, `69.88%` vs Greedy) on `TEST_SEED=42` ([notes/h100-scaling-readiness.md](notes/h100-scaling-readiness.md)).
- [x] **Rung 4 (8×H100 Sprint: `Zeroberry-AS` + Flywheel):** Gen 3–5 (`6.0M` CRN states), `--sq-tile-interaction`, post-move `Zeroberry-AS`, AS→Q distillation → `TEST_SEED=42` `Zeroberry-Q` **`55.43% (+10.05)`**, `Zeroberry-AS` **`57.16% (+11.35)`** ([notes/h100-sprint-report.md](notes/h100-sprint-report.md)).
- [x] **Rung 5 (External Engines, Exact `bag==0`/`bag==1` & GPU CRN Search):** Macondo `v1.0.2` H2H harness + `TCP_NODELAY` KServe v2 server; `4M` exact-EG outcomes + Gen-6 `K=12` CRN; pure-rules `bag==0` & `bag==1` solvers → `TEST_SEED=42` beats `macondo-tf` **`51.46%`** zero-search / **`54.02%`** search and matches uncapped `BestBot` (`50.54% ± 2.41%`, 1,024g) ([notes/rung5-report.md](notes/rung5-report.md)).
- [x] **Rung 6 (AS-Leaf Flywheel, Scaling Study, Exact `bag==2` PEG v2 & `bestbot-infer` Parity):** Gen-7/8 AS-leaf CRN (`4.0M` states), exact `bag==2`, PEG v2 → `TEST_SEED=42` `AS7-M` **`57.60% (+11.35)`** vs HastyBot; **`52.01%`** zero-search / **`55.17%`** search vs `macondo-tf`; parity with uncapped `BestBot` (`50.22%`) and `bestbot-infer` (`49.98%` across 4,096g VAL+TEST) ([notes/rung6-report.md](notes/rung6-report.md)).
- [x] **Rung 7 (`v1.0` Release — Decisive Victory over Uncapped `bestbot-infer`):** Full report in [notes/rung7-report.md](notes/rung7-report.md).
  - [x] Gen 9–12 `10L` `playable_cs` `Zeroberry-AS` (`7.15M`) + `Zeroberry-Belief v2` (`M=4` DP mixture, decoupled `Q10-S` observer, without-replacement sampling) + Stage-3 `as_sym_de_ply2` disjoint leaf + self-play split-half calibrated $\hat\tau(b)$ + bitter-lesson all-legal `bag <= 7` PEG.
  - [x] Full Fable + Astra 6.3 benchmark, bug, bitter-lesson, and efficiency audits ([notes/rung7-audits-and-design.md](notes/rung7-audits-and-design.md)).
  - [x] Pre-registered held-out `TEST_SEED=42` (`pair_offset=20000`, `4,096p = 8,192g`, `trunc=0/68,486`): **`51.61% ± 0.83% (+3.78σ, p=0.000154), +1.65 ± 1.42 pts (+2.28σ)`** vs 100% truly uncapped `MacondoZig v1.0.2 bestbot-infer` (`2.4×` faster mean / `5.1×` faster p50).
  - [x] Held-out `TEST_SEED=42` single-pass: **`51.69% ± 0.83% (+3.98σ), +3.87 ± 1.46 pts`** vs `macondo-tf` (matched zero-EG, `4,000p`); **`58.27% ± 0.55% (+13.48)`** vs Classic `HastyBot` & **`73.37% (+52.72)`** vs `Greedy` (`10,000p`).
  - [x] Public `v1.0` release: GitHub renamed to `int3/zeroberry`, MIT `LICENSE` + GPL-3.0 `csrc/LICENSE`, all 6 checkpoints + manifest uploaded to Hugging Face `int3/zeroberry@v1.0` (`130.75 MB`), post-`v1.0` future improvements audit written to [notes/future-improvements-audit.md](notes/future-improvements-audit.md).

## Next — Rung 8+ / Parking Lot (see [notes/future-improvements-audit.md](notes/future-improvements-audit.md))

- [ ] Search-error decomposition + upgraded regret suite + isolated `none / v2 / v4` belief ablation.
- [ ] Search-policy distillation (`OnlineASSearch` → `AS`/`Q`) and frozen-trunk `V_leaf(after-state, my_rack, opp_rack)` v2.
- [ ] Population-trained `Belief v4` (diverse Zeroberry actors, latent opponent adaptation, soft likelihood floor).
- [ ] Compact student distillation + late-tail pruning + ONNX/WebGPU export for browser demo & native Apple Silicon M4 benchmarks.
- [ ] Longitudinal concept-emergence probes & counterfactual KLV2 disagreement study across Rung 1→7.
