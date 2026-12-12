# TODO

Living queue for `zeroberry`. Keep this file short (<100 lines); full chronological history lives in [notes/README.md](notes/README.md) and [runs/index.jsonl](runs/index.jsonl).

## Completed Milestones (Rung 0 – Rung 4)

- [x] **Rung 0 (C Core & Harness):** Zero-copy `libmagpie_rl.so` over MAGPIE `b94dae9` (`26.5k g/s`), CSR moves, disjoint `TEST`/`VAL`/`TRAIN` seeds, Greedy baseline `33.20% (-41.32)` on `TEST_SEED=42` ([notes/rung0-report.md](notes/rung0-report.md)).
- [x] **Rung 1 (Outcome-Only Self-Play):** `1.78M` `ZeroBerryQNet` + EMA + FastAPI/Plotly `:8000` dashboard → `47.86% ± 0.56% (-6.26)` vs HastyBot on `TEST_SEED=42` ([notes/rung1-brief.md](notes/rung1-brief.md)).
- [x] **Rung 2 & 2b (Spatial Aux & Concept Probes):** 4 spatial aux heads + emergence probes (`KLV2 R²=0.843`) + disagreement mining → `49.40% ± 0.56% (-1.34)` on `TEST_SEED=42` (`50.38%` Rung 2b VAL) ([notes/beating-hastybot-log.md](notes/beating-hastybot-log.md)).
- [x] **Rung 3 (Zero-Prior CRN Distillation — Beating HastyBot):** C-backed 2-ply/4-ply CRN teacher + multi-move distillation → **`53.16% ± 0.57% (+6.56)`** (`+10.9σ`, `69.88%` vs Greedy) on `TEST_SEED=42` ([notes/h100-scaling-readiness.md](notes/h100-scaling-readiness.md)).
- [x] **Rung 4 (8×H100 Sprint: `ZeroBerry-AS` + Flywheel):** 4.3× H100 CRN speedup, 8-arm teacher audit, Gen 3–5 (`6.0M` CRN states), `--sq-tile-interaction`, post-move `ZeroBerry-AS`, AS→Q distillation → `TEST_SEED=42` Track 1 `ZeroBerry-Q` **`55.43% ± 0.55% (+10.05)`** (`425 g/s`), Track 2 `ZeroBerry-AS` **`57.16% ± 0.55% (+11.35)`** (`113 g/s`) ([notes/h100-sprint-report.md](notes/h100-sprint-report.md)).

## Active — Rung 5 (Weekend 8×H100 Sprint: Beat `macondo-tf` & Macondo Sim Bots)

Full plan in [notes/roadmap.md](notes/roadmap.md).

- [x] Download Macondo `v1.0.2` (`macondo` + `macondo-zig`), `macondo-tf` / `macondo-tf-selfplay` ONNX weights, and `onnxruntime-gpu`.
- [x] Organize repo chronological log & roadmap ([notes/README.md](notes/README.md), [notes/roadmap.md](notes/roadmap.md), updated `BRIEF.md`/`TODO.md`/`README.md`).
- [x] Build local GPU Triton KServe v2 server (`scripts/serve_triton_onnx.py`) + paired-seed `macondo-zig` SIU match runner (`scripts/eval_vs_macondo.py`) and verify `macondo-tf` vs HastyBot parity (`58.79% ± 1.26%` on 2k VAL pairs).
- [x] Run baseline H2H benchmarks: `ZeroBerry-Q` tied `macondo-tf` (`49.90% / +2.93 pts`, `4.9 ms` vs `11.2 ms`), `ZeroBerry-AS` tied `macondo-tf-selfplay` (`49.56% / +1.68 pts`), `48.88% / +1.44 pts` vs `macondo-tf`, and beat uncapped 2-ply `macondo-sim2` (`50.90% / +2.57 pts` at `8.7 ms` vs `748 ms`).
- [ ] Wrap MAGPIE's exact pure-rules `bag == 0` solver (`third_party/MAGPIE/src/impl/endgame.c`) into `libmagpie_rl.so` + unit tests.
- [ ] Build online 2-stage adaptive CRN search wrapping `ZeroBerry-AS` + exact `bag == 0` solver and benchmark matched-budget H2H vs `macondo-tf` & Macondo sim bots.
- [ ] Land systems optimizations: pinned-memory C→GPU H2D, 8-GPU sharded eval, full-game `WORKERS_PER_GPU=4` validation, fixed-shape CUDA graphs for `ZeroBerry-AS`.
- [ ] Add draw-luck control variate + public move history + learned zero-prior opponent-rack belief `P(R_opp | H_t, x_t)`.
- [ ] Run Gen 6–8 self-play + deeper `ZeroBerry-AS` (`8L–12L d=256`) + AS→Q distillation on 8×H100, then held-out `TEST_SEED=42` final table + Dropbox sync.

## Parking Lot

- [ ] Re-run concept-emergence probes & disagreement mining on final Rung 4/5 champions.
- [ ] Distill best teacher net into quantized C NNUE inside MAGPIE's rollouts.
- [ ] Public Eric-Jang-style interactive writeup & playable browser demo.
