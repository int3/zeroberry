# TODO

Living queue for `zeroberry`. Keep this file short (<100 lines); full chronological history lives in [notes/README.md](notes/README.md) and [runs/index.jsonl](runs/index.jsonl).

## Completed Milestones (Rung 0 – Rung 4)

- [x] **Rung 0 (C Core & Harness):** Zero-copy `libmagpie_rl.so` over MAGPIE `b94dae9` (`26.5k g/s`), CSR moves, disjoint `TEST`/`VAL`/`TRAIN` seeds, Greedy baseline `33.20% (-41.32)` on `TEST_SEED=42` ([notes/rung0-report.md](notes/rung0-report.md)).
- [x] **Rung 1 (Outcome-Only Self-Play):** `1.78M` `ZeroBerryQNet` + EMA + FastAPI/Plotly `:8000` dashboard → `47.86% ± 0.56% (-6.26)` vs HastyBot on `TEST_SEED=42` ([notes/rung1-brief.md](notes/rung1-brief.md)).
- [x] **Rung 2 & 2b (Spatial Aux & Concept Probes):** 4 spatial aux heads + emergence probes (`KLV2 R²=0.843`) + disagreement mining → `49.40% ± 0.56% (-1.34)` on `TEST_SEED=42` (`50.38%` Rung 2b VAL) ([notes/beating-hastybot-log.md](notes/beating-hastybot-log.md)).
- [x] **Rung 3 (Zero-Prior CRN Distillation — Beating HastyBot):** C-backed 2-ply/4-ply CRN teacher + multi-move distillation → **`53.16% ± 0.57% (+6.56)`** (`+10.9σ`, `69.88%` vs Greedy) on `TEST_SEED=42` ([notes/h100-scaling-readiness.md](notes/h100-scaling-readiness.md)).
- [x] **Rung 4 (8×H100 Sprint: `ZeroBerry-AS` + Flywheel):** 4.3× H100 CRN speedup, 8-arm teacher audit, Gen 3–5 (`6.0M` CRN states), `--sq-tile-interaction`, post-move `ZeroBerry-AS`, AS→Q distillation → `TEST_SEED=42` Track 1 `ZeroBerry-Q` **`55.43% ± 0.55% (+10.05)`** (`425 g/s`), Track 2 `ZeroBerry-AS` **`57.16% ± 0.55% (+11.35)`** (`113 g/s`) ([notes/h100-sprint-report.md](notes/h100-sprint-report.md)).

## Completed — Rung 5 (Weekend 8×H100 Sprint: External Engines, PEG & GPU CRN Search)

Full report in [notes/rung5-report.md](notes/rung5-report.md).

- [x] Download Macondo `v1.0.2` (`macondo` + `macondo-zig`), `macondo-tf` / `macondo-tf-selfplay` ONNX weights, and `onnxruntime-gpu`.
- [x] Organize repo chronological log & roadmap ([notes/README.md](notes/README.md), [notes/roadmap.md](notes/roadmap.md), updated `BRIEF.md`/`TODO.md`/`README.md`).
- [x] Build local GPU Triton KServe v2 server (`scripts/serve_triton_onnx.py` w/ `TCP_NODELAY`) + paired-seed `macondo-zig` SIU match runner (`scripts/eval_vs_macondo.py`) and verify `macondo-tf` parity (`58.79% ± 1.26%` vs Hasty).
- [x] Wrap MAGPIE's exact pure-rules `bag == 0` solver (`mrl_vec_solve_endgame`) + exact pure-rules `bag == 1` hypergeometric PEG (`mrl_vec_fork_bag1_exact_csr`) into `libmagpie_rl.so` + unit tests (`54/54` passing).
- [x] Generate `4.0M` exact-EG real-outcome games + `2.0M × K=12` Gen-6 WP-CRN states (`WPG=4`), train outcome-calibrated `ZeroBerry-Q` (`55.92%` TEST vs Hasty) and phase-weighted Gen-6 `ZeroBerry-AS` (`51.46% ± 0.86% (+3.32σ)` zero midgame search vs `macondo-tf` on `TEST_SEED=42`).
- [x] Build online GPU CRN search (`zeroberry/search.py`), run 8-arm matched-seed ablation (Arm 4 `q_ply2 M=10, 64→192` + hybrid `bag==0` + exact `bag==1` PEG hit `57.90%` VAL / `54.02% (+4.59σ)` TEST vs `macondo-tf`), and match uncapped `BestBot` (`threads=1`) at parity (`50.54% ± 2.41%` on 1,024 `TEST_SEED=42` games; `51.07%` on 512 VAL games; `11.5×` faster p50 / `6.8×` faster mean in the same 64-worker run).
- [x] Run retrospective 48-game `bag == 0` oracle decomposition (`0` WDL flips), Opus audit, Dropbox backup (`scripts/sync_dropbox.sh`), and `runs/index.jsonl` ledger update.

## Next — Rung 6 / Parking Lot

- [ ] Learned zero-prior opponent-rack belief `P(R_opp | H_t, x_t)` for history-conditioned CRN resampling (to push past `55%+` vs uncapped `BestBot`).
- [ ] Exact pure-rules `bag == 2` enumeration (`<= 36` unordered tile pairs) to close the remaining `-1.58 pt` PEG entry deficit.
- [ ] Benchmark backed-up Rung 5 checkpoints natively on an M4 Max MacBook Pro (MPS/CoreML) head-to-head against 12-core `BestBot`.
- [ ] Re-run concept-emergence probes & disagreement mining on final Rung 5 champions.
- [ ] Public interactive writeup & playable browser demo.
