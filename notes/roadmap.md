# Rung 5 Weekend Roadmap — Beating `macondo-tf` & Macondo Sim Bots

**Date:** 2026-12-12  
**Hardware:** 8× NVIDIA H100 80GB HBM3, 224 Xeon 8480+ cores, 1.8 TiB RAM (ephemeral weekend rental — sync checkpoints to `dropbox:ZeroBerry` and push `runs/` to git continuously).  
**Starting Champions (strictly zero-prior, zero search, `TEST_SEED=42` 10k pairs vs Classic HastyBot):**
- Track 1 (`ZeroBerry-Q`, `1.78M` single-pass, `425 g/s`): **`55.43% ± 0.55%` (`+10.05 ± 0.95` pts)**
- Track 2 (`ZeroBerry-AS`, `4.50M` 2-stage top-12 reranker, `113 g/s`): **`57.16% ± 0.55%` (`+11.35 ± 0.95` pts)**

---

## Goal & Competitive Yardsticks (NWL23)

Beat **`macondo-tf`** and challenge/beat **Macondo's Monte Carlo sim bots** given a **fixed compute and/or wall-clock time budget**, while keeping ZeroBerry **100% zero-prior** (no KLV2 leaves, no static-equity candidate prefiltering, no hand-crafted strategy heuristics). **Single-pass inference is NOT a hard restriction** — we track both no-search neural strength and matched-budget search strength transparently.

| Reference Opponent (Macondo v1.0.2, NWL23) | Published vs HastyBot | Compute / Search Profile | Availability |
|---|---|---|---|
| `macondo-tf-selfplay` (`FAST_ML_BOT`, 8L×192, `3.7M`) | `57.07% ± 0.18%` | Top-50 KLV static equity → 1 NN pass (50 after-states) | Public ONNX (`domino14/macondo-value-nets`) |
| `macondo-tf` (`FAST_ML_BOT`, 12L×256, `9.6M`, 81M games) | `58.42% ± 0.18%` | Top-50 KLV static equity → 1 NN pass (50 after-states) | Public ONNX (`domino14/macondo-value-nets`) |
| `SIMMING_BOT` (`2-ply`, `fixedSimPlies=2`, `50` plays) | `58.62% ± 1.61%` | 2-ply MC sim (ties `macondo-tf` at `49.94% ± 0.78%` H2H) | Native `macondo-zig` binary |
| `SIMMING_BOT` (`5-ply`, `fixedSimPlies=5`, `100` plays) | `62.80% ± 1.58%` | 5-ply MC sim + KLV leaves + endgame leaves | Native `macondo-zig` binary |
| `SIMMING_INFER_BOT` (`go auto`, elite) | `>63%` | Bayesian rack inference + 5-ply sim + PEG + exact endgame | Native `macondo-zig` binary |
| `Scribblez` (`eigen7/Scribblez`) | Research repo (Phase 2/6) | No public pretrained weights; its baseline is Macondo BestBot | Reference design docs only |

---

## Phased Execution Plan

### Phase A — External Benchmark Harness & Baseline Ranking (COMPLETE — 2026-12-12)
1. **Installed Macondo `v1.0.2`** (`macondo` + `macondo-zig`) + `macondo-tf` / `macondo-tf-selfplay` ONNX weights in `artifacts/external/` + `onnxruntime-gpu` in `.venv`.
2. **Built local GPU KServe v2 server** ([../scripts/serve_triton_onnx.py](../scripts/serve_triton_onnx.py), with `TCP_NODELAY` fixing a 40ms delayed-ACK bottleneck → `11.1 ms` p50) + **paired-seed `macondo-zig` SIU bridge** ([../zeroberry/macondo_bridge.py](../zeroberry/macondo_bridge.py), [../scripts/eval_vs_macondo.py](../scripts/eval_vs_macondo.py), Opus spot-checked, 4 unit tests).
3. **Measured baseline H2H table (`VAL_SEED=100_000`, [../runs/h100-r5-macondo-baselines/notes.md](../runs/h100-r5-macondo-baselines/notes.md)):**
   - Calibration: `macondo-tf` vs Classic HastyBot = **`58.79% ± 1.26%` (`+10.62` pts)** (2,000 pairs; matches published `58.42%`).
   - `ZeroBerry-Q` (`1.78M`, `4.88 ms/mv`) vs `macondo-tf` (`9.6M`, `11.18 ms/mv`): **`49.90% ± 1.26%` (`+2.93 ± 2.14` pts, `+2.69σ` spread)** (2,000 pairs).
   - `ZeroBerry-AS` (`4.50M` K=12, `8.69 ms/mv`) vs `macondo-tf-selfplay` (`3.7M`): **`49.56% ± 1.17%` (`+1.68 ± 2.03` pts)** (2,000 pairs).
   - `ZeroBerry-AS` (`4.50M` K=12, `8.69 ms/mv`) vs `macondo-tf` (`9.6M`, `11.09 ms/mv`): **`48.88% ± 1.20%` (`+1.44 ± 2.08` pts)** (2,000 pairs).
   - `ZeroBerry-AS` (`8.69 ms/mv`) vs `macondo-sim2` (`c=15, 100ms`): **`54.40% ± 3.39%` (`+8.53` pts)**; vs **uncapped Stop99 `macondo-sim2` (`748 ms/mv` p50)**: **`50.90% ± 3.27%` (`+2.57` pts)**!
   - Key insight: Both ZeroBerry models outscored `macondo-tf` by `+1.4` to `+2.9` pts while sitting at `48.9–49.9%` WR because `rank_mode="hybrid"` maximizes spread for `bag > 21` (unlike `macondo-tf`'s pure win-probability ranking) and ZeroBerry has no `bag == 0` solver yet.

### Phase B — High-ROI Zero-Prior Search & Exact Endgame (Target: `>60–63%` vs HastyBot, beat `macondo-tf` & `2-ply`!)
1. **Wrap MAGPIE's exact pure-rules `bag == 0` solver** (`third_party/MAGPIE/src/impl/endgame.c`):
   - Expose `mrl_solve_endgame(...)` in `csrc/magpie_rl.c` + `zeroberry/env.py` + unit tests (100% pure game rules, zero prior).
   - Eliminates the `+4.11 pts/turn` `bag == 0` policy regret immediately at eval time *and* supplies exact terminal targets for `bag == 0` training rows.
2. **Online 2-Stage Adaptive CRN Search over `ZeroBerry-AS`:**
   - Use `ZeroBerry-Q` to propose top-`K` (`K=12–24`), `ZeroBerry-AS` to rank + prune to top-`M` (`M=4–8`), then run batched CRN rollouts with **`ZeroBerry-AS` leaf evaluation** (or fast `ZeroBerry-Q` rollouts + `ZeroBerry-AS` root/leaf value blend) and adaptive best-arm allocation (`R` scales cleanly to any ms/move budget!).
   - Benchmark matched-time H2H vs `macondo-tf`, `2-ply`, and `5-ply` Macondo sim!
3. **Optional pre-endgame (`bag == 1..7`) deeper rollout / exact enumeration:**
   - Our `Regret@K` audit showed `bag=1..10` costs `+5.11 pts/turn`. Enumerating small-bag deals (`bag <= 2..3`) or allocating deeper 4-ply + `endgame.c` leaf solves closes the largest remaining tactical gap.

### Phase C — Systems Optimizations (2×–8× Speedups for Weekend Iteration)
1. **Pinned host memory for C → GPU transfers (`~28%` of CRN wall time):** Replace pageable `malloc` staging (`non_blocking=True` is currently synchronous) with reusable pinned host tensors in `policy.py` & `afterstate.py`.
2. **Confirm `WORKERS_PER_GPU=4` on full-game CRN mix** (preliminary GPU-0 bench hit `100%` util, `520 W`, `48.8/80 GB` VRAM, ~25–40% faster than `WPG=2` → `~750–850 states/s` across 8×H100).
3. **8-GPU sharded evaluation (`scripts/eval_paired.py` / `eval_vs_macondo.py`):** 10,000 paired seeds in ~20–25s instead of ~3 min.
4. **Fixed-shape CUDA Graphs (`torch.compile(mode="reduce-overhead")`)** for `ZeroBerry-AS` fixed `[B*K, 225]` grids to minimize online search latency.

### Phase D — Algorithmic Upgrades & Gen 6–8 Self-Play on 8×H100 (Target: Beat `macondo-tf` *even without search*, beat `5-ply` & challenge `SIMMING_INFER_BOT` *with search*)
1. **Draw-luck correction control variate** (Astra §11 / Scribblez): subtract `alpha * (V_postdraw - E[V_postdraw | s, a])` from CRN rollout targets to slash the `22.4 pt` within-world diff std, yielding 2–3× cleaner value targets per rollout.
2. **Public 2–4 turn action history + learned zero-prior opponent-rack belief `P(R_opp | H_t, x_t)`:**
   - Add opponent's last-move board plane + recent public action summary to `ZeroBerry-AS` (still 100% zero-prior — pure observable game history!).
   - Train a lightweight zero-prior rack-belief head on self-play replay (true opponent leaves) and sample opponent racks from the learned belief during online CRN search (directly rivaling `SIMMING_INFER_BOT` without any KLV!).
3. **AS-Leaf CRN Data Gen + Larger `ZeroBerry-AS` (`8L–12L d=256`, `~6–9M` params) + Gen 6–8 Flywheel:**
   - Generate higher-quality `K=12–16` CRN targets with exact `bag==0` solves + draw-luck correction + stronger Gen-5+ policy.
   - Train deeper `ZeroBerry-AS` (proper warm-start / width-matched depth expansion, avoiding the from-scratch `8L384` pitfall) + `ZeroBerry-AS` → `ZeroBerry-Q` distillation.
4. **Final held-out `TEST_SEED=42` milestone table** (vs Classic HastyBot, `macondo-tf`, `2-ply`, `5-ply`, and `SIMMING_INFER_BOT` under matched time/compute budgets) + concept-emergence probes on final champions.
