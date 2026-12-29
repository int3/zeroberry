# Zeroberry (`v1.0` – `v1.6` + Pure MIT Blood Engine) — Apple Silicon (M4 Mac Mini, 16 GB) Benchmark & Profiling Report

**Date:** 2026-12-17 *(updated 2026-12-20: Rung 8/`v1.1` MPS; 2026-12-21: hybrid ANE+MPS + pipelined `Q`; 2026-12-23: `v1.2`, Rung 13 `late_eg_retry`, and Gate G0 strip-mixer; 2026-12-27: `v1.5` + MIT Blood ARM64 solver + fused Metal shaders + CoreML batch/sparse `Q=35` + ensemble pipelining; 2026-12-28: `v1.6` `EG0Net` Metal/CoreML ANE acceleration + 100% MIT Blood Scrabble engine replacing MAGPIE)*  
**Hardware:** Apple M4 Mac Mini (`$599` base model) — 10-core CPU (4P + 6E), 10-core GPU, 16-core Neural Engine, 16 GB unified memory  
**Software:** macOS ARM64, Blood native ARM64 (`--opt 3 --lto full`, `build/libblood_endgame.dylib`), Apple Clang 21 (`build/libcoreml_ane.dylib`), Python 3.13.5, PyTorch 2.16.0 (MPS), CoreMLTools 9.0 (`MLProgram` FP16 on ANE), ONNX Runtime 1.32.0 (CoreML MLProgram + CPU), `MacondoZig v1.0.2` (native ARM64, `NWL23.kwg`, `NWL23.wmp`, `NWL23.klv2`)  
**Raw JSONs:** `runs/m4-mini-bench/`

---

## 1. Executive Summary

To replace the 8×H100-vs-1-CPU-thread latency comparison in `README.md` with honest same-machine consumer hardware numbers, we ported Zeroberry `v1.0` cleanly to Apple Silicon (macOS `libmagpie_rl.dylib` + PyTorch MPS), verified tight numerical parity and top-1 move agreement against CPU FP32 (including a 1,000-position NaN/Inf stress test), profiled where wall-clock time goes on the M4 Mini, applied high-ROI MPS fixes, evaluated MLX, and measured uncontended single-stream (`--workers 1`) latency head-to-head against `macondo-tf` and `bestbot-infer` from `Macondo v1.0.2`:

1. **Single-Pass Neural (`Q + AS ens3 + TTA`, zero search; `51.69%` WR over `macondo-tf` on `8,000` held-out games):** Runs at **`220.6 ms` mean / `218.2 ms` p50** on M4 MPS — **7% faster mean / 18% faster median** than `macondo-tf` on the exact same M4 Mini even when `macondo-tf` uses Apple CoreML MLProgram (`236.4 ms` mean / `265.0 ms` p50; verified identical game spreads vs CPU across all 16 shared pairs = 32 games), and **`2.15×` faster mean / `2.47×` faster median** than `macondo-tf` on CPU (`473.3 ms` / `539.0 ms`). Single-Pass Primary (`Q + AS-a + TTA`, `58.27%` vs HastyBot) runs at **`76.1 ms` mean / `74.6 ms` p50**.
2. **Full `v1.0` Search + Belief (`51.61%` WR over uncapped `bestbot-infer` on `8,192` held-out games):** Heavily GPU-bound (**96.4%** of wall time in `ZeroBerry-AS` + `ZeroBerry-Q` neural forward, an estimated ~200 TFLOPs per searched midgame move from ~46k `ZeroBerry-AS` evals × ~4.0 GFLOPs + `ZeroBerry-Q` evals). On the base M4's 10-core GPU, Full `v1.0` takes **`65.5 s` mean / `87.3 s` p50** (`2` pairs / `45` moves) vs. `MacondoZig v1.0.2 bestbot-infer` (`trunc=0`) at **`10.67 s` / `9.68 s`** (1 thread), **`2.72 s` / `2.77 s`** (4 threads), and **`1.95 s` / `1.97 s`** (8 threads). *(Note: uncontended single-thread `bestbot-infer` runs `3.8×` faster on M4 than its `40.9 s` mean under 192-worker CPU contention on the H100 cluster, which drove the removed cluster-era latency ratio.)*
3. **Fast Consumer Search tier (`Q + AS-a`, no `ens3`/TTA, `R1=64 → R2=128`, `Belief v2`, exact `bag 0/1/2`; strength not validated):** Cuts M4 search latency to **`7.50 s` mean / `7.19 s` p50** at `--search-threads 4` (`4` pairs / `94` moves — ~8.7× faster mean / ~12× faster median across separate VAL slices).
4. **Key MPS Fixes & Why MLX Was Skipped:**
   - Defaulting `NeuralQPolicy.chunk_size = 16384` on MPS eliminated a **60×** Metal heap swap-thrashing cliff on blank-rack turns (`N > 200k` moves) vs. the shipped CUDA default (`262144`).
   - Defaulting `AfterStateRerankerPolicy.as_batch_size = 128` on MPS avoided a `+26%` per-item cache-spill cliff at `bs >= 192` (and eliminated the old `1024` unified-memory spike).
   - Pre-casting MPS FP16 trunks with `.half()` while keeping final heads in FP32 gave **`1.15×`** on `ZeroBerry-AS` and **`1.20×`** on `ZeroBerry-Q` over `torch.amp.autocast`, and tightened 24-turn `ZeroBerry-Q` parity (`2.06e-3 → 7.84e-4`). Combined with `as_batch_size=128`, this delivered a **`1.34×`** end-to-end speedup over our initial `as_batch_size=256` `autocast` baseline (`83.2 s → 62.1 s` mean on the profiled game).
   - **MLX (`0.32.5`, `mx.compile`, FP16) was evaluated and skipped:** PyTorch 2.16 MPS native FP16 (`1.445 ms/item` on `ZeroBerry-AS` at `bs=128`) is **`1.23×` faster than compiled MLX (`1.782 ms/item`)** and **`2.1×` faster** on `ZeroBerry-Q (B=1)`, so an MLX backend is not justified.

---

## 2. PyTorch MPS Numerical & Move Parity (Step 1)

All isolated checks compare against CPU FP32 across 24 real game turns (`VAL_SEED + 10..11`) using the frozen `v1.0` checkpoints (`artifacts/weights/v1.0/nwl23/`):

| Backend / Precision | `ZeroBerry-Q` (`max |Δprob|` / `|Δsp|` / top-1) | `ZeroBerry-AS` (`ens3+TTA, K=24`, `|Δwp|` / `|Δsp|` / top-1) | `ZeroBerry-Belief v2` (`|Δπ|` / `|Δf_keep|`) | Search + Belief top-1 match (22 pos) |
|---|---|---|---|---|
| **MPS FP32** | `1.67e-6` / `5.07e-7` / `24/24` (`3.89 ms`) | `1.79e-7` / `3.05e-7` / `24/24` (`279.9 ms`) | `1.91e-6` / `6.91e-6` (`3.78 ms`) | **`22/22` (`100%`)** |
| **MPS FP16 (default: native `.half()` Q/AS + FP32 heads; Belief FP32)** | **`7.84e-4` / `7.75e-4` / `24/24`** (`3.40 ms`) | **`2.26e-4` / `1.92e-4` / `24/24`** (`216.1 ms`) | `1.91e-6` / `6.91e-6` *(pinned FP32)* | **`21/22` (`95.5%`, 1 near-tie)** |
| MPS FP16 (`autocast` on Belief, tested & rejected) | — | — | `4.01e-3` / `6.88e-3` (`4.07 ms`) | — *(exceeds `2e-3` bar & slower)* |
| MPS BF16 (`autocast`, tested & rejected) | `1.69e-2` / `6.60e-3` / `24/24` (`3.99 ms`) | `1.94e-3` / `1.40e-3` / `24/24` (`250.4 ms`) | `3.03e-2` / `6.95e-2` (`4.08 ms`) | — *(exceeds `2e-3` bar)* |

- **1,000-position NaN/Inf & parity stress test (native `.half()` Q + AS on MPS across 43 full games, 151 blank-rack turns, 118 `bag == 0` turns):**
  - `NaN/Inf` count: **`0 / 1,000`** for `ZeroBerry-Q` and **`0 / 1,000`** for `ZeroBerry-AS`.
  - 200-position CPU FP32 parity subset: `ZeroBerry-Q` **`199/200` (`99.5%`)** top-1 agreement (`max_d_prob = 3.02e-3`), `ZeroBerry-AS` **`199/200` (`99.5%`)** top-1 agreement (`max_d_wp = 2.02e-3`).
- **Precision policy:** `ZeroBerry-Q` and `ZeroBerry-AS` default to native FP16 trunk + FP32 output heads on MPS (`--amp-dtype fp32` remains available for `1e-6` parity). `ZeroBerry-Belief v2` (and its observer Q) stays pinned to FP32 on MPS because FP32 is both faster (`3.78 ms` vs `4.07 ms`) and 1,000× tighter (`6.9e-6` vs `6.9e-3`).
- **FP32 vs FP16 note:** FP16 is not required on Apple Silicon — MPS FP32 is already `4.6×` faster than 1-thread CPU FP32 (`98.8 ms` vs `458.1 ms` on Single-Pass Primary) and produced identical game outcomes and scores across all 48 games vs CPU FP32. Native FP16 adds `1.30×` end-to-end on Single-Pass Primary (`98.8 → 76.1 ms`) and `1.45×` on `ZeroBerry-AS` (`bs=256`), while halving activation memory.

---

## 3. Single-Stream Consumer Hardware Benchmarks (Step 2)

All runs below are uncontended single-stream (`--workers 1`) paired-seed evaluations on `VAL_SEED=100_000` with explicit `torch.mps.synchronize()` around timed Zeroberry turns.
- **Timing boundaries:** Zeroberry `agent_total` includes MAGPIE movegen + observation building + neural/search evaluation + `torch.mps.synchronize()`. Macondo latency includes `macondo-zig` movegen + evaluation (plus local loopback HTTP round-trip to `serve_triton_onnx.py` for `macondo-tf`).
- **Memory note:** On macOS unified memory, `ru_maxrss` reports host CPU RSS and omits private Metal GPU buffers (`torch.mps.driver_allocated_memory()` adds `~0.3–0.4 GB` in single-pass modes and `~2.3 GB` during search). All `bestbot-infer` runs verified `engine=MacondoZig/v1.0.2 leaves=NWL23 winpct=default lexicon=NWL23` and **`infer_movetime_trunc = 0`**.
- **Sample-size note:** Single-pass runs span 32–48 games (~400–580 moves); `bestbot-infer` `4t`/`8t` span 24 games (285 moves); `bestbot-infer` `1t` and Fast Consumer Search span 8 games (~94–97 moves); Full `v1.0` spans 4 games (45 moves, plus 12 moves in the standalone profile). Tail percentiles (`p95`) on 4–8 games carry higher sampling variance.

| Engine & Mode | Backend / Threads | Games (Pairs) | Mean / Move | p50 / Move | p95 / Move | Host Peak RSS* | Raw JSON |
|---|---|---:|---:|---:|---:|---:|---|
| **Zeroberry `v1.0` Single-Pass Primary** (`Q + AS-a + TTA`, zero search) | MPS FP16 (`4` C threads) | `48` (`24p`) | **`76.1 ms`** | **`74.6 ms`** | `82.4 ms` | `639 MB` | `singlepass_primary_mps_fp16_24p.json` |
| Zeroberry `v1.0` Single-Pass Primary (`Q + AS-a + TTA`) | MPS FP32 (`4` C threads) | `48` (`24p`) | `98.8 ms` | `97.4 ms` | `109.2 ms` | `637 MB` | `singlepass_primary_mps_fp32_24p.json` |
| Zeroberry `v1.0` Single-Pass Primary (`Q + AS-a + TTA`) | CPU FP32 (`1` BLAS thread) | `48` (`24p`) | `458.1 ms` | `457.5 ms` | `473.1 ms` | `2,083 MB` | `singlepass_primary_cpu_fp32_24p.json` |
| Zeroberry `v1.0` Single-Pass Primary (`Q + AS-a + TTA`) | CPU FP32 (`4` BLAS threads, 20-turn check) | `20` turns | `267.5 ms` | `271.8 ms` | `274.1 ms` | — | *(inline check)* |
| **Zeroberry `v1.0` Single-Pass Ensemble** (`Q + AS ens3 + TTA`, zero search) | MPS FP16 (`4` C threads) | `48` (`24p`) | **`220.6 ms`** | **`218.2 ms`** | `229.8 ms` | `705 MB` | `singlepass_ens3_vs_macondotf_coreml_24p.json` |
| `macondo-tf` (`9.6M`, zero EG; verified 16/16 pairs identical vs CPU) | ONNX CoreML (`MLProgram`, GPU+ANE) | `48` (`24p`) | `236.4 ms` | `265.0 ms` | `272.7 ms` | `167 MB`† | `singlepass_ens3_vs_macondotf_coreml_24p.json` |
| `macondo-tf` (`9.6M`, zero EG) | ONNX CPU (multi-thread) | `32` (`16p`) | `473.3 ms` | `539.0 ms` | `544.6 ms` | `167 MB`† | `singlepass_ens3_vs_macondotf_cpu_16p.json` |
| **Zeroberry Fast Consumer Search** *(strength not validated)* | MPS FP16, `--search-threads 1` | `8` (`4p`) | `9.51 s` | `7.44 s` | `22.30 s` | `3,059 MB` | `fast_search_st1_4p.json` |
| **Zeroberry Fast Consumer Search** *(strength not validated)* | MPS FP16, **`--search-threads 4`** | `8` (`4p`) | **`7.50 s`** | **`7.19 s`** | `16.34 s` | `3,202 MB` | `fast_search_st4_4p.json` |
| **Zeroberry Fast Consumer Search** *(strength not validated)* | MPS FP16, `--search-threads 8` | `8` (`4p`) | `7.25 s` | `7.18 s` | `15.50 s` | `3,409 MB` | `fast_search_st8_4p.json` |
| **Zeroberry `v1.0` Full Search + Belief** (`R=128→256→384`, `ens3+TTA`, `as_sym_de_ply2`) | MPS FP16, **`--search-threads 4`** | `4` (`2p`, 45 mv) | **`65.5 s`** | **`87.3 s`** | `104.3 s` | `3,349 MB` | `full_v1_vs_bestbot_t4_2p.json` |
| **`MacondoZig v1.0.2 bestbot-infer`** (`trunc=0`) | CPU, `1` thread | `8` (`4p`, 97 mv) | `10.67 s` | `9.68 s` | `20.25 s` | `576 MB` | `bestbot_infer_t1_4p.json` |
| **`MacondoZig v1.0.2 bestbot-infer`** (`trunc=0`) | CPU, **`4` threads** | `24` (`12p`, 285 mv) | **`2.72 s`** | **`2.77 s`** | `4.91 s` | `925 MB` | `bestbot_infer_t4_12p.json` |
| **`MacondoZig v1.0.2 bestbot-infer`** (`trunc=0`) | CPU, **`8` threads** | `24` (`12p`, 285 mv) | **`1.95 s`** | **`1.97 s`** | `3.51 s` | `1,355 MB` | `bestbot_infer_t8_12p.json` |

*\*Host CPU `ru_maxrss` only; MPS runs additionally allocate `~2.3 GB` in Metal private buffers during search (`torch.mps.driver_allocated_memory()`). †`macondo-zig` RSS only; the separate local ONNX Runtime server adds `~150–300 MB` for the `38.5 MB` `macondo-tf` model. `CoreMLExecutionProvider` requires `ModelFormat=MLProgram` (default CoreML `NeuralNetwork` format splits `macondo-tf` into 89 partitions and fails at `bs=50`).*

**Exact Fast Consumer Search CLI flags:**
```bash
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.0/nwl23 \
  --as-extra-checkpoints --no-tta-transpose \
  --search-m 12 --search-r1 64 --search-halve-m2 4 --search-r2 128 \
  --search-halve-m3 0 --search-r3 0 \
  --search-late-search-m 12 --search-late-halve-m2 4 \
  --search-late-worlds-cap 64 --search-late-worlds-r2 128 --search-late-rollout-as-k 4 \
  --search-bag1-m 24 --search-bag2-m 14 --search-threads 4 \
  --device mps --workers 1 --macondo-bot bestbot-infer --macondo-threads 4 --pairs 4
```

---

## 4. Stage-by-Stage Profiling Breakdown (Full `v1.0` Search + Belief)

Instrumented across 1 complete game (`VAL_SEED + 500`, 12 agent turns spanning `bag=86` down to `bag=0`, including midgame search, pruned turns, `bag <= 14` late rollouts, `bag <= 7` all-legal AS PEG, and exact `bag == 0` solves) with explicit `torch.mps.synchronize()` around every GPU call. Note that the "Before Step 3" column already included the `chunk_size=16384` fix and `as_batch_size=256` (the old shipped CUDA default `chunk_size=262144` / `as_batch_size=1024` thrashed unified memory by ~60× on blank turns):

| Stage | Initial MPS (`autocast fp16`, `as_bs=256`) | Tuned MPS (`native .half()`, `as_bs=128`) | % of Tuned Wall Time |
|---|---:|---:|---:|
| **`ZeroBerry-AS` GPU/MPS (all)** | `762.66 s` (`76.4%`) | **`541.65 s`** (`1.41×` faster) | **`72.7%`** |
| — AS root (`K=24`, `ens3+TTA`) | `2.27 s` | `1.99 s` | `0.3%` |
| — AS root (`bag <= 7` all-legal) | `4.93 s` | `5.40 s` | `0.7%` |
| — AS search leaves (`~213k` item evals) | `755.46 s` | `534.25 s` | `71.7%` |
| **`ZeroBerry-Q` GPU/MPS (root + inner)** | `208.50 s` (`20.9%`) | **`176.99 s`** (`1.18×` faster) | **`23.8%`** |
| — Q root | `0.06 s` | `0.04 s` | `0.0%` |
| — Q inner search plies (`149` batched calls) | `208.44 s` | `176.96 s` | `23.7%` |
| **CPU C exact endgame solver (`bag 0/1/2`)** | `22.16 s` (`2.2%`) | `20.40 s` | **`2.7%`** |
| **CPU C MAGPIE movegen / `fork_crn` / afterstate** | `3.34 s` (`0.3%`) | `3.36 s` | **`0.5%`** |
| — C `fork_crn` / `step_obs_gen` | `2.99 s` | `3.04 s` | `0.4%` |
| — C `AfterstatePool.compute` | `0.34 s` | `0.32 s` | `0.0%` |
| **Python / NumPy / tensor-transfer glue** | `1.58 s` (`0.2%`) | `2.22 s` | **`0.3%`** |
| **`ZeroBerry-Belief v2` (total, FP32)** | `0.38 s`* | `0.57 s` | **`0.1%`** |
| — 27-tile counterfactual movegen + observer Q | — | `0.18 s` | `0.02%` |
| — Belief neural forward (`6` calls) | `0.02 s` | `0.02 s` | `0.00%` |
| — Multiset backward-DP sampling (`1,024` worlds) | `0.35 s` | `0.35 s` | `0.05%` |
| **Total game agent wall time (12 turns)** | **`998.60 s`** (`83.2 s` mean) | **`745.18 s`** (**`62.1 s` mean**) | **`100.0%` (`1.34×` faster)** |

*\*Initial profile run omitted `placed_counts` on `PublicOppMove`; fixed via `extract_public_opp_move` in the tuned run (`0.18 s` total for CF27 + observer Q across the full game).*

---

## 5. Step 3 Optimization Findings & MLX Evaluation

### 5.1 High-ROI MPS Fixes Landed
1. **Blank-turn Metal working-set fix (`zeroberry/models/policy.py`, `scripts/eval_paired.py`):** `NeuralQPolicy` previously defaulted to `chunk_size=262144` (sized for 80 GB H100s). On blank-rack turns (`N > 200k` CSR moves), a single chunk allocated >10 GB in PyTorch's MPS caching allocator, overflowing the 16 GB M4 Mini's working set and slowing all subsequent MPS calls **~60×** (`242 ms → 15,030 ms`). Defaulting `chunk_size=16384` on MPS holds Metal driver allocation flat at `~2.3 GB` with zero thrashing.
2. **M4 cache sweet spot (`zeroberry/models/afterstate.py`):** Sweeping `ZeroBerry-AS` batch size on MPS revealed a sharp **`+26%` per-item latency cliff** above `bs=128` (`1.445 ms/item` at `bs=128` vs `1.820 ms/item` at `bs=192` and `1.826 ms/item` at `bs=256`). Defaulting `as_batch_size=128` on MPS recovers the full `1.26×` throughput advantage.
3. **Native FP16 weights + FP32 output heads (`policy.py`, `afterstate.py`):** Pre-casting trunk weights to `.half()` on MPS (keeping final `wdl_head`/`spread_head` and `q_fc2`/`q_ln2` in FP32) eliminates per-layer `autocast` weight casting and LayerNorm conversions, yielding **`1.15×`** on `ZeroBerry-AS` and **`1.20×`** on `ZeroBerry-Q` while tightening 24-turn `ZeroBerry-Q` parity vs CPU FP32 (`2.06e-3 → 7.84e-4`).
4. **Thread scaling (`--search-threads 4`):** On single-stream M4, raising `--search-threads` from `1` (the H100 192-worker default) to `4` cut Fast Consumer Search mean latency from `9.51 s → 7.50 s` (`1.27×`) and p95 from `22.30 s → 16.34 s` (`1.36×`), with `AfterstatePool` also inheriting `max(2, search_threads)` on MPS. Moving to `8` threads added only `+3%` (`7.25 s`).

### 5.2 MLX (`mlx==0.32.5`, `mx.compile`, FP16) Evaluation — Skipped
Because GPU forward is **96.4%** of full move time, we implemented exact `ZeroBerry-AS` (`max_d_prob = 2.77e-4` vs PyTorch CPU FP32) and `ZeroBerry-Q` encoder prototypes in MLX (`mx.compile`, FP16, `mx.fast.scaled_dot_product_attention`, `mx.fast.layer_norm`) and benchmarked them directly against PyTorch 2.16 MPS on the M4 Mini:

| Model & Batch Size | PyTorch MPS `autocast fp16` | PyTorch MPS native `.half()` | MLX `mx.compile` FP16 | MLX vs PT `.half()` |
|---|---:|---:|---:|---:|
| `ZeroBerry-AS` (`bs=16`) | `30.65 ms` (`1.92 ms/it`) | — | `30.60 ms` (`1.91 ms/it`) | `1.00×` *(vs autocast)* |
| `ZeroBerry-AS` (`bs=24`) | `39.83 ms` (`1.66 ms/it`) | **`34.84 ms` (`1.45 ms/it`)** | `43.66 ms` (`1.82 ms/it`) | **`0.80×`** *(PT faster)* |
| `ZeroBerry-AS` (`bs=64`) | `107.13 ms` (`1.67 ms/it`) | **`93.17 ms` (`1.46 ms/it`)** | `113.88 ms` (`1.78 ms/it`) | **`0.82×`** *(PT faster)* |
| `ZeroBerry-AS` (`bs=128`) | `212.17 ms` (`1.66 ms/it`) | **`184.93 ms` (`1.45 ms/it`)** | `228.12 ms` (`1.78 ms/it`) | **`0.81×`** *(PT faster)* |
| `ZeroBerry-AS` (`bs=256`) | `523.86 ms` (`2.05 ms/it`) | `467.49 ms` (`1.83 ms/it`) | **`459.12 ms` (`1.79 ms/it`)** | `1.02×` *(vs PT bs=256; PT bs=128 still 1.23× faster/item)* |
| `ZeroBerry-Q.encode` (`B=1`) | `0.98 ms` | **`0.80 ms`** | `1.68 ms` | **`0.48×`** *(PT 2.1× faster)* |
| `ZeroBerry-Q.encode` (`B=256`) | `143.36 ms` | `125.93 ms` | **`122.12 ms`** | `1.03×` *(tie)* |

**Decision:** Skip MLX (`--backend mlx`). PyTorch 2.16 MPS with native FP16 weights and `as_batch_size=128` already outperforms compiled MLX FP16 by **1.23×** on the dominant `ZeroBerry-AS` workload and **2.1×** on `ZeroBerry-Q (B=1)`, keeping the codebase clean with zero duplicate inference code or extra dependency.

---

## 6. Apple Silicon Usage & Future Optimization Headroom

### Running on Apple Silicon (`--device mps`)
- **Single-pass vs. `macondo-tf` (CoreML):**
  ```bash
  .venv/bin/python scripts/eval_vs_macondo.py \
    --weights-dir artifacts/weights/v1.1/nwl23 --preset single-pass \
    --macondo-bot macondo-tf --device mps --triton-provider coreml \
    --workers 1 --search-threads 4 --pairs 24
  ```
- **Full `v1.1` (`R8-Champ-Z4a`) search vs. `bestbot-infer`:**
  ```bash
  .venv/bin/python scripts/eval_vs_macondo.py \
    --weights-dir artifacts/weights/v1.1/nwl23 \
    --macondo-bot bestbot-infer --macondo-threads 4 \
    --device mps --workers 1 --search-threads 4 --pairs 4
  ```
- **Macondo `CUSTOM_BOT` HTTP server on Apple Silicon:**
  ```bash
  .venv/bin/python scripts/serve_zeroberry_custom_bot.py \
    --weights-dir artifacts/weights/v1.1/nwl23 \
    --device mps --workers 1 --search-threads 4
  ```
- Pass `--amp-dtype fp32` to force full FP32 inference (`< 7e-6` parity vs CPU FP32) instead of the default native FP16 trunk + FP32 heads.

### Why Full Search Is Compute-Bound & Next Optimization Levers
Full `v1.0` search is **GPU compute-bound** (not memory-bandwidth- or dispatch-bound): `ZeroBerry-AS` at `bs=128` transfers ~2.0–2.3 GB (~19 ms at M4's 120 GB/s unified memory bandwidth) vs. 185 ms actual runtime (~2.8 TFLOPS sustained), with flat per-item latency from `bs=24` (`1.451 ms/item`) to `bs=128` (`1.445 ms/item`). Meaningful consumer-GPU speedups therefore require **reducing FLOPs per move**:
1. **Distilling the 3-model `ZeroBerry-AS` ensemble + transpose TTA (`6×` multiplier)** back into a single fast student model (especially for inner lookahead leaves).
2. **Smaller/shallower leaf evaluators** and/or tighter adaptive stopping / Stage-3 candidate pruning.

---

## 7. Rung 8 Native Apple M4 Verification & `ZeroBerry-Q` MPS Optimization (2026-12-20)

Rung 8 ([rung8-report.md](rung8-report.md)) implemented the FLOP-reduction levers above in **`R8-Champ-Z4a`** (`+8.7 MB` auxiliary weights on top of `v1.0`: `r8-cached-vleaf-10L` `3.5 MB` + `r8-as-4L160-leaf-distill` `5.2 MB`), retaining the full `v1.0` edge over uncapped `MacondoZig v1.0.2 bestbot-infer` on pre-registered held-out `TEST` (`51.57% ± 0.81%, +3.78σ`, `4,096p = 8,192g`, `trunc=0`) at a modelled M4 latency of `22.24 s` mean / `19.84 s` p50. Native verification on this M4 Mac Mini confirmed Rung 8 MPS parity, uncovered a major `ZeroBerry-Q` MPS bottleneck once `AS-10L` shrank `16.6×`, and landed a **`2.50×`** (`2.43×` whole-game) `ZeroBerry-Q` MPS speedup — pushing native M4 latency to **`13.74 s` mean / `10.02 s` p50 / `23.94 s` p95** (`10.38 s` mean / `8.93 s` p50 on our `VAL_SEED + 500` reference game, **`5.98×` faster than `v1.0`**).

### 7.1 Native M4 Single-Stream Benchmarks (`--workers 1`, MPS FP16)

All runs use `--device mps --workers 1 --search-threads 4` on `VAL_SEED=100_000` (`pair_offset=0`), executed on `0f9d8e3` + the `ZeroBerry-Q` MPS optimization below (`r8_z4a_vs_bestbot_t4_4p` ran prior to enabling the `max_move_len` slice in §7.3, which cuts another `~5%` off total move time). `R8-Champ-Z4a` ran directly against `MacondoZig v1.0.2 bestbot-infer` (`--macondo-threads 4`, `leaves=NWL23`, `trunc=0`, same-run Macondo `3.67 s` mean / `3.13 s` p50). *Sample-size note: the 8-game (`97`-move) search run carries higher tail variance (`p95`) than the 48-game single-pass runs.*

| Rung 8 Mode (MPS FP16, `4` C threads) | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS | MPS Driver | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **Single-Pass `4L160` (no-TTA)** (`1.30M` AS; `57.00%` vs Hasty) | `48g` (`24p`) | **`14.7 ms`** | **`13.3 ms`** | `17.1 ms` | `592 MB` | `1,124 MB` | `r8_singlepass_4L160_notta_mps_fp16_24p.json` |
| **Single-Pass `6L192 + TTA`** (`2.53M` AS; `57.22%` vs Hasty) | `48g` (`24p`) | **`34.1 ms`** | **`33.2 ms`** | `37.6 ms` | `602 MB` | `1,132 MB` | `r8_singlepass_6L192_tta_mps_fp16_24p.json` |
| **Single-Pass `4L160 + 6L192 + TTA`** (`3.83M` AS; `50.02% / +2.75` vs `macondo-tf`) | `48g` (`24p`) | **`52.1 ms`** | **`51.2 ms`** | `54.8 ms` | `613 MB` | `1,236 MB` | `r8_singlepass_4L6L_tta_mps_fp16_24p.json` |
| **`R8-Champ-Z4a` Full Search + Belief** (`51.57%` vs `bestbot-infer`) | `8g` (`4p`, `97mv`) | **`13.74 s`** | **`10.02 s`** | **`23.94 s`** | `3,569 MB` | `2,354 MB` | `r8_z4a_vs_bestbot_t4_4p.json` |

- **vs. `v1.0` flagship (`65.5 s` mean / `87.3 s` p50 / `104.3 s` p95 across 4g):** **`4.76×` faster mean, `8.71×` faster median, `4.36×` faster p95** across these VAL slices (and **`5.98×` faster** on the exact same `VAL_SEED + 500` reference game in §7.3). Beating Rung 8's `22.24 s / 19.84 s` op-count cost model (`1.62×` mean / `1.98×` p50) is largely driven by the `ZeroBerry-Q` MPS optimization below, which the model predates.
- **vs. `MacondoZig v1.0.2 bestbot-infer` on the same M4:** `R8-Champ-Z4a` median (`10.02 s`) is essentially tied with 1-thread `bestbot-infer` (`9.68 s`, from the separate §3 `8g` run); against 4-thread `bestbot-infer`, the median gap narrowed from `32×` down to **`3.2×`** on the exact same `8g` (`3.13 s` p50; mean `3.7×` vs `3.67 s`) or **`3.6×`** vs the larger §3 `24g` baseline (`2.77 s` p50; mean `5.0×` vs `2.72 s`).
- **Single-pass vs. `macondo-tf` CoreML (`236.4 / 265.0 ms`):** `4L160 + 6L192 + TTA` (`50.02%` WR, `+2.75` spread parity vs. `macondo-tf`) is **`4.5×` faster mean / `5.2×` faster median**; `4L160` (no-TTA) is **`16.1×` faster mean / `19.9×` faster median**.

### 7.2 Rung 8 Model MPS Parity & Batch-Size Sweep

Isolated CPU FP32 parity across 24 midgame positions (`VAL_SEED + 10..12`, `0` NaN/Inf across all models):

| Model (MPS FP32 / MPS FP16 native `.half()` + FP32 heads) | `max \|Δwp\|` vs CPU FP32 | Top-1 Agreement | Notes |
|---|---:|---:|---|
| **`ZeroBerry-AS 4L160`** (`1.30M`) | `1.19e-7` / `2.40e-4` | `24/24` / `24/24` | `0.356 ms/item` at `bs=128` (`0.446` at `bs>=192`, `+25%` cliff) |
| **`ZeroBerry-AS 6L192`** (`2.53M`) | `2.38e-7` / `2.70e-4` | `24/24` / `24/24` | `0.572 ms/item` at `bs=128` (`0.740` at `bs>=192`, `+29%` cliff) |
| **`ZeroBerryCachedVLeaf-10L`** (`M=18, R=256 = 4,608` worlds) | `6.56e-7` / `8.39e-4` *(mean `2.70e-4`)* | `24/24` / `24/24` | **`6.00/6` identical Stage-1 top-6 survivor sets**; **`53.6 ms` total** (`30.4 ms` trunk + `19.6 ms` `score_worlds` + `2.4 ms` sampling + `1.2 ms` `encode_cache`) |

All three `ZeroBerry-AS` sizes (`4L160`, `6L192`, `10L256`) and `ZeroBerry-Q.encode_board_with_perim` (`0.382 ms/env` at `bs=128` → `0.495 ms/env` at `bs>=160`, `+29.4%` cliff) share the exact same M4 MPS cache-spill threshold above `bs=128`.

### 7.3 `ZeroBerry-Q` MPS Optimization (`2.50×`) & Stage-by-Stage Profile (`VAL_SEED + 500`, 12 turns)

Profiling `R8-Champ-Z4a` on our Section 4 reference game (`VAL_SEED + 500`, 12 turns) revealed that once `AS-10L` dropped `16.6×` (`541.7 s → 32.7 s`), **`ZeroBerry-Q` inner search plies jumped to 54.6% (`101.2 s`) of total wall time**. Microbenchmarking a real 256-env (`266,180`-move) search call (`651.1 ms` total: `127.0 ms` `encode` + `524.1 ms` `_score_moves_chunk`) exposed four inference-equivalent MPS fixes landed in `zeroberry/models/qnet.py` and `zeroberry/models/policy.py`:

1. **`torch.where(...).amax(dim=1)` replacing `masked_fill(...).max(dim=1).values`:** `9.49 ms → 0.95 ms` per 16k-move chunk (**`10.0×` faster** on MPS).
2. **1D `index_select` replacing 2D/1D fancy indexing** (`sq_q`, `sq_inter`, `tile_ctx`, `cls_out`, `cur_lead`, `sq_perim`, `board_empty`): `3.35 → 0.31 ms` (**`10.8×`**) on `sq_q`, `3.10 → 0.73 ms` (**`4.2×`**) on `leave_ctx`, `0.80 → 0.08 ms` (**`10.0×`**) on `cls_out`.
3. **Precomputed move tables + exact chunk `max_move_len` slice:** Precomputed `sq_inter_proj(sq_q)` once per board (`[B, 225, 32]`) and fused `27×2` `placed_tile_emb + placed_blank_emb` (+ `tile_inter_proj`) LUTs once per encode, and trimmed trailing zero-padded word slots (`L = max(1, min(15, tiles_length.max()))` from CPU NumPy, zero GPU sync; `303.5 ms → 260.2 ms` on 256 envs, verified exact in `tests/test_qnet_and_replay.py`).
4. **Chunked MPS `encode_batch_size = 128`** in `NeuralQPolicy`: avoided the `+29.4%` MPS cliff above `bs=128` (`127 ms → 98 ms` on `B=256`, bit-identical `0.00` diff in FP32) and cut peak Metal driver memory `3.2×` (`4,375 MB → 1,361 MB` on the profiled game).

Combined, `ZeroBerry-Q` sped up **`2.50×`** on the 256-env microbenchmark (`651.1 ms → 260.2 ms`) and **`2.43×`** across the whole-game `ZeroBerry-Q` stage (`101.18 s → 41.60 s`, slightly lower due to smaller late-game batches). Parity vs CPU FP32 across 64 real midgame envs (`99,627` moves including `23,370` exchanges and `256` passes): **`64/64` (`100%`) top-1 agreement** in both MPS FP32 (`max |Δwp| = 3.87e-7`) and MPS FP16 (`max |Δwp| = 5.25e-4`). End-to-end latency on `VAL_SEED + 500` fell from `15.44 s → 10.38 s` mean (**`5.98×` faster than `v1.0`** on the exact same game):

| Stage (`VAL_SEED + 500`, 12 turns) | `v1.0` Tuned MPS | `R8-Champ-Z4a` (before Q fix) | `R8-Champ-Z4a` (after Q fix) | % of Tuned `Z4a` |
|---|---:|---:|---:|---:|
| **`ZeroBerry-Q` GPU/MPS (root + inner)** | `176.99 s` | `101.18 s` | **`41.60 s`** (`2.43×` faster) | **`33.4%`** |
| **`ZeroBerry-AS 10L` GPU/MPS (root + leaves)** | `541.65 s` | `32.71 s` | **`32.62 s`** (`16.6×` vs `v1.0`) | **`26.2%`** |
| **`ZeroBerry-AS 4L160` rollout GPU/MPS** | — | `27.21 s` | **`26.56 s`** (`74.3k` items) | **`21.3%`** |
| **CPU C exact endgame solver (`bag 0/1/2`)** | `20.40 s` | `19.93 s` | `19.90 s` | **`16.0%`** |
| **CPU C MAGPIE movegen / fork / afterstate** | `3.36 s` | `1.99 s` | `2.00 s` | **`1.6%`** |
| **Python / NumPy / tensor-transfer glue** | `2.22 s` | `1.16 s` | `1.06 s` | **`0.8%`** |
| **`ZeroBerry-Belief v2` (FP32)** | `0.57 s` | `0.57 s` | `0.48 s` | **`0.4%`** |
| **`CachedVLeaf-10L` Stage-1 (`8` turns)** | — | `0.48 s` | **`0.33 s`** (`41 ms/turn`) | **`0.3%`** |
| **Total game agent wall time (12 turns)** | **`745.18 s`** (`62.1 s` mean) | **`185.23 s`** (`15.44 s` mean) | **`124.55 s`** (**`10.38 s` mean / `8.93 s` p50**) | **`100.0%` (`5.98×` vs `v1.0`)** |

### 7.4 Exact `v1.1` (`R8-Champ-Z4a`) Apple Silicon Command
Now that `R8-Champ-Z4a` is packaged as `v1.1` on Hugging Face (identical SHA256 checkpoints to the `v1.0` + `r8-*` runs above), all search flags load automatically from `manifest.json`:
```bash
uv pip install --python .venv/bin/python -e ".[ane]"   # optional: enables CoreML ANE hybrid path
make all                                               # builds libmagpie_rl.dylib + libcoreml_ane.dylib
.venv/bin/python scripts/download_weights.py --revision v1.1
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.1/nwl23 \
  --macondo-bot bestbot-infer --macondo-threads 10 \
  --device mps --workers 1 --search-threads 10 --split val --pairs 4
```

---

## 11. `Zeroberry v1.6` Apple Silicon Optimization & Full MIT Blood Engine Migration (2026-12-28)

Synced to `b2e5c32` (`v1.6`, Rung 28 Blood upgrades: open-hands `ZeroBerryEG0Net` for `bag 3..7` pre-endgame lookahead, `2×` midgame rollout budgets, honest `bag == 2` 1-tile opponent rechecks), eliminated the new M4 `EG0Net` bottleneck, and replaced **all** remaining MAGPIE / GPL runtime dependencies (Layer 1 endgame + Layer 2 Scrabble board/movegen/CRN forks/AfterstatePool/CGP/match runner) with a unified clean-room MIT Blood engine (`build/libblood_endgame.{dylib,so}`, 797 KB).

### 11.1 `ZeroBerryEG0Net` M4 Acceleration & Q-Skipping

1. **Fused Metal `eg0_sq_pcs_feats` shader (`zeroberry/models/metal_kernels.py`, `zeroberry/models/eg0.py`):** Fused the 187-channel `[N, 225, 187]` FP16 board + playable-cross-set + waiting-player cross-set feature packing into one Metal kernel, cached the concatenated input projection weight (`_eval_sq_pcs_w_cache`), and added exact sparse `Q=28` final-block readout (`max |Δ| = 0.00e+00` vs dense CPU FP32).
2. **Native FP16 trunk + FP32 head & Hybrid CoreML ANE (`csrc/coreml_ane.m`, `zeroberry/models/ane.py`, `zeroberry/eg0_inner.py`):** Replaced `EG0Net`'s FP32 `bs=1024` MPS path (which spiked MPS driver memory to `7,458 MB`!) with native FP16 trunk + FP32 head and a hybrid CoreML ANE (`ANEEG0Runner`, `Q=28`, fused QKV `d=160`, `bs=8`) + MPS (`bs=256`, `ane_frac=0.56`) split — cutting `ZeroBerryEG0Net` **`5.0×`** (`85.64 s → 17.36 s`) and slashing MPS driver memory **`5.7×`** (`7,458 MB → 1,305 MB`).
3. **Zero-duplicate `Q` scoring (`zeroberry/models/afterstate.py`, `zeroberry/eg0_inner.py`):** Passed `precomputed_q` into `pol.score_top_k` inside `q_as4` and skipped `ZeroBerry-Q` entirely when `max_n_leg <= K`.

### 11.2 Clean-Room MIT Blood Scrabble Engine (Zero MAGPIE in Native Runtime)

Implemented the full Scrabble engine in `solvers/blood_endgame/src/{rng,klv,engine,engine_api}.blood` using a stateless-slice double-buffered FFI architecture (zero global mutable state, 544-byte L1-resident `EngineState`, single-pass cross-set reuse across movegen + observation extraction, parallel `AfterstatePool` parent precomputation + incremental `cs_apply_move`, unified WDL/MTD-f/null-window endgame solver). Differential-fuzzed to **100% bit-exact parity** against `libmagpie_rl.dylib` (30,000 `xoshiro` seeds, 40 full paired games with exchanges/passes/endgames, all 5 CRN/bag1/bag2 fork modes, 3,000 afterstates, CGP loading, and 390 formatted moves) before deleting `csrc/magpie_rl.{c,h}`, `csrc/patches/`, `csrc/LICENSE`, and `scripts/setup_magpie.sh`. All 150 `pytest` unit/integration tests pass with zero MAGPIE binary.

### 11.3 Controlled 4-Game `v1.6` Waterfall (`VAL_SEED + 500..503`, `10t`, `eg_backend=blood_late`)

| Stage (`VAL_SEED + 500..503`, 4 games) | Untouched `v1.6` (MAGPIE, 52 mv) | M4-Opt `v1.6` (MAGPIE, 52 mv) | **M4-Opt `v1.6` (100% MIT Blood, 51 mv)** | Notes |
|---|---:|---:|---:|---|
| **`ZeroBerryEG0Net` GPU/MPS** | `85.64 s` (`26.2%`) | `17.18 s` (`6.9%`) | **`17.36 s`** (`6.8%`) | **`4.93×` faster** (Metal + ANE + FP16) |
| **`ZeroBerry-AS 4L160` rollout** | `95.69 s` | `92.28 s` | **`93.41 s`** (`36.7%`) | `599k` items (`0.156 ms/item`, ~90% M4 ceiling) |
| **`ZeroBerry-Q` (root + inner)** | `66.08 s` | `62.26 s` | **`58.32 s`** (`22.9%`) | `Q`-skip + `precomputed_q` |
| **`ZeroBerry-AS 10L` (all)** | `54.78 s` | `54.63 s` | **`54.50 s`** (`21.4%`) | `70k` leaves + root `K=24` / `bag<=7` |
| **Engine movegen / fork / afterstate** | `7.08 s` | `5.51 s` | **`9.44 s`** (`3.7%`) | `fork/step 8.16 s` + `AfterstatePool 1.29 s` |
| **Endgame solver (late + `bag==0` root)** | `8.59 s` | `8.32 s` | **`8.40 s`** (`3.3%`) | Blood late `7.50 s` + Blood `bag==0` `0.90 s` |
| **Total agent wall time (4 games)** | **`326.35 s`** | **`247.28 s`** (`1.32×`) | **`254.21 s`** (`1.28×`) | **-72.1 s (-22.1%)**, 100% MIT |
| **Per-move mean / p50 / max** | `6.28 / 1.75 / 93.1 s` | `4.76 / 1.68 / 57.3 s` | **`4.98 / 1.71 / 61.6 s`** | **`1.51×` lower max** |
| **MPS Driver Peak Memory** | `7,458 MB` | `1,306 MB` | **`1,305 MB`** | **`5.71×` lower** |

### 11.4 Native M4 Single-Stream Benchmarks (`v1.6`, 100% MIT Blood, `--workers 1`, `VAL_SEED=100_000`)

| Mode (`VAL_SEED=100_000`, `pair_offset=0`) | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS | MPS Driver | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.6` Single-Pass Ensemble** *(100% MIT Blood + ANE/MPS/Metal)* | `48g` (`24p`) | **`106.0 ms`** | **`106.0 ms`** | **`113.8 ms`** | `917 MB` | `1,220 MB` | `v16_blood_singlepass_ens3_24p.json` |
| **`v1.6` Full Search + Belief + EG0Net** *(100% MIT Blood, `10t`, `2×` rollouts)* | `8g` (`4p`, `97mv`) | **`4.71 s`** | **`2.59 s`** | **`10.98 s`** | `2,985 MB` | `1,345 MB` | `v16_blood_vs_bestbot_t10_4p.json` |
| *Same-run `MacondoZig v1.0.2 bestbot-infer` (`10t`, all cores, `trunc=0`)* | `8g` (`4p`, `98mv`) | *`1.88 s`* | *`1.88 s`* | *`3.09 s`* | *`1,233 MB`* | — | *(from `v16_blood_vs_bestbot_t10_4p.json`)* |

- `v1.6` intentionally doubles midgame rollout budgets (`2×` worlds) and adds `ZeroBerryEG0Net` `bag 3..7` lookahead over `v1.5` (beating `v1.5` by `+3.56σ` on `bag ≤ 7`), which accounts for the `2.88 s → 4.71 s` mean shift on M4 even after our `5.0×` `EG0Net` speedup (`AS-4L160` + `Q` + `AS-10L` + `EG0Net` account for `88%` of wall time at ~90% of M4 silicon ceiling).

### 11.5 Exact `v1.6` (100% MIT Blood) Apple Silicon Command
```bash
./scripts/download_lexicon.sh && make all
.venv/bin/python scripts/download_weights.py --revision v1.6
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.6/nwl23 \
  --macondo-bot bestbot-infer --macondo-threads 10 \
  --device mps --workers 1 --search-threads 10 --split val --pairs 4
```

---

## 8. Precision-Preserving Hybrid ANE+MPS, Pipelined `ZeroBerry-Q`, and Exact Endgame Speedups (2026-12-21)

With M4 GPU encoders already compute-bound (§6, ~2.8 TFLOPS sustained FP16), we targeted the remaining **precision-preserving** hardware and exact algorithmic levers (FP16 ANE without INT8/W8A8 quantization, and no search-budget cuts):

1. **In-process Hybrid GPU (PyTorch MPS FP16) + Apple Neural Engine (CoreML FP16):**
   - `csrc/coreml_ane.m` → `build/libcoreml_ane.dylib` (compiled automatically on macOS by `make all`) wraps Apple's `MLModel predictionFromFeatures:` via `ctypes`, releasing Python's GIL so M4 ANE and M4 GPU execute concurrently inside a single process (Python `coremltools` `ml.predict()` holds the GIL and achieved `1.00×` overlap in threads).
   - `zeroberry/models/ane.py` exports `ZeroBerry-AS` (`10L256`, `4L160`) and `ZeroBerry-Q` (`4L192`) Transformer trunks in Apple's ANE-native `[B, C, 1, S]` `1×1 Conv2d` + channels-first `_LayerNormANE` layout (`bs=8`, FP16 `MLProgram`, `CPU_AND_NE`, `100%` of ops on `MLNeuralEngineComputeDevice`) and disk-caches `.mlmodelc` bundles in `~/.cache/zeroberry/coreml/` (`~90 ms` warm load; `ZEROBERRY_NO_ANE=1` disables ANE cleanly; absent `coremltools` or dylib falls back to MPS automatically).
   - **Rejected ANE layouts:** standard MIL `sdpa` (`[B, 253, D]`: `1.76 ms/it` on `10L256` vs `1.15 ms/it` for split-head `1×1 Conv2d`) and `[1, C, B, S]` spatial-batch packing (extra transposes around attention made `bs=8` slower: `1.29` vs `1.15 ms/it`, and `bs=16`: `1.59` vs `1.41 ms/it`).
   - Isolated hybrid throughput (`N=256` `AS-10L256`: `369.6 → 166.2 ms`, **`2.22×`**; `N=1024` `AS-4L160`: `363.3 → 172.5 ms`, **`2.11×`**; `B=256` `Q` trunk: `98.2 → 50.0 ms`, **`1.96×`**). In `AfterStateRerankerPolicy`, default `as_batch_size` increases to `256` when ANE is active so each batch splits `56% ANE / 44% MPS` (`144 ANE + 112 MPS`, keeping the MPS sub-batch below the `>128` cache cliff).
2. **Pipelined ANE+MPS `ZeroBerry-Q` + Sparse Valid-Tile Move Scoring (`policy.py`, `qnet.py`):**
   - Instead of synchronizing ANE+MPS board encoding before scoring CSR moves (leaving ANE idle during move scoring), `NeuralQPolicy` pipelines ANE encoding of board group `g+1` (32–64 boards) concurrently with MPS CSR move scoring of group `g`, hiding virtually all Q-trunk latency (`~0 ms` net encode cost).
   - Inside `ZeroBerryQNet._score_moves_chunk_with_h32` (MPS inference only), only `~27%` of `[T, win_len]` move slots hold valid placed tiles; running gather + `sq_inter_out` solely on `torch.nonzero(valid)` positions and reducing with `index_add_` / `scatter_reduce_(reduce="amax")` cuts the gather+interaction+pooling sub-stage from `4.94 → 3.56 ms` per 16k chunk. Separately, casting `q_fc2`/`q_ln2` to native FP16 on MPS (only when weights and inputs are pre-cast `float16` with autocast off, leaving CUDA/BF16 autocast and FP32 `wdl_head`/`spread_head` untouched) cuts the MLP+head sub-stage from `3.44 → 2.98 ms` per 16k chunk (`mean |Δwp| = 1.8e-5`).
   - Combined, real 256-env (`189k`-move) `ZeroBerry-Q` latency dropped from `~235 ms` (post-§7.3) → `185.8 ms` (50/50 ANE+MPS) → **`136.5 ms`** (**`1.72×` faster**), with **`255/256` top-1 agreement** vs CPU FP32 (`max |Δwp| = 5.72e-4`, `max |Δsp| = 0.124 pts`).
3. **Exact C Endgame Speedups (`zeroberry/search.py`):**
   - **Exact candidate-level branch-and-bound pruning** in `_solve_bag1_exact` and `_solve_bag2_exact`: evaluates an anchor batch of top prior candidates to establish `best_done_wp`, then evaluates remaining candidates in descending-probability world slices and prunes any candidate with `win_so_far + rem_weight < best_done_wp - 1e-9` (strictly preserving `1e-12` tie-break semantics; verified bit-identical to exhaustive enumeration in `tests/test_search.py`).
   - **Exact late-game CPU/GPU overlap (MPS):** runs `VecGameEnv.solve_endgame` (`eg_m`) in a GIL-releasing thread concurrently with GPU/ANE neural rollouts (`gpu_m = live_cur & ~eg_m`) on mixed `bag == 0` / `bag > 0` plies (verified bit-identical in `tests/test_search.py`).
   - **10-core M4 dynamic work-stealing scaling:** `pool_dispatch` in `csrc/magpie_rl.c` uses an atomic `next_item` counter, so M4's 6 E-cores never stall the 4 P-cores (`128` real `bag==0` worlds: `1t: 18.28 s` → `4t: 4.66 s` → `8t: 2.42 s` → **`10t: 1.96 s`**, `9.31×` vs `1t` / `2.37×` vs `4t`).

### 8.1 Native M4 Single-Stream Benchmarks (`--workers 1`, Hybrid ANE+MPS FP16)

| Mode (`v1.1` weights, `VAL_SEED=100_000`, `pair_offset=0`) | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS | MPS Driver | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.1` Single-Pass Ensemble** (`Q + AS ens3 + TTA`) | `48g` (`24p`) | **`162.4 ms`** *(was `220.6`)* | **`163.4 ms`** *(was `218.2`)* | `166.3 ms` | `716 MB` | `1,188 MB` | `v11_ane_singlepass_ens3_24p.json` |
| **`v1.1` Full Search + Belief** (`--search-threads 10`, vs `bestbot-infer 4t`) | `8g` (`4p`, `97mv`) | **`7.66 s`** *(was `13.74 s`)* | **`5.74 s`** *(was `10.02 s`)* | **`13.62 s`** *(was `23.94 s`)* | `3,753 MB` | `2,393 MB` | `v11_ane_hybrid_vs_bestbot_t4_4p.json` |

- **8-game parity check:** Across all 4 paired seeds (`8` full games, `97` Zeroberry moves vs `MacondoZig v1.0.2 bestbot-infer 4t`, `trunc=0`, same-run Macondo `3.67 s` mean / `3.13 s` p50), `v11_ane_hybrid_vs_bestbot_t4_4p.pairs.jsonl` produced **zero bytes of diff** against the pre-optimization MPS-only `r8_z4a_vs_bestbot_t4_4p.pairs.jsonl` — all 8 games played score-for-score identically (Zeroberry mean `413.00` vs Macondo mean `414.125`) at **`1.79×` faster mean / `1.75×` faster median / `1.76×` faster p95**.
- **Isolated CoreML FP16 parity (24 real game turns vs CPU FP32):** `AS-10L256` `24/24` top-1 (`mean |Δwp| = 2.60e-4`, `max = 2.27e-3`, tighter than or comparable to H100 BF16), `AS-4L160` `23/24` top-1 (`mean |Δwp| = 2.71e-4`), `ZeroBerry-Q` (`64` envs) `64/64` top-1 (`max |Δwp| = 4.25e-4`), plus `< 1e-5` FP32 algebraic equivalence in `tests/test_ane.py`.

### 8.2 Stage-by-Stage Reference Game Profile (`VAL_SEED + 500`, 12 turns)

| Stage (`VAL_SEED + 500`, 12 turns) | `v1.1` MPS-only (`4t`) | Hybrid ANE+MPS (`4t`) | Hybrid + `10t` EG | + Pipelined `Q` (`10t`) | % of Final |
|---|---:|---:|---:|---:|---:|
| **`ZeroBerry-Q` (root + inner)** | `41.60 s` | `33.98 s` | `34.93 s` | **`29.10 s`** (`1.43×`) | `42.2%` |
| **`ZeroBerry-AS 10L` (root + leaves)** | `32.62 s` | `16.66 s` | `16.67 s` | **`16.65 s`** (`1.96×`) | `24.2%` |
| **`ZeroBerry-AS 4L160` rollout** | `26.56 s` | `14.90 s` | `15.77 s` | **`15.84 s`** (`1.68×`) | `23.0%` |
| **CPU C exact endgame solver*** | `19.90 s` | `20.60 s` | `9.74 s` | **`9.74 s`** (`2.04×`) | `14.1%` |
| **CPU C MAGPIE fork / step / pool** | `2.00 s` | `2.02 s` | `1.32 s` | **`1.32 s`** (`1.52×`) | `1.9%` |
| **`ZeroBerry-Belief v2` (FP32) + `CachedVLeaf`** | `0.81 s` | `0.82 s` | `0.84 s` | **`0.82 s`** | `1.2%` |
| **Total game agent wall time (12 turns)** | **`124.55 s`** (`10.38 s` mean) | `83.95 s` (`7.00 s`) | `74.66 s` (`6.22 s`) | **`68.91 s`** (`5.74 s` ref-game mean / `5.58 s` p50) | **`1.81×` vs §7.3 / `10.8×` vs `v1.0`** |

*\*Stage timers sum to `~106%` of total wall time in the hybrid columns because late-game C endgame solving overlaps concurrently with GPU/ANE rollouts on mixed `bag==0` / `bag>0` plies. Raw JSONs: `v11_ane_profile_1g_t{4,8,10}.json`, `v11_ane_pipelined_profile_1g_t{8,10}.json`.*

---

## 9. `Zeroberry v1.2`, Rung 13 `late_eg_retry`, and Gate G0 Strip Mixer on M4 (2026-12-23)

Synced to `d8345b2` (rebuilt MAGPIE with `MovegenBudget` + `libmagpie_rl.dylib` + `libcoreml_ane.dylib`, downloaded `int3/zeroberry@v1.2`), and ran apples-to-apples uncontended single-stream M4 benchmarks (`--device mps --workers 1 --search-threads 10`, `VAL_SEED=100_000`) covering `v1.2` (`CoarseQHead K=64`, midgame EB EOC `eps=2e-4`, `B1` rollout pruning `opp_as_k=2 / late_rollout_as_k=4`, deterministic `MovegenBudget`, and exact `Q=35` sparse-readout final block in `ZeroBerry-AS`), Rung 13 `--search-late-eg-retry`, and the Rung 12 Gate G0 strip-mixer microbenchmark.

### 9.1 `CoarseQHead` & `Q=35` Interaction with Hybrid ANE+MPS

Isolated 256-env (`188,868`-move) and `N=256` after-state microbenchmarks on M4 (CoreML `.mlmodelc` cache rebuilt cleanly under the source-hashed cache key):

- **`CoarseQHead (K=64)` + Hybrid ANE+MPS (`ZeroBerry-Q`, `256` envs / `188,868` moves):**
  - When `use_coarse_filter=True` (`v1.2` inner search plies), `NeuralQPolicy` disables the 100%-ANE pipelined encode branch (`can_pipeline_ane = False`) and uses the **50/50 concurrent ANE+MPS board encoder** followed by `CoarseQHead` + fine CSR scoring on only `64` surviving moves per env — which is the right split because fine scoring shrinks below ANE-only encode time.
  - Timing: `MPS full = 266.5 ms` → `MPS coarse64 = 135.7 ms` (**`1.96×`**) | `Hybrid full (pipelined) = 210.3 ms` → **`Hybrid coarse64 (50/50) = 104.6 ms`** (**`2.01×`** vs `Hybrid full`, **`1.30×`** vs `MPS coarse64`, **`2.55×`** vs `MPS full`), with **`256/256` (`100%`) top-1 agreement** vs full MPS for both `MPS coarse64` and `Hybrid coarse64`.
- **`Q=35` sparse-readout final block + Hybrid ANE+MPS (`N=256` after-states):**
  - `zeroberry/models/ane.py` has not yet been updated to export `Q=35` to CoreML, so the **`44%` MPS half** runs exact `Q=35` sparse readout while the **`56%` ANE half** still runs the dense `253`-token final block.
  - **`AS-10L256` (`N=256`):** `MPS dense = 372.4 ms` → `MPS Q=35 = 347.4 ms` (**`1.07×`**) → **`Hybrid (56% ANE dense + 44% MPS Q=35) = 173.2 ms`** (**`2.01×`** vs `MPS Q=35`).
  - **`AS-4L160` (`N=256`):** `MPS dense = 93.8 ms` → `MPS Q=35 = 79.0 ms` (**`1.19×`**) → **`Hybrid = 49.0 ms`** (**`1.61×`** vs `MPS Q=35`; because `Q=35` sped up the MPS split by `1.19×`, the `56/44` split is now slightly ANE-heavy on `4L160`, leaving a minor future optimization to either add `Q=35` to `ane.py` or shift `4L160`'s split toward `~50/50`).
- **Deterministic `MovegenBudget` vs legacy wall-clock timers on M4 (128 real `bag==0` worlds forked from `bag 1–2`, `10t`):** `movegen_budget=32000` is **`2.1–2.4×` faster** than legacy `50/150 ms` timers (`582 / 464 / 352 / 142 ms` vs `1,246 / 972 / 781 / 335 ms`), and `movegen_budget=8000` runs in `72–261 ms` per 128-world batch.

### 9.2 Native M4 Single-Stream Benchmarks (`v1.2` & Rung 13 `late_eg_retry`, `--workers 1`)

All runs use `VAL_SEED=100_000, pair_offset=0`, `--device mps --workers 1`, and `--search-threads 10` (for search runs) directly against `MacondoZig v1.0.2 bestbot-infer` (`--macondo-threads 4`, `trunc=0`):

| Mode (`VAL_SEED=100_000`, `pair_offset=0`) | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS | MPS Driver | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.2` Single-Pass Ensemble** *(Hybrid ANE+MPS)* | `48g` (`24p`) | **`159.2 ms`** *(vs `v1.1` `162.4`)* | **`158.0 ms`** *(vs `163.4`)* | `165.6 ms` | `1,239 MB` | `1,228 MB` | `v12_ane_singlepass_ens3_24p.json` |
| `v1.2` Single-Pass Ensemble *(pure MPS, `ZEROBERRY_NO_ANE=1`)* | `48g` (`24p`) | `204.2 ms` *(vs `v1.1` `220.6`, **`1.08×`**)* | `206.0 ms` *(vs `218.2`)* | `209.8 ms` | `1,049 MB` | `1,252 MB` | `v12_mps_singlepass_ens3_24p.json` |
| `v1.1` Full Search *(pure MPS, `4t`, §7.1)* | `8g` (`4p`) | `13.74 s` | `10.02 s` | `23.94 s` | `3,569 MB` | `2,354 MB` | `r8_z4a_vs_bestbot_t4_4p.json` |
| `v1.1` Full Search *(Hybrid ANE+MPS, `10t`, §8.1)* | `8g` (`4p`) | `7.66 s` | `5.74 s` | `13.62 s` | `3,753 MB` | `2,393 MB` | `v11_ane_hybrid_vs_bestbot_t4_4p.json` |
| **`v1.2` Full Search** *(pure MPS `10t`, `ZEROBERRY_NO_ANE=1`)* | `8g` (`4p`) | **`8.05 s`** | **`5.51 s`** | `28.81 s` | `3,732 MB` | `2,386 MB` | `v12_mps_vs_bestbot_t4_4p.json` |
| **`v1.2` Full Search** *(Hybrid ANE+MPS, `10t`)* | `8g` (`4p`) | **`5.35 s`** | **`3.03 s`** | `25.22 s` | `3,573 MB` | **`1,329 MB`** | `v12_ane_vs_bestbot_t4_4p.json` |
| **`v1.2 + R13 --search-late-eg-retry`** *(Hybrid ANE+MPS, `10t`)* | `8g` (`4p`) | **`5.38 s`** | **`3.10 s`** | **`22.90 s`** | `3,706 MB` | **`1,296 MB`** | `v12_ane_retry_vs_bestbot_t4_4p.json` |
| *Same-run `MacondoZig v1.0.2 bestbot-infer` (`4t`, `trunc=0`)* | `8g` (`4p`) | *`3.76 s`* | *`3.27 s`* | *`5.64 s`* | *`790 MB`* | — | *(from `v12_ane_vs_bestbot_t4_4p.json`)* |

- **Median move time milestone:** **`v1.2` Hybrid ANE+MPS (`3.03 s` p50) is now faster at the median than same-run 4-thread `bestbot-infer` (`3.27 s` p50)** on the exact same base M4 Mac Mini (and within `1.09×` of the larger 24g `bestbot-infer 4t` baseline `2.77 s` p50), cutting mean latency **`1.43×`** and median **`1.89×`** vs `v1.1` ANE+MPS (`7.66 s / 5.74 s`), and **`12.2×` mean / `28.8×` median** vs `v1.0` (`65.5 s / 87.3 s`).
- **Factoring `v1.1 → v1.2` vs Hybrid ANE+MPS on the 8g match:** Comparing pure MPS `v1.1 (4t)` → `v1.2 (10t)` cuts latency **`1.71×` mean / `1.82×` p50** (`13.74/10.02 s → 8.05/5.51 s`, combining `v1.2`'s algorithmic changes with `4t → 10t`). Adding Hybrid ANE+MPS on top of `v1.2` pure MPS (`10t`) delivers another **`1.51×` mean / `1.82×` p50** (`8.05/5.51 s → 5.35/3.03 s`; exact `8052.0 / 5346.4 = 1.506×`). *(MPS driver memory dropped to `~1.3 GB` in the `v1.2` Hybrid 8g runs and both `v1.2` `VAL_SEED + 500` runs; the `2,386 MB` peak in `v12_mps_vs_bestbot_t4_4p` occurred on its slightly different Game 7 trajectory rather than a systematic Hybrid-vs-MPS memory gap.)*
- **Why `v1.2` `p95` (`25.22 s`) exceeded `v1.1` (`13.62 s`) on these 4 pairs:** Pair 3 (`seed=100003`) flipped from two >100-pt blowouts in `v1.1` (`-134`, `-118`, which early-exited `bag <= 7` via `decided_wp_thresh`) to two contested games in `v1.2` (`-24`, `+63`) that executed full `bag <= 7` all-legal PEG v2 (`v1.2` overall `62.5%` WR, `+22.5` spread vs `v1.1` `50.0%`, `-1.1`). On the controlled `VAL_SEED + 500` reference game below (same board trajectory through `bag=3`), `v1.2` cuts `p95` from `11.98 s → 9.22 s` (`8.15 s` with `late_eg_retry`).
- **Single-pass `Q=35` impact (`48g`):** On pure MPS, `Q=35` cuts single-pass ensemble latency **`1.08×`** (`220.6 → 204.2 ms` mean, `218.2 → 206.0 ms` p50). On Hybrid ANE+MPS, `K=24` (`bs_ane=8`, `round(24 * 0.56) // 8 * 8 = 8`) splits `8` items to dense ANE and `16` items to `Q=35` MPS, trimming latency from `162.4 → 159.2 ms` mean (`163.4 → 158.0 ms` p50, `-3.3%` median).

### 9.3 Exact Reference Game Waterfall (`VAL_SEED + 500`) & Rung 13 `late_eg_retry` on M4

All runs below use the exact same `VAL_SEED + 500` game as §4, §7.3, and §8.2 (`--device mps --search-threads 10` for `v1.2`; `v1.2` finishes in `11` turns instead of `12` because its `bag=3`/`bag=0` line goes out on ply 20, omitting `v1.1`'s trivial `0.5 ms` ply 22 go-out — total wall times are directly comparable):

| Stage (`VAL_SEED + 500`) | `v1.1` MPS-only (`4t`, 12t) | `v1.1` Hybrid (`10t`, 12t) | `v1.2` Pure MPS (`10t`, 11t) | `v1.2` Hybrid (`10t`, 11t) | `v1.2 + late_eg_retry` (`10t`, 11t) | % of `v1.2+retry` |
|---|---:|---:|---:|---:|---:|---:|
| **`ZeroBerry-Q` (root + inner)** | `41.60 s` | `29.10 s` | `19.62 s` | **`16.02 s`** | **`11.77 s`** | `32.9%` |
| **`ZeroBerry-AS 10L` (root + leaves)** | `32.62 s` | `16.65 s` | `21.61 s` | **`11.33 s`** | **`11.35 s`** | `31.7%` |
| — AS-10L root (`K=24` + `bag<=7` all-legal) | `5.41 s` | `3.14 s` | `5.07 s` | `3.00 s` | `3.00 s` | `8.4%` |
| — AS-10L search leaves | `27.21 s` | `13.50 s` | `16.54 s` | `8.33 s` | `8.34 s` | `23.3%` |
| **`ZeroBerry-AS 4L160` rollout** | `26.56 s` | `15.84 s` | `9.65 s` | **`6.37 s`** | **`4.70 s`** | `13.1%` |
| **CPU C exact endgame solver*** | `19.90 s` | `9.74 s` | `7.22 s` | **`7.37 s`** | **`8.84 s`** | `24.7%` |
| **CPU C MAGPIE fork / step / pool** | `2.00 s` | `1.32 s` | `0.87 s` | `0.87 s` | `0.82 s` | `2.3%` |
| **`ZeroBerry-Belief v2` + `CachedVLeaf`** | `0.81 s` | `0.82 s` | `0.86 s` | `0.84 s` | `0.86 s` | `2.4%` |
| **Total agent wall time** | **`124.55 s`** | **`68.91 s`** | **`56.68 s`** | **`39.56 s`** | **`35.82 s`** | **`20.8×` vs `v1.0` (`745.18 s`)** |
| **Per-move mean / p50 / p95 / max** | `10.38 / 8.93 / 23.10 / 29.79 s` | `5.74 / 5.58 / 11.98 / 14.11 s` | `5.15 / 4.16 / 12.78 / 14.69 s` | **`3.60 / 2.61 / 9.22 / 11.66 s`** | **`3.26 / 2.51 / 8.15 / 9.57 s`** | — |
| **Peak RSS / MPS Driver** | `1,640 / 1,360 MB` | `1,992 / 2,420 MB` | `1,503 / 1,297 MB` | **`1,647 / 1,332 MB`** | **`1,517 / 1,332 MB`** | — |

*\*Stage timers exceed total wall time (`~106–108%` across the `v1.2` columns) because late-game C endgame solving overlaps concurrently with GPU/ANE rollouts on mixed `bag==0` / `bag>0` plies. Telemetry on `v1.2`: `8` midgame EOC early exits saving `7,776` worlds (`AS-10L` leaves dropped `18,816 → 12,192`, `AS-4L160` rollouts dropped `77,493 → 31,752`, `CoarseQHead` fired on `119` calls). Raw JSONs: `v12_ane_profile_1g_t10.json`, `v12_ane_retry_profile_1g_t10.json`, `v12_mps_profile_1g_t10.json`.*

- **Rung 13 `--search-late-eg-retry` verdict on Apple M4:** Unlike uncontended H100 (where `late_eg_retry` was `2.12×` faster in Stage 2b `Rollout-AS` but `0.74–0.76×` slower in Stage 2a Q-only screens because GPU Q-only plies took only ~2 ms), on M4 (fast 10-core CPU vs slower consumer GPU) **`late_eg_retry` is a net speedup on the controlled late-game profile and neutral-to-helpful in the 8-game match**:
  - On `VAL_SEED + 500`, `late_eg_retry` cuts total wall time **`-9.5%`** (`39.56 s → 35.82 s`), cutting `bag=11` from `3.69 s → 3.09 s` (`1.20×`) and the worst `bag=3` turn from `11.66 s → 9.57 s` (`1.22×`): spending `+1.47 s` extra on C endgame retries (`7.37 → 8.84 s`, overlapped with GPU/ANE) eliminated **`-6.00 s`** of neural rollout work (`Q` inner calls `110 → 72`, `15.89 → 11.56 s`; `AS-4L160` items `31,752 → 22,344`, `6.37 → 4.70 s`).
  - On the 8-game match vs `bestbot-infer 4t` (`7/8` games score-identical), mean/p50 were essentially flat (`5.35/3.03 s` vs `5.38/3.10 s`, within single-game variance on Game 7 where the trajectory diverged), while `p95` was `-2.32 s` lower (`25.22 → 22.90 s`).

### 9.4 Rung 12 Gate G0 Strip Mixer / `15×15` Mixer Microbenchmark (M4 MPS FP16)

Command: `.venv/bin/python scripts/bench_strip_mixer_g0.py --device mps --out runs/r12-g0-strip-bench/m4_mps_g0.json` (40 interleaved steady-state rounds per batch size, MPS FP16 `autocast`):

| Variant (`p50` ms / speedup vs dense ref) | `4L160` `B=64` | `4L160` `B=128` | `4L160` `B=256` | `4L160` `B=512` | `4L192` `B=64` | `4L192` `B=128` | `4L192` `B=256` | `4L192` `B=512` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `as_full_dense` *(ref for `as_*`)* | `27.32` (`1.00×`) | `54.21` (`1.00×`) | `131.04` (`1.00×`) | `263.49` (`1.00×`) | `31.05` (`1.00×`) | `61.06` (`1.00×`) | `150.95` (`1.00×`) | `303.36` (`1.00×`) |
| **`as_full_sparse_last` (`Q=35`, zero retrain)** | `23.15` (**`1.18×`**) | `45.87` (**`1.18×`**) | `110.04` (**`1.19×`**) | `221.05` (**`1.19×`**) | `26.43` (**`1.17×`**) | `51.73` (**`1.18×`**) | `126.87` (**`1.19×`**) | `254.70` (**`1.19×`**) |
| `trunk_4L_global_dense` *(ref for `trunk_*`)* | `23.71` (`1.00×`) | `46.77` (`1.00×`) | `115.33` (`1.00×`) | `232.01` (`1.00×`) | `26.83` (`1.00×`) | `52.66` (`1.00×`) | `133.15` (`1.00×`) | `267.85` (`1.00×`) |
| `trunk_GMMG_rowcol15` *(hybrid mixer)* | `20.57` (`1.15×`) | `40.46` (`1.16×`) | `98.11` (`1.18×`) | `197.64` (`1.17×`) | `24.39` (`1.10×`) | `47.99` (`1.10×`) | `117.77` (`1.13×`) | `236.54` (`1.13×`) |
| `trunk_MMMM_rowcol15` *(4L mixer ceiling)* | `17.51` (`1.35×`) | `34.23` (`1.37×`) | `80.75` (`1.43×`) | `162.65` (`1.43×`) | `21.94` (`1.22×`) | `43.29` (`1.22×`) | `102.19` (`1.30×`) | `204.99` (`1.31×`) |
| `trunk_GMMG_strip_k29` *(hybrid strip conv)* | `21.39` (`1.11×`) | `42.16` (`1.11×`) | `101.35` (`1.14×`) | `203.98` (`1.14×`) | `25.52` (`1.05×`) | `49.95` (`1.05×`) | `121.61` (`1.09×`) | `244.16` (`1.10×`) |
| `trunk_MMMM_strip_k29` *(4L strip ceiling)* | `19.09` (`1.24×`) | `37.61` (`1.24×`) | `87.23` (`1.32×`) | `175.40` (`1.32×`) | `24.14` (`1.11×`) | `47.22` (`1.11×`) | `109.87` (`1.21×`) | `219.85` (`1.22×`) |
| **`trunk_4L_half_attn`** *(bitter-lesson ctrl)* | `18.38` (**`1.29×`**) | `35.72` (**`1.31×`**) | `90.22` (**`1.28×`**) | `182.87` (**`1.27×`**) | `21.66` (**`1.24×`**) | `42.44` (**`1.24×`**) | `107.62` (**`1.24×`**) | `217.39` (**`1.23×`**) |
| **`trunk_3L_global`** *(depth ctrl)* | `17.86` (**`1.33×`**) | `35.16` (**`1.33×`**) | `86.61` (**`1.33×`**) | `174.25` (**`1.33×`**) | `20.21` (**`1.33×`**) | `39.59` (**`1.33×`**) | `100.03` (**`1.33×`**) | `201.10` (**`1.33×`**) |
| `trunk_4L_ffn_only_ceil` *(no attention)* | `10.10` (`2.35×`) | `19.52` (`2.40×`) | `51.69` (`2.23×`) | `104.62` (`2.22×`) | `13.13` (`2.04×`) | `25.59` (`2.06×`) | `67.14` (`1.98×`) | `134.98` (`1.98×`) |

- **Gate G0 takeaway on Apple Silicon:** Unlike H100 CUDA BF16 (where FlashAttention-3 Tensor Core fusion made strip/row-col mixers `0.50–0.86×` *slower* than global SDPA), on M4 MPS FP16 the hybrid mixers (`GMMG_rowcol15` `1.10–1.18×`, `GMMG_strip_k29` `1.05–1.14×`) do edge out dense global SDPA. However, **both `GMMG` hybrids still lose across every batch size (`64..512`) and width (`4L160`, `4L192`) to simple bitter-lesson controls** (`3L_global` `1.33×`, `4L_half_attn` `1.23–1.31×`). Even the pure-mixer 4-layer ceilings (zero global attention) mostly fail to beat `3L_global`: `MMMM_strip_k29` (`1.11–1.32×`) trails `3L_global` everywhere, and `MMMM_rowcol15` trails `3L_global` on `4L192` (`1.22–1.31×`) while edging ahead only on `4L160` (`1.35–1.43×` vs `1.33×`). Separately, exact zero-retraining `Q=35` (`as_full_sparse_last`) already captures **`1.17–1.19×` end-to-end** on the full `AS` model (`as_full_dense`) with zero architectural change or retraining — confirming Gate G0's rejection on consumer hardware as well as H100.

### 9.5 Exact `v1.2` Apple Silicon Command
```bash
./scripts/setup_magpie.sh && make all
.venv/bin/python scripts/download_weights.py --revision v1.2
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.2/nwl23 \
  --macondo-bot bestbot-infer --macondo-threads 10 \
  --device mps --workers 1 --search-threads 10 --split val --pairs 4
# Add --search-late-eg-retry for the Rung 13 late-game retry variant
```

---

## 10. `Zeroberry v1.5` + MIT Blood Solver, Fused Metal Shaders, & CoreML Batch/Sparse ANE (2026-12-27)

Synced to `59d6f43` (`v1.5` weights `int3/zeroberry@v1.5`, Rung 22–23 MIT Blood endgame/PEG solver compiled natively for macOS ARM64 with `--opt 3 --lto full`), profiled the untouched `v1.5` M4 waterfall across 4 full games (`VAL_SEED + 500..503`, `51` turns), and landed a second wave of precision-preserving Apple Silicon optimizations (zero quantization, zero search-budget cuts):

### 10.1 Precision-Preserving M4 Optimizations

1. **Fused Metal shaders via `torch.mps.compile_shader` (`zeroberry/models/metal_kernels.py`):**
   - `coarse_q_score_8_32`: register-packed Metal kernel fusing `CoarseQHead.forward` (`n_lv=8, d_h=32`) directly from raw `uint8`/`int32` CSR arrays to FP32 scores — **`19.07 ms → 0.60 ms` (`31.8×` faster)** on `237k` moves, with tighter CPU FP32 parity (`max |Δ| = 4.80e-2` vs `7.05e-2` for PyTorch MPS FP16) because intermediate accumulation stays in FP32.
   - `as_sq_pcs_feats` & `q_sq_feats`: fuse 27-bit cross-set bitmask unpacking (and `playable_cs` per-square features + single concatenated linear projection) into one contiguous `[N, 225, 62|63|129]` FP16 pass (**`2.3–3.1×` faster** `embed_tokens`).
   - Replaced the 7-sync FineQ scatter loop in `_score_moves_chunk_with_h32` with a zero-sync, bit-deterministic `[T, 7, d_sq]` `index_copy_` implementation (**`3.8×` faster** FineQ on MPS) and added a CPU `np.argpartition` fast path to `select_coarse_topk`.
2. **CoreML ANE batch dispatch, exact `Q=35` sparse readout, & fused QKV (`csrc/coreml_ane.m`, `zeroberry/models/ane.py`):**
   - Switched `cmane_predict_*_batches` from sequential per-batch `predictionFromFeatures:` to `predictionsFromBatch:options:error:` (`MLArrayBatchProvider`), eliminating `~0.20 ms/batch` inter-batch ANE bubbles (**`+7.3%`** on `Q-4L192`, **`+10.9%`** on `AS-4L160`, **`+2.7%`** on `AS-10L256`).
   - Exported exact `Q=35` sparse-readout final block (`_ANEAfterStateCoreSparse`, pure-ANE `[B, D, 225] @ [B, 225, 7]` gather) to CoreML (`+21%` pure ANE on `AS-4L160`, `+8%` on `AS-10L256`; unused slots always select a real board token with `0.0` weight in `np_w7` so FP16 LayerNorm never sees zero variance on pass/exchange moves).
   - Fused QKV `Conv2d` for `d_model <= 160` (`+6.4%` on `AS-4L160`; kept separate Q/K/V for `d >= 192` where `3*d` spills ANE SRAM).
3. **Zero-gap hybrid ANE+MPS pipelining (`policy.py`, `afterstate.py`, `belief.py`, `rack_infer.py`):**
   - Enabled ANE pipelining under `CoarseQ` with upfront FIFO job queuing on a persistent `ThreadPoolExecutor(1)`, lazy CSR move H2D transfer (hiding H2D behind ANE), and `O(1)` contiguous CSR slicing for subset `live_envs` (eliminating `3.2 ms` NumPy boolean-mask copies). Combined `ZeroBerry-Q` (`B=256`) dropped **`104.6 → 61.3 ms` (`1.71×`)**.
   - Added ensemble-wide ANE+MPS pipelining across all 3 `AS-10L` models + fused `2×N` TTA (`K=24 ens3+TTA`: **`151.3 → 97.5 ms`**, **`1.55×`**), enabled ANE for `use_opp_belief` models, and stopped padding inactive `live_envs` slots on MPS/CPU in `belief.py` / `rack_infer.py`.
4. **Native ARM64 Blood endgame/PEG solver (`solvers/blood_endgame/build.sh`, `eval_vs_macondo.py`, `web_server.py`):**
   - Built `libblood_endgame.so` natively for macOS ARM64 with `--opt 3 --lto full` (`~2%` LTO win, `5.7–6.0×` scaling across M4's 4P+6E cores; `2.0–2.8×` faster than MAGPIE on M4 at parity-matched Rung 23 budgets) and wired all Rung 23 Blood CLI flags through `eval_vs_macondo.py` and `web_server.py`.

### 10.2 Native M4 Single-Stream Benchmarks (`v1.5`, `--workers 1`, `VAL_SEED=100_000`)

| Mode (`VAL_SEED=100_000`, `pair_offset=0`) | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS | MPS Driver | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.5` Single-Pass Ensemble** *(Hybrid ANE+MPS + Metal)* | `48g` (`24p`) | **`102.7 ms`** *(was `159.2` `v1.2`)* | **`102.6 ms`** *(was `158.0`)* | **`106.0 ms`** | `1,078 MB` | `1,220 MB` | `v15_m4opt_singlepass_ens3_24p.json` |
| **`v1.5` Full Search + Belief + Blood** (`10t`, `V4` budgets, vs `bestbot-infer 10t`) | `8g` (`4p`, `97mv`) | **`2.88 s`** *(was `5.35 s` `v1.2`, `7.66 s` `v1.1`)* | **`1.71 s`** *(was `3.03 s` `v1.2`, `5.74 s` `v1.1`)* | **`8.95 s`** *(was `25.22 s` `v1.2`)* | `3,367 MB` | `1,344 MB` | `v15_m4opt_blood_vs_bestbot_t10_4p.json` |
| *Same-run `MacondoZig v1.0.2 bestbot-infer` (`10t`, all cores, `trunc=0`)* | `8g` (`4p`, `97mv`) | *`2.17 s`* | *`1.76 s`* | *`3.27 s`* | *`1,236 MB`* | — | *(from `v15_m4opt_blood_vs_bestbot_t10_4p.json`)* |
| *Same-run `MacondoZig v1.0.2 bestbot-infer` (`4t`, `trunc=0`)* | `8g` (`4p`, `97mv`) | *`3.44 s`* | *`2.81 s`* | *`5.37 s`* | *`834 MB`* | — | *(from `v15_m4opt_blood_vs_bestbot_t4_4p.json`)* |
| *`MacondoZig v1.0.2 bestbot-infer` (`10t`, `trunc=0`, 24g vs single-pass)* | `24g` (`12p`, `285mv`) | *`2.77 s`†* | *`1.85 s`* | *`3.18 s`* | *`1,463 MB`* | — | `bestbot_infer_t10_12p.json` |

- **All-cores (`10t` vs. `10t`) comparison:** Giving `bestbot-infer` all 10 M4 cores (`--macondo-threads 10`) speeds it up **`1.58×` mean / `1.60×` p50** over `4t` on the exact same 8 games (`3.44 / 2.81 s → 2.17 / 1.76 s`, identical game scores and mode counts), and trims `p50` / `p95` over `8t` (`1.97 / 3.51 s → 1.85 / 3.18 s` over 24g; †the 24g `10t` mean of `2.77 s` was pulled up by an uncapped endgame/PEG outlier on a diverged single-pass game trajectory). Against all-cores `10t` `bestbot-infer` on the exact same 8 games, **`v1.5 + Blood` (`2.88 s` mean / `1.71 s` p50) edges it out at the median (`1.71 s` vs. `1.76 s`) while trailing `1.32×` on mean (`2.88 s` vs. `2.17 s`) due to late-game `p95` tail turns (`8.95 s` vs. `3.27 s`)** — cutting `v1.0` latency **`22.8×` mean / `51.1×` median** (`65.5 s / 87.3 s → 2.88 s / 1.71 s`).
- **Single-pass milestone:** `v1.5` Single-Pass Ensemble (`102.7 ms` mean / `102.6 ms` p50) is **`1.55×` faster** than `v1.2` (`159.2 ms`) and **`2.30×` faster mean / `2.58×` faster median** than `macondo-tf` on CoreML (`236.4 ms / 265.0 ms`).

### 10.3 Controlled 4-Game Waterfall (`VAL_SEED + 500..503`, 51/51 Identical Moves)

Every run below executed the exact same 51 moves across 4 complete games (`--device mps --search-threads 10`):

| Stage (`VAL_SEED + 500..503`, 51 identical moves) | Untouched `v1.5` (MAGPIE) | M4-Opt `v1.5` (MAGPIE) | **M4-Opt `v1.5` + Blood** | Speedup (vs Base) |
|---|---:|---:|---:|---:|
| **`ZeroBerry-Q` (root + inner)** | `74.97 s` | `53.50 s` | **`53.56 s`** | **`1.40×`** |
| **`ZeroBerry-AS 10L` (all)** | `50.30 s` | `44.82 s` | **`44.85 s`** | **`1.12×`** *(root K=24: **`1.55×`**)* |
| **`ZeroBerry-AS 4L160` rollout** | `30.86 s` | `24.68 s` | **`23.78 s`** | **`1.30×`** |
| **`ZeroBerry-Belief v5 + NML2` + `CachedVLeaf`** | `4.72 s` | `3.67 s` | **`3.66 s`** | **`1.29×`** |
| **CPU C MAGPIE movegen / fork / afterstate** | `3.97 s` | `3.99 s` | **`4.01 s`** | `0.99×` |
| **CPU C exact endgame solver*** | `22.43 s` | `22.74 s` | **`12.11 s`** | **`1.85×`** |
| **Total agent wall time (4g, 51 turns)** | **`175.46 s`** | **`143.05 s`** (`1.23×`) | **`135.06 s`** | **`1.30×` (`-23.0%`)** |
| **Per-move mean / p50 / p95 / max** | `3.44 / 2.96 / 10.62 / 18.48 s` | `2.81 / 2.49 / 9.18 / 14.09 s` | **`2.65 / 2.49 / 7.30 / 12.39 s`** | **`1.46×` p95 / `1.49×` max** |

*\*Stage timers exceed total wall time because C endgame solving overlaps concurrently with GPU/ANE rollouts on mixed `bag==0`/`bag>0` plies.*

### 10.4 Exact `v1.5` + Blood Apple Silicon Command
```bash
./scripts/setup_magpie.sh && make all
./solvers/blood_endgame/build.sh
.venv/bin/python scripts/download_weights.py --revision v1.5
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.5/nwl23 \
  --eg-backend blood \
  --blood-late-s1-budget 250 --blood-late-budget 2000 --blood-bag12-budget 8000 \
  --blood-late-line-cache --blood-peg-bag12 --blood-peg-budget 2048 \
  --macondo-bot bestbot-infer --macondo-threads 10 \
  --device mps --workers 1 --search-threads 10 --split val --pairs 4
```

---

## 11. `Zeroberry v1.6` Apple Silicon Optimization & Full MIT Blood Engine Migration (2026-12-28)

Synced to `b2e5c32` (`v1.6`, Rung 28 Blood upgrades: open-hands `ZeroBerryEG0Net` for `bag 3..7` pre-endgame lookahead, `2×` midgame rollout budgets, honest `bag == 2` 1-tile opponent rechecks), eliminated the new M4 `EG0Net` bottleneck, and replaced **all** remaining MAGPIE / GPL runtime dependencies (Layer 1 endgame + Layer 2 Scrabble board/movegen/CRN forks/AfterstatePool/CGP/match runner) with a unified clean-room MIT Blood engine (`build/libblood_endgame.{dylib,so}`, 797 KB).

### 11.1 `ZeroBerryEG0Net` M4 Acceleration & Q-Skipping

1. **Fused Metal `eg0_sq_pcs_feats` shader (`zeroberry/models/metal_kernels.py`, `zeroberry/models/eg0.py`):** Fused the 187-channel `[N, 225, 187]` FP16 board + playable-cross-set + waiting-player cross-set feature packing into one Metal kernel, cached the concatenated input projection weight (`_eval_sq_pcs_w_cache`), and added exact sparse `Q=28` final-block readout (`max |Δ| = 0.00e+00` vs dense CPU FP32).
2. **Native FP16 trunk + FP32 head & Hybrid CoreML ANE (`csrc/coreml_ane.m`, `zeroberry/models/ane.py`, `zeroberry/eg0_inner.py`):** Replaced `EG0Net`'s FP32 `bs=1024` MPS path (which spiked MPS driver memory to `7,458 MB`!) with native FP16 trunk + FP32 head and a hybrid CoreML ANE (`ANEEG0Runner`, `Q=28`, fused QKV `d=160`, `bs=8`) + MPS (`bs=256`, `ane_frac=0.56`) split — cutting `ZeroBerryEG0Net` **`5.0×`** (`85.64 s → 17.36 s`) and slashing MPS driver memory **`5.7×`** (`7,458 MB → 1,305 MB`).
3. **Zero-duplicate `Q` scoring (`zeroberry/models/afterstate.py`, `zeroberry/eg0_inner.py`):** Passed `precomputed_q` into `pol.score_top_k` inside `q_as4` and skipped `ZeroBerry-Q` entirely when `max_n_leg <= K`.

### 11.2 Clean-Room MIT Blood Scrabble Engine (Zero MAGPIE in Native Runtime)

Implemented the full Scrabble engine in `solvers/blood_endgame/src/{rng,klv,engine,engine_api}.blood` using a stateless-slice double-buffered FFI architecture (zero global mutable state, 544-byte L1-resident `EngineState`, single-pass cross-set reuse across movegen + observation extraction, parallel `AfterstatePool` parent precomputation + incremental `cs_apply_move`, unified WDL/MTD-f/null-window endgame solver). Differential-fuzzed to **100% bit-exact parity** against `libmagpie_rl.dylib` (30,000 `xoshiro` seeds, 40 full paired games with exchanges/passes/endgames, all 5 CRN/bag1/bag2 fork modes, 3,000 afterstates, CGP loading, and 390 formatted moves) before deleting `csrc/magpie_rl.{c,h}`, `csrc/patches/`, `csrc/LICENSE`, and `scripts/setup_magpie.sh`. All 150 `pytest` unit/integration tests pass with zero MAGPIE binary.

### 11.3 Controlled 4-Game `v1.6` Waterfall (`VAL_SEED + 500..503`, `10t`, `eg_backend=blood_late`)

| Stage (`VAL_SEED + 500..503`, 4 games) | Untouched `v1.6` (MAGPIE, 52 mv) | M4-Opt `v1.6` (MAGPIE, 52 mv) | **M4-Opt `v1.6` (100% MIT Blood, 51 mv)** | Notes |
|---|---:|---:|---:|---|
| **`ZeroBerryEG0Net` GPU/MPS** | `85.64 s` (`26.2%`) | `17.18 s` (`6.9%`) | **`17.36 s`** (`6.8%`) | **`4.93×` faster** (Metal + ANE + FP16) |
| **`ZeroBerry-AS 4L160` rollout** | `95.69 s` | `92.28 s` | **`93.41 s`** (`36.7%`) | `599k` items (`0.156 ms/item`, ~90% M4 ceiling) |
| **`ZeroBerry-Q` (root + inner)** | `66.08 s` | `62.26 s` | **`58.32 s`** (`22.9%`) | `Q`-skip + `precomputed_q` |
| **`ZeroBerry-AS 10L` (all)** | `54.78 s` | `54.63 s` | **`54.50 s`** (`21.4%`) | `70k` leaves + root `K=24` / `bag<=7` |
| **Engine movegen / fork / afterstate** | `7.08 s` | `5.51 s` | **`9.44 s`** (`3.7%`) | `fork/step 8.16 s` + `AfterstatePool 1.29 s` |
| **Endgame solver (late + `bag==0` root)** | `8.59 s` | `8.32 s` | **`8.40 s`** (`3.3%`) | Blood late `7.50 s` + Blood `bag==0` `0.90 s` |
| **Total agent wall time (4 games)** | **`326.35 s`** | **`247.28 s`** (`1.32×`) | **`254.21 s`** (`1.28×`) | **-72.1 s (-22.1%)**, 100% MIT |
| **Per-move mean / p50 / max** | `6.28 / 1.75 / 93.1 s` | `4.76 / 1.68 / 57.3 s` | **`4.98 / 1.71 / 61.6 s`** | **`1.51×` lower max** |
| **MPS Driver Peak Memory** | `7,458 MB` | `1,306 MB` | **`1,305 MB`** | **`5.71×` lower** |

### 11.4 Native M4 Single-Stream Benchmarks (`v1.6`, 100% MIT Blood, `--workers 1`, `VAL_SEED=100_000`)

| Mode (`VAL_SEED=100_000`, `pair_offset=0`) | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS | MPS Driver | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v1.6` Single-Pass Ensemble** *(100% MIT Blood + ANE/MPS/Metal)* | `48g` (`24p`) | **`106.0 ms`** | **`106.0 ms`** | **`113.8 ms`** | `917 MB` | `1,220 MB` | `v16_blood_singlepass_ens3_24p.json` |
| **`v1.6` Full Search + Belief + EG0Net** *(100% MIT Blood, `10t`, `2×` rollouts)* | `8g` (`4p`, `97mv`) | **`4.71 s`** | **`2.59 s`** | **`10.98 s`** | `2,985 MB` | `1,345 MB` | `v16_blood_vs_bestbot_t10_4p.json` |
| *Same-run `MacondoZig v1.0.2 bestbot-infer` (`10t`, all cores, `trunc=0`)* | `8g` (`4p`, `98mv`) | *`1.88 s`* | *`1.88 s`* | *`3.09 s`* | *`1,233 MB`* | — | *(from `v16_blood_vs_bestbot_t10_4p.json`)* |

- `v1.6` intentionally doubles midgame rollout budgets (`2×` worlds) and adds `ZeroBerryEG0Net` `bag 3..7` lookahead over `v1.5` (beating `v1.5` by `+3.56σ` on `bag ≤ 7`), which accounts for the `2.88 s → 4.71 s` mean shift on M4 even after our `5.0×` `EG0Net` speedup (`AS-4L160` + `Q` + `AS-10L` + `EG0Net` account for `88%` of wall time at ~90% of M4 silicon ceiling).

### 11.5 Exact `v1.6` (100% MIT Blood) Apple Silicon Command
```bash
./scripts/download_lexicon.sh && make all
.venv/bin/python scripts/download_weights.py --revision v1.6
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.6/nwl23 \
  --macondo-bot bestbot-infer --macondo-threads 10 \
  --device mps --workers 1 --search-threads 10 --split val --pairs 4
```
