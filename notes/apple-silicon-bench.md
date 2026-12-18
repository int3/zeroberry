# Zeroberry `v1.0` — Apple Silicon (M4 Mac Mini, 16 GB) Benchmark & Profiling Report

**Date:** 2026-12-17  
**Hardware:** Apple M4 Mac Mini (`$599` base model) — 10-core CPU (4P + 6E), 10-core GPU, 16 GB unified memory  
**Software:** macOS ARM64, Apple Clang 21 (`build/libmagpie_rl.dylib`), Python 3.13.5, PyTorch 2.16.0 (MPS), ONNX Runtime 1.32.0 (CoreML MLProgram + CPU), `MacondoZig v1.0.2` (native ARM64, `NWL23.kwg`, `NWL23.wmp`, `NWL23.klv2`)  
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
    --weights-dir artifacts/weights/v1.0/nwl23 --preset single-pass \
    --macondo-bot macondo-tf --device mps --triton-provider coreml \
    --workers 1 --search-threads 4 --pairs 24
  ```
- **Full `v1.0` search vs. `bestbot-infer`:**
  ```bash
  .venv/bin/python scripts/eval_vs_macondo.py \
    --weights-dir artifacts/weights/v1.0/nwl23 \
    --macondo-bot bestbot-infer --macondo-threads 4 \
    --device mps --workers 1 --search-threads 4 --pairs 2
  ```
- Pass `--amp-dtype fp32` to force full FP32 inference (`< 7e-6` parity vs CPU FP32) instead of the default native FP16 trunk + FP32 heads.

### Why Full Search Is Compute-Bound & Next Optimization Levers
Full `v1.0` search is **GPU compute-bound** (not memory-bandwidth- or dispatch-bound): `ZeroBerry-AS` at `bs=128` transfers ~2.0–2.3 GB (~19 ms at M4's 120 GB/s unified memory bandwidth) vs. 185 ms actual runtime (~2.8 TFLOPS sustained), with flat per-item latency from `bs=24` (`1.451 ms/item`) to `bs=128` (`1.445 ms/item`). Meaningful consumer-GPU speedups therefore require **reducing FLOPs per move**:
1. **Distilling the 3-model `ZeroBerry-AS` ensemble + transpose TTA (`6×` multiplier)** back into a single fast student model (especially for inner lookahead leaves).
2. **Smaller/shallower leaf evaluators** and/or tighter adaptive stopping / Stage-3 candidate pruning.
