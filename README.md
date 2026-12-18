<h1>
  <img src="web/public/zeroberry-logo.svg" alt="Zeroberry" width="42" align="absmiddle" />
  Zeroberry
</h1>

**A strictly zero-prior self-play crossword board-game AI.**

Zeroberry learns to play Scrabble-style crossword board games (`NWL23`) from scratch using **only the game rules and self-play** — zero KLV2 leave tables, zero static equity heuristics, zero hand-crafted strategy features, and permutation-invariant move scoring verified by unit tests.

On strictly held-out paired games (`TEST_SEED = 42`), **Zeroberry `v1.0`** decisively beats both **`macondo-tf`** (pure single-pass neural vs. neural, zero search, zero endgame solver) and **`MacondoZig v1.0.2 bestbot-infer`** with no binding wall-clock cap (`5–14` ply Stop99 simulation + `200`-budget rack inference, `0 / 68,486` inference truncations, `600s`/move ceiling).

- **Interactive browser demo & game analyzer (100% client-side):** [int3.github.io/zeroberry](https://int3.github.io/zeroberry/)
- **Pre-trained weights (`v1.0` / `NWL23`, MIT):** [huggingface.co/int3/zeroberry](https://huggingface.co/int3/zeroberry)
- **Full Rung 7 report & methodology:** [notes/rung7-report.md](notes/rung7-report.md)
- **Apple Silicon (M4 Mac Mini) benchmark & profiling report:** [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md)
- **Chronological progression (Rung 0 → Rung 7) & notes index:** [notes/README.md](notes/README.md)
- **Future improvements roadmap (Rung 8+ audit):** [notes/future-improvements-audit.md](notes/future-improvements-audit.md)

---

## Headline Results (`TEST_SEED = 42`, Strictly Zero-Prior)

All benchmarks use paired seeds (identical tile order, swapped seats) on `NWL23`. The headline `bestbot-infer` match was pre-registered at a fixed `4,096` pairs (`8,192` games) on an untouched seed slice (`pair_offset = 20000`) with zero peeking or pooling.

| Zeroberry `v1.0` Mode | Opponent | Pairs (Games) | Win Rate | Spread |
|---|---|---:|---:|---:|
| **Full Search + Belief (`v1.0`)** | **`MacondoZig v1.0.2 bestbot-infer`** (`infer=200`, `0/68,486` truncs, `600s`/mv ceiling) | `4,096` (`8,192`) | **`51.61% ± 0.83%`** (`+3.78σ`, `p=0.00015`) | **`+1.65 ± 1.42`** (`+2.28σ`) |
| **Single-Pass Neural (`Q + AS ens3 + TTA`, zero search)** | **`macondo-tf` (`9.6M`, zero EG)** | `4,000` (`8,000`) | **`51.69% ± 0.83%`** (`+3.98σ`) | **`+3.87 ± 1.46`** (`+5.19σ`) |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **Classic `HastyBot`** (`KLV2`, no PAT/pegadjust) | `10,000` (`20,000`) | **`58.27% ± 0.55%`** | **`+13.48 ± 0.96`** |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **`Greedy`** (max immediate score) | `10,000` (`20,000`) | **`73.37% ± 0.54%`** | **`+52.72 ± 1.02`** |

*(Strength evaluations were executed on 8× NVIDIA H100s for throughput; full cluster provenance and H100 timings are archived in [notes/rung7-report.md](notes/rung7-report.md). Same-machine consumer latency is measured below.)*

---

## Consumer Hardware Performance (Apple M4 Mac Mini, 16 GB)

Uncontended single-stream (`1` game at a time) wall-clock latency measured on a base **`$599` Apple M4 Mac Mini** (10-core CPU, 10-core GPU, 16 GB unified memory; PyTorch 2.16 MPS, ONNX Runtime 1.32, `MacondoZig v1.0.2` ARM64; raw JSONs in `runs/m4-mini-bench/`, full profiling breakdown in [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md)). Zeroberry times include movegen, observation building, inference/search, and `torch.mps.synchronize()`; Macondo times include movegen and evaluation (plus local loopback HTTP to ONNX Runtime for `macondo-tf`).

| Engine & Mode | Backend / Threads | Sample | Mean / Move | p50 / Move | p95 / Move | Host RSS* |
|---|---|---:|---:|---:|---:|---:|
| **Zeroberry `v1.0` Single-Pass Primary** (`Q + AS-a + TTA`, `58.27%` vs HastyBot) | PyTorch MPS (FP16) | `48g` | **`76.1 ms`** | **`74.6 ms`** | `82.4 ms` | `0.64 GB` |
| Zeroberry `v1.0` Single-Pass Primary (`Q + AS-a + TTA`) | PyTorch MPS (FP32) | `48g` | `98.8 ms` | `97.4 ms` | `109.2 ms` | `0.64 GB` |
| Zeroberry `v1.0` Single-Pass Primary (`Q + AS-a + TTA`) | PyTorch CPU (FP32, 4t / 1t) | `20mv` / `48g` | `267.5 / 458.1 ms` | `271.8 / 457.5 ms` | `274.1 / 473.1 ms` | `2.08 GB` |
| **Zeroberry `v1.0` Single-Pass Ensemble** (`Q + AS ens3 + TTA`, `51.69%` vs `macondo-tf`) | PyTorch MPS (FP16) | `48g` | **`220.6 ms`** | **`218.2 ms`** | `229.8 ms` | `0.71 GB` |
| **`macondo-tf`** (`9.6M`, zero EG; 16/16 pairs identical vs CPU) | ONNX CoreML (`MLProgram`) | `48g` | `236.4 ms` | `265.0 ms` | `272.7 ms` | `0.17 GB`† |
| `macondo-tf` (`9.6M`, zero EG) | ONNX CPU (multi-thread) | `32g` | `473.3 ms` | `539.0 ms` | `544.6 ms` | `0.17 GB`† |
| **Zeroberry Fast Consumer Search** *(strength not validated)* | PyTorch MPS (FP16), `4` C threads | `8g` (`94mv`) | **`7.50 s`** | **`7.19 s`** | `16.34 s` | `3.20 GB` |
| **Zeroberry `v1.0` Full Search + Belief** (`51.61%` vs `bestbot-infer`) | PyTorch MPS (FP16), `4` C threads | `4g` (`45mv`) | **`65.5 s`** | **`87.3 s`** | `104.3 s` | `3.35 GB` |
| **`MacondoZig v1.0.2 bestbot-infer`** (`trunc=0`) | CPU, `1` thread | `8g` (`97mv`) | `10.67 s` | `9.68 s` | `20.25 s` | `0.58 GB` |
| **`MacondoZig v1.0.2 bestbot-infer`** (`trunc=0`) | CPU, `4` threads | `24g` (`285mv`) | **`2.72 s`** | **`2.77 s`** | `4.91 s` | `0.93 GB` |
| **`MacondoZig v1.0.2 bestbot-infer`** (`trunc=0`) | CPU, `8` threads | `24g` (`285mv`) | **`1.95 s`** | **`1.97 s`** | `3.51 s` | `1.35 GB` |

*\*Host CPU `ru_maxrss` only; MPS additionally uses `~2.3 GB` in private Metal buffers during search (`torch.mps.driver_allocated_memory()`). †`macondo-zig` RSS only; the local ONNX Runtime server adds ~0.2–0.3 GB. Tail `p95` values on 4–8 game search runs carry higher variance.*

**Takeaways on consumer hardware:**
- **Single-pass neural vs. neural:** On the same M4 Mac Mini, Zeroberry `v1.0` Single-Pass Ensemble (`51.69%` WR over `macondo-tf`) is **7% faster mean / 18% faster median** than `macondo-tf` even when `macondo-tf` uses Apple CoreML (`220.6 / 218.2 ms` vs `236.4 / 265.0 ms`), and `2.15×` faster mean / `2.47×` faster median than `macondo-tf` on CPU.
- **Full search vs. `bestbot-infer`:** Full `v1.0` search is **96.4% GPU compute-bound** (`72.7%` `ZeroBerry-AS` + `23.8%` `ZeroBerry-Q`, an estimated ~200 TFLOPs across ~46k 10-layer Transformer evals per searched turn). On a base 10-core M4 GPU it takes `~65 s/move` vs. `2.7 s/move` for 4-thread `bestbot-infer` (and uncontended 1-thread `bestbot-infer` runs in `10.7 s/move` on M4 vs `40.9 s/move` under 192-worker contention on the H100 cluster). For interactive consumer play on base Apple Silicon, a single-AS **Fast Consumer Search** preset (`R1=64→R2=128`, exact flags in [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md), strength not validated) runs in **`~7.5 s/move`**. We intend to optimize full-search latency further in upcoming work (e.g., by distilling the `ZeroBerry-AS` 3-model ensemble + TTA back into a single fast model, alongside tighter pruning and smaller leaf networks).
- **PyTorch MPS vs. MLX:** Profiling and microbenchmarking confirmed PyTorch 2.16 MPS with native FP16 weights + FP32 output heads (`as_batch_size=128`, `chunk_size=16384`) is `1.23×` faster than compiled MLX 0.32.5 FP16 on `ZeroBerry-AS`, so no separate MLX backend is needed.

---

## How Zeroberry Works

Zeroberry `v1.0` combines four strictly zero-prior components trained purely from self-play (~131 MB total weights):

1. **Proposal Network (`ZeroBerryQNet`, `1.78M` params):** An encode-once 4-layer Pre-LN board Transformer with square-tile multiplicative interaction that scores all legal moves in a single forward pass to propose top-`K` candidates.
2. **Post-Move After-State Evaluator (`ZeroBerry-AS`, `3 × 7.15M` params):** A 10-layer board Transformer operating on exact post-move board geometry, cross-checks, and rule-derived playable cross-sets, distilled from multi-move 4-ply common-random-numbers (CRN) self-play rollouts.
3. **Opponent Rack-Belief Network (`Zeroberry-Belief`, `3.79M` params):** An `M=4` multiset dynamic-programming mixture conditioned on public game history and counterfactual observer `Q`-values, sampling opponent racks without replacement.
4. **Calibrated CRN Search & Pure-Rules Endgame:** Successive-halving CRN lookahead (`R1=128 → R2=256 → R3=384`) with self-play split-half calibrated shrinkage $\hat\tau(b) = (0.0098, 0.0176, 0.0341, 0.0861)$, all-legal-move pre-endgame evaluation on `bag ≤ 7`, exact `bag == 1` & `bag == 2` enumeration, and exact `bag == 0` endgame solving.

---

## Getting Started & Running Benchmarks

### 1. Setup

```bash
git clone https://github.com/int3/zeroberry.git
cd zeroberry

# Create virtualenv and install Zeroberry (add `eval` extra for onnxruntime / macondo-tf)
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,train,eval,web]"

# Clone & build pinned MAGPIE (b94dae9 + csrc/patches/), NWL23 lexicon data, and build/libmagpie_rl.{so,dylib}
./scripts/setup_magpie.sh
make all

# Verify installation with CPU unit tests
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q
```

*(On an 8×H100 Linux box, `./scripts/bootstrap_h100.sh` runs the full setup in one shot.)*

### 2. Download Pre-Trained Weights (`v1.0`)

```bash
.venv/bin/python scripts/download_weights.py --revision v1.0
```

This downloads all 6 checkpoints (`131 MB`), `tau-calibration.json`, and a self-contained `manifest.json` from [int3/zeroberry](https://huggingface.co/int3/zeroberry) into `artifacts/weights/v1.0/nwl23/` and verifies SHA256 checksums. Passing `--weights-dir artifacts/weights/v1.0/nwl23` automatically loads all checkpoints, calibrated $\hat\tau(b)$, and search/belief settings from `manifest.json` (and any individual CLI flag overrides the manifest).

### 3. Benchmark vs. Classic HastyBot & Greedy (`eval_paired.py`)

Fast single-pass zero-search evaluation (`2,000` paired validation games via `--screen`, or `10,000` held-out test pairs via `--test`):

```bash
.venv/bin/python scripts/eval_paired.py \
  --weights-dir artifacts/weights/v1.0/nwl23 \
  --screen --opponents hasty greedy --device cuda:0
```

### 4. Benchmark vs. Macondo (`macondo-tf`, `BestBot`, `bestbot-infer`)

First install the official `Macondo v1.0.2` release (`macondo` + `macondo-zig` + `data/`) into `artifacts/external/macondo/` (from [domino14/macondo v1.0.2](https://github.com/domino14/macondo/releases/tag/v1.0.2), or pass `--macondo-dir <path>`). For `macondo-tf`, also download `macondo-tf` ONNX weights from [domino14/macondo-value-nets](https://huggingface.co/domino14/macondo-value-nets) into `artifacts/external/macondo-models/` (or pass `--model-repo <path>`) and ensure `onnxruntime` is installed (`-e ".[eval]"`).

**Single-pass neural vs. `macondo-tf` (zero search, zero endgame solver):**

```bash
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.0/nwl23 --preset single-pass \
  --split val --pairs 2000 --macondo-bot macondo-tf \
  --gpus 0 --workers 8
```

**Full Zeroberry `v1.0` search + belief vs. `bestbot-infer`:**

```bash
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.0/nwl23 \
  --split val --pairs 128 --macondo-bot bestbot-infer \
  --gpus 0 --workers 16
```

*(Adjust `--gpus` and `--workers` to match your machine; `--split test --pair-offset 20000 --pairs 4096` reproduces the pre-registered held-out `TEST` run. On Apple Silicon Macs, pass `--device mps --workers 1 --search-threads 4` — e.g., `--weights-dir artifacts/weights/v1.0/nwl23 --preset single-pass --macondo-bot macondo-tf --device mps --triton-provider coreml --workers 1 --pairs 24` — and use `--amp-dtype fp32` if exact FP32 parity is desired. Override any individual knob via CLI flags, e.g. `--no-compile`, `--no-belief`, `--search-r1 64`.)*

---

## Licensing

- **Zeroberry Python codebase, neural architectures, training/evaluation scripts, documentation, and trained model weights:** [MIT License](LICENSE).
- **C engine adapter (`csrc/magpie_rl.h`, `csrc/magpie_rl.c`, `csrc/patches/`) and compiled shared library (`build/libmagpie_rl.so`):** [GNU General Public License v3.0 or later (`GPL-3.0-or-later`)](csrc/LICENSE), because `csrc/` links directly against [MAGPIE](https://github.com/jvc56/MAGPIE) (`GPL-3.0`). Note that distributing or running the Python code together with the compiled `libmagpie_rl.so` in a single combined process is governed by `GPL-3.0` as a combined work.
- **Lexicon files (`NWL23.kwg`):** Not distributed by Zeroberry; generated locally via MAGPIE's setup script and subject to NASPA's lexicon terms.
