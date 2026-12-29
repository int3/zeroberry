<h1>
  <img src="web/public/zeroberry-logo.svg" alt="Zeroberry" width="42" align="absmiddle" />
  Zeroberry
</h1>

**A strictly zero-prior self-play crossword board-game AI.**

Zeroberry learns to play Scrabble-style crossword board games (`NWL23`) from scratch using **only the game rules and self-play** — zero KLV2 leave tables, zero static equity heuristics, and zero hand-crafted strategy features.

On strictly held-out paired games, **Zeroberry** beats **`Macondo v1.0.2`**'s **`macondo-tf`** (pure single-pass neural vs. neural) and uncapped **`bestbot-infer`** (at both `infer=200` and `infer=1000`), while running full search at **`1.7 s` median / `2.9 s` mean** per move on a base Apple M4 Mac Mini (matching 10-thread `bestbot-infer`'s `1.8 s` median on the same machine).

- **Web Demo & Game Analyzer:** [zeroberry.jezng.com](https://zeroberry.jezng.com/)
- **Technical Report:** [zeroberry.jezng.com/reports/](https://zeroberry.jezng.com/reports/)
- **Pre-Trained Weights (`v1.6` / `NWL23`, MIT):** [huggingface.co/int3/zeroberry](https://huggingface.co/int3/zeroberry)

**Why "Zeroberry"?** It's a homage to the bots on [isc.ro](https://isc.ro/) — several of them are named after berries (Waxberry, Inkberry, Dogberry, etc.).

---

## Try It: Web Demo & Local Server

- **Browser demo ([zeroberry.jezng.com](https://zeroberry.jezng.com/)):** Runs 100% client-side via WebGPU/WASM. Uses fast **Instant (1-Pass)** analysis by default; **Full Search** is available on demand, but slow in-browser due to WebGPU overhead.
- **Local Web UI (recommended for Full Search):** Runs the same interface backed by native PyTorch (Apple Silicon MPS + Neural Engine, or CUDA/CPU).

```bash
./scripts/setup_local.sh
.venv/bin/python scripts/serve_web.py
```

---

## Headline Results (`NWL23`, Strictly Zero-Prior)

All matches use paired seeds (identical tile order, swapped seats) on strictly held-out test games (`TEST_SEED = 42`).

| Zeroberry Mode | Opponent | Pairs (Games) | Win Rate | Spread |
|---|---|---:|---:|---:|
| **Full Search + Belief (`v1.6`)** | **`Macondo v1.0.2` `bestbot-infer`** (`infer=200`, no time caps) | `4,096` (`8,192`) | **`50.89% ± 0.81%`** (`+2.16σ`) | `-0.12 ± 1.38` (`-0.17σ`) |
| **Full Search + Belief (`v1.5`)** | **`Macondo v1.0.2` `bestbot-infer`** (`infer=200`, no time caps) | `4,096` (`8,192`) | **`51.62% ± 0.84%`** (`+3.78σ`) | **`+1.49 ± 1.47`** (`+1.99σ`) |
| **Full Search + Belief (`v1.1`)** | **`Macondo v1.0.2` `bestbot-infer`** (`infer=1000`, no time caps) | `4,096` (`8,192`) | **`51.32% ± 0.83%`** (`+3.11σ`) | **`+1.59 ± 1.39`** (`+2.24σ`) |
| **Full Search + Belief (`v1.1`)** | **`Macondo v1.0.2` `bestbot-infer`** (`infer=200`, no time caps) | `4,096` (`8,192`) | **`51.57% ± 0.81%`** (`+3.78σ`) | **`+1.66 ± 1.42`** (`+2.30σ`) |
| **Single-Pass Neural (`Q + AS ens3 + TTA`, zero search)** | **`Macondo v1.0.2` `macondo-tf`** (`9.6M`, zero EG) | `4,000` (`8,000`) | **`51.69% ± 0.83%`** (`+3.98σ`) | **`+3.87 ± 1.46`** (`+5.19σ`) |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **Classic `HastyBot`** (`KLV2`) | `10,000` (`20,000`) | **`58.27% ± 0.55%`** | **`+13.48 ± 0.96`** |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **`Greedy`** (max immediate score) | `10,000` (`20,000`) | **`73.37% ± 0.54%`** | **`+52.72 ± 1.02`** |

*(Single-pass weights are shared across `v1.0`–`v1.6`. `v1.6` adds the pure-MIT Blood endgame solver, open-hands `ZeroBerryEG0Net` (`5.4 MB`) for `bag 3..7` pre-endgame lookahead, `2×` midgame rollout budgets, and honest `bag == 2` 1-tile opponent rechecks on top of `v1.5`'s zero-parameter Shtarkov `NML2` rack inference — beating `v1.5` by `+3.56σ` (`50.65% ± 0.36%`, `45–16` on `4,096` `bag ≤ 7` paired games) and cutting `p95` move latency `2×` — see [notes/README.md](notes/README.md) and [notes/rung28-report.md](notes/rung28-report.md).)*

---

## Consumer Hardware Latency (Apple M4 Mac Mini, 16 GB)

Single-game wall-clock latency measured on a base Apple M4 Mac Mini (10-core CPU, 10-core GPU, 16-core Neural Engine, 16 GB unified memory), comparing Zeroberry (100% MIT Blood engine + hybrid PyTorch MPS + CoreML ANE + fused Metal shaders) against `Macondo v1.0.2` on the same machine:

| Zeroberry Mode | Latency (mean / p50) | Same-Machine Comparison (mean / p50) |
|---|---:|---|
| **Single-Pass Compact** *(matches `macondo-tf`)* | **`52 ms / 51 ms`** | vs. `macondo-tf`: `236 ms / 265 ms` *(CoreML)* · `473 ms / 539 ms` *(CPU)* |
| **Single-Pass Ensemble** *(`v1.6`, beats `macondo-tf`)* | **`106 ms / 106 ms`** | vs. `macondo-tf`: `236 ms / 265 ms` *(CoreML)* · `473 ms / 539 ms` *(CPU)* |
| **Full Search + Belief** *(`v1.5` + Blood, `10t`, beats `bestbot-infer`)* | **`2.9 s / 1.7 s`** | vs. `bestbot-infer`: `2.2 s / 1.8 s` *(10t, all cores)* · `3.4 s / 2.8 s` *(4t)* · `10.7 s / 9.7 s` *(1t)* |
| **Full Search + Belief + EG0** *(`v1.6`, `10t`, `2×` rollouts, beats `v1.5`)* | **`4.7 s / 2.6 s`** | vs. `bestbot-infer`: `1.9 s / 1.9 s` *(10t, same 8 games)* |
| **Full Search + Belief** *(`v1.0` baseline)* | `65.5 s / 87.3 s` | `14×–23×` slower mean / `34×–51×` slower median |

In single-pass neural play, Zeroberry beats `macondo-tf` while running `2.2×–2.5×` faster on CoreML. In full search using all 10 CPU cores, `v1.5` matches 10-thread `bestbot-infer` at the median (`1.71 s` vs. `1.76 s`), while `v1.6` adds `2×` midgame rollout budgets and `ZeroBerryEG0Net` `bag 3..7` lookahead (`4.71 s` mean / `2.59 s` median; `1.3 GB` MPS memory). See [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md) for the full stage-by-stage profiling breakdown, memory footprint, and FP32/CPU/MLX comparisons.

---

## How Zeroberry Works

Zeroberry `v1.1` combines five strictly zero-prior components trained purely from self-play (~140 MB total weights) — see the [Technical Report](https://zeroberry.jezng.com/reports/) for the full write-up:

1. **Proposal Network (`Zeroberry-Q`, `1.78M` params):** An encode-once 4-layer board Transformer that scores all legal moves in a single forward pass to propose top-`K` candidates.
2. **Post-Move After-State Evaluator (`Zeroberry-AS`, `3 × 7.15M` params):** A 10-layer board Transformer operating on exact post-move board geometry, cross-checks, and rule-derived playable cross-sets, distilled from multi-move common-random-numbers (CRN) self-play rollouts.
3. **Opponent Rack-Belief Network (`Zeroberry-Belief`, `3.79M` params):** A multiset dynamic-programming mixture conditioned on public game history and counterfactual `Q`-values, sampling opponent racks without replacement.
4. **Fast Search Auxiliaries (`CachedVLeaf-10L` `0.88M` + `AS-4L160` `1.30M`):** `CachedVLeaf-10L` caches the 10-layer board trunk once per candidate to screen 256 CRN rack worlds cheaply, while distilled `AS-4L160` handles inner rollout move selection.
5. **Calibrated CRN Search & Pure-Rules Endgame:** Successive-halving CRN lookahead with self-play-calibrated Empirical-Bayes shrinkage, all-legal pre-endgame evaluation on `bag ≤ 7`, exact `bag == 1` & `bag == 2` enumeration (with branch-and-bound pruning), and exact `bag == 0` endgame solving.

---

## Running Benchmarks & Exploring Further

After running `./scripts/setup_local.sh`, install the optional dev/eval/training extras if you want to run tests, Macondo benchmarks, or training scripts:

```bash
uv pip install --python .venv/bin/python -e ".[dev,eval,train]"
```

### Unit Tests

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q
```

### Benchmark vs. HastyBot & Greedy (`eval_paired.py`)

Fast single-pass zero-search evaluation (`--screen` for 2,000 validation pairs, `--test` for 10,000 held-out test pairs):

```bash
.venv/bin/python scripts/eval_paired.py \
  --weights-dir artifacts/weights/v1.6/nwl23 \
  --screen --opponents hasty greedy --device cuda:0   # or --device mps
```

### Benchmark vs. Macondo (`macondo-tf` & `bestbot-infer`)

Download [Macondo v1.0.2](https://github.com/domino14/macondo/releases/tag/v1.0.2) (`macondo`, `macondo-zig`, `data/`) into `artifacts/external/macondo/` (or pass `--macondo-dir`). For `macondo-tf`, also download its ONNX weights from [domino14/macondo-value-nets](https://huggingface.co/domino14/macondo-value-nets) into `artifacts/external/macondo-models/` (or pass `--model-repo`).

```bash
# Single-pass neural vs. macondo-tf (zero search, zero endgame solver)
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.6/nwl23 --preset single-pass \
  --split val --pairs 2000 --macondo-bot macondo-tf \
  --gpus 0 --workers 8

# Full Zeroberry v1.6 search + belief vs. bestbot-infer
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.6/nwl23 \
  --split val --pairs 128 --macondo-bot bestbot-infer \
  --gpus 0 --workers 4
```

*(On Apple Silicon Macs, replace `--gpus 0 --workers ...` with `--device mps --workers 1 --search-threads 10` — see [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md). For full development history and deep dives across Rung 0 → Rung 12, see [notes/README.md](notes/README.md).)*

---

## Licensing

- **Zeroberry native runtime (Python codebase, neural architectures, training/evaluation scripts, CoreML/Metal acceleration in `csrc/coreml_ane.m`, clean-room Blood Scrabble engine & endgame/PEG solver in `solvers/blood_endgame/`, documentation, and trained model weights):** [MIT License](LICENSE) — **100% MIT with zero GPL/MAGPIE dependencies**.
- **Optional browser WASM build (`web/wasm/`):** The separate client-side WebAssembly adapter links against [MAGPIE](https://github.com/jvc56/MAGPIE) (`GPL-3.0`) when compiled to WASM and remains subject to `GPL-3.0-or-later` if built.
- **Lexicon files (`NWL23.kwg`):** Not distributed by Zeroberry; downloaded locally via `./scripts/download_lexicon.sh` and subject to NASPA's lexicon terms.
