<h1>
  <img src="web/public/zeroberry-logo.svg" alt="Zeroberry" width="42" align="absmiddle" />
  Zeroberry
</h1>

**A strictly zero-prior self-play crossword board-game AI.**

Zeroberry learns to play Scrabble-style crossword board games (`NWL23`) from scratch using **only the game rules and self-play** — zero KLV2 leave tables, zero static equity heuristics, and zero hand-crafted strategy features.

On strictly held-out paired games (`TEST_SEED = 42`), **Zeroberry `v1.1`** beats **`Macondo v1.0.2`**'s **`macondo-tf`** (pure single-pass neural vs. neural, zero search, zero endgame solver) and **`bestbot-infer`** (uncapped `5–14` ply Stop99 simulation at both **`200`-budget** and **`1000`-budget** rack inference, `0` truncations) while cutting native Apple M4 search latency **~8.5×** (`7.7 s` mean / `5.7 s` median vs. `v1.0`'s `65.5 s / 87.3 s`).

- **Interactive browser demo & game analyzer (100% client-side):** [int3.github.io/zeroberry](https://int3.github.io/zeroberry/)
- **Pre-trained weights (`v1.2` / `NWL23`, MIT):** [huggingface.co/int3/zeroberry](https://huggingface.co/int3/zeroberry)
- **Key rung reports:** [notes/rung7-report.md](notes/rung7-report.md) (`v1.0`) · [notes/rung8-report.md](notes/rung8-report.md) (`v1.1`) · [notes/rung11-report.md](notes/rung11-report.md) · [notes/rung12-report.md](notes/rung12-report.md) (`v1.2`)
- **Apple Silicon (M4 Mac Mini) benchmark & profiling report:** [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md)
- **Chronological progression (Rung 0 → Rung 12) & notes index:** [notes/README.md](notes/README.md)

Note that the browser demo runs single-pass neural play and lightweight on-demand search rather than the full 3-stage GPU engine.

**Why "Zeroberry"?** It's a homage to the bots on [isc.ro](https://isc.ro/) -- several of them are named after berries (Waxberry, Inkberry, Dogberry etc).

---

## Headline Results (`TEST_SEED = 42`, Strictly Zero-Prior)

All benchmarks use paired seeds (identical tile order, swapped seats) on `NWL23`. Each `bestbot-infer` match was pre-registered at a fixed `4,096` pairs (`8,192` games) on an untouched seed slice (`pair_offset = 35000` for `infer=200`, `pair_offset = 50000` for `infer=1000`) with zero peeking or pooling.

| Zeroberry `v1.1` Mode | Opponent | Pairs (Games) | Win Rate | Spread |
|---|---|---:|---:|---:|
| **Full Search + Belief (`v1.1`)** | **`Macondo v1.0.2` `bestbot-infer`** (`infer=1000`, `0/68,526` truncs, `900s`/mv ceiling) | `4,096` (`8,192`) | **`51.32% ± 0.83%`** (`+3.11σ`, `p=0.0019`) | **`+1.59 ± 1.39`** (`+2.24σ`) |
| **Full Search + Belief (`v1.1`)** | **`Macondo v1.0.2` `bestbot-infer`** (`infer=200`, `0/68,453` truncs, `600s`/mv ceiling) | `4,096` (`8,192`) | **`51.57% ± 0.81%`** (`+3.78σ`, `p=0.00016`) | **`+1.66 ± 1.42`** (`+2.30σ`) |
| **Single-Pass Neural (`Q + AS ens3 + TTA`, zero search)** | **`Macondo v1.0.2` `macondo-tf`** (`9.6M`, zero EG) | `4,000` (`8,000`) | **`51.69% ± 0.83%`** (`+3.98σ`) | **`+3.87 ± 1.46`** (`+5.19σ`) |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **Classic `HastyBot`** (`KLV2`, no PAT/pegadjust) | `10,000` (`20,000`) | **`58.27% ± 0.55%`** | **`+13.48 ± 0.96`** |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **`Greedy`** (max immediate score) | `10,000` (`20,000`) | **`73.37% ± 0.54%`** | **`+52.72 ± 1.02`** |

*(Single-pass weights are shared across `v1.0`–`v1.2`; `v1.2` adds deterministic endgame `MovegenBudget`, adaptive `bag 1/2` branch-and-bound, `13.4K`-param `CoarseQHead`, midgame EOC stopping, and exact sparse-readout final-block inference — validated at **`50.22% ± 0.74%` WR, `+1.63 ± 1.18 pts` spread** across `2,048` paired `VAL` games vs. `v1.1` while cutting uncontended H100 `p50` `1.42×` and matched late-game `1.36×`. See [notes/rung12-report.md](notes/rung12-report.md).)*

---

## Consumer Hardware Latency (Apple M4 Mac Mini, 16 GB)

Single-game wall-clock latency measured on a base Apple M4 Mac Mini (10-core CPU, 10-core GPU, 16-core Neural Engine, 16 GB unified memory), comparing Zeroberry (hybrid PyTorch MPS + CoreML ANE) against `macondo-tf` and `bestbot-infer` from `Macondo v1.0.2` on the same machine:

| Zeroberry Mode | Latency (mean / p50) | Same-Machine Comparison (mean / p50) |
|---|---:|---|
| **Single-Pass Compact** *(Rung 8, matches `macondo-tf`)* | **`52 ms / 51 ms`** | vs. `macondo-tf`: `236 ms / 265 ms` *(CoreML)* · `473 ms / 539 ms` *(CPU)* |
| **Single-Pass Ensemble** *(`v1.1`, beats `macondo-tf`)* | **`162 ms / 163 ms`** | vs. `macondo-tf`: `236 ms / 265 ms` *(CoreML)* · `473 ms / 539 ms` *(CPU)* |
| **Full Search + Belief** *(`v1.1`, beats `bestbot-infer`)* | **`7.7 s / 5.7 s`** | vs. `bestbot-infer`: `10.7 s / 9.7 s` *(1t)* · `2.7 s / 2.8 s` *(4t)* · `2.0 s / 2.0 s` *(8t)* |
| **Full Search + Belief** *(`v1.0` baseline)* | `65.5 s / 87.3 s` | `8.5×` slower mean (`10.8×` on the profiled reference game) at comparable strength (`51.6%` WR) |

In single-pass neural play, Zeroberry `v1.1` beats `macondo-tf` at ~162 ms/move (`1.5×–1.6×` faster than `macondo-tf` on CoreML), while Rung 8's compact 2-model ensemble matches `macondo-tf` at ~52 ms/move (`4.5×–5.2×` faster). For full search, `v1.1` runs at `7.7 s` mean / `5.7 s` median on the base M4 Mini (using MPS GPU, CoreML ANE, and 10 CPU threads — `~2.0×` the median of 4-thread `bestbot-infer` on the 24-game baseline, or `~1.8×` on the same 8-game match, matching the pre-ANE path score-for-score across all 8 games; `51.57%` held-out WR measured on H100). See [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md) for the full profiling breakdown, `15 ms` instant single-pass tier, FP32/CPU/MLX comparisons, memory footprint, and exact Mac setup.

---

## How Zeroberry Works

Zeroberry `v1.1` combines five strictly zero-prior components trained purely from self-play (~140 MB total weights):

1. **Proposal Network (`ZeroBerryQNet`, `1.78M` params):** An encode-once 4-layer Pre-LN board Transformer with square-tile multiplicative interaction that scores all legal moves in a single forward pass to propose top-`K` candidates.
2. **Post-Move After-State Evaluator (`ZeroBerry-AS`, `3 × 7.15M` params):** A 10-layer board Transformer operating on exact post-move board geometry, cross-checks, and rule-derived playable cross-sets, distilled from multi-move 4-ply common-random-numbers (CRN) self-play rollouts.
3. **Opponent Rack-Belief Network (`Zeroberry-Belief`, `3.79M` params):** An `M=4` multiset dynamic-programming mixture conditioned on public game history and counterfactual observer `Q`-values, sampling opponent racks without replacement.
4. **Board-Cached Stage-1 Leaf & Fast Rollout Selector (`CachedVLeaf-10L` `0.88M` + `AS-4L160` `1.30M`):** `CachedVLeaf-10L` caches the frozen 10-layer board trunk once per candidate and scores 256 CRN rack worlds via a 2-layer cross-attention residual head, while distilled `AS-4L160` handles inner rollout move selection (keeping all leaf evaluations on the full 10-layer `AS` model).
5. **Calibrated CRN Search & Pure-Rules Endgame:** Successive-halving CRN lookahead (`R1=256 → R2=384 → R3=384`) with adaptive Stage-3 stopping (`z=2.0`), self-play split-half calibrated shrinkage $\hat\tau(b) = (0.0098, 0.0176, 0.0341, 0.0861)$, all-legal-move pre-endgame evaluation on `bag ≤ 7`, exact `bag == 1` & `bag == 2` enumeration, and exact `bag == 0` endgame solving.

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

### 2. Download Pre-Trained Weights (`v1.2`)

```bash
.venv/bin/python scripts/download_weights.py --revision v1.2
```

This downloads all 9 checkpoints (`140 MB`), `tau-calibration.json`, and a self-contained `manifest.json` from [int3/zeroberry](https://huggingface.co/int3/zeroberry) into `artifacts/weights/v1.2/nwl23/` and verifies SHA256 checksums. Passing `--weights-dir artifacts/weights/v1.2/nwl23` automatically loads all checkpoints, calibrated $\hat\tau(b)$, and search/belief settings from `manifest.json` (and any individual CLI flag overrides the manifest).

### 3. Benchmark vs. Classic HastyBot & Greedy (`eval_paired.py`)

Fast single-pass zero-search evaluation (`2,000` paired validation games via `--screen`, or `10,000` held-out test pairs via `--test`):

```bash
.venv/bin/python scripts/eval_paired.py \
  --weights-dir artifacts/weights/v1.2/nwl23 \
  --screen --opponents hasty greedy --device cuda:0
```

### 4. Benchmark vs. Macondo (`macondo-tf`, `BestBot`, `bestbot-infer`)

First install the official `Macondo v1.0.2` release (`macondo` + `macondo-zig` + `data/`) into `artifacts/external/macondo/` (from [domino14/macondo v1.0.2](https://github.com/domino14/macondo/releases/tag/v1.0.2), or pass `--macondo-dir <path>`). For `macondo-tf`, also download `macondo-tf` ONNX weights from [domino14/macondo-value-nets](https://huggingface.co/domino14/macondo-value-nets) into `artifacts/external/macondo-models/` (or pass `--model-repo <path>`) and ensure `onnxruntime` is installed (`-e ".[eval]"`).

**Single-pass neural vs. `macondo-tf` (zero search, zero endgame solver):**

```bash
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.2/nwl23 --preset single-pass \
  --split val --pairs 2000 --macondo-bot macondo-tf \
  --gpus 0 --workers 8
```

**Full Zeroberry `v1.2` search + belief vs. `bestbot-infer`:**

```bash
.venv/bin/python scripts/eval_vs_macondo.py \
  --weights-dir artifacts/weights/v1.2/nwl23 \
  --split val --pairs 128 --macondo-bot bestbot-infer \
  --gpus 0 --workers 4
```

*(Adjust `--gpus` and `--workers` to match your GPU VRAM — e.g., up to 8 workers per 80 GB H100. Passing `--split test --pair-offset 35000 --pairs 4096 --no-compile --search-threads 2 --macondo-threads 3` uses the same seed slice and search config as the pre-registered `v1.1` held-out `TEST` run. On Apple Silicon Macs, install the optional `ane` extra (`-e ".[ane]"`) and pass `--device mps --workers 1 --search-threads 10` — see [notes/apple-silicon-bench.md](notes/apple-silicon-bench.md) for Mac options. Override any individual knob via CLI flags, e.g. `--no-compile`, `--no-belief`, `--search-r1 64`.)*

---

## Licensing

- **Zeroberry Python codebase, neural architectures, training/evaluation scripts, documentation, and trained model weights:** [MIT License](LICENSE).
- **C engine adapter (`csrc/magpie_rl.h`, `csrc/magpie_rl.c`, `csrc/patches/`) and compiled shared library (`build/libmagpie_rl.so`):** [GNU General Public License v3.0 or later (`GPL-3.0-or-later`)](csrc/LICENSE), because `csrc/` links directly against [MAGPIE](https://github.com/jvc56/MAGPIE) (`GPL-3.0`). Note that distributing or running the Python code together with the compiled `libmagpie_rl.so` in a single combined process is governed by `GPL-3.0` as a combined work.
- **Lexicon files (`NWL23.kwg`):** Not distributed by Zeroberry; generated locally via MAGPIE's setup script and subject to NASPA's lexicon terms.
