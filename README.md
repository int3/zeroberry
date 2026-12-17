# Zeroberry

**A strictly zero-prior self-play crossword board-game AI.**

Zeroberry learns to play Scrabble-style crossword board games (`NWL23`) from scratch using **only the game rules and self-play** — zero KLV2 leave tables, zero static equity heuristics, zero hand-crafted strategy features, and permutation-invariant move scoring verified by unit tests.

On strictly held-out paired games (`TEST_SEED = 42`), **Zeroberry `v1.0`** decisively beats both **`macondo-tf`** (pure single-pass neural vs. neural, zero search, zero endgame solver) and **`MacondoZig v1.0.2 bestbot-infer`** with no binding wall-clock cap (`5–14` ply Stop99 simulation + `200`-budget rack inference, `0 / 68,486` inference truncations, `600s`/move ceiling), while running **2.4× faster mean / 5.1× faster median** per move (8×H100 GPU vs. 1 CPU thread per Macondo game).

- **Pre-trained weights (`v1.0` / `NWL23`, MIT):** [huggingface.co/int3/zeroberry](https://huggingface.co/int3/zeroberry)
- **Full Rung 7 report & methodology:** [notes/rung7-report.md](notes/rung7-report.md)
- **Chronological progression (Rung 0 → Rung 7) & notes index:** [notes/README.md](notes/README.md)
- **Future improvements roadmap (Rung 8+ audit):** [notes/future-improvements-audit.md](notes/future-improvements-audit.md)

---

## Headline Results (`TEST_SEED = 42`, Strictly Zero-Prior)

All benchmarks use paired seeds (identical tile order, swapped seats) on `NWL23`. The headline `bestbot-infer` match was pre-registered at a fixed `4,096` pairs (`8,192` games) on an untouched seed slice (`pair_offset = 20000`) with zero peeking or pooling.

| Zeroberry `v1.0` Mode | Opponent | Pairs (Games) | Win Rate | Spread | Latency (mean / p50) |
|---|---|---:|---:|---:|---:|
| **Full Search + Belief (`v1.0`)** | **`MacondoZig v1.0.2 bestbot-infer`** (`infer=200`, `0/68,486` truncs, `600s`/mv ceiling) | `4,096` (`8,192`) | **`51.61% ± 0.83%`** (`+3.78σ`, `p=0.00015`) | **`+1.65 ± 1.42`** (`+2.28σ`) | `16.9s / 8.2s` *(vs `40.9s / 41.6s`)* |
| **Single-Pass Neural (`Q + AS ens3 + TTA`, zero search)** | **`macondo-tf` (`9.6M`, zero EG)** | `4,000` (`8,000`) | **`51.69% ± 0.83%`** (`+3.98σ`) | **`+3.87 ± 1.46`** (`+5.19σ`) | `54.6 ms / 43.1 ms` *(vs `77.8 / 58.0 ms`)* |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **Classic `HastyBot`** (`KLV2`, no PAT/pegadjust) | `10,000` (`20,000`) | **`58.27% ± 0.55%`** | **`+13.48 ± 0.96`** | `36.9 games/s` *(1× H100)* |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **`Greedy`** (max immediate score) | `10,000` (`20,000`) | **`73.37% ± 0.54%`** | **`+52.72 ± 1.02`** | `48.5 games/s` *(1× H100)* |

> **Hardware note:** Zeroberry runs neural inference on GPU (benchmarked across 8× NVIDIA H100s at 192 concurrent workers vs. 1 CPU thread per Macondo game), so wall-clock timings reflect that hardware asymmetry rather than equal-FLOP parity.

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

# Clone & build pinned MAGPIE (b94dae9 + csrc/patches/), NWL23 lexicon data, and build/libmagpie_rl.so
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

This downloads all 6 checkpoints (`131 MB`), `tau-calibration.json`, and `manifest.json` from [int3/zeroberry](https://huggingface.co/int3/zeroberry) into `artifacts/weights/v1.0/nwl23/`.

### 3. Benchmark vs. Classic HastyBot & Greedy (`eval_paired.py`)

Fast single-pass zero-search evaluation (`2,000` paired validation games via `--screen`, or `10,000` held-out test pairs via `--test`):

```bash
W=artifacts/weights/v1.0/nwl23
.venv/bin/python scripts/eval_paired.py \
  --screen --opponents hasty greedy \
  --agent "$W/zeroberry-q-1.8m.pt" \
  --as-checkpoint "$W/zeroberry-as-7.2m-a.pt" \
  --as-top-k 24 --rank-mode wp --tta-transpose --compile \
  --batch-size 256 --num-threads 16 --device cuda:0
```

### 4. Benchmark vs. Macondo (`macondo-tf`, `BestBot`, `bestbot-infer`)

First install the official `Macondo v1.0.2` release (`macondo` + `macondo-zig` + `data/`) into `artifacts/external/macondo/` (from [domino14/macondo v1.0.2](https://github.com/domino14/macondo/releases/tag/v1.0.2), or pass `--macondo-dir <path>`). For `macondo-tf`, also download `macondo-tf` ONNX weights from [domino14/macondo-value-nets](https://huggingface.co/domino14/macondo-value-nets) into `artifacts/external/macondo-models/` (or pass `--model-repo <path>`) and ensure `onnxruntime` is installed (`-e ".[eval]"`).

**Single-pass neural vs. `macondo-tf` (both zero endgame solver):**

```bash
W=artifacts/weights/v1.0/nwl23
.venv/bin/python scripts/eval_vs_macondo.py \
  --split val --pairs 2000 --macondo-bot macondo-tf \
  --agent "$W/zeroberry-q-1.8m.pt" \
  --as-checkpoint "$W/zeroberry-as-7.2m-a.pt" \
  --as-extra-checkpoints "$W/zeroberry-as-7.2m-b.pt" "$W/zeroberry-as-7.2m-c.pt" \
  --as-top-k 24 --rank-mode wp --hybrid-bag-threshold 21 --tta-transpose --compile \
  --gpus 0 --workers 8
```

**Full Zeroberry `v1.0` search + belief vs. uncapped `bestbot-infer`:**

```bash
W=artifacts/weights/v1.0/nwl23
.venv/bin/python scripts/eval_vs_macondo.py \
  --split val --pairs 128 --macondo-bot bestbot-infer \
  --macondo-sim-cap 1000 --macondo-sim-bestcap 10000 --macondo-infer-budget 200 --macondo-threads 1 \
  --agent "$W/zeroberry-q-1.8m.pt" \
  --as-checkpoint "$W/zeroberry-as-7.2m-a.pt" \
  --as-extra-checkpoints "$W/zeroberry-as-7.2m-b.pt" "$W/zeroberry-as-7.2m-c.pt" \
  --as-top-k 24 --rank-mode wp --hybrid-bag-threshold 21 --tta-transpose --compile \
  --search --search-m 18 --search-r1 128 --search-halve-m2 6 --search-r2 256 --search-halve-m3 3 --search-r3 384 \
  --search-stage1-leaf-mode as_ply2_k1 --search-leaf-mode as_ply2_k1 --search-stage3-leaf-mode as_sym_de_ply2 --search-opp-as-k 8 \
  --search-calibrated-tau 0.0098 0.0176 0.0341 0.0861 \
  --search-late-bag 14 --search-late-search-m 18 --search-late-halve-m2 6 \
  --search-late-worlds-cap 160 --search-late-worlds-r2 256 --search-late-rollout-as-k 8 \
  --search-late-peg-v2 --search-late-peg-all-legal --search-late-peg-prop-k 0 \
  --search-late-eg-solve --search-late-eg-soft-ms 10 --search-late-eg-hard-ms 30 \
  --search-exact-bag1 --search-bag1-m 48 --search-bag1-eg-soft-ms 30 --search-bag1-eg-hard-ms 100 \
  --search-exact-bag2 --search-bag2-m 28 --search-bag2-eg-soft-ms 50 --search-bag2-eg-hard-ms 150 \
  --endgame-solver --eg-plies 15 --eg-soft-ms 1000 --eg-hard-ms 3000 --eg-close-fw-margin 20 --eg-margin 0 \
  --belief-checkpoint "$W/zeroberry-belief-3.8m.pt" \
  --belief-observer-q "$W/zeroberry-belief-observer-q-1.8m.pt" \
  --belief-scale 1.0 --belief-eps 0.15 --belief-samples 1024 --belief-min-bag 1 --belief-max-bag 86 \
  --gpus 0 --workers 16 --search-threads 1
```

*(Adjust `--gpus` and `--workers` to match your machine; `--split test --pair-offset 20000 --pairs 4096` reproduces the pre-registered held-out `TEST` run.)*

---

## Licensing

- **Zeroberry Python codebase, neural architectures, training/evaluation scripts, documentation, and trained model weights:** [MIT License](LICENSE).
- **C engine adapter (`csrc/magpie_rl.h`, `csrc/magpie_rl.c`, `csrc/patches/`) and compiled shared library (`build/libmagpie_rl.so`):** [GNU General Public License v3.0 or later (`GPL-3.0-or-later`)](csrc/LICENSE), because `csrc/` links directly against [MAGPIE](https://github.com/jvc56/MAGPIE) (`GPL-3.0`). Note that distributing or running the Python code together with the compiled `libmagpie_rl.so` in a single combined process is governed by `GPL-3.0` as a combined work.
- **Lexicon files (`NWL23.kwg`):** Not distributed by Zeroberry; generated locally via MAGPIE's setup script and subject to NASPA's lexicon terms.
