# ZeroBerry

**Zero-prior self-play crossword board-game AI + concept-emergence study.**

ZeroBerry trains neural crossword board-game models (`ZeroBerryQNet` single-pass, `ZeroBerry-AS` post-move after-state evaluator, and zero-prior CRN search) from scratch using **only game rules and self-play** — zero KLV2 leave tables, zero static equity heuristics, zero hand-crafted strategy features, and permutation-invariant move scoring verified by unit tests.

Built across NVIDIA DGX Spark (GB10) and 8×H100 nodes on top of [MAGPIE](https://github.com/jvc56/MAGPIE) via a zero-copy C wrapper (`build/libmagpie_rl.so`).

- **Chronological project log & notes index:** [notes/README.md](notes/README.md)
- **Active Rung 5 weekend roadmap (beating `macondo-tf` & Macondo sim bots):** [notes/roadmap.md](notes/roadmap.md)

---

## Results (Strictly Zero-Prior, Zero Search)

All evaluations use paired seeds (`scripts/eval_paired.py`) against Classic HastyBot (KLV2 static equity, without PAT/pegadjust/poolshift) on NWL23. `TEST_SEED=42` (10,000 paired seeds = 20,000 games) is strictly held out for milestone evaluations only.

| Milestone | Params | VAL Confirm (10k pairs) vs HastyBot | Held-Out `TEST_SEED=42` (10k pairs) vs HastyBot | Key Lever |
|---|---|---|---|---|
| Greedy Baseline (`r0`) | — | `33.68% (-40.65)` | `33.20% (-41.32)` | Raw immediate score |
| Rung 1 Gen 2 (`r1-gen2-res-slide`) | `1.78M` | `47.60% (-6.27)` | `47.86% (-6.26)` | Encode-once `ZeroBerryQNet` + residual spread |
| Rung 1 Gen 3+EMA (`r1-ab-ema-5ep`) | `1.78M` | `48.66% (-4.10)` | — | `5` epochs + `EMA(0.998)` |
| Rung 2a (`r2-01-spatial-aux`) | `1.78M` | `49.18% (-2.40)` | `49.40% (-1.34)` | 4 per-square spatial auxiliary heads |
| Rung 2b (`r2b-all54m-trans-oppreply`) | `1.78M` | `50.38% (-1.09)` | — | `5.4M` diverse shards + main-diagonal transpose aug + `opp_reply_score` aux + `hybrid bag>21` |
| Rung 3 Gen 1 (`r3-01-crn-distill`) | `1.78M` | `52.45% (+4.25)` | **`52.64% ± 0.57% (+5.04 ± 0.97)`** | `100k` zero-prior 2-ply CRN (`K=6, R=12`) multi-move distillation |
| Rung 3 Gen 2 (`r3-gen2-1.78M`) | `1.78M` | `52.98% (+5.65)` | **`53.16% ± 0.57% (+6.56 ± 0.97)`** | `120k` Gen-2 CRN w/ 4-ply for `bag <= 7` (`141.6 games/s`, `69.88%` vs Greedy, `+3.5σ` vs Gen 1) |
| Rung 3 Gen 2 Leave-Pres (`r3-gen2-1.78M-leavepres`) | `1.78M` | `53.39% (+6.37)` | — | Leave-preserving offline CRN (`preserve_opp_leave=1`; `70.19%` vs Greedy) |
| Rung 4 Gen 5 Single-Pass (`h100-r4-gen5-1.78M-asdistill`) | `1.78M` | **`56.16% (+10.13)`** | **`55.43% ± 0.55% (+10.05 ± 0.95)`** | 8×H100 Gen 3–5 (`6M` CRN states) + sq-tile interaction + noiseless AS→Q distill (`425 g/s`, `72.35%` vs Greedy, **`52.80% / +10.1σ` H2H vs Spark Gen 2**) |
| Rung 4 Gen 5 After-State (`h100-r4-gen5-as-6L256`, 2-stage top-12) | `4.50M` (+ `1.78M` prop) | **`57.12% (+11.32)`** | **`57.16% ± 0.55% (+11.35 ± 0.95)`** | Zero-prior `ZeroBerry-AS` post-move Transformer (exact post-move board/cross-checks/anchors, zero search, `113 g/s`, `72.25%` vs Greedy, **`51.20% / +4.4σ` H2H vs single-pass**) |

See [notes/README.md](notes/README.md) for the full chronological timeline & notes index, [notes/roadmap.md](notes/roadmap.md) for the active Rung 5 weekend plan, [runs/index.jsonl](runs/index.jsonl) for the full 37-run ledger, [notes/h100-sprint-report.md](notes/h100-sprint-report.md) for the 8×H100 sprint report, and [notes/astra-6.3-audit.md](notes/astra-6.3-audit.md) for the pre-H100 architecture audit.

---

## Repository Layout

```text
ZeroBerry/
├── AGENTS.md                       # Discipline, seed ranges & agent instructions
├── BRIEF.md                        # Project roadmap (Rung 0 → Rung 3+)
├── TODO.md                         # Living task queue
├── H100_RUNBOOK.md                 # Self-contained 8xH100 sprint & artifact-sync runbook
├── Makefile                        # Builds build/libmagpie_rl.so (LTO against libmagpie_core.a)
├── pyproject.toml
├── csrc/
│   ├── magpie_rl.h                 # Flat C ABI header (single-game, VecGameEnv, CSR, CRN fork)
│   └── magpie_rl.c                 # Thin C wrapper, persistent pthread pool & paired match runner
├── zeroberry/
│   ├── _lib.py                     # ctypes bindings & enums
│   ├── env.py                      # GameContext, CrosswordGame, VecGameEnv (padded + CSR + CRN)
│   ├── eval.py                     # Disjoint-seed paired evaluator (TEST_SEED=42, VAL_SEED=100_000)
│   ├── models/
│   │   ├── qnet.py                 # Encode-once ZeroBerryQNet Transformer + sq-tile interaction + aux
│   │   ├── afterstate.py           # ZeroBerry-AS post-move Transformer + 2-stage reranker policy
│   │   └── policy.py               # Batched NeuralQPolicy (strictly zero-prior)
│   ├── replay.py                   # Self-play replay dataset writer & loader
│   ├── train.py                    # Rung 1–2 outcome + spatial-aux training loop
│   ├── crn_sim.py                  # Zero-prior 2-ply / 4-ply CRN neural simulator
│   ├── distill.py                  # Multi-move CRN distillation + replay co-training (torchrun DDP)
│   └── dashboard.py                # FastAPI + Plotly local dashboard (Ladder, Curves, Emergence, Board)
├── scripts/
│   ├── setup_magpie.sh             # Clones pinned MAGPIE (b94dae9), downloads NWL23, builds core & .wmp
│   ├── bootstrap_h100.sh           # One-shot Linux/8xH100 VM bootstrap
│   ├── sync_dropbox.sh             # Bandwidth-capped rclone artifact sync (<=2 Gbps default)
│   ├── launch_multi_gpu_gen.sh     # Parallel N-GPU disjoint-seed CRN shard generator
│   ├── generate_selfplay.py        # Self-play replay shard generator
│   ├── generate_sim_distill.py     # Multi-move CRN distillation shard generator
│   ├── train_rung1.py              # Rung 1–2 training entrypoint
│   ├── train_distill.py            # Rung 3+ CRN distillation + DDP training entrypoint
│   ├── eval_paired.py              # Canonical paired-seed evaluator
│   ├── run_probes.py               # Concept-emergence linear probes across checkpoints
│   ├── mine_disagreements.py       # 4-ply MAGPIE disagreement mining vs. HastyBot
│   ├── serve_dashboard.sh          # Launches local dashboard on 0.0.0.0:8000
│   └── gpu_lock.sh                 # flock guard for single-GPU hosts
├── runs/                           # Append-only experiment ledger, configs, metrics, evals & notes
├── notes/                          # Deep dives (Rung 0 report, experiment log, H100 scaling report)
├── tests/                          # 47 unit tests (C ABI, CSR parity, zero-prior, CRN, afterstate & Macondo bridge)
└── third_party/
    └── MAGPIE/                     # Gitignored; created by scripts/setup_magpie.sh
```

---

## Quickstart

### One-Shot Setup (Linux / CUDA GPU)
```bash
./scripts/bootstrap_h100.sh
```
This creates `.venv`, installs CUDA PyTorch + `zeroberry[dev,train,web]`, builds pinned MAGPIE (`b94dae9`, `NWL23.wmp`, `libmagpie_core.a`) and `build/libmagpie_rl.so`, checks GPU visibility, and runs all 47 CPU unit tests.

### Manual Setup (CPU-only or Custom PyTorch)
```bash
# 1. Create Python virtualenv
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,train,web]"

# 2. Clone & build MAGPIE (b94dae9), NWL23 data, NWL23.wmp, and libmagpie_core.a
./scripts/setup_magpie.sh

# 3. Build libmagpie_rl.so
make all

# 4. Run full unit-test suite (47 tests)
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q

# 5. Launch local experiment dashboard on :8000
./scripts/serve_dashboard.sh
```

### Scaling on an 8×H100 Node
See [H100_RUNBOOK.md](H100_RUNBOOK.md) for the full self-contained 8×H100 execution plan (`scripts/launch_multi_gpu_gen.sh`, `torchrun` DDP with coalesced gradient all-reduce, replay refresh, and bandwidth-capped `rclone` checkpoint backup via `scripts/sync_dropbox.sh`).

### Optional `.rit` Generation
`scripts/setup_magpie.sh` builds `NWL23.kwg`, `NWL23.klv2`, and `NWL23.wmp` (~123 MB) and skips the optional ~1.9 GB `NWL23.rit` by default. Pass `--with-rit` if you want to generate it later, and pass `use_rit=True` to `GameContext`.
