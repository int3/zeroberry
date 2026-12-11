# zeroberry

Zero-prior self-play ZeroBerry + concept-emergence study on NVIDIA DGX Spark (GB10 GPU, 20 Arm64 Grace cores, 128 GB unified memory).

Currently at **Rung 0** (MAGPIE C RL harness, C-batched `VecGameEnv`, paired-seed evaluation harness, tests, and Spark throughput benchmarks). See [BRIEF.md](BRIEF.md) for the project roadmap and [notes/rung0-report.md](notes/rung0-report.md) for the verified Rung 0 ABI, baselines, and benchmark results.

## Repository Layout

```text
zeroberry/
├── AGENTS.md
├── BRIEF.md
├── notes/rung0-report.md            # Verified ABI, tensor layouts, baselines & Spark benchmarks
├── Makefile                   # Builds build/libmagpie_rl.so (LTO against libmagpie_core.a)
├── pyproject.toml
├── scripts/
│   ├── setup_magpie.sh        # Clones pinned MAGPIE (b94dae9), downloads NWL23, builds core & .wmp
│   └── benchmark_rung0.py     # CLI cross-check & Spark throughput benchmarks
├── csrc/
│   ├── magpie_rl.h            # Flat C ABI header
│   └── magpie_rl.c            # Thin C wrapper + persistent pthread pool + paired match runner
├── zeroberry/
│   ├── __init__.py
│   ├── _lib.py                # ctypes bindings & enums
│   ├── env.py                 # GameContext, CrosswordGame, VecGameEnv
│   └── eval.py                # Paired-seed evaluation harness (C built-ins & Python policies)
├── tests/
│   ├── conftest.py
│   ├── test_wrapper.py
│   ├── test_vec_env.py
│   └── test_eval.py
└── third_party/
    └── MAGPIE/                # Gitignored; created by scripts/setup_magpie.sh
```

## Quickstart

```bash
# 1. Create Python virtualenv (numpy + pytest)
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Clone & build MAGPIE (b94dae9), NWL23 data, NWL23.wmp, and libmagpie_core.a
./scripts/setup_magpie.sh

# 3. Build libmagpie_rl.so
make all

# 4. Run unit tests & MAGPIE CLI parity check (21 tests)
.venv/bin/pytest

# 5. Run 5,000-pair CLI cross-check & Spark throughput benchmarks
.venv/bin/python scripts/benchmark_rung0.py
```

### Optional `.rit` generation
`scripts/setup_magpie.sh` builds `NWL23.kwg`, `NWL23.klv2`, and `NWL23.wmp` (~123 MB) and skips the optional ~1.9 GB `NWL23.rit` by default. Pass `--with-rit` if you want to generate it later, and pass `use_rit=True` to `GameContext`.
