# `blood_endgame` — Clean-Room MIT Scrabble `bag == 0` Endgame Solver Prototype in Blood (`v0.0.24`)

A stripped-down, clean-room, MIT-licensed Scrabble `bag == 0` endgame solver written from first principles in [Blood](https://github.com/anomalyco/blood) (`v0.0.24`), exported as a C ABI shared library (`--opt 3 --emit cdylib --emit-header`) callable directly from Python `ctypes` + NumPy.

## Structure

- `package.blood` — Blood package manifest (`ffi` export policy `zb_blood_*`)
- `src/board.blood` — 15×15 standard Scrabble board multipliers, English tile scores, 28-byte `@repr(C)` `Move`
- `src/kwg.blood` — Clean-room `.kwg` DAWG/GADDAG reader (public little-endian `u32` node specification)
- `src/movegen.blood` — Cross-set / cross-score computation and anchor-based Gordon GADDAG move generator
- `src/zobrist.blood` — Deterministic SplitMix64 Zobrist tables
- `src/solver.blood` — Stripped-down negamax alpha-beta solver (pure raw move-score ordering, optional power-of-2 TT, zero-alloc pre-allocated move arena; deliberately no KLV/killer/PV/best-reply/incremental-movegen heuristics)
- `src/lib.blood` — `@export` C ABI (`zb_blood_gen_moves`, `zb_blood_bench_movegen_batch`, `zb_blood_solve_one`, `zb_blood_solve_batch` using `std.tasks.PoolTasks`)
- `src/profile_main.blood` — Zero-allocation `@budget(max_heap_allocs: 0)` test + standalone `blood profile --alloc` entry
- `ref_c_solver.c` — 1-to-1 clean-room reference C11 implementation for language-vs-algorithm separation
- `build.sh` — Runs `blood test` and builds `libblood_endgame.so` + `blood_endgame.h` into `artifacts/tmp/blood-toolchain/build/`
- `parity_gate1.py` — 250-position (273,525-move) 100.00% movegen parity check vs MAGPIE
- `parity_gate2.py` — 183-position 100.00% exact minimax spread parity check vs MAGPIE
- `benchmark.py` / `benchmark_results.json` / `BENCHMARK.md` — Apples-to-apples benchmark suite and compiler audit

## Quick Run

```bash
./solvers/blood_endgame/build.sh
.venv/bin/python solvers/blood_endgame/parity_gate1.py
.venv/bin/python solvers/blood_endgame/parity_gate2.py
.venv/bin/python solvers/blood_endgame/benchmark.py
```

See [BENCHMARK.md](BENCHMARK.md) for full parity numbers, Blood vs C11 vs Stock MAGPIE timings, 1→64 thread `PoolTasks` scaling, and `blood profile` (`--prove`, `--static`, `--asm`, `--alloc`) audit results.
