# Report 02 Outline — Making Neural Search Fast on Consumer Hardware

1. **Introduction (`#intro`)**
   - Pick up from Report 01: `v1.0` beat `BestBot + infer` on an 8×H100 cluster, but took 65.5 s mean / 87.3 s median on a $599 M4 Mac Mini vs. 2–3 s for multi-threaded CPU Macondo.
   - Headline arc: 87.3 s → 5.74 s median (65.5 s → 7.66 s mean) with zero strength loss (holding `51.6%` at `inferbudget=200` and `51.3%` at `inferbudget=1000`).
   - **Figure 1 (`#fig-waterfall`):** Two-panel M4 Speedup Waterfall & Amdahl's Law Bottleneck Shift across the profiled 12-turn game (`745 s → 185 s → 125 s → 84 s → 69 s`, `10.8×`).

2. **Profile First—And Why You Can't Just Cut Search Budget (`#profile-first`)**
   - 96.4% neural forward time (~200 TFLOPs/move); `Zeroberry-AS` alone took 73% of wall time.
   - Falsified shortcut: cutting candidate count `M` and worlds `R` looked tied at 1,024 games (`50.0%`) but lost `-1.05 pp` over 4,096 games.
   - Real diagnosis: separating where 10-layer capacity matters (root ranking & leaves) from low-stakes inner plumbing (first-round screening & 92.3% inner move selection).

3. **Cutting 70% of FLOPs Without Losing Strength (`#algorithmic-cuts`)**
   - **Board-Cached Late Fusion (`ZeroBerryCachedVLeaf`, 0.88M / 3.5 MB):** KV-cache insight for tree search — run 10L trunk once per candidate (`18` times) instead of `2,304`, score `256` belief-sampled worlds via a tiny 2-layer cross-attention residual head (`~14 s → 40 ms`), and evaluate Round 2 finalists on completely fresh worlds (eliminating first-round winner's-curse pooling bias).
   - **Figure 2 (`#fig-cached-vleaf`):** Visual comparison of `v1.0` brute-force screening (`2,304` 10L passes) vs. Board-Cached Late Fusion (`18` cached trunks + `256` lightweight queries).
   - **Asymmetric Distillation (`4L160`, 1.30M / 5.2 MB):** Distill a fast 4-layer student strictly for inner rollout move selection while keeping every leaf on the frozen 10-layer model, plus 2σ adaptive stopping before the final shootout. Contrast with shrinking `Zeroberry-Q` (failed: lost `-1.9 pp` vs. HastyBot).
   - Verified strength over 16,384 test games (`51.57%` at `inferbudget=200`, `51.32%` at `inferbudget=1000`).

4. **Chasing the Next Bottleneck on Apple Silicon (`#mps-bottlenecks`)**
   - Amdahl's Law: `Zeroberry-AS 10L` fell `16.6×` (`542 s → 32.6 s`), making `Zeroberry-Q` jump to 55% of wall time (`101 s`).
   - Unified memory cliffs: 60× Metal swap cliff at `chunk_size=262k` on blank racks (`→ 16k`), `+26–29%` cache-spill cliff above `bs=128` (`3.2×` lower Metal memory).
   - Pre-cast FP16 trunks (FP32 heads) beating `autocast` by `1.15–1.20×` — and why we evaluated and skipped MLX (PyTorch MPS was `1.23–2.1×` faster).
   - Exploiting 27% tile sparsity in `Zeroberry-Q` move scoring + precomputed lookup tables (`2.43×` faster Q → `13.7 s` mean / `10.0 s` median).

5. **Putting the Entire SoC to Work: GPU + Neural Engine + 10-Core CPU (`#heterogeneous-ane`)**
   - GPU compute-bound (~2.8 TFLOPS FP16) while the 16-core Apple Neural Engine sat idle on the same die.
   - ANE-native Transformer layout (`[B, C, 1, S]` `1×1 Conv2d` + channels-first LayerNorm: `1.76 → 1.15 ms/item`, 100% ANE execution).
   - Escaping Python's GIL (`coremltools` gave `1.00×` overlap → thin Objective-C `ctypes` shim) for 56/44 ANE/GPU batch splitting (`2.1–2.2×` throughput) and pipelined `Zeroberry-Q` (`~0 ms` net encode time).
   - Overlapping exact C endgames with GPU/ANE rollouts + atomic work-stealing across 4 P-cores + 6 E-cores (`9.3×` scaling).
   - **Figure 3 (`#fig-soc-pipeline`):** Concurrent SoC execution diagram across ANE, GPU, and 10-core CPU.
   - Byte-identical verification (8/8 identical native M4 games, **7.66 s mean / 5.74 s median**; single-pass 3-model ensemble `221 → 162 ms`).

6. **Exact Pruning, Hardware Determinism & Proxy-Metric Traps (`#exact-and-discipline`)**
   - Adaptive branch-and-bound for exact `bag == 1/2` pre-endgames (`2.00×` speedup on `bag == 1`, 38.6% worlds pruned, zero magic constants).
   - Replacing wall-clock timeouts (49.9% cap-hit rate!) with hardware-deterministic `MovegenBudget` (`1t == 4t` bit-identical, `2.1×` faster root `bag == 0`, strength-neutral over 2,048 games).
   - Two proxy-metric traps caught by downstream decision testing: higher offline belief bits (`+0.55–0.82 bits`) and better split-half CV on $p_0$-scaled $\tau$ both failed to improve actual move decisions.

7. **What Comes Next (`#next`)**
   - Where the remaining `5.7 s` median sits (`42%` Q, `24%` AS-10L, `23%` AS-4L, `14%` exact endgame) and open room for further speedups toward `~2–3 s` matching multi-threaded CPU Macondo.
