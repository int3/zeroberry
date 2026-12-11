# Rung 0 Baseline — Pure Greedy vs. Classic HastyBot

- **Hypothesis / Goal:** Establish zero-prior Greedy anchor and verify exact MAGPIE CLI parity + Spark CPU throughput before Rung 1.
- **Outcome:** Greedy wins **33.20% ± 0.56%** (`-41.32 ± 1.03` spread) vs. classic HastyBot over 10,000 paired seeds (`seed=42`, NWL23), bit-for-bit matching native MAGPIE CLI `autoplay`.
- **Throughput:** Pure-C `HastyBot vs. Greedy` hits 26,460 games/s (20 cores); Python `VecGameEnv` (`B=256`, full obs + all legal moves) hits 1,114 games/s (27.5k turns/s NumPy Greedy).
- **Details:** See `notes/rung0-report.md`.
