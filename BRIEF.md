# ZeroBerry Active Brief — Rung 5 Complete → Rung 6

> **Status:** Rung 5 is **COMPLETE**! On held-out `TEST_SEED=42`, strictly zero-prior `ZeroBerry` beats **`macondo-tf`** with **zero midgame search** (`51.46% ± 0.86% (+3.32σ), +4.80 pts` at `16.5 ms/mv` vs `21.9 ms/mv`), beats `macondo-tf` decisively with Tier 2 `q_ply2` search (`54.02% ± 1.72% (+4.59σ), +6.78 pts`), and **matches uncapped Macondo `BestBot` (`threads=1`) at parity** (`50.54% ± 2.41%` across 1,024 held-out test games; `51.07%` across 512 VAL games) at **`11.5×` faster p50 / `6.8×` faster mean** in the same 64-worker run (`503 / 1,212 ms` vs `5,787 / 8,250 ms`; `336 / 681 ms` uncontended on 1 GPU + 8 cores).  
> **Full Rung 5 report:** [notes/rung5-report.md](notes/rung5-report.md) | **Chronological record:** [notes/README.md](notes/README.md)

---

## Next Frontier (Rung 6)

1. **Zero-Prior Opponent-Rack Belief `P(R_opp | H_t, x_t)`:** Train a history-conditioned rack posterior from self-play so CRN search weights feasible opponent racks by observed plays/exchanges rather than uniform resampling.
2. **Exact Pure-Rules `bag == 2` Enumeration:** Extend `mrl_vec_fork_bag1_exact_csr` to 2-in-the-bag (`<= 36` unordered pairs) to close the remaining `-1.58 pt` pre-endgame entry deficit vs `BestBot`.
3. **Native Consumer Hardware Demo (M4 Max MacBook Pro):** Benchmark the exact backed-up Rung 5 checkpoints (`dropbox:ZeroBerry/h100_checkpoints/`) on Apple Silicon MPS/CoreML directly against 12-core `BestBot` under matched wall-clock budgets.
4. **Concept-Emergence Probes & Interactive Writeup:** Re-run Rung 2 linear probes on Rung 5 champions and publish an interactive writeup.
