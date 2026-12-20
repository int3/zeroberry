# Zeroberry Active Brief — Rung 9 Complete (Search-Error Audit & Neutral `CachedVLeaf` Ablation)

> **Status:** **Rung 9 is COMPLETE!** Frozen champion **`R8-Champ-Z4a`** (`51.57% ± 0.81%, +3.78σ, p=0.000158` on `4,096p = 8,192g` pre-registered `TEST_SEED=42` vs. uncapped `bestbot-infer inferbudget=200`, pinned to `r8-cached-vleaf-10L`, at `22.2 s` mean / `19.8 s` p50 modelled Apple M4 compute) remains unbeaten after an exhaustive **`3,680`-position audit** (`1,152` Bank v1 + `2,528` non-circular terminal+EG positions across Bank v2, Kill-Gate B, Kill-Gate C Part 2, and Bank v3):
>
> - **Neutral `CachedVLeaf-10L` Ablation (`r9-vleaf-V001-opp1`):** Single-seed isolated ablation on `1.28M` train / `32k` pure-terminal VAL found R8's unablated `p2_blend=0.40` hurt (`+0.00065 nats`) and `dropout=0.05` was flat; pure-neutral `(p2=0.0, drop=0.0, opp_weight=1.0)` reached **`CE = 0.38404` (`-0.00158 nats` vs. R8 `0.38562`, `spRMSE 59.85`; `V001h-opp05` `0.38388`)**. Updated `scripts/train_cached_vleaf.py` defaults to `(0.0, 0.0, 1.0)`. Full-game H2H vs. `r8-cached-vleaf-10L` is required before shipping `V001-opp1` under a new preset name.
> - **Search, leaf, shrinkage & 1-move belief audit:** Dropped Rung 9A (`mu_b` & per-world CV), Rung 9B (`Belief @ 0.92`, linear history probe, `BelTau`), and 6 search/operator tweaks (`0/6` Holm `p < 0.05`). On `Kill-Gate A` (`32k` VAL), frozen-trunk blind residual beyond per-bucket Platt was `-0.0031 nats` pooled (`bag_after=0` + `bag 1..7 -0.0030`) and only `-0.00036..-0.00059 nats` for `bag >= 29`. On `Bank v3` (`512` strictly independent games, Stage 1+2 `search_hybrid_bag=0` w/ `V001-opp1`, omitting Stage 3), no significant gain was detected for Ply-2 `CachedVLeaf` (`+0.015 pp, p=0.87`), `CF4L_WP` (`+0.086/+0.105 pp, p=0.37–0.43`), a memoryless 1-move `AS11` proxy (`-0.006/-0.092 pp`), or `tau` recalibration (`+0.001 pp`), while Retained-Leave Oracle remained strong (`+0.434 pp, z=+3.67`). Confirmed `search_hybrid_bag=0` beats `hybrid` by `+0.23..+0.39 pp/move (p=0.001–0.013)`.
>
> **Rung 9 Report:** [notes/rung9-report.md](notes/rung9-report.md) | **Rung 8 Report:** [notes/rung8-report.md](notes/rung8-report.md) | **Rung 7 (`v1.0`) Report:** [notes/rung7-report.md](notes/rung7-report.md) | **Chronological Index:** [notes/README.md](notes/README.md)

---

## Next Frontier (Rung 10 Options — Awaiting Decision)

1. **Fresh Pre-Registered `TEST_SEED=42` (`offset 50000`) vs. Uncapped `bestbot-infer (inferbudget=1000)`:** Currently `50.84% ± 1.91%` CV (`52.34% ± 2.22%` raw on `512p` `offset 35000`); resolving formally on untouched seeds requires a fresh `offset 50000` run (`4,096`–`8,192` pairs).
2. **Native Apple M4 Verification & `v1.1` Release:** Benchmark pinned `R8-Champ-Z4a` (`r8-cached-vleaf-10L` + `4L160`) natively on an Apple M4 Mac Mini (and separately evaluate `r9-vleaf-V001-opp1` in full-game paired VAL H2H if considering a swap).
3. **Next-Paradigm Rung 10 Architecture:** End-to-end RL / value+policy training from full `Z4a` search trajectories, multi-turn sequential particle-filter belief preserving history, or longitudinal Rung 1→8 concept-emergence interpretability probes.
