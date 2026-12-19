# r8-val-z4a-v2-vs-bestbot-infer

- **Config (`R8-Z4a`):** `CachedVLeaf-10L` Stage 1 (`M=18, R1=256`, always retaining AS #1, zero Stage-1 pooling / winner's curse) → fresh unbiased Stage 2 (`M2=6, R2=384`, 100% frozen `v1.0` `Q11-S` + `AS12-10L` `leaf_fast_single=True`) → Stage 3 (`M3=3, R3=384`, `as_sym_de_ply2`, `rollout_as=4L160`, `opp_as_k=4`, `AS12-10L` leaves, `adaptive_halve_z=2.0`) + `rollout_as=4L160` on `bag 3..14` (`late_rollout_as_k=8`) + exact `v1.0` `bag 0/1/2` + `Belief v2`.
- **M4 Mini Latency (32g conservative MPS profile, `4L160 = 0.38 ms/item`):**
  - **`mean = 22.24 s [19.26, 25.55]`** (`3.1×` faster than `v1.0`'s `69.57 s`)
  - **`p50 = 19.84 s [17.56, 22.78]`** (`4.5×` faster than `v1.0`'s `89.72 s`)
  - **`p90 = 42.39 s`** (`2.7×` faster than `v1.0`'s `114.11 s`)
  - Even `bag >= 35` alone is `24.38 s` mean / `25.32 s` p50.
- **Result (`VAL_SEED=100000`, `offset=0`, `1,024` pairs = `2,048` games vs. 100% uncapped `MacondoZig v1.0.2 bestbot-infer`, `trunc = 0 / 17,104`):**
  - **Win Rate:** **`54.00% ± 1.55% (+5.06σ)`** (`first 512p = 53.17%`, `second 512p = 54.83%`)
  - **Spread:** **`+4.02 ± 2.79 pts (+2.82σ)`** (`median = +9.0 pts`)
  - **Endgame / late:** `close(<=10) = 60.5% (162g)`, `bag0_lead = 51.6% (+6.0 pts)`
  - **Paired vs. `Z3` (`51.44%`, identical `1,024` pairs):** **`+2.56% ± 1.80% (z = +2.80)`**, **`+2.20 ± 3.04 pts`**.
- **Mechanism:** Eliminating Stage-1 pooling removes Stage-1 winner's-curse bias from Stage 2 (`384` completely fresh unbiased CRN worlds vs. `v1.0`'s `128` selection-biased + `256` fresh worlds), while `CachedVLeaf-10L` uses `Belief v2` over `256` worlds for Stage-1 screening in `~40 ms`.
