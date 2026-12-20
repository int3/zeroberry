# r8-test-z4a-vs-bestbot-infer (PRE-REGISTERED HELD-OUT TEST — DECISIVE WIN!)

- **Pre-registration:** Committed & pushed at `3cd6160` (`runs/r8-test-z4a-vs-bestbot-infer/prereg.json`) BEFORE launch; fixed `4,096` pairs (`8,192` games), `TEST_SEED=42`, untouched `pair_offset=35000..39095`, zero early stopping / peeking.
- **Candidate (`R8-Champ-Z4a`):** Frozen `v1.0` weights + `CachedVLeaf-10L` (`3.5 MB`, Stage 1 `M=18, R1=256`, zero Stage-1 pooling) + `4L160` (`5.2 MB`, strictly for Stage-3 ply-1/2 `k=4` and `bag 3..14` `lk=8` rollout selection) + fresh unbiased Stage 2 (`M2=6, R2=384`) + Stage 3 (`M3=3, R3=384`, `as_sym_de_ply2`, `leaf_fast_single=True`, `adaptive_halve_z=2.0`) + unmodified `v1.0` exact `bag 0/1/2` + `Belief v2` (`search_hybrid_bag=0`).
- **Apple M4 Mini Compute (32-game conservative MPS profile, `4L160 = 0.38 ms/item`):**
  - **Mean:** `22.24 s [19.26, 25.55]` (`3.1×` faster than `v1.0`'s `69.57 s`)
  - **p50:** `19.84 s [17.56, 22.78]` (`4.5×` faster than `v1.0`'s `89.72 s`)
  - **p90:** `42.39 s` (`2.7×` faster than `v1.0`'s `114.11 s`)
- **Held-Out `TEST` Result vs. 100% Uncapped `MacondoZig v1.0.2 bestbot-infer` (`inferbudget=200`, `trunc = 0 / 68,453`):**
  - **Win Rate:** **`51.57% ± 0.81%`** (**`z = +3.78σ`**, `p = 0.000158`, **`+10.9 [+5.2, +16.6]` Elo**)
  - **Spread:** **`+1.66 ± 1.42 pts`** (**`z = +2.30σ`**) [`420.68` vs `419.02`], `median = +3.0 pts`
  - **Close games (`<= 10 pts`):** `54.8%` (`767` games); `bag0_lead = 49.4% (+2.3 pts)` (`WR|lead = 91.5%`, `WR|trail = 12.5%`)
  - **Same-run H100 latency (`64w`):** `7.54 s` mean / `3.08 s` p50 vs. Macondo `13.98 s` / `13.07 s`.
- **Verdict:** Decisively beats uncapped `bestbot-infer` (`p = 0.000158`, 95% lower bound `50.76% > 50.0%`); unpaired vs. `v1.0` (`51.61% ± 0.83%`) is `-0.04 ± 1.17 pp` (exploratory per `prereg.json`) at `4.5×` faster modelled M4 p50 / `3.1×` faster modelled M4 mean.
