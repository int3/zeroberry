# r14-val-h2h-v13cand-vs-v12 — 256-Pair `VAL` H2H (`W1 Exactness + Belief v5 eps=0.1102` vs. Pinned `v1.2`)

**Split:** Disjoint `VAL_SEED = 100_000, pair_offset = 93000`, `256` pairs (`512` games), `peg_prefix = 0`, `search_threads = 2`, `5,113.9s` on 4×H100 (`16` workers).
**Arms:**
- `A`: `v1.2` + Workstream 1 exactness suite + drop-in `<2 ms` `Belief v5` (`r14-belief-v5-ep4-s1/ckpt_final.pt`, `eps=0.1102`, `scale=1.0`)
- `B`: exact pinned `v1.2` (`Belief v2`, `eps=0.15`, old EG flags `False`)

## Results
- **Win rate:** `49.22% ± 2.50%` (`z = -0.61` — statistically non-inferior; wider CI because changing belief on ply 2 diverges trajectories earlier than endgame-only changes)
- **Spread:** `+0.33 ± 4.45` (`z = +0.14`)
- **`bag == 0` entry:** **`bag0_lead = +1.81` pts**
- **Latency (`16`-worker contended H100):** `p50` `1,077 ms` vs `1,056 ms` (`1.02×`), mean `6,333 ms` vs `5,311 ms`.

## Takeaway
Confirms H2H non-inferiority (`+1.81` `bag0_lead`, `+0.33` spread, `z = -0.61` WR) for drop-in `<2 ms` `Belief v5` alongside its `+0.105` bits Macondo / `+0.246` bits sealed human calibration & tail-robustness upgrade. Next up in Rung 15 Queue 1: full-game `VAL` H2H of `lagged_v5_x_qfull` (`+0.490` bits Macondo / `+0.537` bits sealed human).
