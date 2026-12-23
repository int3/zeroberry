# r13-val-h2h-retry-vs-v12-confirm768 — 768-Pair Confirmation of `late_eg_retry` Alone vs. Pinned `v1.2`

**Split:** Disjoint `VAL_SEED = 100_000, pair_offset = 91000`, `768` pairs (`1,536` games), `peg_prefix = 0`, `search_threads = 2`, deterministic `MovegenBudget`.
**Arms:** `A = v1.2 + search_late_eg_retry=True (no_trunc_fw=False)` vs. `B = pinned v1.2`.

## Results
- **`offset 91000` (`768` pairs = `1,536` games):**
  - `WR = 49.84% ± 0.59% (z = -0.54)` (`2–0: 9`, `0–2: 12`, discordant `10 vs 12`, exact binomial `p = 0.8318`)
  - `Spread = +0.27 ± 0.74 pts (z = +0.71)` (`bag == 0` lead `+0.12`, spread sign `95 vs 72`, exact `p = 0.0884`)
  - Latency (`48` workers × `2t`): `p50 1,303 → 1,314 ms` (`+0.8%`), `mean 5,750 → 6,732 ms` (`+17.1%`).
- **Pooled `1,024` pairs (`2,048` games: `offset 90000` `256p` + `offset 91000` `768p`):**
  - `WR = 50.17% ± 0.51% (z = +0.65)` (discordant `18 vs 13`, exact `p = 0.4731`)
  - `Spread = +0.43 ± 0.67 pts (z = +1.26)` (spread sign **`136 vs 96`**, exact `p = 0.0103`).

## Takeaway
The `offset 90000` `256`-pair `WR = 51.17% (z = +2.21)` did **not** replicate as a `+8 Elo` win-rate jump (the earlier z-score came from `8 vs 1` discordant pairs), though spread sign favors retry (`136 vs 96`, `p = 0.0103`). Crucially, `late_eg_retry=True` *alone* still suffered from the truncated `first_win=True` depth-2/3 move bug (`zeroberry/search.py:1234`, diagnosed on `pair=80508` / `80244`), which we now evaluate together with `late_eg_no_trunc_fw=True` in the 4-arm Bank A+B benchmark (`runs/r13-no-trunc-fw-val/`).
