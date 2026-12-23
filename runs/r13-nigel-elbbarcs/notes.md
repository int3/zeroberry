# r13-nigel-elbbarcs — Nigel Richards `elbbarcs.com` Pre-Endgame & Endgame Benchmark

**Script:** `scripts/eval_nigel_elbbarcs.py`
**Source:** Francis Desjardins & Gilles Blanchette's archive (`elbbarcs.com`): 9 North American `bag == 1` pre-endgames (`OTCWL16` ex 1–2, `TWL06` ex 1–7) and 135 North American `RawData.zip` endgames (strictly redacted via `gcg_redactor.py`, evaluated under `NWL23`).

## Results

### Part 1 — 9 North American `bag == 1` Pre-Endgames (zero-leak)
- **`Zeroberry v1.2 + late_eg_retry=True`:** **`9 / 9` (`100%`) optimal on `NWL23`**.
  - Finds `10M.(F)LU` (`8/8`, Stage-1 `AS` rank 7) on `TWL06_ex1` that even Nigel missed.
  - Nails Nigel's `L10 NOG` (down 62, `AS` rank 0) and `11L NU` (down 82, `AS` rank 1).
  - Exposed our `tried_eg` lockout bug live on `TWL06_ex6`: `v1.2` (`retry=False`) picked a `1/8` move; `v1.2 + retry=True` found the `2/8` optimal move.
  - Every optimal move across all 9 positions ranked inside Stage-1 `AS` top-8.

### Part 2 — `RawData.zip` `bag == 0` Endgames (`109 / 135` `NWL23`-legal games, `294` exact moves)
- **Full `Zeroberry v1.2` (`256k` solver):**
  - Overall: **`99.66%` (`293/294`) optimal, `0.044` pts lost, `0/152` win blunders** (beats Quackle v1.0.4 `94.4% / 0.262` and Nigel `98.8% / 0.035` orig dict).
  - Nigel's turns (`155` moves): **`100.00%` (`155/155`) optimal, `0.000` pts lost, `0/104` win blunders**.
- **Pure Single-Pass `Zeroberry-AS` (`v1.2 --preset single-pass`, ZERO search/alpha-beta):**
  - Overall: **`72.45%` optimal, `2.531` pts lost, `3/152` win blunders**.
  - Nigel's turns: **`74.19%` optimal, `1.955` pts lost, `1/104` win blunders**.
  - Top-10 opponent turns (`102` moves): **`72.55%` optimal, `2.451` pts lost** — outperforming World Top-10 human players (`63.06% / 3.11` orig dict, `55.88% / 5.56` NWL23) with a single neural forward pass.
- Top-20 standout Nigel games also mined into `report.json`.
