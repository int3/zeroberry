# r14-val-h2h-w1-exact-vs-v12 — Workstream 1f 512-Pair `VAL` Confirmation vs. Pinned `v1.2`

**Split:** Disjoint `VAL_SEED = 100_000, pair_offset = 92000`, `512` pairs (`1,024` games), `peg_prefix = 0`, `search_threads = 2`, deterministic `MovegenBudget`.
**Arms:**
- `A`: `v1.2` + bundled Workstream 1 exactness suite (`search_late_eg_retry=True`, `search_late_eg_no_trunc_fw=True` at `bag 3..14`, `search_bag12_eg_no_trunc_fw=False` at `bag 1–2`, `eg_close_fw_exact_only=True` at `bag == 0`)
- `B`: exact pinned `v1.2` (`all 4 flags False`)

## Results (`6,970.5s` on 6×H100, `24` workers)
- **Win rate:** **`50.59% ± 0.93%` (`z = +1.24`, `+4.1 Elo`)** — discordant WR pairs **`15 vs 10`**
- **Spread:** **`+0.15 ± 1.11` (`z = +0.27`)** — discordant spread pairs **`90 vs 73`**
- **`bag == 0` entry:** `bag0_mean_lead = +0.40` pts, `bag0_lead_frac = 50.59%`
- **Latency (`24`-worker contended H100):** `p50` identical (`1,075.1 ms` vs `1,074.8 ms`), mean `6,528 ms` vs `5,455 ms` (reflecting `late_eg_retry=True` solving previously locked-out late endgames).

## Decision
**ACCEPTED & LOCKED for `v1.3`:** Bundled Workstream 1 exactness suite eliminates three verified endgame bugs (`tried_eg` lockout, `bag 3..14` truncated `first_win` hallucination `-57.1%` flips, and `bag == 0` unexact `first_win`) while delivering positive full-game `VAL` H2H (`+0.59% WR, +0.40 bag0_lead`) at identical `p50` latency.
