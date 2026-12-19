# r8-val-z3-v4-vs-bestbot-infer (REJECTED — RETAIN BELIEF v2)

- **Hypothesis:** Test whether `r8-belief-v4-pop` (`s=0.92`, `+0.035 bits` on held-out search/PEG `bag <= 14`) beats incumbent `Belief v2 (s=1.00)` when paired on identical `1,024` VAL pairs (`offset=0`) against uncapped `bestbot-infer`.
- **Result (`1,024` pairs = `2,048` games, `trunc = 0 / 17,070`):**
  - `Z3 + Belief v4 (s=0.92)`: `WR = 50.88% ± 1.66% (+1.04σ)`, `Spread = +0.59 ± 2.94 pts`, `close(<=10) = 53.4%`, `bag0_lead = +2.8 pt`.
  - vs. `Z3 + Belief v2 (s=1.00)`: `WR = 51.44% ± 1.70% (+1.66σ)`, `Spread = +1.82 ± 2.95 pts`.
- **Decision:** Failed pre-committed promotion gate (`paired z >= 2.0`); **retain incumbent `v1.0` `Belief v2`**. Consistent with Fable's offline diagnosis (`v2` had higher overall `val_search` bits `1.1108` vs `v4`'s `1.1032`).
