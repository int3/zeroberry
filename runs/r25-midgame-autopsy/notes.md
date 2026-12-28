# Rung 25 — Midgame (`bag >= 15`) Strength Autopsy & Dual-Ceiling Study

- **Hypothesis:** After Rungs 20–24 upgraded `bag <= 14`, genuine midgame (`bag >= 15`) playing strength might still live in target bias (martingale optimism), model capacity, inner reply strength, terminal/4-ply search depth, or `M3_4x` search width.
- **Method:** Four staged non-circular experiments on strictly disjoint `VAL` offsets (`410k`, `420k`, `430k`, `440k`, `450k`; `TEST_SEED = 42` untouched):
  1. Gate 0 (`1,415` roots vs `bestbot-infer`),
  2. Phase 1 (`48,000` shared-prefix `K=8, R=8` terminal+waypoint roots + matched 4-arm `10L256` fine-tune),
  3. Phase 2 (`3,213` midgame roots, fixed true-rack judge),
  4. Phase 3 (`5,613` full-coverage `p=1.0` roots, `640` player-games, exact conditional pre-draw-leave Rao-Blackwellized redraw judge — `31%` variance cut, zero belief bias).
- **Results:**
  - **Closed midgame levers:** `A4_spread` (`-6/-10 bps`), `Q24`/`S0-18` funnel recall (`0.9%/1.7%`, ZB wins), `A6_term_sel` (`-291 bps, z=-3.74`), `S3_m2_term_s3` `bag 15..28` (`-5.6/-5.4 bps`, `79/98`), `S4_m2_6l192` (`-0.7/-9.0`, `26/27`), `ens3` leaf (`<1%` sibling MSE cut), `cal(AS12)` 2-param logit shift (`1/132 = 0.8%` flips despite cutting `-340.3 -> -13.9 bps` martingale bias), `t1_term` (`49.26%` single-pass, sibling MSE `8.45 -> 8.31`).
  - **Phase 3 (`5,613` roots, `p=1.0`, exact RB judge vs `M2_2x`):**
    - `P3_m3_4x` (`+6.07s/pg`): `-6.7 ± 22.3` (`AS4+B`) / `+3.7 ± 20.9` (`HASTY`), `118/125` (`bag 21..28` `36/13` did not replicate: `18/20`).
    - `P3_ply4` (`as_sym_de_ply4 R3=512`, `+1.74s/pg`): `-28.8 ± 28.5` / `-4.6 ± 23.8`, `193/203`.
    - `P3_search_ceiling` (`M3 + ply4 R3=1024 + AS12 k=4`, `+14.03s/pg`): `-8.7 ± 28.8` / `-11.3 ± 24.6`, `191/204`.
    - `P3_belief_ceiling` (`M2_2x` + exact pre-draw leave `(L, E)`): **`+165.1 ± 40.5 bps/pg (+7.99σ)`** (`AS4+B`) / **`+117.7 ± 33.9 bps/pg (+6.80σ)`** (`HASTY`), `342/142` (`TUNE 170/68`, `CONFIRM 172/74`).
- **Diagnosed cause & decision:** `AS12-a` already explains `R² = 0.926` (`bag >= 50`), `0.878` (`29..49`), and `0.805` (`15..28`) of noise-free 4-ply sibling variance; no detectable gain ($\gtrsim 30\text{ bps/pg}$ at 80% power) remains from midgame search depth/width above `M2_2x`. Keep `R24-Full`'s `M2_2x` as the `v1.6` midgame default; scope Rung 26 belief work by benchmarking `Uniform` vs `NML2` vs `Exact Leave` on Macondo/human games.
- **Full report:** [notes/rung25-report.md](../../notes/rung25-report.md)
