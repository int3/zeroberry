# r14-trigo-high-n — Nigel Richards `15B TRIGO (+9)` 2013 NSC High-N Exact-EG Analysis

**Script:** `scripts/analyze_trigo_high_n.py` (`1039.3s` on 6×H100)
**Position:** Ben Schoenbrun vs. Nigel Richards, 2013 NSC Round 16 (`web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg`, Ply 22, `bag = 6`, Nigel on `?EGIORT`, trailing `311–367 (-56)`).

## Results (`R = 4,096` paired CRN worlds, `128k` MovegenBudget exact `bag == 0` alpha-beta)
1. **Zero-search Stage-1 `Zeroberry-AS`** ranked Nigel's 9-point setup `15B.TRIGO (+9)` at **`#8 / 4,962` legal moves** (`39.40%`), beating dozens of 70+ pt bingos (`D4.GOaTIER +75` ranked `#6`).
2. **Uniform prior (`96.8%` exact `bag == 0`):** **`#1 15B.TRIGO (+9)` (`52.19% ± 1.53%`)** decisively beats **`#2 D4.GROT (+20)` (`48.36% ± 1.52%`, `Δ = +3.82%`, `z = +4.20`)** and `#3 C1.I(N)GOT` (`46.64%`, `z = -6.51`).
3. **`Belief v2` (`95.5%` exact `bag == 0`):** `#1 D4.GROT` (`38.22% ± 1.48%`) and `#2 15B.TRIGO` (`37.08% ± 1.48%`) are statistically tied (`z = -1.31`), with `#3 D4.TROG` far behind (`33.26%`, `z = -8.56`).
4. **Oracle `CGINNST` (`100.0%` exact):** Knowing Schoenbrun's exact clogging rack (`CGINNST`, zero vowels/blanks), `#1 M1.TEG` (`68.29%`) wins cleanly (`15B.TRIGO` drops to `33.84%`).
