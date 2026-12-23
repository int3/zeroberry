# r13-alleten-high-n — Nigel Richards `ALLETEN` Ply 22 High-N Exact-EG Analysis

**Script:** `scripts/analyze_alleten_high_n.py`
**Position:** Mike Johnson vs. Nigel Richards, Word Cup 2025 Round 11 (`web/app/src/data/games/02_johnson_richards_55430.gcg`, Ply 22, `bag = 7`, Nigel on `ALLETEN`, leading `379–326 (+53)`, opponent's prior turn was `J11 (SE)E +6` leaving `DUSTIER`).

## Hypothesis
Test whether Macondo's 5-ply KLV2 `#1 8K (YE)NTE (+24)` (`82.8%`) holds up when rolled out to **exact `bag == 0` alpha-beta proof**, and separate the effect of **rack inference** (`Uniform` vs `Belief v2` vs `Macondo infer -budget 1000` 1,200-leave posterior sampled directly into Zeroberry's exact-EG engine vs `Oracle DUSTIER`) from rollout policy (`Zeroberry-AS` vs `Zeroberry-Q`).

## Method
- `R = 10,240` paired CRN worlds across 15 top moves (`128k` MovegenBudget + `late_eg_retry=True` → `98.6–98.9%` proven-exact `bag == 0` solves), plus `R = 1,024` exact spread (`first_win=False`) and `R = 4,096` `Q`-rollout sensitivity check.

## Results
1. **Macondo's `#1 8K (YE)NTE` collapses to `#14 / 15` under exact `bag == 0` playout across every prior:**
   - Macondo `infer(1000)`: `64.73%` (`-14.64% ± 1.14%` vs `#1`, `z = -25.15`)
   - `Belief v2`: `64.23%`; `Uniform`: `67.78%`; `Oracle DUSTIER`: `65.50%`.
2. **Rack inference drives the `B6 ALLEE` vs. exchange flip (`-12.3%` on `B6 ALLEE`):**
   - **Uniform:** `#1 B6 ALLEE` (`88.14%`) dominates exchanges by `+3.5–6.7%`.
   - **Macondo `infer(1000)` (`S: 96.6%, E: 99.7%`):** Top 7 moves are all exchanges led by `#1 ex.AEELLNT` (`79.37% ± 0.78%`, `+3.57% ± 1.10%` over `#8 B6 ALLEE`, `z = +6.36`); Nigel's `ex.EELLT` is `#6` (`76.04%`).
   - **`Belief v2` (15% uniform defensive mix, `S: 79.7%, E: 92.1%`):** `#1 B6 ALLEE` (`76.33%`), `#2 ex.ELLT` (`76.05%`), `#3 ex.EELLNT` (`76.00%`) are a statistical dead heat (`z = -0.49 / -0.61`); Nigel's `ex.EELLT` is `#4` (`74.96%`).
   - **Oracle `DUSTIER`:** `B6 ALLEE`, `B6 ANELE`, and `ex.AEELLNT` all win `100.00%` (`ex.EELLT` `93.27%`).
3. **`Q`-rollout sensitivity (`R = 4,096`)** confirms the identical qualitative ranking.
