# Rung 18 Report: Eliminating Hand-Picked Lapse Constants via 0-New-Parameter Shtarkov Posterior NML

**Date:** 2026-12-25  
**Hardware:** 8× NVIDIA H100 80GB (224 CPUs)  
**Starting Baseline:** Frozen `v1.4` (`C1_proper`, 18 conditional stacking weights + `belief_eps = 0.1102` + `belief_bma_eps = 0.2585`, fit using hand-picked synthetic lapse simulators `sp_partial_dict`/`sp_vocab`) + Rung 17 locked speed profile (`R17_2k_eoc64`)

---

## 1. Executive Summary & Motivation

An audit after Rung 16 caught an anti-eyeballing violation in `v1.4`: although `C1_proper` trained on zero human games, its synthetic lapse mixture included hand-picked parameters (`sp_partial_dict` `0.35..0.90` word-knowledge rate and `sp_vocab` `25%` / top-`18` cutoff) chosen after observing human-dev failure modes, and inherited two prior floors (`belief_eps = 0.1102`, `belief_bma_eps = 0.2585`).

**Rung 18 Goal:** Replace all 19 tainted parameters with a **100% strictly zero-prior, anti-eyeballing** mechanism that:
1. Uses **zero** hand-picked lapse simulators, **zero** fitted stacking weights, **zero** `eps` floors, and **zero** human data in design/tuning/selection;
2. Preserves or improves real full-game strength and tail safety against arbitrary suboptimal opponents (greedy bots, single-missed-move lapses, humans, or a zero-prior local best-response adversary).

### Headline Result — Locked Winner: 0-New-Parameter Shtarkov Posterior `NML2` (`A7_nml2_0p`)

On candidate unique leaves (or `(L, E)` pairs for exchanges) with exact leave-space hypergeometric (or proposal) mass $w_{\text{unif}, i}$ and 8-tier spread BMA posterior $w_{\text{bma}, i}$ under clean zero-prior lagged `Belief v5` (`belief_eps = 0.0`, `defensive_eps = 0.0`):

$$w_{\text{NML2}, i} = \frac{\max\!\bigl(w_{\text{unif}, i},\, w_{\text{bma}, i}\bigr)}{Z_{\text{NML}}}, \qquad Z_{\text{NML}} = \sum_{j=1}^U \max\!\bigl(w_{\text{unif}, j},\, w_{\text{bma}, j}\bigr) \in [1, 2]$$

This introduces **0 new parameters** (eliminating all 18 stacking weights + `0.1102` + `0.2585`), adds **`0.0 ms` latency**, and mathematically guarantees a deterministic pointwise worst-case floor $\log_2(w_{\text{NML2}, i} / w_{\text{unif}, i}) \ge -\log_2 Z_{\text{NML}} \ge -1.000\text{ bit}$ on **every** candidate leave, turn, and move type (placements, passes, and exchanges).

| Benchmark (All Strictly Zero-Prior Selected; External Diagnostics Strictly One-Shot After Locking) | `A7_nml2_0p` (Locked R18, **0 new params**) | Frozen `v1.4` (`C1_proper`, **19 params**) | Delta / Verdict |
|---|---:|---:|---|
| **Full-Game Paired `VAL` H2H (`512p = 1,024g`, `offset 180k`, both R17 speed)** | **`51.51% ± 1.81%`** (`+2.47 ± 3.01` pts, `651/1558 ms`) | `48.49%` (`667/1539 ms`) | **`+1.51%` (`z = +1.64`)**, `bag0_lead = +2.56`, `0 ms` overhead |
| **Pre-Registered Untouched `TEST` vs. `bestbot-infer` (`4,096p = 8,192g`, `offset 85k`, `trunc=0`)** | **`51.62% ± 0.84%`** (`+3.78σ`, `p=0.000157`, **`+11.2` Elo**, `+1.49 ± 1.47` pts, `1.63s/5.94s`) | `51.39% ± 0.82%` (`+3.33σ`, `+9.6` Elo, `+1.48`, `1.97s/9.31s`) | **Highest 8k `TEST` WR in project history**, `0` tainted params, `1.57×` faster mean (`8.3×` faster p50 than Macondo) |
| **External `VAL` vs. `bestbot-infer` (`inferbudget=200`, `512p = 1,024g`, `offset 200k`, `trunc=0`)** | **`51.81% ± 2.25%`** (`+3.79 ± 4.12` pts, `1.12s` p50 / `4.26s` mean) | — | **`+1.58σ` WR / `+1.81σ` spread**, `close<=10` `53.1%`, **`23.7×` faster p50 / `6.3×` faster mean** than Macondo |
| **Step 3d Production Search Bank (`240g / 2,165t`, `R_eval=256`, vs `unif`)** | `ALL: +25.4 ± 45.5` · **`bag≤14: +32.8`** · **`bag 3..7: +26.9`** | `ALL: +38.5` · `bag≤14: +25.6` · `bag 3..7: +0.5` | `#1` zero-prior arm overall; beats `v1.4` in `bag≤14` (`+7.2`) & `bag 3..7` (`+26.4`, all 3 pops!) |
| **Step 3d `AS10L_miss_top1` (`64g / 578t`, single missed move, vs `unif`)** | **`+78.8 ± 120.2`** (`bag≤14: +102.5`, `cvar5: -522.0`) | `+69.6` (`bag≤14: +74.8`, `cvar5: -656.2`) | Beats `v1.4` on mean, `bag≤14`, and worst-5% game tail |
| **Step 3a 5-Family Zero-Prior NLL (`320g / 2,656t`, `N=1024` JK)** | `macro5: +0.917b` · **`worst_CVaR5: -0.735b`** · **`min: -0.875b`** | `macro5: +1.175b` · `worst_CVaR5: -1.492b` · `min: -2.050b` | **`>2×` safer tail**; beats neutral `0.5*HG+0.5*A3` on `strong3` & tail |
| **Step 5b One-Shot Sealed Human (`68g / 871t`, `N=2048` JK, read-only)** | `bag≤14: +0.292b` (`CVaR5: -0.711b`) · `ALL: +0.675b` (`min: -0.882b`) | `bag≤14: +0.312b` (`CVaR5: -1.612b`) · `ALL: +0.898b` (`min: -1.901b`) | Statistically tied in `bag≤14` (`-0.020b`) with **`>2.2×` safer `CVaR5`** (`+0.901b`) |
| **Step 5a Certified `TRIGO` Ply 22 (`R=4,096`, `100%` exact `bag==0`, read-only)** | **`#1 15B.TRIGO` (`43.01%`)** (`+1.10%` over `#2 D4.GROT`) | `#1 15B.TRIGO` (`40.01%`) (`+0.56%` over `#2 D4.GROT`) | Wider margin for Nigel's play than `v1.4` |
| **Step 5a Certified `ALLETEN` Ply 22 (`R=4,096`, `100%` exact `bag==0`, read-only)** | `P(ERS): 26.5%` (`2.8×` unif); `#1 B6.ALLEE 83.28%` ≈ `#2 ex.EELLNT 82.92%` (`z=-0.47`) | `P(ERS): 46.9%`; `#1 ex.EELLNT 80.92%` > `#2 B6.ALLEE 79.80%` (`z=-1.38`) | Collapses uniform `+3.52%` gap `10×` to `0.35%` dead heat; all 4 exchanges > `B6.ANELE` |

---

## 2. Why Safe Subgame LPs Failed — and Astra 6.3's Joint-$H$ Resolution (Steps 1–2c)

Before landing on Shtarkov NML, we thoroughly tested game-theoretic safe subgame solving (inspired by Libratus/Pluribus safe resolving) to see if we could guarantee non-exploitability directly at decision time (`zeroberry/safe_subgame.py`, `7/7` unit tests):

1. **Step 1 (`runs/r18-step1-exact-diag/`): Pointwise Clipped Gift LP (`M_bar[x] >= M_bar[x0] - g(L)`):**
   - Exact gift calibration on `n = 48` natural `bag 2 -> 1` `VAL` turns (~1,200 pairs) showed `g_exact = 3.95%` and confirmed Fable's `g_split_q_as = 2.36%` (`bias -1.59%`, `MAE 3.27%`, `r = 0.604`) is a conservative gift estimator.
   - However, on exact noise-free `bag == 1` (`n = 96` non-decided `VAL` turns, `10` contested), pointwise single-rack safety retained **`0.0%` pure capacity** (`0/96` flips) and only **`10.8%` (`v5`) / `1.3%` (`v1.4`) mixed capacity**. On `ALLETEN` (`U = 1,201`, `R = 16`), it collapsed `100%` back to `B6.ALLEE`.
2. **Step 2 (`runs/r18-step2-signed-gadget/`): Fable's Signed-Margin Resolve Gadget (`S(x) >= 0` across all 4 phases):**
   - Tested unclipped signed opponent margin $s(L) = Q_{\text{opp}}(L, a) - \max_{a' \ne a} Q_{\text{opp}}(L, a')$ with split-half OOS validation across `n = 231` `VAL` turns (`bag 1`, `3..7`, `8..14`, `15..45`).
   - Despite `P(s > 0) = 43.6%` rational mass and `E[s | s > 0] = +2.66%` positive credits, single-rack `S_H(x) >= 0` still retained **`0.0%` pure capacity** and only **`10.1–14.6%` mixed capacity** overall (`bag 3..7`: `2.8–5.3%`). Policy A Pure Maximin achieved `S_in = +0.76 bp`, `S_oos = -2.71 bp`, `dWP = -5.44 ± 4.27 bp`.
   - *Methodological lesson:* Also confirmed never to importance-reweight a small `64`-leaf uniform sample to score sharp posteriors (ESS collapses to `~5`, causing artificial `-17 to -29 bp` winner's curse).
3. **Step 2c (`runs/r18-step2c-joint-h-adv/`): Astra 6.3's Joint Hidden-Rack ($H \mid T$) Mechanism & True Non-Clairvoyant Adversary:**
   - Using MAGPIE's native two-rack CGP (`"MOVER_RACK/OTHER_RACK"`), we integrated over ALL $\le 36$ consistent `(H, bag)` worlds on `N = 24` unconditioned `bag_before == 2` `VAL` positions (`25` contested subgames).
   - **Dramatic confirmation:** Integrating over our hidden rack $H \mid T$ shrinks worst-case per-rack loss by **`30×–100×`** (`3,000 bp → +30.56 bp` for `sp_bma9`; `3,500 bp → +113.89 bp` for `v1.4`), restoring **`98.8%` Joint-$H$ safe exploitation capacity** (`67.41 / 68.23 bp`)!
   - Against the true non-clairvoyant Pre-Move Local Best-Response Adversary (`n = 24`), `B_v5_uncon` had `Delta_BR = +0.00 bp` (`0/24` exploited), and `B_sp_bma9`, `B_th_bma`, and `I_v14_uncon` were each exploited on only `1/24` positions (`Delta_BR = +17.36 bp`, `D_max = 416.67 bp`).
   - **Mechanism takeaway:** Single-rack safe LPs overestimate exploitability by `~50×` because the opponent cannot see our rack $H$ when choosing their move. Because exact online Joint-$H$ range solving is intractable, **unconstrained search over a mathematically tail-bounded, zero-parameter posterior** is the right scalable architecture.

---

## 3. Dead Ends Tested Along the Way (Steps 2b & 2d)

- **Pure 0-param Spread BMA (`eps = 0`)** (`runs/r18-step2b-zeroparam-bma/`): Strong on self-play (`+1.640b`), but marginal likelihood crushes low-$\beta$ tiers on missed moves, causing `-6.04b` tail misses and a **`-42.9 ± 33.5 bps/g` (`z = -2.51`)** regression vs. `v1.4` in Step 3d production search (`-64.6 bps/g, z = -2.82` on `greedy + miss1`).
- **Likelihood-Level Trembling-Hand BMA** (`(1 - \lambda)\text{softmax} + \lambda / |A(R)|`, `runs/r18-step2d-trembling-bma/`): Still suffered `-5.96b` tail misses (`4.6–6.3% < -2b`) because `1 / |A(R)| ≈ 1/400` is crushed by racks where the played move is high-ranked.
- **5-Family Minimax-Regret Stacking with `uniform_random`:** Rejected in pre-launch audit by both Fable and Astra 6.3 (`uniform_random` has $p_U(R \mid a) \propto h(R) / |A(R)| \ne p_{\text{hg}}$ and dominates minimax bit-regret).

---

## 4. Zero-Prior Shtarkov NML Derivation, Audit & Selection (Steps 3a–3d)

### 4.1 Step 3a: 5-Family Strictly Parameter-Free Zero-Prior Benchmark (`320g / 2,656t`, `N = 1024` JK)

All 5 evaluation families use **zero** human data and **zero** hand-picked lapse constants: `AS-10L`, `AS-4L160`, `ZeroBerry-Q`, `greedy` (`argmax(score)`), and Astra's 0-constant `AS10L_miss_top1` (single missed move: `AS-10L` plays `#2` whenever `>= 2` moves exist).

| Predictor | New Params | `macro5` JK | `strong3` JK | `robust2` JK | `worst_CVaR5` | `worst_min` |
|---|---:|---:|---:|---:|---:|---:|
| `A3_lagv5_spbma` (unprotected `eps=0`) | 0 | `+1.2286b` | `+1.6396b` | `+0.6120b` | `-3.922b` | `-6.039b` |
| `A4_eq50_A3` (neutral `0.5*HG + 0.5*A3`) | 0 | `+0.9307b` | `+1.1745b` | `+0.5652b` | `-0.891b` | `-0.978b` |
| **`A7_NML2_A3` (`NML(HG, A3)`, `v5_eps=0`)** | **0** | **`+0.9173b`** | **`+1.1903b`** | **`+0.5079b`** | **`-0.735b`** | **`-0.875b`** |
| `A8_NML3_full` (`NML(HG, A2, A3)`, `v5_eps=0`) | 0 | `+0.9157b` | `+1.2049b` | `+0.4818b` | `-0.859b` | `-1.082b` |
| `C_eps25_A3` (1-scalar `0.25*HG + 0.75*A3`) | 1 | `+1.1215b` | `+1.4408b` | `+0.6427b` | `-1.699b` | `-1.936b` |
| `REF_v14` (tainted `C1_proper`, reference only) | 19 | `+1.1745b` | `+1.5134b` | `+0.6662b` | `-1.492b` | `-2.050b` |

### 4.2 Production Implementation & Opus High-Effort Audit

Wired `aggregation_mode: str = "auto" | "bma" | "conditional_stack" | "nml2" | "nml3"` into `ZeroPriorLogitBMAInferrer` and `build_bma_inferrer_from_cfg` ([rack_infer.py](file:///home/ubuntu/src/zeroberry/zeroberry/rack_infer.py)) plus CLI flags in [eval_vs_macondo.py](file:///home/ubuntu/src/zeroberry/scripts/eval_vs_macondo.py). Opus high-effort review verified zero math bugs across placements, passes, and exchanges; per Opus's review we added `nml_k`/`has_lag` diagnostics, fixed the `use_stack is not True` config guard, nulled unused legacy manifest keys in `eval_vs_macondo.py`, expanded pass/exchange/exact NML unit tests (`17/17` passed), and included the neutral `0.5*HG + 0.5*A3` control (`A4_eq50_A3`) in Step 3d.

### 4.3 Step 3d: Real Production Search Paired Decision Bank (`240` `VAL` games, `2,165` turns, `R_eval = 256`)

Evaluated all 7 arms inside real `OnlineASSearchPolicy` (with R17 speed profile, neutral `unif` trajectory, zero winner's curse `R_eval = 256` disjoint true-leave CRN worlds) across `128 strong_as10 + 48 greedy + 64 AS10L_miss_top1`:

| Arm vs. `unif` (`bps/game`) | `ALL_240g` (`cvar5`) | `bag <= 14` | `bag 3..7` | `strong_as10` (`bag≤14`) | `AS10L_miss_top1` (`bag≤14`) | `ALL` vs. `REF_v14` |
|---|---:|---:|---:|---:|---:|---:|
| `A3_spbma_0p` (unprotected) | `-4.3 ± 47.9` (`-990.5`) | `+7.7` | — | `+3.8` (`-3.4`) | `-0.4` (`+54.6`) | **`-42.9 ± 33.5` (`z=-2.51`)** |
| `A4_eq50_A3` (neutral `50/50`) | `+18.6 ± 44.9` (`-785.2`) | `+32.5` | `+13.2` | `+4.2` (`+20.6`) | `+52.7` (`+89.4`) | `-19.9 ± 34.6` (`z=-1.13`) |
| **`A7_nml2_0p` (LOCKED WINNER)** | **`+25.4 ± 45.5` (`-710.1`)** | **`+32.8`** | **`+26.9`** | `+11.9` (`+14.3`) | **`+78.8` (`+102.5`)** | **`-13.2 ± 37.5` (`z=-0.69`)** |
| `A8_nml3_0p` (`NML(HG,A2,A3)`) | `+23.4 ± 44.2` (`-626.3`) | `+30.4` | `+22.6` | `+18.2` (`+22.1`) | `+63.2` (`+84.5`) | `-15.1 ± 37.5` (`z=-0.79`) |
| `C_eps25_A3` (`eps = 0.25`) | `+16.2 ± 48.3` (`-925.7`) | `+13.7` | — | `+26.7` (`+11.4`) | `-21.0` (`+35.4`) | `-22.3 ± 37.7` (`z=-1.16`) |
| `REF_v14` (19 tainted params) | `+38.5 ± 43.5` (`-648.1`) | `+25.6` | `+0.5` | `+27.7` (`+11.9`) | `+69.6` (`+74.8`) | `0.0` |

**Selection rationale (zero human peeking):** `A7_nml2_0p` beat `A4_eq50_A3` on mean WP, `bag 3..7` (`+26.9` vs `+13.2`), and `cvar5` (`-710` vs `-785`); beat `A8_nml3_0p` on `ALL_240g`, `bag <= 14`, `bag 3..7`, `AS10L_miss_top1`, `greedy`, and Step 3a; beat `REF_v14` in `bag 3..7` on **all three opponent populations** (`+33.1` strong, `+7.7` greedy, `+27.2` miss1); and is strictly the simplest architecture (2 experts, 1 BMA loop, exact `-1.000b` floor).

---

## 5. Full-Game Confirmation & One-Shot Read-Only External Diagnostics (Steps 4–5)

1. **Full-Game Paired `VAL` H2H (`runs/r18-val-h2h-nml2-vs-v14/eval.json`, `512p = 1,024g`, `offset 180k`, both R17 speed):**
   - **`A7_nml2_0p` vs. Frozen `v1.4`:** **`51.51% ± 1.81%` (`z = +1.64`)**, Spread **`+2.47 ± 3.01` (`z = +1.61`)**, `bag0_lead = +2.56`, identical latency (`651/1558 ms` vs `667/1539 ms`).
2. **External `VAL` H2H vs. Macondo `bestbot-infer` (`runs/r18-val-nml2-vs-bestbot-infer-1k/eval.json`, `inferbudget=200`, `512p = 1,024g`, `offset 200k`, `trunc=0/8,470`):**
   - **`A7_nml2_0p + R17` vs. Uncapped `bestbot-infer`:** **`51.81% ± 2.25%` (`+1.58σ`, `+12.6 Elo`)**, Spread **`+3.79 ± 4.12` (`+1.81σ`, `423.91` vs `420.12`)**, `close<=10` **`53.1%`** (`97g`), `bag0_lead = +4.4 pts` (`51.3%`), latency **`1.12s` p50 / `4.26s` mean** vs. Macondo **`26.56s` p50 / `26.87s` mean** (**`23.7×` faster p50 / `6.3×` faster mean**).
3. **One-Shot Sealed Human (`runs/r18-step5b-oneshot-sealed-human/report.json`, `68g / 871t`, `N = 2048` JK):**
   - `bag <= 14` (`172t / 52g`): `NML2 = +0.2918b` vs `v1.4 = +0.3119b` (statistically tied, `d = -0.0201b` `[-0.1134, +0.0697]`), with **`+0.901b` safer `CVaR5`** (`-0.711b` vs `-1.612b`) and `min = -0.882b` vs `-1.878b`.
   - `ALL` (`871t / 68g`): `NML2 = +0.6751b` (`CVaR5 = -0.698b`, `min = -0.882b`, `0.00% < -2b`, `Z = 1.427`) vs `v1.4 = +0.8983b` (`CVaR5 = -1.505b`, `min = -1.901b`).
4. **One-Shot Certified Nigel Richards Diagnostics (`runs/r18-step5a-nigel-certified/report.json`, `R = 4,096`, `100.0%` exact `bag == 0`):**
   - **`TRIGO` Ply 22:** `r18_nml2_0p` ranks **`#1 15B.TRIGO` (`43.01% ± 1.51%`)** ahead of `#2 D4.GROT` (`41.91%`, `-1.10%`, `z=-1.24`) and `#3 C1.I(N)GOT` (`38.43%`, `-4.58%`) — wider margin than `v1.4` (`+0.56%`).
   - **`ALLETEN` Ply 22 (`U = 1,201`, `Z = 1.4617`):** `r18_nml2_0p` lifts `P(ERS)` `2.8×` (`9.5% → 26.5%`), `P(S)` `42.9% → 60.5%`, and `EIRSTU` `4.2×` (`+2.070b`), collapsing uniform's `+3.52%` `B6.ALLEE` lead (`z = +5.08`) by `10×` to a **`0.35%` statistical dead heat** (`#1 B6.ALLEE 83.28%` vs `#2 ex.EELLNT 82.92%`, `z = -0.47`), while ranking all 4 exchanges clearly above `B6.ANELE` (`76.98%`, `z = -8.94`).

---

## 6. Pre-Registered Untouched 8,192-Game Held-Out `TEST` Confirmation (`offset = 85000`)

Executed strictly after locking `A7_nml2_0p + R17_2k_eoc64` on `VAL` (`runs/r18-test-nml2-vs-bestbot-infer-85k/eval.json`, `4,096` pairs = `8,192` games, `TEST_SEED = 42`, `pair_offset = 85000..89095`, zero interim WR peeking, `64` workers, `--macondo-threads 3`, `9h 21m`):

- **Win Rate:** **`51.62% ± 0.84%`** (**`+3.78σ`**, two-sided **`p = 0.000157`**, **`+11.2` Elo**) — `675` 2–0 vs `548` 0–2 (`701` won vs `563` lost, `2,832` splits; net **`+138` pairs**).
- **Spread:** **`+1.49 ± 1.47` pts** (`+1.99σ`, `420.18` vs `418.69`, median `+3.0`).
- **Close games (`<= 10` pts):** **`54.5%`** (`774` games); **Bag-0:** `+2.51` pts (`WR | lead = 90.7%`, `WR | trail = 12.4%`).
- **Macondo verification:** `trunc = 0 / 68,209`, `mean_sims = 170.4`, `mean_bits = 1.282`.
- **Latency (identical 64w cluster setup to `v1.4`):** ZeroBerry `p50 = 1.63s` / `mean = 5.94s` vs Macondo `13.48s` / `14.70s` (**`8.3×` faster median / `2.47×` faster mean** than Macondo; **`1.57×` faster mean** than `v1.4`'s `9.31s`).

Ready to freeze & publish as **`Zeroberry v1.5`** on Jez's go-ahead!
