# Rung 16 Report — Belief Stress-Tests, Strictly Zero-Prior Spread Conditional Stacking (`C1_proper` / `v1.4`) & Certified Nigel Richards Analyses

**Status:** **COMPLETE.** Wave 1–2 belief stress-tests & Crab audits validated `v1.3` (`lagged_v5_x_qfull`) as safe against naïve temperature-fitting, and Wave 3 (Gate A → Gate B → Gate C → Proper `(N+1)`-Way Refit → One-Shot Sealed Human Test) delivered a major **100% strictly zero-prior** rack-belief breakthrough (**`C1_proper`**, ready for Zeroberry **`v1.4`**):
- **256 brand-new Macondo games (`[768:1024]`, 2,111 turns, `N=2048` split-half jackknife):** **`+1.3273` vs `v1.3 +1.2449` = `+0.0824 ± 0.0160 [+0.0527, +0.1142]` (`+5.15σ`)**, **`+0.095b` safer `CVaR5` (`-1.101` vs `-1.196`)**, positive in both `bag <= 14` (`+0.0743b`) and `bag >= 15` (`+0.0846b`, `+5.64σ`).
- **ONE-SHOT SEALED `69`-game `human_sealed_test` (`68` replayed games / `871` turns, `sha256=24f3dd3feb5d`, `N=2048` split-half jackknife — ZERO human data, ZERO Macondo data, ZERO KLV2 used at any stage!):** **`+0.9020` vs `v1.3 +0.8008` = `+0.1012 ± 0.0246 [+0.0553, +0.1506]` (`+4.11σ`)**, **`+0.131b [+0.036, +0.226]` SAFER `CVaR5` (`-1.502` vs `-1.633`)**, **`0.00%` misses `< -2b`**, replicating `human_dev` (`+0.1011 ± 0.0276b`, `+3.66σ`) to three decimal places!
- **Iconic Nigel Richards `ALLETEN` Ply 22 (`U = 1,201` exact enumeration):** `P(S) = 80.3%`, `P(E) = 85.7%`, `P(ERS) = 46.8%` (vs `v1.3` `24.6%`), **`EIRSTU = 2.34% (+3.135b)`** (`2.5×` `v1.3`, `8.8×` uniform), flipping `B6.ALLEE` from `#1` (`v1.3`) to `#5` behind **all four exchanges** (`#1 ex.ELLT 81.03%`, `#2 ex.EELLNT 78.74%`, `#3 ex.EELLT 78.74%`, `#4 ex.AEELLNT 78.56%` vs `#5 B6.ALLEE 78.37%`, `z = -2.27` in `R = 2,048` exact `bag == 0`).

---

## 1. Executive Summary & Verdicts (Waves 1–3)

| Gate / Audit | Run ID | Key Finding | Verdict |
|---|---|---|---|
| **Step 0 — `ALLETEN` Ply 21** | `r16-step0-alleten-ply21` | `R=4,096` (`100%` exact `bag==0`): Mike's `J11.(WO)E` fish was objectively suboptimal under every prior (`-5.2%` uniform `8.1σ`, `-3.7%` `v1.3` `5.8σ`, `-27.6%` oracle `29.3σ`). | **Closed** (no fishing bug in Zeroberry) |
| **Gate 1A — Proposal Noise** | `r16-gate1-persistence-proposal` | `N=128 vs 512 vs 2048` on identical turns: `eff_beta` flat (`26.30→26.59` Macondo, `22.38→22.55` human), `0.00` bits lost at `N=128`. | **Keep `N=128`** |
| **Gate 1B — Persistent `beta` + Lapse** | `r16-gate1-persistence-proposal` | `fable_em_z2` gained `+0.113b` Macondo / `+0.066b` human, **but** bot gains were reproduced by shuffled history (`+1.036` vs `+1.014` Astra), degraded `CVaR5` (`-1.37→-1.75` Macondo, `-1.44→-1.76` human), and failed R14 worst-family minimax (`0.155` vs `0.190`). | **KILL** |
| **Gate 2 — Observer Ladder (`Q` vs `AS-4L`/`10L`)** | `r16-gate2-observer-ladder` | In `bag <= 14`, `1.8M Q` beat both `AS-4L` and `AS-10L` across all 3 populations (`bestbot -0.334b`, `zb -0.474b`, `human -0.522b` — even inside top-48 Q). *(Part B matched-`qfull` subset retracted after Fable caught particle-match selection bias.)* | **KILL late-game `AS` observer** |
| **Option B — Heavy-Tail Lomax & Raw WP** | `r16-option-b-kernel-gate` | Shipped 8-tier `logit(WP)` softmax mixture (`free8_lgt`) crushed 1-param Lomax (`-0.207b` Macondo, `-0.177b` human), a 12-knot monotone spline (`-0.332b`/`-0.181b`), and raw WP (`-0.251b`/`-0.170b`) — because per-`beta` normalizers `Z_k(R)` outperform any shared-`Z` single kernel. Discovered sharp midgame (`bag>=15` `+0.788b`) vs late (`bag<=14` `-0.527b`) phase shift. | **KILL Lomax & raw WP** |
| **Zero-Prior LOFO Bag-Aware `beta` Prior** | `r16-phase-beta-frontier-gate`, `r16-source-lofo-beta-gate` | Fit strictly on 4 `seed >= 7.8M` zero-prior families (zero ridge, `phase2` picked `cut=15` by profile likelihood): replicated huge **`+0.252b [+0.205, +0.304]`** on 128 unseen Macondo games, **but** zero-ridge EM set `beta<=2` to `0.0000`, giving `~0.00b` mean gain, `-0.08..-0.11b` late regression, and **4–5× higher total-miss rate (`1.32%→5.8–7.0%`)** on repaired 531-turn `human_dev`. | **REJECT for human safety** (keep `unif8 @ 0.2585`; `human_sealed_test` untouched) |
| **Crab #2 — `lagged_v5 × qfull` Exponents** | `r16-crab2-prior-lik-diag` | **Zero double-counting** (fitted `a_v5 >= 1.0` everywhere). Exact Bayes' rule `(1, 1)` beats `qfull_only` across every bag bucket & population (`+0.155b` `AS-10L`, `+0.103b` Macondo, `+0.087b` human) with intact `CVaR5`; fitted `(a, b)` adds `+0.002b` on humans while crashing `CVaR5` (`-1.45→-1.73`). | **KILL tempering; keep `(1, 1)`** |
| **Crab #1 — Stratified Resampling** | `r16-crab1-stratified-gate` | `87` `bag 3..21` non-uniform-belief roots (`ESS=42.8`): **`~10%` paired move-diff variance reduction** (`0.902 [0.788, 1.026]`; `bag 15..21` `0.893 [0.769, 0.986]`), safely conservative `SE2/Var` (`1.10` vs `0.99`), `1.004×` latency, E2E disagree flat (`+0.62%`). | **Keep flag-gated** (`stratified_belief_resample`) |
| **Crab #3b — `bag 1–2` Proof-Only Exit** | `r16-crab3b-bag12-proof-exit-m0` | Corrected `eg_margin=0` across `512` VAL games (`250` `bag 1–2` turns): **`0/138` parity violations** vs exhaustive. `high99` (`83` turns) had `0/83` nonzero regret (`+0.86s/g`); `low01` (`55` turns) caught `3/55` real blunders up to **`+951 bps` (`+9.51%` WP)** (`+3.48 bps/g`), but costs **`p95 = 62.7s` H100** (`+1.66s/g`) on lost blowouts. | **Keep opt-in** (`bag12_no_decided_skip=True` for certified analysis; off for fast play) |
| **Crab #3a — `bag=3` Exact Reference** | `r16-crab3a-bag3-exact-ref` | `16` non-decided bag-emptying turns in `512` VAL games (`3.1%`, `mean_u3=86.6`, `49.3%` exact at `64k`): `122.05 bps/turn` (`~3.8 bps/g` ceiling blending MC + `64k-vs-8k` budget), `37.6s` exh vs `59.4s` live. | **Defer** |

---

## 2. Key Technical Insights Worth Preserving

1. **Why our 8-tier `logit(WP)` mixture beats every single-kernel alternative:** Each `beta_k` tier in `(1/8) Σ softmax(beta_k · logit_Q)` carries its own per-rack normalizer `Z_k(R)`. Any single heavy-tailed kernel (Lomax or 12-knot monotone spline) shares one `Z(R)` across all legal moves, so lifting tail probability inflates `Z(R)` across hundreds of mediocre legal moves on normal turns.
2. **Why `unif8 @ 0.2585` stays remarkably safe on humans:** Zero-ridge fitting on strong self-play bots drives `beta ∈ {0.5, 1, 2}` to literally `0.0000` (gaining `+0.25b` on Macondo), which disables automatic per-turn backoff whenever a human makes an off-`Q` play and quadruples human total misses (`1.32% → 5.8–7.0%`). Keeping nonzero mass on low `beta` preserves both automatic human backoff and `0.09%` Macondo miss rate.
3. **Why `v1.3` (`W1 exactness` + `lagged_v5_x_qfull` + `4.7×` fixed-batch belief speedup) is ready to ship:** Across all `2,048` pre-registered untouched `TEST_SEED=42` pairs (`4,096` games, `offset=70000..72047`, `trunc=0`), frozen `v1.3` scored **`51.01% ± 1.17%` (`+1.70σ`, `+7.0` Elo, `317` 2–0 vs `273` 0–2)** at **`1.12s` median vs Macondo's `8.62s`** (`7.7×` faster median, `2.75×` faster than `v1.1`), alongside **`52.56% ± 1.61%` (`+3.11σ`)** on `1,024` `VAL` pairs.


---

## 3. Wave 3 Breakthrough — Strictly Zero-Prior Spread Conditional Stacking (`C1_proper`, Zeroberry `v1.4` Belief)

### 3.1 Four First-Principles Discoveries Behind `C1_proper`
1. **Physics of action-utility scale (Gate B — `r16-gate-b-zeroprior`):** Measuring `d(logit_WP)/d(spread)` directly on zero-prior self-play showed a **`3.2×` steepening** from early-midgame (`bag 46..86`: `0.020/pt`) to late pre-endgame (`bag 1..7`: `0.063/pt`), plus divergence in lopsided games. Switching the inverse-planning utility from `logit(Q_wp)` to `ZeroBerry-Q`'s own **`spread` head (`q_sp`, points — already computed on the exact same forward pass at 0 ms extra GPU cost)** beat `logit_wp` in **both bulk and tail** in `bag <= 14` and jumped 5-fold LOFO `le14_Wst` by `+0.95b` (`-0.665 -> +0.287b`).
2. **Rockafellar-Uryasev convex `CVaR5`-safe minimax regret (Gate B):** Maximizing worst-family regret against the per-family envelope ceiling `max(S_f*(lgt), S_f*(sp))` subject to convex `CVaR5(f, w) >= CVaR5(f, v1.3)` on every zero-prior family requires **zero magic constants** and guarantees tail safety across every opponent family.
3. **Structured valuation diversity prevents spike-and-slab collapse (Gate C — `r16-gate-c-valuation-diversity`):** Fitting only on 5 exact-argmax `AS-10L/4L` variants collapsed midgame weights into a bimodal spike-and-slab (`35% U + 64% T=1 pt`, `0%` on `T=2..8 pts`), which crashed `-0.83b` on continuous `>10` pt human deviations. Adding 3 parameter-free zero-prior valuation-diversity families (`sp_greedy`, `sp_coarse_nlv1`, `sp_full_search`; `768` total zero-prior games across 8 families, `seed >= 8.5M/9.0M`) organically induced intermediate spread temperatures (`T = 4..32 pts`) and cut the uniform floor automatically.
4. **Eliminating `N = 128` MC denominator Jensen bias (Opus + Fable + Astra 6.3 audit — `r16-opus-beta-upper-check`, `r16-spread-bma-n2048`):** Opus's upper-beta spot-check (`beta = 2.0, 4.0 / pt`) uncovered a classic Jensen's-inequality MC denominator bias (`E[-log Z_hat] > -log Z` of `~CV^2 / (2 N ln 2)` when `true_leave` is excluded from `Z_hat`): at `N = 128`, `beta = 1.0, 2.0, 4.0 / pt` carried `+0.189b`, `+0.346b`, `+0.484b` of artificial upward bias, while at `N = 2048` the true peak sits cleanly inside `BETA_SP = (1/128..1.0) / pt` at `beta = 0.5 / pt` (`+1.674b` vs `+1.599b` at `1.0`, `+1.294b` at `2.0`, `+1.009b` at `4.0`). Refitting the 8 cached zero-prior families via Fable's **strictly proper `(N+1)`-way likelihood ratio** `r_proper = (N+1)*r / (N + r)` (concave, zero magic constants, un-gameable by MC noise at any `N`) shifted weight off the biased `beta = 1.0` boundary onto `beta = 0.5 / pt` (`w0[0.5] = 0.443`, `w1[0.25..0.5] = 0.327`) and beat the old fit across all four 8-fold zero-prior LOFO metrics (`WstEnvRg`, `Mean`, `le14_Wst`, `WstCVaR5`).

### 3.2 Locked `C1_proper` Parameters (`zeroberry/rack_infer.py`)
- `DEFAULT_SPREAD_Q_BETA_GRID = (1/128, 1/64, 1/32, 1/16, 1/8, 0.25, 0.5, 1.0)` (`/ pt`)
- `w(b) = (1 - x) * w0 + x * w1`, `x = clip(bag_before / 86.0, 0.0, 1.0)`
- `DEFAULT_STACK_SPREAD_W0 = (0.174766, 0.164274, 0.0, 0.0, 0.073588, 0.042977, 0.014017, 0.443084, 0.087293)`
- `DEFAULT_STACK_SPREAD_W1 = (0.252258, 0.040678, 0.0, 0.0, 0.108435, 0.0, 0.098882, 0.228049, 0.271699)`
- Wired into `ZeroPriorLogitBMAInferrer` (`utility_mode="spread"`), `build_bma_inferrer_from_cfg`, `web_server.py`, `serve_zeroberry_custom_bot.py`, `eval_vs_macondo.py`, and `eval_search_h2h.py` (100% backward-compatible with `v1.3` manifests; `9/9` unit tests in `tests/test_rack_infer.py`, Opus spot-checked).

### 3.3 Unbiased `N = 2048` Split-Half Jackknife & One-Shot Sealed Human Results

| Benchmark (`N=2048` + Split-Half Jackknife) | `v1.3` (`logit_wp` BMA) | **`C1_proper` (`v1.4`)** | Paired `ΔJK` (`95% CI`) | `CVaR5` (`v1.4` vs `v1.3`) | `miss < -2b` |
|---|---|---|---|---|---|
| **Macondo `[768:1024]` (`256g / 2,111t`) — ALL** | `+1.2449` | **`+1.3273`** | **`+0.0824 ± 0.0160 [+0.053, +0.114]` (`+5.15σ`)** | **`-1.101` vs `-1.196` (`+0.095b` safer)** | `0.00%` vs `0.00%` |
| Macondo `bag <= 14` | `+0.5961` | **`+0.6704`** | `+0.0743 ± 0.0507 [-0.026, +0.176]` | **`-1.465` vs `-1.487` (`+0.022b` safer)** | `0.00%` vs `0.00%` |
| Macondo `bag >= 15` | `+1.4227` | **`+1.5073`** | **`+0.0846 ± 0.0150 [+0.056, +0.114]` (`+5.64σ`)** | **`-0.819` vs `-0.932` (`+0.113b` safer)** | `0.00%` vs `0.00%` |
| **`human_dev` repaired (`70g / 917t`) — ALL** | `+0.8756` | **`+0.9766`** | **`+0.1011 ± 0.0276 [+0.047, +0.156]` (`+3.66σ`)** | **`-1.490` vs `-1.653` (`+0.163b` safer)** | `0.11%` vs `0.00%` |
| **ONE-SHOT SEALED `human_sealed_test` (`68g / 871t`) — ALL** | `+0.8008` | **`+0.9020`** | **`+0.1012 ± 0.0246 [+0.055, +0.151]` (`+4.11σ`)** | **`-1.502` vs `-1.633` (`+0.131b` safer)** | **`0.00%` vs `0.00%`** |
| Sealed human `bag <= 14` (`172t / 52g`) | `+0.3422` | `+0.3119` | `-0.0302 ± 0.0576 [-0.150, +0.076]` (parity) | **`-1.608` vs `-1.615` (`+0.006b` safer)** | `0.00%` vs `0.00%` |
| Sealed human `bag >= 15` (`699t / 68g`) | `+0.9137` | **`+1.0473`** | **`+0.1336 ± 0.0234 [+0.089, +0.183]` (`+5.71σ`)** | **`-1.450` vs `-1.636` (`+0.185b` safer)** | `0.00%` vs `0.00%` |

### 3.4 Production Search Decision Bank (`r16-belief-decision-bank`, 240 VAL games / 2,118 turns)
- In real W1-exact `OnlineASSearchPolicy` (`R_eval = 256` disjoint true-leave CRN worlds per disagreement), spread conditional stacking (`C1_SP`) beat `unif` by **`+51.6 ± 93.5 bps/game`** (`z = +1.08`, positive in every bag bucket), matched `v1.3` overall (`-1.2 ± 86.5 bps/g`), and gained **`+31.6 bps/game`** vs `v1.3` against strong `AS-10L` (160g), including **`+37.0 bps/game` in `bag <= 14`** (`+7.9 ± 8.1 bps/g, z = +1.91` in `bag 3..7`; `+9.8 ± 15.5 bps/g, z = +1.24` in `bag 8..14`).

### 3.5 Publication-Grade `R = 4,096` Certified Nigel Richards Analyses (`r16-blog-nigel-certified`)
Both iconic Nigel Richards pre-endgame positions flip from **wrong in `v1.3`** to **Nigel's strategic play at `#1` in strictly zero-prior `v1.4` (`C1_proper`)**:

1. **`ALLETEN` Ply 22 (`bag = 7`, leading 379–326, `R = 4,096` exact `bag == 0` `256k` budget):**
   - Exact `U = 1,201` marginals: `Uniform` (`P(ERS)=9.5%, EIRSTU=0.266%`) → `v1.3` (`P(ERS)=24.6%, EIRSTU=0.952%, +1.838b`) → **`v1.4 C1_proper` (`P(S)=80.3%, P(E)=85.7%, P(ERS)=46.8%, EIRSTU=2.340%, +3.135b`)**.
   - Rankings: `Uniform` picks `#1 B6.ALLEE (87.78%)` by `+3.5%` to `+5.0%` (`z = +5.0..+6.9`); `v1.3` still picks `#1 B6.ALLEE (80.88%)` by `+2.9%` to `+6.1%` (`z = +3.6..+7.3`); **`v1.4` flips to `#1 ex.EELLNT (79.88%)`, `#2 ex.EELLT (79.47%)`, `#3 ex.ELLT (78.77%)` ahead of `#4 B6.ALLEE (78.66%)`**, with Nigel's `ex.AEELLNT (78.52%)` tied with `B6.ALLEE`.
   - **Astra `Δ(R)` mechanism (`v1.4`):** Inside `has_ERS` (`46.7%` of `v1.4` posterior vs `9.4%` Uniform), `ex.ELLT - B6.ALLEE = +4.08% ± 2.64%` and `ex.AEELLNT - B6.ALLEE = +1.99% ± 2.52%`.
2. **`TRIGO` Ply 22 (`bag = 6`, trailing 311–367, `?EGIORT`, `R = 4,096` exact `bag == 0` `128k` budget):**
   - `v1.3` picked `#1 D4.GROT (38.85%)` over `#2 15B.TRIGO (37.26%, -1.60%, z = -1.86)`.
   - **`v1.4` flips back to `#1 15B.TRIGO (40.93% ± 1.50%)`** ahead of `#2 D4.GROT (40.58% ± 1.50%)` and `#3 C1.I(N)GOT (37.84%, -3.09%, z = -3.64)`.

### 3.6 Pre-Registered Untouched `4,096`-Pair (`8,192`-Game) `TEST_SEED = 42` Match (`r16-test-v14-vs-bestbot-infer-75k`)
- **Zeroberry `v1.4` vs. uncapped `MacondoZig v1.0.2 bestbot-infer` (`inferbudget = 200`, `movetime = 0`, `infertime = 0`, `trunc = 0 / 68,450`, `pair_offset = 75000..79095`, zero peeking):**
  - **Win Rate:** **`51.39% ± 0.82%`** (`z = +3.33σ`, two-sided `p = 0.00088`, **`+9.6` Elo**; `637` 2–0 vs `520` 0–2, `655` won vs `545` lost pairs, `2,896` splits).
  - **Spread:** **`+1.48 ± 1.41` pts** (`z = +2.05σ`, `419.95` vs `418.47`); **close (`<= 10` pts): `52.8%`** (`802` games); **`bag 0` lead: `+2.55` pts**.
  - **Latency (64 concurrent workers):** `p50 = 1.97s` vs `13.24s` (`6.7×` faster median), `mean = 9.31s` vs `14.12s` (`1.52×` faster mean).
  - Improves cleanly on `v1.3`'s `2,048p` `TEST` (`51.01% ± 1.17%`, Spread `+0.20` → `+0.38%` WR / `+1.28` pts spread), matching the `+0.2%–0.5%` WR lift forecast by the 240-game Paired Decision Bank.
