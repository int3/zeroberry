# Rung 20 Report — Inner `bag ∈ {1, 2}` Rollout Blind Spot, Scalar Distillation Limit, Honest `bag == 2` 1-Tile Re-Verification & Public-Info Exact-Inner Analysis Mode

**Date:** 2026-12-26  
**Hardware:** 8× NVIDIA H100 80GB (224 CPUs)  
**Parent Baseline:** `Zeroberry v1.5` (`ab24698`, Rung 19)  
**Advisors Consulted:** Fable, Astra 6.3 (post-Gate-1 failure synthesis), and Opus (high-effort code & statistical spot-check)

---

## Executive Summary

Rung 19 ([rung19-alleten-gto.md](rung19-alleten-gto.md)) showed that `Zeroberry v1.5`'s preference for `B6.ALLEE` over Nigel Richards's winning exchange on `ALLETEN` Ply 22 (`bag == 7`) was driven by a massive Ply 23 (`bag == 2`) continuation artifact: inside `bag 3..14` rollouts, when a simulated world transitions to `bag ∈ {1, 2}`, `v1.5` plays a fast neural policy (`CoarseQ K=64 → Q11-S top-4 → AS-4L160`) rather than invoking the `bag 1/2` solver.

Rung 20 investigated whether we could fix this blind spot in a strictly zero-prior, anti-eyeballing manner across five staged gates:

1. **Gate 0a & 0b (Exposure & Inner Regret Census, `seed_base = 400,000`, `192` pairs = `768` player-games):**
   - `100.0%` of searched `bag 3..14` roots hit inner `bag ∈ {1, 2}` nodes (`1,890.5` visits/player-game: `62.0%` `bag == 1`, `38.0%` `bag == 2`).
   - Against the `bag12` budget-capped solver reference (`n = 2,400` visits, reloaded at `turn = 20`), `v1.5 prod` incurs **`3.951% ± 0.663%`** WP regret per visit (`4.475%` in `bag 3..7`), split 50/50 between proposal (`1.957%`) and rerank (`1.993%`).
   - Cheap neural inference scaling fails: widening `K` with `AS-4L160` gives `0%` recovery (`4.039%`), and all-legal 3-model `AS-10L` (`7.5×` slower) recovers only `16%` (`3.319%`; `+4.76 ± 32.19 bps/pg` Judge E / `-3.64 ± 20.23 bps/pg` Judge P in Gate 0b).
2. **Gate 1 (Exact-Teacher Neural Distillation — Closed at `20k` States with Scalar BCE):**
   - Generated `20,016` disjoint self-play `bag ∈ {1, 2}` states (`seed >= 20,000,000`, `K <= 24` coverage-complete candidates) and trained 5 specialists (`as4_full`, `as4_half`, `as10_full`, `q_full`, `q_head`) with pure neutral exact-WP BCE and strict `game_seed`-grouped `90/10` splits (trainer-vs-inference parity verified to `1.7e-5`).
   - On `1,200` untouched states from the `400k` harvest, the strongest specialist (`Qb12full_K16_AS10b12`, best of 14 arms) reduced regret from `4.484% ± 0.768%` to `3.853% ± 0.705%` (`+0.631% ± 0.462%`, `2.7σ` unadjusted — small and real, yet **`85.9%` of regret remained unsolved**); iso-compute `Qb12full_K4_AS4b12` recovered `9.7%` (`+0.436% ± 0.414%`).
   - Fixed-cohort dev failure anatomy (`n = 1,975`) proved **`85–87%` of all WP regret is within-class tactical ranking** (`within_reg = 2.03%–2.40%` vs `class_reg = 0.37%–0.40%`): scalar BCE calibrated away `v1.5`'s `+1.1%` optimistic bias on `bag_after == 0` moves (shifting `pick_empties` from `84.0% → 71.9%`), without resolving which specific bag-emptying move wins.
   - Read-only `ALLETEN` Ply 23 (`200` racks, single-board canary): `as10_b12` improved top-1 on `8K` racks (`36.4% → 48.1%`, vs `2.6%` for `q11`), whereas `as4_b12` (`med_rank 10 → 52`) and `qb12_full` (`top-4 16.9% → 3.9%`) regressed sharply.
   - Following joint Fable + Astra 6.3 review, we **closed scalar neural distillation** at `20k` states with this architecture (future neural work should factor perfect-information `bag == 0` value + explicit world marginalization outside the net).
3. **Gate 2A (Fable's Honest `bag == 2` Teacher Audit, Shortlist/World Frontiers & Clairvoyance Trap, `seed >= 25M`, `n = 100 + 100` independent states, `2,048` player-games):**
   - **Real live-engine bug discovered in `v1.5`'s `_solve_bag2_exact`:** `_solve_bag2_exact` evaluates `tiles_played >= 2` moves against a `bag == 0` alpha-beta opponent, but `tiles_played <= 1` moves against the sloppy neural `bag == 1` opponent (~4% regret). On `100` fresh independent live `bag == 2` roots (`live rate = 0.159 turns/player-game`), this inflates 1-tile plays by **`+2.24% ± 0.96%` mean** (`+4.39% ± 1.72%` max/state), causes `v1.5` to over-play 1-tile fishes on **`11%` of `bag == 2` turns** (`81.0%` honest vs `70.0%` `v1.5`), and loses **`0.465% ± 0.424%` WP/turn (`7.4 ± 6.7 bps/pg`)**.
   - **Reconciled `bag == 2` `M = 28` truncation regret:** Earlier Gate 0a (`0.733%`) and Gate 1 (`0.796%`) audits used the neural-opponent reference (inflating 1-tile plays outside top-28) on inner visits; on fresh live `bag == 2` roots under the honest opponent, `M = 28` truncation regret is **`0.347% ± 0.258%` (`5.5 bps/pg`, `0.333%` emptying-only)**.
   - **Proposer frontier:** At `K <= 28`, fast `Q11_v15` (`< 1ms`) was not statistically beaten by `AS10_v15`, `Qb12_full`, or `AS10_b12` (`bag == 1 K=8`: `1.25% ± 0.89%` vs `Qb12 1.19% ± 0.79%`, `AS10 1.56%`; `bag == 2 K=8`: `0.54%` vs `AS10 0.82%`), making `Q11_v15` the natural latency-optimal proposer for inner shortlist verification.
   - **Clairvoyance / determinization trap proven empirically:** Choosing an inner move using the outer CRN world's concrete hidden rack incurs **`3.48% ± 1.32%` (`bag == 1`)** and **`2.24% ± 0.73%` (`bag == 2`)** honest WP regret plus **`+3.63% / +4.71%`** fake optimism bias (`E[max] - max E`).
   - **Budget cap transparency:** At `eg_budget = 16,000`, `47.0%` (`bag == 1`) and `53.0%` (`bag == 2`) of full-union candidate solves hit the movegen budget cap (mostly low-priority junk/deep moves).
4. **Gate 2B (Full `755`-Root `bag 3..14` Decision Bank, Null Control & Paired Control-Variate Audit):**
   - Evaluated all `755` harvested `bag 3..14` roots (`322` `bag 3..7` + `433` `bag 8..14`, `192` pairs; note `144` roots overlap with Gate 0b's exploratory bank) with `prod`, null control `prod_reseed`, `exact_b1_K8` (public-info `K=8, bud=2000` at `bag == 1` only), and `exact_b12_K8` (public-info `K=8, bud=2000` at `bag ∈ {1, 2}`):
     - **Null control (`prod_reseed`):** `44.1%` / `29.6%` MC flip rates; Judge P = `+18.31 ± 25.49 bps/pg`, Judge E = `+13.29 ± 25.06 bps/pg` (statistically zero).
     - **`exact_b1_K8` (`bag == 1` only, `41.3s/root`):** Judge P = `+7.05 ± 16.35 bps/pg`, Judge E = `+10.31 ± 15.47 bps/pg` (not significant).
     - **`exact_b12_K8` (`bag ∈ {1, 2}`, `85.4s/root`, `41×` slower than `prod`):** **Judge P (conservative lower bound) = `+25.77 ± 20.33 bps/pg` (`2.48σ` nominal; `p ≈ 0.08` after 6-way Bonferroni — suggestive, not confirmed)**; Judge E (optimistic upper bound sharing the arm's continuation policy and cache) = `+38.65 ± 20.30 bps/pg`.
   - **Astra 6.3 Paired Control-Variate Covariance Audit (`n = 128` roots):** Despite strong correlation (`corr_P_E = 0.821`, `var_ratio_D_over_E = 0.358` for `b12`), small `m ∈ {2, 4, 8}` did not beat `prod` agreement (even with in-sample reference overlap bias, `68–69%` vs `70.3%`, SE ≈ `4 pp`), showing `E - P` is too heavy-tailed for cheap 2–8 world control-variate corrections to recover the `41×` cost.
5. **Engine Implementation (`zeroberry/search.py`, Opus-Audited, `140/140` Tests Green):**
   - Added **`bag2_honest_1tile: bool = False`** (opt-in): protects both emptying and non-emptying candidates from unverified non-emptying pruning in Phase 2 BnB, skips trivial `1.000` forced-win / `0.000` hopeless-loss rechecks, and re-verifies surviving threatening non-emptying candidates against an information-set shortlist opponent (`Q11 K=bag2_honest_opp_k, bud=bag2_honest_opp_budget`) over the `<= 36` unique unordered opponent racks (passing true public `turn_number` and exporting `bag2_honest_verified`). On `48` fresh `bag == 2` roots (`seed >= 26M`, disjoint from all training shards), this ran `7` rechecks (down from `84` before the `1.000`/`0.000` tie guard), added `+1.12s/bag2_turn` (`+28%` on `bag == 2` turns, `+178ms/player-game` amortized), and flipped `3/48` (`6.25%`) 1-tile plays to 2-tile bag-emptying plays (note: those 3 flips were not independently adjudicated; gating should be done against Macondo/strong humans rather than greedy HastyBot).
   - Added **`inner_exact_bag12: bool = False`** (opt-in high-compute analysis mode, supporting `inner_exact_bag12_proposer ∈ {"q", "as"}`): solves inner `bag ∈ {1, 2}` rollout nodes strictly from public CGP + public `turn_number` with per-root caching and zero hidden-rack leakage.
   - **Prominent negative finding on `ALLETEN` Ply 22:** Under uniform prior (`opp_posterior = None`, `R1=16, R2=32`), both `inner_exact_q8` (`297s`) and `inner_exact_as12` (`398s`) **still selected `B6.ALLEE`** — consistent with Rung 19's finding that flipping `ALLETEN` Ply 22 requires **both** Bayesian rack belief (`opp_posterior`) and deep Ply 23 continuation solving, and that `bag == 2` continuation alone under uniform prior does not flip the position.

---

## Detailed Gate-by-Gate Results

### Gate 0a — Exposure & Inner `bag ∈ {1, 2}` Regret Census (`seed_base = 400,000`, `192` pairs)

Source: [gate0a_exposure.json](../runs/r20-bag12-rollout/gate0a_exposure.json), [gate0a_census.json](../runs/r20-bag12-rollout/gate0a_census.json).

- **Exposure (`768` player-games):** `bag 3..7` searched roots = `0.419/pg` (`100%` hit `bag 1/2`), `bag 8..14` searched roots = `0.564/pg` (`100%` hit `bag 1/2`), total inner visits = `1,890.5/pg` (`62.0%` `bag == 1`, `38.0%` `bag == 2`).
- **Inner WP regret (`n = 2,400`, budget-capped `bag12` reference, states reloaded at `turn = 20`):**
  - `v1.5 prod` (`CoarseQ K=64 → Q11-S top-4 → AS-4L160`): **`3.951% ± 0.663%`** (`bag1: 3.906%`, `bag2: 4.025%`, `root_bag 3..7: 4.475% ± 0.873%`).
  - Proposal vs. rerank split: `1.957%` proposal + `1.993%` rerank (`CoarseQ` innocent: `3.951%` vs `3.885%`).
  - `all_legal_AS4`: `4.039%` (`0%` recovery); `all_legal_AS10` (`7.5×` slower): `3.319%` (`16%` recovery).

### Gate 1 — Exact-Teacher Neural Distillation Pilot (`20,016` states, `seed >= 20M`)

Source: [gate1_specialist_eval.json](../runs/r20-bag12-rollout/gate1_specialist_eval.json), `runs/r20-bag12-rollout/gate1_train_*.json`.

- **Dataset:** `20,016` disjoint self-play `bag ∈ {1, 2}` states (`50.4% bag1 / 49.6% bag2`, `56.1%` counterfactual `bag 3..7 → 1/2`, `K <= 24` candidates: top-12 `AS-10L` + top-4 `Q11-S` + 8 uniform legal), strict `game_seed`-grouped `90/10` split (`18,041` train / `1,975` dev), pure neutral WP BCE, 50% exact board-transpose augmentation, EMA `0.995`. Trainer-vs-inference parity verified (`max_abs_diff = 1.7e-5`).
- **Dev curves (all unfrozen models overfit `dev_bce` by ep 2–4):**
  - `as4_full` (`18k`): `dev_bce 0.15973 → 0.15731` (ep 3), `dev_regret 2.879% → 2.776%`
  - `as4_half` (`9k`): `dev_bce 0.15973 → 0.15784` (ep 4), `dev_regret 2.879% → 2.795%`
  - `as10_full` (`18k`): `dev_bce 0.15832 → 0.15410` (ep 2), `dev_regret 2.577% → 2.430%`
  - `q_full` (`18k`): `dev_bce 0.16150 → 0.15810`, `dev_top4 1.170% → 1.040%`, `dev_top1 2.834% → 2.833%`
  - `q_head` (frozen trunk + `CoarseQHead`): `dev_bce 0.17109`, `dev_top4 1.493%` (worse than base `Q11-S`).
- **Untouched `400k`-harvest eval (`n = 1,200`, pair-clustered 95% CIs):**

| Arm | ALL WP Regret (`n=1,200`) | Gain vs. Prod | `bag == 1` (`n=726`) | `bag == 2` (`n=474`) |
|---|---:|---:|---:|---:|
| `v15_prod` | `4.484% ± 0.768%` | `0.000%` | `4.296%` | `4.772%` |
| `v15_all_AS10` | `4.139% ± 0.730%` | `+0.344% ± 0.487%` | `4.003%` | `4.348%` |
| `Qb12full_K4_AS4b12` *(iso-compute)* | `4.048% ± 0.782%` | `+0.436% ± 0.414%` | `3.908%` | `4.262%` |
| `Qb12full_K8_AS4b12` | `3.939% ± 0.714%` | `+0.545% ± 0.428%` | `3.900%` | `3.998%` |
| `Qb12full_K16_AS10b12` *(best of 14)* | `3.853% ± 0.705%` | `+0.631% ± 0.462%` | `3.771%` | `3.979%` |
| `all_AS4b12_half` vs `all_AS4b12_full` | `4.275%` vs `4.202%` | `+0.208%` vs `+0.282%` | `4.390%` vs `4.029%` | `4.099%` vs `4.467%` |

- **Fixed-cohort dev failure anatomy (`n = 1,975`):**
  - `AS4_v15`: `tot_reg = 2.879%` (`class_reg = 0.397%` + `within_reg = 2.482%`), `signed_err(bag0) = +1.038%`, `signed_err(bag>0) = -0.665%`
  - `AS4_b12`: `tot_reg = 2.776%` (`class_reg = 0.373%` + `within_reg = 2.403%`), `signed_err(bag0) = -0.169%`, `signed_err(bag>0) = +0.064%`
  - `AS10_v15`: `tot_reg = 2.577%` (`class_reg = 0.345%` + `within_reg = 2.232%`), `signed_err(bag0) = +1.169%`, `signed_err(bag>0) = -0.059%`
  - `AS10_b12`: `tot_reg = 2.430%` (`class_reg = 0.401%` + `within_reg = 2.029%`), `signed_err(bag0) = +0.003%`, `signed_err(bag>0) = +0.262%`
- **Read-only `ALLETEN` Ply 23 (`200` racks, single-board canary):**
  - `ALL_200`: `as10_v15` `34.0%` top-1 (`med_rank 3.0`), `as10_b12` `35.5%` (`3.0`), `as4_v15` `19.0%` (`5.0`), `as4_b12` `13.0%` (`15.0`), `q11` `13.0%` (`14.0`), `qb12_full` `9.5%` (`16.0`).
  - `8K_racks`: `as10_b12` **`48.1%`** top-1 (`med_rank 2.0`, up from `as10_v15`'s `36.4%` and `q11`'s `2.6%`), while `as4_b12` fell from `15.6%` (`med_rank 10.0`) to `5.2%` (`52.0`) and `qb12_full` top-4 fell from `16.9%` to `3.9%`.

### Gate 2A — Honest `bag == 2` Teacher Audit & Frontiers (`seed >= 25M`, `n = 100 + 100`)

Source: [gate2a_honest_frontier.json](../runs/r20-bag12-rollout/gate2a_honest_frontier.json) (disjoint from all training shards `20M–20.03M` and from `VAL`/`TEST`).

- **Live root frequency (`2,048` player-games):** `bag == 1`: `0.234 turns/pg`, `bag == 2`: `0.159 turns/pg`.
- **`v1.5` sloppy 1-tile `bag == 2` bug (`n = 100` independent roots, `eg_budget = 16,000`):**
  - `best_empties`: `81.0%` honest vs `70.0%` `v1.5_solver`.
  - 1-tile inflation (`v15 - honest`): mean = **`+2.240% ± 0.963%`**, max per state = **`+4.390% ± 1.717%`**.
  - Live WP lost by `v1.5` sloppy 1-tile evaluation: **`0.465% ± 0.424%`** (`2.2σ`) = **`7.4 ± 6.7 bps/pg`**.
  - `M = 28` truncation regret on live `bag == 2` roots: `0.375% ± 0.265%` (`v15`), **`0.347% ± 0.258%`** (`honest`, `5.5 bps/pg`), **`0.333% ± 0.257%`** (`emptying-only`).
- **Clairvoyance / determinization bias (`n = 100` each):**
  - `bag == 1`: fake optimism gap `3.625% ± 2.091%`, honest regret of clairvoyant chooser = **`3.477% ± 1.317%`**.
  - `bag == 2`: fake optimism gap `4.708% ± 2.001%`, honest regret of clairvoyant chooser = **`2.242% ± 0.733%`**.
- **Shortlist frontiers (`%` WP regret vs. union best, `n = 100` each):**
  - `bag == 1`: `Q11_v15` (`K4=1.88, K8=1.25, K12=1.00, K24=0.38, K32=0.25`), `Qb12_full` (`K8=1.19`), `AS10_v15` (`K8=1.56, K32=0.75`), `AS4_v15` (`K8=2.06`).
  - `bag == 2` (honest): `Q11_v15` (`K4=1.06, K8=0.54, K12=0.50, K28=0.35, K64=0.19`), `AS10_v15` (`K4=1.16, K8=0.82, K12=0.57, K28=0.35, K64=0.10`), `Qb12_full` (`K8=0.92`), `AS10_b12` (`K8=0.88`).
  - `Q11_v15` is not statistically beaten by `AS10_v15` or the Gate 1 specialists at `K <= 28` and runs in `< 1 ms`, making it the latency-optimal proposer for inner verification.
- **Budget cap rate (`eg_budget = 16,000`):** `47.0%` (`bag == 1`), `53.0%` (`bag == 2`) across the full union candidate pool.

### Gate 2B — Full `755`-Root `bag 3..14` Decision Bank (`192` pairs, `seed_base = 400,000`)

Source: [gate2b_full_root_bank.json](../runs/r20-bag12-rollout/gate2b_full_root_bank.json). Note: `144/755` roots overlapped with Gate 0b's exploratory bank; `exact_b1_K8` and `exact_b12_K8` denote public-info-set `Q11 K=8 / 2k-budget` inner verification (not unpruned exact solves).

| Arm | Mean Latency | Flips (`bag 3..7` / `8..14`) | Judge P (`bps/pg`, conservative) | Judge E (`bps/pg`, optimistic/shared policy) |
|---|---:|---:|---:|---:|
| `prod_reseed` *(null control)* | `2.00s` | `44.1%` / `29.6%` | `+18.31 ± 25.49` | `+13.29 ± 25.06` |
| `exact_b1_K8` *(bag 1 only)* | `41.3s` | `17.7%` / `12.0%` | `+7.05 ± 16.35` | `+10.31 ± 15.47` |
| `exact_b12_K8` *(bag 1 & 2)* | `85.4s` | `24.5%` / `17.3%` | **`+25.77 ± 20.33`** (`2.48σ` nominal) | `+38.65 ± 20.30` |

- **Multiple-testing caveat:** Across 3 arms × 2 judges, Judge P's `+25.77 ± 20.33` (`p = 0.013` nominal) adjusts to `p ≈ 0.08` under 6-way Bonferroni — suggestive evidence of real population-level headroom (~`20–30 bps/pg` judge estimate, concentrated ~73% in `bag == 2`), not confirmed game-level H2H strength.
- **Paired control-variate covariance (`n = 128` roots):** `exact_b1_K8` (`corr = 0.904`, `var_ratio = 0.191`), `exact_b12_K8` (`corr = 0.821`, `var_ratio = 0.358`). Even with in-sample `R2 = 32` overlap (which mechanically biases agreement upward with `m`), `m ∈ {2, 4, 8}` stayed at `68–69%` vs `prod` `70.3%` (SE ≈ `4 pp`), ruling out cheap small-`m` control variates as a drop-in tournament speedup.

### Step 3 — Engine Implementation, Opus Audit & Verification

- **Code changes:** [zeroberry/search.py](../zeroberry/search.py) (`bag2_honest_1tile`, `inner_exact_bag12`, `inner_exact_bag12_proposer ∈ {"q", "as"}`, public CGP + public `turn_number` serialization with `rem == 0` guard, extended `honest_guard` preventing unverified non-emptying incumbents from pruning any candidate, `bag2_honest_verified` export, strict signature matching, exception-safe `close()`).
- **Unit tests:** [tests/test_bag12_honest.py](../tests/test_bag12_honest.py) (`3/3` pass, including hidden-rack permutation invariance, BnB-vs-non-BnB parity under `bag2_honest_1tile`, `bag2_honest_verified` export, and signature-miss error check); full `pytest` suite passes cleanly (`140 passed, 1 skipped` on Linux).
- **Live `bag == 2` benchmark (`48` fresh roots, `seed >= 26M`, `M=28, bud=32k, nt=12`, [verify_fixes.json](../runs/r20-bag12-rollout/verify_fixes.json)):**
  - Before `1.000`/`0.000` tie guard: `84` rechecks, `+9.80s/bag2_turn` (`+1,559ms/pg`), `3/48` flips.
  - After `1.000`/`0.000` tie guard: **`7` rechecks (`12×` fewer)**, **`+1.12s/bag2_turn` (`+28%` on `bag == 2` turns, `+178ms/pg` amortized)**, identical **`3/48` (`6.25%`)** flips (all 1-tile fishes corrected to 2-tile bag-emptying plays; not independently adjudicated).
- **Read-only `ALLETEN` Ply 22 (`opp_posterior = None`, `R1=16, R2=32`):** Both `inner_exact_q8` (`296.9s`) and `inner_exact_as12` (`397.7s`) still picked `B6.ALLEE` under uniform prior — confirming that fixing `ALLETEN` requires combining `inner_exact_bag12` with Bayesian rack belief (`opp_posterior`).

---

## Durable Takeaways & Future Directions

1. **Do not pursue brute-force scalar BCE distillation of `bag 1/2` exact WP:** With `20k` states and current `ZeroBerryASNet`/`ZeroBerryQNet`, `86%` of inner regret remains unsolved because 85–87% is within-class combinatorial endgame ranking. A future neural rung should factor the problem into a **perfect-information `bag == 0` after-state value model** with explicit external marginalization over the `8`/`36` hidden worlds.
2. **Never use determinized outer CRN hidden racks for inner move selection:** Clairvoyant inner choices introduce `2.2%–3.5%` honest WP regret and `+3.6%–4.7%` fake optimism bias.
3. **Production gating for `bag2_honest_1tile=True`:** Because `bag2_honest_1tile` corrects over-optimistic 1-tile plays against a strong `bag == 1` opponent (`+7.4 ± 6.7 bps/pg` at `+178ms/pg`), any promotion to the default search manifest should be gated against Macondo (`bestbot-infer`) and strong human benchmarks rather than greedy HastyBot.
