# Zeroberry `v1.0` — Future Improvements Audit (Rung 8+ Roadmap)

**Date:** 2026-12-17  
**Independent Advisors:** Fable (`claude --model fable`, with full repo/sidecar inspection) and Astra 6.3 (`codex -m gpt-6.3-astra`)  
**Baseline:** Zeroberry `v1.0` (`R7-Champ-BitterLesson`, **`51.61% ± 0.83%`, `+3.78σ`, `+11.2 Elo`**, `+1.65 ± 1.42 pts` over 100% uncapped `MacondoZig v1.0.2 bestbot-infer` on `4,096` pre-registered held-out TEST pairs).

---

## 0. Scientific Record Corrections (Fable Sidecar Audit)

Before launching Rung 8, Fable audited the raw `4,096`-pair `.pairs.jsonl` sidecar and run ledger and flagged four over-strong interpretations to keep strictly honest:

1. **`close(≤10)` is not the whole story — the edge comes across 0–50 pt games while 51–100 pt games trail.** Net wins above 50% across all `8,192` held-out TEST games (summing to `+132` net wins = `51.61%`):

   | Final Margin Band | Games | Zeroberry WR | Net Wins vs. 50% |
   |---|---:|---:|---:|
   | `0–10` | `725` | **`56.0%`** | `+43.5` |
   | `11–50` | `2,432` | **`56.0%`** | `+147.0` |
   | `51–100` | `2,481` | `46.3%` | `-91.5` |
   | `101–150` | `1,513` | `48.7%` | `-19.5` |
   | `>150` | `1,041` | **`55.0%`** | `+52.5` |

   Both advisors note that conditioning on *final* margin is post-outcome selection; a plausible hypothesis is that win-probability (`wp`) ranking intentionally trades blowout margin for conversion in competitive games, which should be tested prospectively at fixed bag thresholds (`bag = 20, 7, 0`) in Rung 8.
2. **Belief v3's online harm is a hypothesis, not proven.** H2H-3a was `-3.39 ± 3.97 pts` (`z = -1.67`) at `50.00%` WR, and the `val_offset2048` regression (`49.80%`) confounded Belief v3 with the `observer_q` mismatch and `Q12-S`.
3. **Belief v2's standalone online gain has not been isolated on/off.** Belief v2 shipped alongside adaptive PEG; Rung 8 should run a clean paired `none / v2 / v4` ablation on identical seeds.
4. **Rung 7 position-regret gains (`-29%` / `-32%`) had `|z| < 0.7`** and scored regret only among moves chosen by tested arms (so shared mistakes scored zero).

---

## 1. Strength Frontier (`51.6%` → `53%+` vs. Uncapped `bestbot-infer`)

**Where the remaining room is:** Zeroberry leads at `bag == 0` in `49.8%` of games (`+3.2 pt` mean lead) and wins `91.2%` when ahead vs. Macondo's `87.7%` (`12.3%` Zeroberry comeback rate). Effectively the entire `+1.61 pp` edge appears at or after `bag == 0`, while the pre-`bag == 0` midgame is at parity. Because a privileged perfect-leave oracle gained only `+2.2 ± 1.7 pp` over uniform, Fable estimates **`~53%` is realistic** via belief + continuation-value improvements, while **`55%` requires fundamentally stronger midgame continuation values**, not just more worlds.

### Joint Priority Order

1. **Fix the measurement instrument first (Search-Error Decomposition & Upgraded Regret Suite):**
   - Run a factorial search decomposition varying shortlist width `K`, rollout count `R`, and depth on identical positions to separate candidate omission, ranking error, and rollout bias by phase.
   - Upgrade `eval_position_regret.py` to include extra legal candidates (and `bestbot-infer`'s move strictly for evaluation-only reference), belief-sampled worlds, and an independent continuation referee. *Gate:* must reproduce the sign of known H2H outcomes.
2. **Search-Policy Distillation (Both Advisors' Top Lever):**
   - Generate training targets using strong offline Zeroberry search (not shallow `R=16–48` 2-ply CRN), distilling soft root preferences and paired move-value differences weighted by inverse paired SE into `Zeroberry-AS` and `Zeroberry-Q`.
   - Oversample positions where search overturns static ranking while retaining ordinary positions; use independent rollout samples to avoid winner's curse; track `Q` top-`K` shortlist recall as a separate gate.
3. **`V_leaf(after-state, my_rack, opp_rack)` v2 (Frozen-Trunk Residual):**
   - Rung 7 `V_leaf` v1 cut oracle-rack VAL WDL CE from `0.422 → 0.400` (`-0.023` nats) and `opp_reply_rmse` by `-6.39 pts`, while its `512p` H2H (`50.24% ± 2.16%`) was underpowered and confounded by 3 epochs of outcome-only trunk drift.
   - **Rung 8 design:** Freeze the CRN-distilled `Zeroberry-AS` trunk completely and train a zero-init logit-space residual conditioned on `opp_rack` (strictly zero when `opp_rack` is absent, used *only* at simulated search leaves while keeping simulated policies blind). *Gate:* lower `bag >= 15` regret under belief-sampled racks, then a `4,096p` H2H.
4. **Architecture / Capacity Scaling Last:**
   - `16L` did not beat `10L` on `2k` screens; test wider `10L×384` (`15.6M`), longer public-history context, and richer board–rack interactions *only after* search-distilled targets improve.

---

## 2. Belief v4 — Population-Robust, Calibrated Opponent Inference

**Hypothesis for Belief v3's fragility:** `65%` of its training actors chose deterministically from `Q11-S`'s top 16/24, encouraging near-hard exclusion ("this policy would never play that") that collapsed ESS (`~70–90`) under opponent-policy mismatch. Average bits rewarded sharpening without pricing catastrophic zero-weight exclusions of the true rack.

**Rung 8 Belief v4 Blueprint:**
- **Population self-play:** Train across diverse frozen Zeroberry generations, architectures, search budgets, and genuine exploration temperatures — **never** on Macondo games (whose moves encode KLV2 leaves). Hold out entire policy families for validation.
- **Latent opponent adaptation:** Condition on public move/exchange history so surprising opponent moves widen uncertainty rather than overconfidently excluding tiles.
- **Calibrated soft likelihood:** Reserve hard exclusions strictly for mathematical impossibilities; learn a confidence-dependent mixture with the legal hypergeometric deal and use importance weights with an ESS fallback rather than repeated resampling.
- **Evaluation gates:** Leave-one-policy-out log loss, worst-decile loss, catastrophic near-zero true-rack rate, and downstream search regret — followed by a clean paired `none / v2 / v4` online H2H on identical seeds.

---

## 3. Consumer Hardware & Browser Deployment (M4 MacBook Pro / WebGPU)

The `v1.0` champion uses `~27M` active params (`Q11-S` + `3× AS-10L` + `Belief v2` + `Q10-S` observer), whereas the Rung 6 compact pair (`6.28M` = `12.5 MB` bf16) already beat `macondo-tf` (`51.61%`) without midgame search.

1. **Knowledge compression:** Distill `ens3 + TTA` and full search into a single compact `4.5M` `Zeroberry-AS` + `1.8M` `Zeroberry-Q`.
2. **Cut the late-game latency tail first:** `bag <= 14` accounts for ~`70%` of H2H wall time, so shrinking networks alone will not fix interactive latency. Add alpha-beta pruning to exact `bag == 1/2` solvers and an anytime search budget with learned stopping rules.
3. **Tiered interactive engine:** Ship `Q`-only (instant) → `Q + single AS` (`<100 ms`) → `32–64`-world adaptive search (`~1 s`).
4. **Native M4 & WebGPU benchmarks:** Port movegen/endgame to WASM and networks to WebGPU; validate FP16/INT8 quantization by **move agreement and regret**, not logit MSE; publish warm p50/p95 latency, download size, startup time, and memory on named consumer hardware.
5. **Release hygiene for browser builds:** Verify GPL-3.0 obligations for any MAGPIE-derived WASM code and avoid bundling copyrighted `NWL23.kwg`.

---

## 4. Scientific & Interpretability Directions

The Rung 1→7 checkpoint archive is a unique longitudinal record of zero-prior concept emergence:

1. **Extend linear probes (`emergence.json`) across Rung 1→7:** KLV2 `R²` peaked at `0.843` in Rung 1 Gen 3 and *dropped* to `0.799` in Rung 2b even as play strengthened. Measure whether later `Zeroberry-AS` generations replace static leave value with *board-conditional* leave value.
2. **What does Zeroberry know that KLV2 misses?** Match candidate moves on immediate score + KLV2 leave value, regress `AS − KLV2` on board openness, bag parity, score differential, and unseen tile composition, and validate causally via counterfactual board edits and independent rollouts (keeping KLV2 strictly analysis-only).
3. **Prospective margin/conversion study:** Compare `wp` vs. `spread` ranking from identical positions stratified by score at `bag = 20, 7, 0`, swapping belief, search, and endgame components independently to separate creating winning positions from converting them.

---

## 5. Known Traps & Dead Ends to Avoid in Rung 8

- **Underpowered `512p` H2Hs (`SE ≈ 1.1 pp`):** Do not promote on `512p` or interpret a `50.2%` `512p` result as falsification.
- **Bundled ablations:** Never change belief, proposal `Q`, and PEG simultaneously without isolated controls.
- **Observer-Q mismatch:** Always pair every belief checkpoint with its exact training observer (`--belief-observer-q`).
- **Average-bits tunnel vision:** Never promote belief models on mean log-likelihood alone without checking tail exclusion failure and online search regret.
- **Root leakage / staleness:** Never feed belief posteriors or `opp_rack` into the root evaluator.
- **Previously falsified ideas (without new evidence):** Learned-uncertainty heads, bandit allocators, draw-CV, deeper `as_de_ply4` midgame search, hand-picked phase scalars, or distilling noisy search argmaxes as hard one-hot targets.
- **Seed hygiene:** Never reuse held-out `TEST_SEED = 42` offsets `0–12047` or `20000–24095`; pre-register a fresh disjoint slice before any Rung 8 milestone. Never compare `53.47%` VAL `macondo-tf` (asymmetric EG) with `51.69%` TEST `macondo-tf` (matched zero-EG).
