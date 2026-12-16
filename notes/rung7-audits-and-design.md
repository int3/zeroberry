# Rung 7 Audits, Bug Fixes & Design Roadmap (Fable + Astra 6.3 Synthesis)

This durable engineering log records all independent **Fable** and **Astra 6.3** audits conducted during Rung 7 (2026-12-15 – 2026-12-16), their verified empirical findings, and the prioritized engineering + algorithmic roadmap toward decisively beating truly uncapped `MacondoZig v1.0.2 bestbot-infer`.

---

## 1. Benchmark Integrity & Hardening Audit (2026-12-15, Commit `0c5cbe9`)

- **Auditors:** Fable + Astra 6.3 + Opus spot-check, verified against upstream `MacondoZig v1.0.2` (`elite.zig`, `siu/autoplay.zig`, `rangefinder/infer.zig`).
- **Critical bug caught & fixed:** Upstream `go auto` defaulted to `default_auto_infer_ms = 20_000` (20s), silently truncating `inferbudget=200` on 1-thread turns (`info infer status movetime`, ~122/200 mini-sims). Fixed in [macondo_bridge.py](../zeroberry/macondo_bridge.py) by explicitly sending `movetime 600000` and `infertime 180000` in uncapped mode, failing closed on `info string ignored` / empty `ml` candidates, rejecting count-only `ex.<k>` as executable moves, and logging full `macondo_diag` (`provenance`, phase `modes`, `infer_ran`, `infer_movetime_trunc`, `mean_sims`, `mean_bits`).
- **Impact of uncapping `bestbot-infer`:** Macondo mean latency rose `19.8s → 32.3s` (`p50 22.7s → 31.7s`), `trunc=0/34,302`, worth ~1.0 pp of opponent strength.
- **Verification:** Added [test_benchmark_integrity.py](../tests/test_benchmark_integrity.py) (exact `reset_paired` rack swap & Greedy mirror symmetry; bit-identical hidden-state invariance for `Belief v2` and `OnlineASSearchPolicy` across `mid`, `bag 3..7`, `bag==2`, `bag==1`; live `macondo-zig` uncapped vs truncated check).
- **First held-out `TEST` baseline vs truly uncapped `bestbot-infer` (`trunc=0`):** `R7-Gen11-BeliefV2` (`--split test --pair-offset 10000`, `2,048p = 4,096g`, [test_offset10000_r7_gen11_beliefv2_vs_uncapped_bestbot_infer_2048p.json](../runs/h100-r7-eval/test_offset10000_r7_gen11_beliefv2_vs_uncapped_bestbot_infer_2048p.json)): **`50.89% ± 1.15% (+1.51σ), +2.11 ± 2.07 pts (+2.00σ)`**.

---

## 2. Automatic Data-Gen Phase Allocation Audit (2026-12-16)

- **Trigger:** Evaluating bitter-lesson alternatives to hand-picked phase mixes (`bag >= 8` vs `bag 1..7` vs `bag == 0`) and skipping forced turns.
- **Joint verdict (Fable + Astra 6.3):**
  - **Reject** training-time prioritized replay (overfits noisy targets & degrades calibration) and static top-2 margin turn skipping (blind spot on confidently-wrong positions + margin compression).
  - **Adopt (for Gen-13+):** Once-per-generation cross-fitted solver-aware phase allocation table $q(b) \propto f_b \sqrt{v_b r_b / c_b}$ clamped to $[0.5\times, 2\times]$ with a `25%` uniform floor (keeping `bag 1..7` healthy ~12–15% so `Q` and `AS` never starve), plus flat `R=16` (or 2-stage `R_low=16 / R_high=48` on contenders within `2 SE`) to trade redundant world count for 2–3× more distinct boards per GPU-hour.

---

## 3. Bitter-Lesson Audit of Search & `Belief <-> Q/AS` Boundary (2026-12-16)

Evaluated 4 candidate simplifications of `zeroberry/search.py`: (1) learned uncertainty head $\hat\sigma(s,a)$ on `AS`, (2) unified anytime/bandit world allocator (Thompson/IDS/Gumbel), (3) removing `bag <= 7` `late_peg_v2` candidate-coverage buckets, and (4) feeding external `Belief` vectors directly into `ZeroBerry-AS`.

| Proposal | Joint Verdict | Mechanism |
|---|---|---|
| **(3) Remove `bag <= 7` PEG coverage scaffolding** | **Do it (#1)** | **Fable:** On `bag <= 7`, score *all* legal moves directly with `AS` (deletes `late_peg_prop_k` & tile-count buckets without retraining `Q`). **Astra:** Or add a listwise retrieval head on `Q` and delete `late_peg_v2` once omitted-WP regret matches/beats it. |
| **(1) Learned uncertainty head $\hat\sigma(s,a)$** | **Kill the head** | Both independently derived two fatal traps: *(a) Teacher-noise trap:* $\mathbb{E}[(\hat V_T - V_{AS})^2] = (V_T - V_{AS})^2 + \operatorname{Var}(\hat V_T)$ learns "volatile position", not "AS error"; *(b) CRN trap:* marginal $\hat\sigma(s,a)$ misses paired covariance $\rho_{ab}$ of $AS(k)-AS(0)$. **Replace with:** unbiased offline split-half estimator $\tau^2 = \mathbb{E}[(d_A-\mu)(d_B-\mu)]$ per bag bucket. |
| **(2) Fancy bandit allocator** | **Kill** | Correlated CRN arms + early-stopping peeking bias + GPU batch fragmentation hurt in practice. Keep sequential halving; optionally simplify interface to a single fixed-block halving loop behind `search(pos, budget)`. |
| **(4) External belief-conditioned `AS` (`V(s, b)`)** | **Kill / replace** | Root belief is stale at inner leaves, requires counterfactual movegen inside search, and overfits to one opponent policy. Superseded by Fable's world-conditioned leaf below. |

### Two Higher-Leverage Breakthroughs Identified
1. **Opponent-Rack-Aware Leaf Value Net `V_leaf(after-state, my_rack, opp_rack)` (Fable B — top Rung 7/8 bet):**
   Inside every simulated CRN world, `search.py` already knows the sampled `opp_rack` (drawn from public `ZeroBerry-Belief`), yet at the ply-2 leaf `ZeroBerry-AS` discards `opp_rack`. Thus rack belief only affects ply-1 and is forgotten at the leaf—explaining why midgame search (`bag >= 35`) barely improves over static AS (`0.35–0.38%` vs `0.39%` regret). Training `V_leaf(after-state, my_rack, opp_rack)` on blind-policy self-play outcomes (used *only* at simulated leaves, never at root; hidden-state-invariant because worlds come strictly from public belief) propagates belief through the leaf AND provides massive CRN Rao-Blackwell variance reduction, with zero strategy fusion and a clean held-out log-loss gate.
2. **Strong-Search Pairwise Counterfactual Distillation (`L_pair`) & Continuation Quality (Astra #5):**
   Distill within-position move differences `(V(a) - V(b))` from stronger/broader searches and improve ply-1/2 continuations (rollout policy bias costs more Elo than finite-world sampling noise).

*Note on Belief v2 architecture probe (2026-12-16):* With `use_unif_component=True`, `pi_0` collapsed to `0.0014%`; instead `Component 1` spontaneously emerged as a 2× softer archetype ramping from `36.3% (bag>=35)` to `51–53% (bag 1..7)` from the `4×` search/PEG mix. Always credit `Component 1` (not `pi_0`) in reports.

---

## 4. Full-Codebase Bug & Correctness Audit (2026-12-16)

- **Auditors:** Fable (full repo: `csrc/magpie_rl.c`, `env.py`, `search.py`, `belief.py`, `belief_rerank.py`, `afterstate.py`, `crn_sim.py`, `distill.py`, `macondo_bridge.py`, `eval_vs_macondo.py`, `eval_search_h2h.py`) + Astra 6.3 Part A (full source of `search.py`, `belief.py`, `belief_rerank.py`, `afterstate.py`, `eval_search_h2h.py`).
- **Verified Clean (no bugs found by either auditor):** C public CRN forks (zero hidden-rack or bag-order leakage), Bag-1 & Bag-2 exact hypergeometric/Bayesian marginalization, Belief forward DP & backward sampling, AS transpose TTA symmetry, Macondo bridge exchange redaction & `trunc=0` timeout handling, paired SE statistics, and label perspective/sign conventions.

### Confirmed Bugs & Verified Impact

| Priority | ID | Location | Mechanism & Verification | Planned Fix |
|---|---|---|---|---|
| **P1 (Active)** | Fable P1-1 | `eval_vs_macondo.py:298`, `eval_search_h2h.py:130` | Belief nets always received the *current search proposal `Q`* instead of the `observer_q_ckpt` stored in the belief checkpoint (`Q10-S` for v2, `Q11-S` for v2+v3). The rejected `49.80%` Gen-12+v3 run fed `Q12-S` features into `Q10/Q11`-trained belief nets! | Load `observer_q_ckpt` directly from the belief checkpoint, decoupled from proposal `Q`, and fail loudly on mismatch. |
| **P1 (Active)** | Fable P1-2 + P2-1 | `train_belief_rerank.py:389-414`, `belief.py:899-910`, `search.py:1434` | (a) `Belief v3` trained `65%` on actors picking deterministically from `Q11-S`'s top-16/24 (and its exploration branch was a no-op with `temp=0.0`), causing overconfident hard exclusions on moves ranked `>24` by `Q11-S` (e.g. search or Macondo moves). (b) Double-resampling: v3 resamples ~326 proposals down to `ESS≈70-90`, then `search.py:1434` redraws up to `768` worlds **with replacement** across stages! **Confirmed by H2H-3a:** `Belief v3 (scale=0.5)` lost **`-3.39 pts` (`bag0_lead=-2.88`)** to `Belief v2` even with `Q11-S`! | Fix without-replacement permutation walk for uniform-weight belief pools (`search.py`), draw larger pool (`1024+`), log ESS + fallback when ESS low; fix `train_belief_rerank.py` exploration + diverse proposal actors before any v3.1 retrain. |
| **P1 (Active)** | Fable P1-3 | `zeroberry/search.py:1369` | PEG v2 hardcodes `eff_tau_s2 = 0.0`, completely ignoring `late_prior_tau_wp` (`0.02`) on `bag 3..7` confirmation. | Set `eff_tau_s2 = max(0.0, float(self.cfg.late_prior_tau_wp))` (no Stage-1 bias since prior doesn't use Stage-1 worlds). |
| **P1 (Active)** | Fable P2-6 / Astra A07 | `zeroberry/search.py:540-554` | `as_sym_de_ply2` selects ply-2 move with `model 1` (`m2_idx=1`), then scores it with the *entire* ensemble including `model 1` (retaining max-selection bias). | Exclude `m2_idx` from `score_selected_moves` leaf evaluation. |
| **P1 (Active)** | Fable P2-2 / Astra A06 | `zeroberry/search.py:1468-1483, 1531-1546` | (a) At `bag 8..14` with `M>8`, adaptive stop can terminate on weak Stage-1 `Q` rollouts without running Stage-2 `AS` confirmation. (b) Adaptive stop omits the `0.01/R` variance floor used in shrinkage. | Require `s1_allow_late_as` on late roots before adaptive stop; share one paired-SE helper with `0.01/R` floor. |
| **P1 (Active)** | Astra A09 | `zeroberry/search.py:755-790` | Exact `bag == 1` solver gates on `_ply <= 1` instead of `~tried_eg`: retries timed-out worlds a second time and misses solves after pass-pass-placement. | Track per-world `tried_eg` mask exactly like `bag == 2`. |
| **P1 (Active)** | Astra A02 / A04 / A05 | `zeroberry/search.py:1109-1114, 1397-1433` | (a) `iw_perm` slice views mutated in place by `iw_perm[:] = ...` before `np.concatenate`. (b) Renormalized subset IW is biased. (c) Collapsed `ESS <= 1.05` fell back to unweighted `var / R`. | Copy slices / rebind `iw_perm`; keep fallback variance `0.04` when `ESS <= 1.05`; use without-replacement permutation only on equal-weight belief draws (returning `None` for weights). |
| **P1 (Metric)** | Fable P1-4 | `scripts/train_belief_rerank.py:321-329, 499-501` | InfoNCE set normalization excluded candidate 0 (true leave), slightly inflating validation bits. **Verified on CPU (`task-3945`):** `val_zs` `+0.7163b → +0.7111b` (`-0.0052b`), `val_search` `+0.5348b → +0.5280b` (`-0.0068b`) — >98.7% of the reported gain is genuine, and OOD `bestbot-infer` (`+1.51b`) already used fair all-candidate context. | Switch `set_weights` to uniform all-1s (`[N, K+1]`) in training & validation. |
| **P2 (Latent)** | Astra A01 | `zeroberry/models/belief.py:589-601` | Zero-init `keep_head`/`exch_head` has no deterministic symmetry breaking across `M=4` mixture components. **Verified on CPU:** existing `Belief v2` checkpoint broke symmetry cleanly (`max|dw| = 0.18–0.27` across all 6 component pairs). | Use `nn.init.normal_(..., std=1e-3)` on future fresh belief trainings. |
| **P2 (Latent)** | Astra A03/A08/A10/A13-A15 + Fable P2-3/P2-9 | `search.py`, `afterstate.py`, `eval_*.py`, `magpie_rl.c` | (a) `as_ply1` ignores `use_spread`; (b) `late_search_m` ignored at `bag 8..14` when `late_peg_v2=True`; (c) `eval_search_h2h.py` missing split-range bounds; (d) `eval_vs_macondo.py` JSON omits search `vars(args)`; (e) `afterstate.py:225` resets `consec_after=0` on 0-pt blank placements (fix on next retrain so feature convention stays consistent); (f) `infer_max_bag` applied after bag1/bag2 exact branches; (g) `bag_set_to_tiles` in `magpie_rl.c:2163` resets `start_tile_index=0` (safe in current callers since bag2 children never call `return_rack_to_bag`, harden defensively). | Fix all Python P2s immediately alongside the P1 patchset; harden `magpie_rl.c` on next C rebuild; fix `consec_after` at next AS retrain. |

### H2H Isolation Results Confirming the Diagnosis (2026-12-16)
- **H2H-1 (`Gen12-orig` = `Q12-S + AS12-16L primary` vs `Gen11`, 512p):** `WR=50.63% ± 2.19%, Spread=+0.39, bag0_lead=-2.03` — reproduces the `-1.68 pt` `bag0_lead` drop seen vs `bestbot-infer`!
- **H2H-2 (`Hybrid12-Q11` = `Q11-S + [AS12-10L-midfocus primary, AS12-10L-pure12, AS11-10L]` vs `Gen11`, 512p):** **`WR=50.88% ± 2.20%, Spread=+0.93, bag0_lead=+0.59`** — faster AND `+2.62 pts` stronger on `bag0_lead` than `Gen12-orig`!
- **H2H-3a (`Belief v3 scale=0.5` vs `Belief v2`, both `Q11-S + Gen11`, 512p):** **`WR=50.00% ± 2.41%, Spread=-3.39 ± 3.97, bag0_lead=-2.88`** — directly confirms Fable P1-2 + P2-1!

---

## 5. Systems & Experimental Efficiency Audit (2026-12-16)

- **Auditors:** Fable + Astra 6.3 (8× H100 80GB SXM + 224 Xeon cores + 1.8 TB RAM).
- **Key finding:** **Model size is NOT the main bottleneck.**
  - Midgame `ens3 + TTA` (`6×` leaf passes) adds only **`+11%`** latency (`1.05s → 1.16s`).
  - **`~70%` of H2H time is the late-game tail (`bag <= 14`)**, where `p50` hits `40s` at `bag 8..14` vs `2.4s` at `bag >= 35`.
  - **Macondo evals are `76–80%` CPU-bound on Macondo** (`32.3s` vs `8.2s`).
  - **Training is GPU-bound** (`<10%` fixed step overhead).

### Ranked Zero-Corner-Cutting Speedups

| Rank | Optimization | Est. Speedup / Signal Gain | Effort | Notes |
|---:|---|---|---|---|
| **1** | **Dynamic single-pair work queue + incremental JSONL per-pair sidecar** in both `eval_search_h2h.py` & `eval_vs_macondo.py` | **1.15–1.30× wall-clock** + **~2× paired cross-experiment efficiency** + crash resumability | Small | Replaces static `pool.map` shards (69% H2H / 78% Macondo utilization); saves every pair immediately. |
| **2** | **Share search & belief seeds across mirrored H2H games** (`(base_seed + pair_idx, ply)` only — drop `mover`/`start_seat` XOR) | **1.1–1.5×+ variance reduction** (zero bias) | Trivial (5 lines) | Identical agents play identical games; near-identical configs stay coupled until they actually disagree. |
| **3** | **Promote frozen Position-Regret Suite (`scripts/eval_position_regret.py`) as default screener** | **7–13× more Elo signal per GPU-hour** | Medium | 512p H2H SE is `±1.1 pp` (only sees `~3 pp` jumps); 400–2,000 fixed positions resolve `~0.3 pp/game` in 15–30 min. Keep full H2H / Macondo for promotion. |
| **4** | **Attack late-game tail (`bag <= 14`)** | **1.5–2.0× H2H** | Small–Medium | (a) Exact branch-and-bound pruning in `bag==1` & `bag==2` solvers (100% identical decision rule!); (b) log per-bag-bucket latency; (c) evaluate `as_de_ply4` vs terminal rollouts at `bag 8..14` (`3s` vs `60s p50`). |
| **5** | **Port generator batching fixes to live search** | **1.2–1.5× H2H** | Small | Raise `sim_batch_size` cap `512 → 1024`, `AS` batch `256 → 1024`, `Q` chunk `32768 → 262144` (eliminates partial-chunk masked-copy slow path). |
| **6** | **Sweep Macondo worker concurrency (`128 → 160 / 192` on 224 cores)** with strict `trunc=0` / `mean_sims` parity check | **1.2–1.4× Macondo evals** | Trivial | Watch wall-clock solver timeouts; consider node-based endgame limits before raising concurrency. |
| **7** | **Two-stage CRN data-gen (`R=16` all → `+32` on contenders within `2 SE`) + `fused=True` AdamW** | **~1.8× CRN datagen** | Medium | Focuses rollouts on real contenders without reducing `R=48` label precision on close moves. |
