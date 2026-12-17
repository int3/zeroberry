# Zeroberry Rung 7 (`v1.0`) Final Report

**Dates:** 2026-12-14 – 2026-12-17  
**Hardware:** 8× NVIDIA H100 80GB SXM, 224 Xeon Platinum 8480+ cores, 1.8 TiB RAM  
**Frozen Champion:** `R7-Champ-BitterLesson` (`runs/h100-r7-eval/frozen_champion_r7.json`, git SHA `3fed6e5`)  
**Public Release (`v1.0` / `NWL23`, MIT weights):** [huggingface.co/int3/zeroberry](https://huggingface.co/int3/zeroberry) (`tag v1.0`) · [github.com/int3/zeroberry](https://github.com/int3/zeroberry)

---

## 1. Executive Summary

Rung 7 broke through Rung 6's `50%` parity baseline (`49.98% ± 1.18%` vs. `bestbot-infer` under upstream's default 20 s inference / 180 s move limits before `0c5cbe9`) to achieve a **statistically decisive, pre-registered held-out `TEST` victory over `MacondoZig v1.0.2 bestbot-infer` with no binding wall-clock cap** (`0 / 68,486` inference truncations; `600 s`/move and `180 s`/infer ceilings; Stop99 `cap=1000, bestcap=10000`) while staying **100% strictly zero-prior** (zero KLV2 leave tables, zero static equity, zero Macondo labels, zero hand-tuned shrinkage scalars via self-play calibrated $\hat\tau(b)$). Note that `Zeroberry-Belief v2` shipped alongside adaptive PEG and its standalone online delta has not yet been isolated on/off ([future-improvements-audit.md](future-improvements-audit.md) §0).

| Zeroberry `v1.0` Mode | Opponent | Held-Out `TEST_SEED=42` Slice | Pairs (Games) | Win Rate | Spread | Same-Run Latency (mean / p50) |
|---|---|---|---:|---:|---:|---:|
| **Full Search + Belief (`v1.0`)** | **`MacondoZig v1.0.2 bestbot-infer`** (`go auto`, `5–14` ply, top-100, `cap=1000`, `bestcap=10000`, `infer=200`, **`0/68,486` truncs**, `600s`/mv ceiling) | `pair_offset=20000` *(pre-registered, untouched)* | `4,096` (`8,192`) | **`51.61% ± 0.83%`** (**`z=+3.78σ`**, `p=0.000154`, **`+11.2 [+5.4, +17.0]` Elo**) | **`+1.65 ± 1.42`** (`z=+2.28σ`, `p=0.0224`, `median=+3.0`) | `16.93s / 8.17s` *(vs `40.90s / 41.63s`, 192w; **2.4× / 5.1× faster**)* |
| **Single-Pass (`Q + AS ens3 + TTA`, zero search, zero EG)** | **`macondo-tf` (`9.6M`, zero EG)** | `pair_offset=0` | `4,000` (`8,000`) | **`51.69% ± 0.83%`** (`+3.98σ`) | **`+3.87 ± 1.46`** (`+5.19σ`) | `54.6 ms / 43.1 ms` *(vs `77.8 / 58.0 ms`, 64w)* |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **Classic `HastyBot`** (`KLV2`, no PAT/pegadjust) | `pair_offset=0` | `10,000` (`20,000`) | **`58.27% ± 0.55%`** | **`+13.48 ± 0.96`** | `36.9 games/s` *(1× H100)* |
| **Single-Pass Primary (`Q + AS-a + TTA`, zero search)** | **`Greedy`** | `pair_offset=0` | `10,000` (`20,000`) | **`73.37% ± 0.54%`** | **`+52.72 ± 1.02`** | `48.5 games/s` *(1× H100)* |

> **Honest hardware & latency disclosure:** Zeroberry executes batched neural inference on GPU (8× H100 across 192 concurrent evaluation workers), while each `MacondoZig` game runs on 1 CPU thread (`--macondo-threads 1`, zero wall-clock truncation). Latency ratios reflect this GPU-vs-CPU setup rather than matched-FLOP hardware parity.

---

## 2. Frozen `v1.0` Architecture & Checkpoints

Total footprint: **130.75 MB** across 6 PyTorch checkpoints (MIT-licensed on [int3/zeroberry](https://huggingface.co/int3/zeroberry), tag `v1.0`, backed up on `dropbox:ZeroBerry/h100_checkpoints/`):

| HF File (`v1.0/nwl23/`) | Params | SHA256 (16) | Internal Lineage | Role |
|---|---:|---|---|---|
| `zeroberry-q-1.8m.pt` | `1,785,088` | `892d299e894ea579` | `h100-r7-gen11-q-1.78M-warm/ckpt_final.pt` | Proposal `Q`-network (`ZeroBerryQNet` 4L `d=192`, sq-tile interaction) |
| `zeroberry-as-7.2m-a.pt` | `7,152,823` | `b8b8731ec68ccbf0` | `h100-r7-gen12-as-7.16M-10L-midfocus/ckpt_final.pt` | Primary after-state evaluator (`ZeroBerryASNet` 10L `d=256` + `playable_cs`) |
| `zeroberry-as-7.2m-b.pt` | `7,152,823` | `f3ebad64985e5483` | `h100-r7-gen12-as-7.16M-10L-pure12/ckpt_final.pt` | Ensemble member B (`10L d=256`, pure Gen-12 midgame-focused CRN) |
| `zeroberry-as-7.2m-c.pt` | `7,152,823` | `100810bc06b221dc` | `h100-r7-gen11-as-7.16M-10L-4ply-pcs/ckpt_final.pt` | Ensemble member C (`10L d=256`, Gen-11 4-ply CRN) |
| `zeroberry-belief-3.8m.pt` | `3,789,519` | `e92d2becfe988fe1` | `h100-r7-belief-v2-m4unif-qcf/ckpt_best.pt` | Opponent rack-belief network (`M=4` multiset DP mixture) |
| `zeroberry-belief-observer-q-1.8m.pt` | `1,785,088` | `c919e64bdd19736a` | `h100-r7-gen10-q-1.78M-warm/ckpt_final.pt` | Exact counterfactual observer `Q` paired with Belief v2 training |

---

## 3. Key Technical Breakthroughs in Rung 7

### 3.1 Gen 9–12 `10L` `playable_cs` After-State Scaling
- Scaling `ZeroBerryASNet` from `6L d=256` (`4.50M`, Rung 6) to **`10L d=256` (`7.15M`)** with rule-derived playable cross-sets (`--use-playable-cs`) distilled on 4-ply CRN rollouts — combined with `Q11-S` and transpose TTA — pushed held-out `TEST` single-pass strength against Classic HastyBot from **`57.60% (+11.35)` → `58.27% ± 0.55% (+13.48 ± 0.96)`** (`+0.67 pp / +2.13 pts` on `20,000` games; note this comparison bundles `10L`, `Q8-S → Q11-S`, and TTA) and single-pass apples-to-apples (both zero-EG) vs. `macondo-tf` to **`51.69% ± 0.83% (+3.98σ), +3.87 ± 1.46 pts`**.
- Scaling deeper to `16L` (`11.1M`, `AS12-16L-ext`) did not beat `10L` on `2k` screens or H2H (`H2H-1` `50.63%`, `bag0_lead=-2.03` vs. `Hybrid12-Q11` `H2H-2` `50.88%`, `bag0_lead=+0.59`), and `Q12-S` was flat against `Q11-S` (`49.99%` on `2k` training screen / `50.16%` in `val_q12_final_vs_hasty_and_q11_2000p.json`), so `Hybrid12-Q11` (`Q11-S` + `[AS12-midfocus, AS12-pure12, AS11-10L]`) was selected on validation.

### 3.2 `Zeroberry-Belief v2` (Emergent Soft Archetype & Decoupled Observer)
- Trained strictly from Zeroberry self-play (zero Macondo games, zero KLV2) as an **`M = 4` exact multiset dynamic-programming mixture** conditioned on public board/history and counterfactual observer `Q`-values (`Q10-S`).
- Mixture inspection (`notes/rung7-audits-and-design.md`) showed `π₀` collapsed to `0.0014%` while the remaining head weights broke symmetry cleanly (`max |Δw| = 0.18–0.27` across all 6 component pairs), and **`Component 1`** emerged as a **`2×` softer archetype** whose mixture weight rises from **`36.3%` at `bag >= 35` to `51–53%` at `bag 1..7`**.
- **Critical bugfix from full-codebase audit:** `NeuralRackBeliefPolicy` originally defaulted to using the search policy's live proposal `Q` (`Q11-S`/`Q12-S`) as its counterfactual observer, causing a silent distribution mismatch whenever `Q` advanced past `Q10-S`. Adding explicit `--belief-observer-q` restored exact training-time observer parity. Sampling from the `1,024`-sample uniform-weight pool was also fixed to walk a **without-replacement permutation**, giving completely disjoint world sets across Stages 1, 2, and 3.
- **Note on Belief v3 (`InfoNCE` counterfactual reranker):** Although Belief v3 gained `+1.51 bits` offline, H2H-3a showed `-3.39 ± 3.97 pts` (`z = -1.67`, `50.00%` WR) and the rejected `val_offset2048` bundle (`49.80%`) confounded Belief v3 with the `observer_q` mismatch and `Q12-S`. We kept Belief v2 (`scale=1.0, eps=0.15, samples=1024`) in `v1.0` under the working hypothesis that Belief v3's self-play top-24 actors risked hard-exclusion overconfidence; isolating Belief v2 on/off and building population-trained Belief v4 are prioritized for Rung 8 ([future-improvements-audit.md](future-improvements-audit.md)).

### 3.3 Stage-3 Disjoint-Leaf Double-Eval (`as_sym_de_ply2`)
- Replacing `as_ply2_k1` in Stage 3 (`M3=3, R3=384`) with **`as_sym_de_ply2` (`opp_as_k=8`)** — scoring opponent replies with one ensemble member and excluding that selector (`exclude_model_idx`) from the leaf evaluation to suppress winner's-curse selection bias — yielded our largest suggestive single-component H2H gain in H2H-4: **`51.95% ± 2.14%` (`z=+1.79`, not individually significant at `p < 0.05`), `Spread +1.88 ± 3.86`, `bag0_lead +1.70`** at `+16%` latency.

### 3.4 Bitter-Lesson Search Calibration: Unbiased Split-Half $\hat\tau(b)$ & All-Legal `bag ≤ 7` PEG
- **Eliminating hand-tuned shrinkage scalars:** `H2H-6` exposed an accidental `eff_tau_s2 = 0.02` clamp on `bag 3..7` that put `80%` weight on the static `AS` prior. We replaced all hand-tuned shrinkage scalars with **`scripts/calibrate_search_tau.py`** (structural thresholds `hybrid_bag_threshold=21`, `early_gap=0.08`, and `prune_gap=0.07` remain), estimating unbiased split-half RMS error of `Hybrid12-Q11` directly from self-play (`runs/h100-r7-eval/calibrated_tau_hybrid12.json`):
  - `bag >= 35`: **`0.0098`** `[0.0084, 0.0111]`
  - `bag 15..34`: **`0.0176`** `[0.0154, 0.0195]`
  - `bag 8..14`: **`0.0341`** `[0.0291, 0.0385]`
  - `bag 3..7` *(applied across `bag 1..7`)*: **`0.0861`** `[0.0780, 0.0935]` (explaining why `0.02` was `4.3×` too tight!)
- **All-legal `bag ≤ 7` PEG (`late_peg_all_legal=True`, `late_worlds_r2=256`):** Removed hand-crafted per-`tiles_played` candidate buckets and `Q`-proposal recall blind spots in pre-endgame by scoring *all* legal moves directly with `Zeroberry-AS` before running exact-endgame rollout worlds.

### 3.5 Benchmark Hardening & Full-Codebase Audits
Full details in [rung7-audits-and-design.md](rung7-audits-and-design.md):
- Caught and fixed `MacondoZig`'s silent default `infertime=20_000 ms` truncation (`0c5cbe9`), verifying **`infer_movetime_trunc = 0`** across all `68,486` inferences in our `4,096`-pair TEST run (`modes.static = 0`, `mean_sims = 170.7`, `mean_bits = 1.290`).
- Completed full-codebase bug, bitter-lesson, and systems-efficiency audits by Fable and Astra 6.3, fixing `bag_set_to_tiles` C underflow centering (`csrc/patches/magpie_bag_set_to_tiles.patch`, applied automatically by `scripts/setup_magpie.sh`), `torch._dynamo` `recompile_limit=8` eager fallback (`cache_size_limit=64`), without-replacement belief sampling, decoupled `observer_q_ckpt`, `as_sym_de_ply2` selector exclusion, per-world `tried_eg` tracking in exact `bag == 1`, and dynamic single-pair work queues with incremental `.pairs.jsonl` sidecars.
- Built and tested a strictly zero-leak Macondo native `autoplay` `CUSTOM_BOT` HTTP server + pure-stdlib GCG redactor (`zeroberry/gcg_redactor.py`, `scripts/serve_zeroberry_custom_bot.py`, `scripts/zeroberry_custom_bot_client.py`). A 16-pair native `autoplay` parity gate against `SIMMING_INFER_BOT` (`runs/h100-r7-eval/autoplay_gate_16p_summary.txt`) completed `14/14` non-timeout pairs with zero Zeroberry errors, `-0.727` pair correlation, and `+5.68 pts/g` for Zeroberry (2 pairs timed out inside Macondo Go's own `siuengine` on `bag=4/6` turns).

---

## 4. Deep Dive on the Pre-Registered `4,096`-Pair Held-Out `TEST` Match

Committed prior to execution in `runs/h100-r7-eval/frozen_champion_r7.json` (`f9457b4`) on strictly untouched `TEST_SEED = 42` pair indices **`20000..24095`** (disjoint from pair indices `0..9999` and Gen-11's `10000..12047`; actual RNG seeds `20042..24137`), with fixed sample size (`4,096` pairs = `8,192` games), no peeking, and no pooling:

- **Primary endpoint (paired WinRate):** **`51.61% ± 0.83%`** (`SE = 0.426%`, **`z = +3.78σ`**, `p = 0.000154`, Elo **`+11.2 [+5.4, +17.0]`**).
- **Paired Spread:** **`+1.65 ± 1.42 pts`** (`SE = 0.724`, **`z = +2.28σ`**, `p = 0.0224`, `421.58 vs 419.93`, `median = +3.0`).
- **Pair outcome distribution (`4,096` unique pairs verified from sidecar):** `671` sweeps won (`2–0`), `18` half-sweeps won (`1.5–0.5`), `2,854` splits (`1–1`), `10` half-sweeps lost (`0.5–1.5`), `543` sweeps lost (`0–2`) — **`+128` net full pair sweeps**.
- **Phase & margin diagnostics:**
  - `bag == 0` arrival: Zeroberry leads in `49.8%` of games (`+3.16 pt` mean lead); conversion when ahead at `bag == 0` is **`91.2%`** vs. Macondo's **`87.7%`** (`12.3%` Zeroberry comeback rate).
  - Bingo / exchange rates: `15.83%` vs. `15.92%` bingos; `2.72%` vs. `2.62%` exchanges.
  - Final-margin breakdown across `8,192` games (note: post-outcome conditioning — see [future-improvements-audit.md](future-improvements-audit.md) §0): `0–10` pts `56.0%` (`725g`, `+43.5` net wins), `11–50` pts `56.0%` (`2,432g`, `+147.0`), `51–100` pts `46.3%` (`2,481g`, `-91.5`), `101–150` pts `48.7%` (`1,513g`, `-19.5`), `>150` pts `55.0%` (`1,041g`, `+52.5`).
- **Macondo provenance (`MacDiag`):** `engine=MacondoZig/v1.0.2 leaves=NWL23 winpct=default lexicon=NWL23`, `modes={'sim': 87676, 'peg': 1911, 'endgame': 12920, 'static': 0, 'other': 0}`, `infer ran=68486 noinfo=15048 other=4142 trunc=0 mean_sims=170.7 mean_bits=1.290`.

### Validation Progression Leading to `v1.0` Freeze

| Checkpoint / Eval (vs. `MacondoZig v1.0.2 bestbot-infer`) | Pair Indices & Count | Win Rate | Spread | Notes |
|---|---|---:|---:|---|
| Rung 6 Champion *(zero belief)* | `TEST 0..1023` (`1,024p`) | `49.73% ± 1.68%` | `+0.04 ± 2.80` | Pre-`0c5cbe9` (upstream 20 s infer / 180 s move defaults; no trunc counter) |
| Rung 7 `Gen11 + Belief v2` *(pre-bitter-lesson)* | `TEST 10000..12047` (`2,048p`) | `50.89% ± 1.15%` (`+1.51σ`) | `+2.11 ± 2.07` (`+2.00σ`) | `trunc=0`, first positive edge |
| Rung 7 `Gen12 + Belief v3` *(rejected)* | `VAL 2048..3071` (`1,024p`) | `49.80% ± 1.61%` (`-0.24σ`) | `+1.67 ± 2.82` | `trunc=0`, rejected (observer mismatch + `Q12-S` + Belief v3) |
| **`v1.0` (`R7-Champ-BitterLesson`)** | `VAL 4096..5119` (`1,024p`) | **`51.34% ± 1.61%`** (`+1.64σ`) | `-0.56 ± 2.83` | `trunc=0`, frozen before opening `TEST 20000` |
| **`v1.0` (`R7-Champ-BitterLesson`) — Pre-Registered Final** | **`TEST 20000..24095` (`4,096p`)** | **`51.61% ± 0.83%`** (**`+3.78σ`**) | **`+1.65 ± 1.42`** (`+2.28σ`) | **`trunc=0/68,486`, decisive win (`p = 0.000154`)** |

**Status of pre-registered secondary runs in `frozen_champion_r7.json`:**
- Completed: `4,000p` `TEST` vs `macondo-tf` (matched zero-EG, `51.69% ± 0.83%`), `10,000p` `TEST` vs Classic `HastyBot` (`58.27%`) & `Greedy` (`73.37%`), and the 16-pair Macondo native `autoplay` `CUSTOM_BOT` parity gate (`runs/h100-r7-eval/autoplay_gate_16p_summary.txt`).
- Deferred / not run for `v1.0` release: `512p` native `autoplay`, `1,024p` `TEST` vs `BestBot` (`inferbudget=0`), and `4,000p` `TEST` vs `macondo-tf` with both sides running 15-ply endgame solving (cancelled twice after `3,968/4,000` pairs because `macondo-zig`'s `go endgame depth 15 winout` has no wall-clock timeout and hung indefinitely on 5–9 positions).

---

## 5. What Didn't Ship (Dead Ends & Deferred Ideas)

- **Outcome-only `V_leaf(after-state, my_rack, opp_rack)` v1:** Slashed oracle-rack VAL WDL CE (`0.42236 → 0.39901`, `-0.023` nats) and `opp_reply_rmse` (`23.85 → 17.46`, `-6.39 pts`), yet was flat in `512p` H2H-5 (`50.24% ± 2.16%`, `-0.52 pts`) because 3 epochs of outcome-only fine-tuning drifted the trunk away from `R=48` CRN leave calibration. Deferred to Rung 8 as a frozen-trunk logit-space residual.
- **Belief v3 online:** Held back pending population self-play training and isolated `none / v2 / v4` H2H ablation.
- **Hand-picked phase scalars, learned $\hat\sigma(s,a)$ head, bandit allocators, `AS12-16L-ext` primary, `Q12-S`, and `as_de_ply4` midgame search:** Rejected by audits or validation.

See [future-improvements-audit.md](future-improvements-audit.md) for the joint Fable + Astra 6.3 Rung 8+ roadmap.
