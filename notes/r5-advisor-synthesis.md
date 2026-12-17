# Rung 5 Advisor Synthesis (Fable + Astra 6.3) & Revised Execution Plan

**Date:** 2026-12-12  
**Inputs:** Independent critiques from Fable (`claude --model fable`) and Astra 6.3 (`codex -m gpt-6.3-astra`) after reviewing Rung 4 `TEST_SEED=42` champions (`Zeroberry-Q` `55.43%`, `Zeroberry-AS` `57.16%`) and Rung 5 Phase A H2H vs Macondo (`Zeroberry-Q` `49.90% / +2.93 pts` vs `macondo-tf`, `Zeroberry-AS` `wp` `49.43% / +1.08 pts` vs `macondo-tf`, `50.90% / +2.57 pts` vs uncapped 2-ply `macondo-sim2`).

---

## 1. Unanimous Diagnosis (What Both Advisors Independently Flagged)

1. **The single biggest unexploited leak is spread-to-win conversion (Fable's killer table):**
   | Bot | Spread vs Classic HastyBot | WR above 50% | **pp per spread pt** |
   |---|---:|---:|---:|
   | `Zeroberry-Q` (`1.78M`) | `+10.05` | `+5.43` | **`0.54`** |
   | `Zeroberry-AS` (`4.50M`) | `+11.35` | `+7.16` | **`0.63`** |
   | `macondo-tf` (`9.6M`) | `+10.62` | `+8.79` | **`0.83`** |
   - `Zeroberry-AS` **already outscores `macondo-tf` against HastyBot (`+11.35` vs `+10.62` pts)**, yet converts `0.63 pp/pt` vs `0.83 pp/pt` — **2–3 pp of pure win rate left on the table**.
   - **Root cause:** In `crn_sim.py`, non-terminal ply-2 CRN leaf win-probability targets come from **our own Q-net's bootstrapped WDL output**, not real terminal game outcomes. After 5 self-bootstrapped generations, the WDL head lost variance/risk sensitivity and collapsed into a near-monotone function of spread (explaining why `rank_mode=wp` barely changed `Zeroberry-Q`).
2. **`Zeroberry-Q` vs `Zeroberry-AS` vs `macondo-tf` (`49.90%` vs `49.43%`) is inside noise** (`±1.25 pp` each at 2k pairs). Stop tuning on HastyBot or 2k pairs — use **4k–10k pairs vs `macondo-tf`** for neural promotion and report **Pareto curves (WR vs ms/move + hardware allocation)** vs `BestBot`.
3. **Explicitly kill / deprioritize this weekend:**
   - Architecture scaling to 8L–12L before fixing supervision.
   - Public history + learned opponent-rack belief (`P(R_opp | H_t)`) — too much surface area for `+0.3–1 pp`.
   - More Q-leaf CRN generations (midgame Q-leaf teacher is saturated).
   - Blind `K=24` inference expansion without training coverage (OOD tail exploitation).
   - Data-gen-only systems micro-optimizations (pinned H2D / CUDA graphs) before endgame + online search + win-head fixes land.

---

## 2. Revised Ruthless Execution Order (Next 24–36 Hours on 8×H100 + 224 Cores)

1. **Step 1 — Exact Pure-Rules `bag == 0` Solver (`mrl_vec_solve_endgame`):**
   - Wrap MAGPIE's `endgame_solve_inline` with `static_leaf_playouts = false` (100% pure rules, zero KLV2), time cap, optional `first_win` window, and exact self-play parity tests.
   - Wire into `eval_vs_macondo.py` & `eval_paired.py`; measure direct WR & latency delta vs `macondo-tf` and `BestBot` (`+1–2 pp` expected).
2. **Step 2 — Outcome-Calibrated Real-Win WDL Head + Wider `K=16–24` AS Coverage:**
   - Generate **2–4M real-outcome self-play games** with `Zeroberry-Q` / `Zeroberry-AS` + exact `bag == 0` solver across all 8×H100 (<15 min!).
   - Also record per-turn phase diagnostics (lead at `bag == 0` vs final result, close-game conversion, WDL calibration by bag & spread).
   - Fine-tune `Zeroberry-AS` (and `Zeroberry-Q`) with **real terminal WDL outcomes** (score-aware + bag-aware!) + **wider `K=16` + random-tail negatives** (fixing the `K=24` OOD regression and recovering the 2–3 pp spread-to-win conversion gap!).
   - **Gate:** Target **>52% WR vs `macondo-tf` even with zero search** (at ~9–12 ms/mv)!
3. **Step 3 — Batched GPU Online CRN Search over `Zeroberry-AS` (with Bayesian Shrinkage + Late-Game Exact Playout/Solver):**
   - Stage 1: `Zeroberry-Q` proposes top-`K` (`12–16`), `Zeroberry-AS` ranks + prunes to top `M` (`4–6`) and provides Bayesian prior `v_prior(a)`.
   - Stage 2: Batched CRN rollouts (`mrl_vec_fork_crn_csr`) over `R` shared worlds:
     - **Astra S2 leaf:** Opponent reply scored by `Zeroberry-AS` (over top-4 replies from Q), reusing `1 - V_AS(after_opp_reply)` as the leaf value for free!
     - **Fable shrinkage fix:** Choose by Bayesian posterior mean shrinking rollout mean toward `v_prior(a)` using paired `SE^2 = var(D)/R` (eliminates `K=16, R=8` winner's curse!).
     - **Late game (`bag <= 7`):** Deeper playout / terminal win outcomes + exact `bag == 0` solver; **`bag == 1`:** exact pure-rules ≤8-tile enumeration calling `mrl_vec_solve_endgame`!
   - **Two budget tiers:**
     - **Tier 1 (`15–25 ms/mv`):** decisively beat `macondo-tf` (`>53–55%`).
     - **Tier 2 (`250 ms – 1.5 s/mv`):** challenge & beat uncapped `BestBot` (`6.5s` p50 on 1 core).
4. **Step 4 — Overnight Search-Teacher Gen-6 `Zeroberry-AS` Distillation (8×H100):**
   - Use our validated `Zeroberry-AS + Exact Endgame + Online Search` teacher to generate **Gen-6 AS-leaf + exact-endgame + real-outcome-WDL** training shards across 8×H100.
   - Train Gen-6 `Zeroberry-AS` (`6L d=256` warm-start, plus optional `8L d=256` A/B) and promote only on a high-precision H2H win vs Gen-5.
5. **Step 5 — Final Frozen `TEST_SEED=42` Milestone Tables, Opus Audit & Dropbox Backup:**
   - Freeze champions, run `TEST_SEED=42` once (`10k` pairs vs Classic HastyBot, `5k–10k` vs `macondo-tf`, `500–1k` vs uncapped `BestBot`), sync checkpoints via `scripts/sync_dropbox.sh`, and push full writeup.
