# ZeroBerry Interpretability Pilot — Residual Strategy Distillation ("Cyborg HastyBot")

**Machine:** DGX Spark (NVIDIA GB10 CUDA, 20 Grace Arm cores, 128 GB unified RAM).  
**Repo Boundary:** Keep all new pilot code cleanly inside `interp/` and outputs inside `runs/interp-pilot/` (do not modify `zeroberry/` training/search logic unless adding a tiny read-only helper).

---

## 1. Scientific Goal & Pre-Registered Win Condition

Single-pass **ZeroBerry `v1.0`** (`Q + AS-a + TTA`, zero search) beats Classic **`HastyBot`** (`score + KLV2` leave table) **`58.27% ± 0.55% (+13.48 pts)`** over 20,000 held-out games.

Because `HastyBot` already computes exact move score + `KLV2` leave synergy, that **`+8.27 pp`** gap is **by construction everything beyond `score + leave`**: board geometry, premium-square exposure, tempo/lead-dependent openness, unseen power-tile defense, and leave×board interactions — exactly where human Scrabble theory is vaguest.

Inspired by *Cyborg Language Models* (`splice-and-verify`), **without** falling into the SAE lookup-table trap (re-deriving `KLV2` or indexing 225 square coordinates):

> **Goal:** Distill ZeroBerry's strategy residual beyond `score + leave` into a **small, human-readable set of `≤ 20` short Python rules** (each `≤ 15` lines, **strictly zero coordinate tables / zero word-identity lookups / zero neural sub-nets**), splice them onto vanilla `HastyBot`, and measure how much of ZeroBerry's `+8.27 pp` edge they causally recover in head-to-head play!

### Pre-Registered Gates (evaluated ONCE at the end on untouched `TEST_SEED = 42`, `4,000` paired seeds = `8,000` games)
- **Headline Win:** `≤ 20` readable rules recover **≥ 50% of the gap (`≥ 54.2%` vs. vanilla HastyBot)** AND at least 1–2 rules either put a crisp quantitative price on folk wisdom or **reverse conventional defensive wisdom** and hold up under independent rollouts!
- **Solid Result:** `25%–50%` recovery (`52.1%–54.1%`) with crisp, interpretable pricing of board/tempo heuristics.
- **Honest Kill / Negative:** `< 25%` recovery (`< 52.1%`) or requiring lookup-table-sized rules — cleanly confirming the "irreducible smooth high-dimensional soup" hypothesis.

---

## 2. Step-by-Step Pilot Plan

### Step 0 — Spark Setup (~3 min)
1. Ensure `~/.local/bin` is on `PATH`. Create `.venv` with CUDA PyTorch (`uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev,eval]"` — verify `torch.cuda.is_available()` on GB10!).
2. Build MAGPIE (`./scripts/setup_magpie.sh && make all`) and verify CPU tests (`CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q`). *(Tip: you can inspect `~/src/scrabble-ai/third_party/MAGPIE` if you want to verify build flags, but keep `~/src/ZeroBerry` self-contained.)*
3. Download frozen `v1.0` weights (`131 MB`) from Hugging Face:
   ```bash
   .venv/bin/python scripts/download_weights.py --revision v1.0
   ```

### Step 1 — Build the Dual-Lens Residual Dataset (`interp/build_dataset.py`)
Generate **`~100,000` diverse midgame positions** (`bag >= 8`, strictly disjoint `TRAIN` and `VAL` seeds — **never** touch `TEST_SEED = 42`!). For each position, collect the deduplicated union of `HastyBot`'s top-24 and `ZeroBerry-Q`'s top-24 legal moves, and record:
- `HastyBot` fields: `score`, `klv2_leave`, `static_equity = score + klv2_leave`.
- `ZeroBerry v1.0` fields (single-pass primary `AS-a + TTA`): `as_wp`, `as_spread`, `as_delta_spread`, `as_opp_reply_score`.

Construct **two clean analytical slices** (Fable + Astra dual design):
1. **Slice A — Surgical Matched-Move Pairs (Astra's zero-confounder lens):**  
   Pairs of competitive moves `(a1, a2)` on the same board that play the **exact same multiset of tiles** (ideally within `±2` pts immediate score, exact same kept leave, exact same draw count, exact same unseen pool!). Any ZeroBerry preference `as_wp(a1) - as_wp(a2)` here is **100% pure board geometry & conditional strategy**, with zero KLV2/dictionary confound!
2. **Slice B — Full Implied-Leave Residual (Fable's full-gap lens):**  
   First fit **ZeroBerry's own implied leave function** `L_zb(leave, bag_bucket)` (using leave tile counts + bag phase only, zero board info!) so minor differences between `KLV2` and ZeroBerry's learned leaves aren't mislabeled as "board strategy." Define:
   - Pure board/tempo residual: `R_pure(s, a) = as_spread(s, a) - (score(a) + L_zb(leave, bag))` (and WP equivalent)
   - Direct HastyBot patch residual: `R_hasty(s, a) = as_spread(s, a) - (score(a) + klv2_leave(a))`

### Step 2 — Coordinate-Free Primitives & Linear Baseline (`interp/primitives.py`, `interp/eval_cyborg.py`)
Define clean, fast, **strictly coordinate-free, dictionary-free** board/pool/game-state primitives computed from post-move board state, `cross_sets`, `cross_scores`, `unseen_counts`, `my_leave`, and `scalars` (e.g., newly exposed/blocked `TW`/`DW`/`TL`/`DL` squares, vowel-next-to-premium exposure, hook accessibility weighted by unseen `S`/blanks/high tiles, total board anchors / open bingo lanes, score lead & bag remaining, asymmetric leave-vs-unseen fit to newly created hooks, bonus-square control, etc.).

**Hard Anti-Boring / Anti-Cheating Rules (enforce strictly!):**
- **NO** `(row, col)` coordinate tables or square-specific weights.
- **NO** word-identity lookups or dictionary tables beyond public MAGPIE `cross_sets`/`cross_scores`.
- **NO** neural sub-nets or giant opaque trees — every final rule must be a readable Python function **`≤ 15` lines** (and `≤ 20` rules total!).

Build the fast closed-loop arena verifier **`interp/eval_cyborg.py`**:
- Plays **`Cyborg-HastyBot`** (`argmax_a [score(a) + klv2_leave(a) + sum_i w_i * rule_i(s, a)]` over HastyBot's top-24 or top-48 candidates) vs. **vanilla `HastyBot`** on paired `VAL` seeds (`2,000` pairs = `4,000` games, parallelized across Spark's 20 cores!).
- **First measure Control Baseline:** Simple linear fit over ~10–15 textbook human board-geometry features (how much of the `+8.27 pp` gap does basic textbook defense/openness already capture?).

### Step 3 — Iterative Rule Synthesis, Discovery & Pareto Curve (`interp/synthesize.py`)
1. Run symbolic discovery / residual mining (on **Slice A** matched-move pairs AND **Slice B** full residual) to find concise nonlinear / conditional interaction rules (e.g., *score-lead × board openness*, *unseen S/blank × TWS exposure*, *asymmetric leave-vs-opponent hook access*, *bag-phase × exchange/fishing thresholds*, *cases where conventional defensive wisdom reverses!*).
2. Fit weights `w_i` cleanly on `TRAIN` residuals (and/or lightweight `VAL` selection — never touching `TEST`!), prune redundant rules via L1/forward-selection, and plot the **Pareto curve of HastyBot Arena Win Rate vs. Number of Rules (`1, 3, 5, 10, 15, 20`)**!
3. **Mine for Surprising / Counterintuitive Rules:** Explicitly look for rules with high held-out fidelity on Slice A/B that **quantify** or **contradict** standard human folklore, and validate those specific positions with independent multi-ply rollouts (to confirm ZeroBerry is genuinely *right*, not exploiting a neural quirk!).

### Step 4 — Held-Out Verification, Emergence Timeline & Counterfactual Boards
1. **Final Held-Out TEST (touch ONCE!):** Freeze the best `≤ 20`-rule Cyborg-HastyBot and evaluate on `4,000` paired seeds (`8,000` games) of **`TEST_SEED = 42`** vs. vanilla `HastyBot` (plus check matched-move preference fidelity on held-out Slice A!).
2. **Bonus Companion Plot — Concept Emergence Across Gen 2 → Gen 12:** If Step 3 recovers `≥ 25%` of the gap, pull ~8–10 milestone checkpoints across Gen 2 → Gen 12 from Dropbox (`rclone copy dropbox:ZeroBerry/h100_checkpoints/...`) and measure *when* each extracted rule's preference emerges across self-play generations!
3. **Counterfactual Showcase Examples:** Export 5–10 concrete, verified board positions where flipping **1 unseen tile** (e.g., `S` unseen vs. played) or **score lead** flips a counterintuitive move — with the exact extracted rule explaining why — ready for the write-up!
4. **Report & Opus Spot-Check:** Write a crisp, honest report to `runs/interp-pilot/report.md` (with the full readable Python code of all `≤ 20` extracted rules!) and run an **Opus spot-check** (`claude -p --model opus --no-session-persistence --tools= -- "..."`) auditing anti-cheating compliance, `TEST_SEED` hygiene, and rollout verification of any novel rules. Flag any `claude` auth error rather than skipping.

**Stop and report results to Jez before committing/pushing to `origin/master`.**
