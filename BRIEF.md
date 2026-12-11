# Rung 1 Overnight Build & Training Brief

> **MODE:** Overnight / Hillclimb mode. Work autonomously through Steps 0–5 below, commit cleanly at each milestone, and **stop at the end of Rung 1** (do **not** add Rung 2 spatial auxiliary heads or concept probes yet—keep Rung 1 strictly outcome-only `WDL + spread` so we get a clean controlled baseline). Leave the local dashboard running and write a concise summary of what happened overnight.

---

## Settled Decisions from Rung 0 Review

1. **Flat CSR ragged move buffers:** Add a CSR mode to `csrc/magpie_rl.c` and `VecGameEnv` (`total_moves`, `move_offsets[B+1]`, `move_env_idx[total_moves]`, flat move arrays) so blank-heavy racks never waste 8–10× Q-head compute/bandwidth on padding. Keep padded mode or update tests with exact CSR-vs-padded parity.
2. **Disjoint immutable seed ranges:** `TEST_SEED = 42` (10k pairs, held-out only), `VAL_SEED = 100_000` (2k pairs screen / 10k pairs confirm), `TRAIN_SEED_BASE = 1_000_000` (disjoint per gen/worker). Expose via canonical `scripts/eval_paired.py`.
3. **Zero-prior hygiene:** Always `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`. Enforce permutation invariance of `Q(s, a)` over move order with a unit test + random tie-breaking.
4. **Compact replay format (Rung 2-ready):** Sample **1–2 random turns per game** (avoiding over-correlating 25 turns from one terminal coin flip). Store pre-move obs + **played move only** + terminal `WDL` (3-class from mover's perspective) & `spread`, **plus** two `15×15` binary masks of newly placed tiles (our played move and the opponent's immediate reply, ~60 bytes/sample—unused in Rung 1 loss, ready for Rung 2 spatial heads on the exact same datasets).
5. **Skip `NWL23.rit`:** Already 26.5k games/s pure-C without it.
6. **Architecture & Gen 0 exploration:**
   - **Trunk:** Compact 4–6 layer Pre-LN Transformer (~1.5–2.5M params, e.g. `d_model=192, n_heads=6`) over 253 tokens (`1` CLS/game-state + `225` board squares + `27` tile-type rack/unseen tokens).
   - **All-moves `Q(s, a)` head:** Encode board once per turn; for every legal move in the CSR batch, gather & mean/max-pool trunk embeddings of newly placed squares (`0` for exchange/pass), embed `leave_counts[27]`, concat `[cls, pooled_sq, leave_emb, score_norm, tiles_played, is_exchange, is_pass, is_bingo]` → 2-layer MLP → `(wdl_logits[3], spread_pred)`.
   - **Gen 0 exploration:** Pure deterministic Greedy almost never exchanges or plays low-scoring rack-fixing moves. During Gen 0 self-play data generation, mix in light exploration (e.g. randomizing first 1–2 plies + ~5–10% random legal moves, ensuring exchanges are sampled) so Gen 1 actually observes exchanges and leave tradeoffs.

---

## Step-by-Step Plan for Tonight

### Step 0 — Environment & W&B Setup
- Install PyTorch for GB10 CUDA 13.0 into `.venv` (`uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu130` — `torch 2.14.1+cu130` is confirmed working on this Spark in sibling repos) plus `wandb`, `fastapi`, `uvicorn`, `pyyaml`, `tqdm`. Add `[train]` and `[web]` optional extras to `pyproject.toml`.
- Verify `torch.cuda.is_available() == True` (`NVIDIA GB10`) and BF16/FP16 matmul works.
- Verify W&B logging works by loading `WANDB_API_KEY` from `~/wb-key` at runtime (strip whitespace; **never print or commit the key**) into project `zeroberry`.

### Step 1 — Harness Upgrades (CSR + Canonical `eval_paired.py`)
- Implement CSR ragged move extraction in `csrc/magpie_rl.c` + `zeroberry/env.py` + `Makefile` rebuild.
- Lock `TEST_SEED`, `VAL_SEED`, `TRAIN_SEED_BASE` in `zeroberry/eval.py` and build `scripts/eval_paired.py` (`--screen`, `--confirm`, `--test`) writing structured JSON compatible with `runs/<id>/eval.json`.
- Add unit tests for CSR parity vs. padded mode and seed-split helpers. Run `pytest` and Opus spot-check on the C/Python CSR diff.

### Step 2 — Local Web UI (`FastAPI` + `Plotly.js`)
- Build a clean, lightweight local dashboard (`zeroberry/dashboard.py` + single-file HTML/Plotly.js template, no complex Node build required) served on `0.0.0.0:8000` (reachable over Tailscale at `http://spark:8000` / `http://<host>:8000`), reading directly from `runs/index.jsonl` and `runs/<id>/{config.yaml,metrics.jsonl,eval.json,notes.md}`:
  - **Runs & Ladder tab:** sortable table of `runs/index.jsonl` + paired win-rate progression chart vs. Greedy and vs. HastyBot with 95% CI error bars.
  - **Training Curves tab:** multi-run overlay from `metrics.jsonl` (total loss, WDL loss, spread loss, grad norms, periodic val win rate, games/sec & steps/sec) with EMA smoothing slider, log-scale toggle, and step vs. wall-time x-axis toggle.
  - **Run Detail pane:** displays `config.yaml`, `eval.json`, and `notes.md`.
- Add `scripts/serve_dashboard.sh` and launch the dashboard in the background (verify HTTP 200 on `/`, `/api/runs`, and that it already renders the Rung 0 baseline row!).

### Step 3 — Replay Format + Encode-Once `Q(s, a)` Model
- Implement compact self-play trajectory generator saving sharded binary/NPZ replay files to `artifacts/selfplay_data/` (1–2 sampled turns/game, including the Rung-2-ready `15×15` next-move placed-square masks).
- Implement the encode-once Pre-LN Transformer + CSR all-moves `Q(s, a)` head (`zeroberry/models/`).
- Implement move selection using `Q(s, a)`: rank by expected win probability `P(win) + 0.5 * P(draw)` (with spread tie-break when confident, e.g. `|2*wp - 1| > 0.94`, to prevent blowout saturation!).
- Write mandatory unit tests:
  1. **Permutation invariance:** shuffling CSR move order produces identical `Q(s, a)` scores (within float tol).
  2. **Zero-prior check:** model forward pass never reads KLV/diagnostics.
  3. **End-to-end smoke test:** generate 1,000 games → train 20 steps on GB10 GPU → eval 50 pairs → verify `runs/` + W&B logging + dashboard displays the smoke run cleanly (mark smoke run `status: smoke` or delete before real Gen 1).
- Run an **Opus spot-check** on the model, loss, replay generator, and self-play policy code before launching long training runs!

### Step 4 — Rung 1 Self-Play Generations (Gen 0 → Gen 1 → Gen 2 → Gen 3+ Overnight)
Run under `./scripts/gpu_lock.sh`, logging every run to `runs/<run_id>/`, `runs/index.jsonl`, and W&B (`zeroberry`), saving **milestone checkpoints** (e.g. 25%, 50%, 100% of steps per gen) in `artifacts/checkpoints/<run_id>/` for future Rung 2 probing:
- **Gen 0 → Gen 1 (`r1-gen1-*`):**
  - Generate ~1–2M Greedy+exploration games (2–4M positions; measure exact generation rate on Spark and size so data-gen takes ~15–30 min, not hours).
  - Train `Q(s, a)` on terminal `WDL` (3-way cross-entropy) + lightly weighted `spread` (Smooth-L1). Track per-head gradient norms in `metrics.jsonl` so we verify spread isn't drowning WDL (or vice versa).
  - Evaluate periodically on `VAL_SEED` (500–1,000 pairs during training, then 2,000-pair screen + 10,000-pair confirm at end of gen) vs. **Greedy** and vs. **HastyBot**.
  - Also log **behavioral diagnostics** at eval time: exchange rate, average tiles played, bingo rate, mean score, opponent mean score!
- **Gen 2 → Gen 3+ (`r1-gen2-*`, `r1-gen3-*`, ...):**
  - Use the best Gen $k$ model with light exploration (randomized first 1–2 plies + small softmax temperature or $\epsilon$-greedy) to generate fresh self-play games (~1–2M games/gen).
  - Train Gen $k+1$ (keep a clean sliding window of recent generations or compare warm-start vs. fresh-init if time permits, logging every ablation cleanly).
  - Evaluate vs. **Greedy**, vs. **HastyBot**, and vs. **previous Gen** on `VAL_SEED`.
  - Keep iterating generations overnight while strength is still climbing (or run 1–2 diagnostic ablations if it plateaus—e.g. exploration temperature, batch size, learning rate, or spread-head weight—always staying strictly inside Rung 1 outcome-only supervision!).
  - Once you have a clear best Rung 1 checkpoint, run ONE **held-out `TEST_SEED=42` (10,000 pairs)** evaluation vs. Greedy and HastyBot and record it in `runs/index.jsonl`.

### Step 5 — Morning Handoff
- Commit all code, tests, `runs/` logs, and `TODO.md` updates (never commit `artifacts/` or secrets).
- Leave the FastAPI+Plotly dashboard running on `:8000` (and verify it responds).
- Summarize in your final message:
  - Rung 1 progression table (Gen 0 → Gen N win rates vs. Greedy, HastyBot, and prior Gen with 95% CIs, plus exchange/bingo behavioral stats).
  - Any bugs, stalls, or surprises diagnosed overnight.
  - Links/commands to open the local dashboard (`http://spark:8000`) and W&B project.
