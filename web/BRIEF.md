# Zeroberry Browser Demo & Game Analyzer — Build Brief

Build a polished, **100% client-side** browser app (WASM + WebGPU/ONNX Runtime Web) inside `web/` that lets users:
1. **Play against Zeroberry ("Strong" mode)** — zero-prior `Zeroberry-Q` (`1.78M`) proposing top-16 candidates → `Zeroberry-AS` (`4.5M` post-move Transformer) reranking + MAGPIE's exact `bag == 0` endgame solver (~50–150 ms/move in browser; zero server GPU needed).
2. **Inspect "Zeroberry's Brain" (Interpretability)** — rich, interactive visualizations of what the Rung 5 neural nets are actually predicting, plus a drop-in slot ready for Rung 6's Opponent Rack Belief head.
3. **Analyze full games (Lichess-style Game Review)** — paste/upload any `.gcg` file or pick from a curated library of famous/recent North American (`NWL23`) championship games, with per-move annotations (`!!`, `!`, `?!`, `?`, `??`), win-probability/spread chart, accuracy scores, and alternative-move inspection.

---

## 1. Zero-Conflict Repo Boundary (IMPORTANT)

The H100 agent is actively working on Rung 6 in `zeroberry/`, `csrc/`, `runs/`, `notes/`, and `scripts/train_*.py` on `main`. To guarantee clean rebases/merges from this `web-demo` branch:

- **Put all browser/WASM/UI code inside `web/`.**
- **Only add ONE new standalone script outside `web/`:** `scripts/export_web_models.py` (imports `zeroberry/models/` read-only; do **not** edit `zeroberry/`, `csrc/magpie_rl.c`, `runs/`, or existing training scripts).
- **Keep large binary assets gitignored** (`web/public/assets/*.onnx`, `web/public/assets/*.kwg`, `web/public/assets/*.wasm`, `web/app/node_modules/`, `web/app/dist/` — add these patterns cleanly inside `web/.gitignore` rather than editing root `.gitignore`!).
- **No "Scrabble" trademark in UI branding:** Brand cleanly as **Zeroberry** ("a zero-prior crossword board game AI", paying homage to classic ISC.ro `<Something>Berry` bots).

### Target Directory Layout

```text
Zeroberry/
├── scripts/
│   └── export_web_models.py          # PyTorch -> ONNX FP16 exporter + manifest.json generator
└── web/
    ├── .gitignore                    # Ignores node_modules/, dist/, *.onnx, *.kwg, *.wasm, *.mjs build outputs
    ├── BRIEF.md                      # This file
    ├── Makefile                      # Builds zeroberry_wasm.{mjs,wasm} with Emscripten using MAGPIE's Makefile-wasm flags
    ├── wasm/
    │   └── zeroberry_wasm.c          # Self-contained single-threaded Emscripten C wrapper over third_party/MAGPIE/src/
    ├── public/
    │   └── assets/
    │       ├── manifest.json         # Model filenames, version, as_top_k, rank_mode, feature/belief capabilities
    │       ├── NWL23.kwg             # 4.6 MB dictionary (copied from MAGPIE; do NOT ship 123 MB .wmp!)
    │       ├── zeroberry_q.onnx      # ~3.5 MB FP16 (takes raw MAGPIE arrays!)
    │       └── zeroberry_as.onnx     # ~9.0 MB FP16 (takes raw MAGPIE after-state arrays!)
    └── app/                          # Vite + React + TypeScript frontend
        ├── package.json
        ├── index.html
        └── src/
            ├── engine/               # Web Worker: WASM wrapper + onnxruntime-web (WebGPU w/ WASM fallback) + Strong pipeline
            ├── analyzer/             # .gcg parser, full-game analysis loop, !! / ! / ?! / ? / ?? classifier, accuracy calc
            ├── components/           # 15x15 interactive board, tile rack, heatmap/attention overlays, Brain panel, Rack Belief slot, Eval graph, Move list
            └── data/games/           # Curated famous & recent NWL23 championship .gcg games + metadata
```

---

## 2. Step-by-Step Build Plan

### Step 0 — Local Setup & Pull Rung 5 Champion Checkpoints
- **Local Mac toolchain:** `node` (v24), `npm`, `uv`, `python3` are installed; install Emscripten via `brew install emscripten` if `emcc` is missing.
- **MAGPIE source & `NWL23.kwg`:** Run `./scripts/setup_magpie.sh` (or fetch `NWL23.kwg` — only `4.6 MB`, no need for `.wmp` or `.rit` for the browser!). Check `third_party/MAGPIE/Makefile-wasm` and `.github/workflows/test-wasm.yml` for MAGPIE's verified Emscripten flags.
- **Pull Rung 5 champion checkpoints** from the H100 node (`ubuntu@91.239.86.25`) into local gitignored `artifacts/checkpoints/`:
  ```bash
  mkdir -p artifacts/checkpoints/h100-r5-q-outcome-asdistill artifacts/checkpoints/h100-r5-gen6-as-6L256-warm
  scp ubuntu@91.239.86.25:~/src/Zeroberry/artifacts/checkpoints/h100-r5-q-outcome-asdistill/ckpt_best.pt artifacts/checkpoints/h100-r5-q-outcome-asdistill/
  scp ubuntu@91.239.86.25:~/src/Zeroberry/artifacts/checkpoints/h100-r5-gen6-as-6L256-warm/ckpt_best.pt artifacts/checkpoints/h100-r5-gen6-as-6L256-warm/
  ```
  *(Check the checkpoint configs on load — Rung 5 champions use `Zeroberry-Q` `1.78M` + `Zeroberry-AS` `4.50M` `6L d=256`, `rank_mode="wp"`, `as_top_k=16`.)*

### Step 1 — Future-Proof ONNX Export (`scripts/export_web_models.py`)
**CRITICAL DESIGN CONTRACT (so Rung 6 swaps in with 0 frontend changes):**
- Both `zeroberry_q.onnx` and `zeroberry_as.onnx` must accept **raw MAGPIE integer/scalar arrays** (`board_tiles`, `board_is_blank`, `cross_sets` as `int32`, `cross_scores`, `anchors`, `my_rack` / `my_leave`, `unseen_counts`, `scalars`, plus raw CSR move arrays for `Zeroberry-Q`).
- Perform **all** derived feature math (`cross_sets` bit-unpacking, `playable_cs` if enabled, normalization, residual spread skip, etc.) **inside the ONNX graph itself**! That way if Rung 6 changes input features or adds `playable_cs` / rack belief, upgrading the demo is literally re-running `scripts/export_web_models.py` and dropping in new `.onnx` + `manifest.json`.
- **Export ALL interpretability outputs that Rung 5 already computes:**
  - From `zeroberry_q.onnx`:
    - `wdl_probs [T, 3]` (`[P(loss), P(draw), P(win)]`), `spread_pred [T]` (in points), `delta_spread [T]` (pure future equity = `spread_pred - (cur_lead + score)`), `opp_reply_score [T]` (predicted opponent next-turn score in points, from `opp_reply_score_head`!)
    - `spatial_probs [1, 225, 4]` (sigmoid of `spatial_aux_head`: `[my_placed, opp_reply, my_placed_win, opp_reply_win]`)
    - `tile_to_board_attn [27, 225]` (optional: average last-layer attention weights from the 27 tile-type tokens to the 225 board squares—verify cheap export!)
  - From `zeroberry_as.onnx` (batched over top `K` after-states, e.g. `K = 16`):
    - `wdl_probs [K, 3]`, `spread_pred [K]`, `delta_spread [K]`, `opp_reply_score [K]` (from `ZeroBerryASNet.opp_reply_score_head`!)
    - `tile_to_board_attn [K, 27, 225]` (optional, or for top-1/selected candidate)
- Export clean **FP16** (or FP32 with FP16 weights; verify numerical parity `< 1e-3` against PyTorch in `onnxruntime` Python AND test that `onnxruntime-web` WebGPU & WASM backends load and match PyTorch outputs cleanly — watch out for `int64` / bitwise shift ops in WebGPU, prefer `int32` / float arithmetic inside ONNX!).
- Emit `web/public/assets/manifest.json` with model versions, filenames, `as_top_k: 16`, `rank_mode: "wp"`, `capabilities: { spatial_aux: true, opp_reply_score: true, tile_attention: true, rack_belief: false }`.

### Step 2 — Single-Threaded Emscripten WASM Engine (`web/wasm/zeroberry_wasm.c`)
- Compile directly against `third_party/MAGPIE/src/` using MAGPIE's `Makefile-wasm` flags (single-threaded, no pthreads, no `WMP` required—uses `NWL23.kwg` loaded from memory/Emscripten virtual FS).
- Expose a clean flat C ABI for the Web Worker:
  1. Init context from in-memory `NWL23.kwg` + `english` letter dist + `standard15` layout (zero KLV/leave tables needed!).
  2. Single-game lifecycle: new random/seeded game, custom rack/board setup, play move by index or coordinate/word, undo/seek to any ply.
  3. Observation extraction: exact raw arrays matching `zeroberry_q.onnx` inputs.
  4. All-legal-moves generation (`MOVE_RECORD_ALL`, with `compute_leave_for_move` blank-exchange fix from `csrc/magpie_rl.c`!) + formatted move strings (e.g. `8D QUARTZ`, `exch AEI`, `PASS`).
  5. Post-move after-state extraction for `K` chosen move indices (reusing MAGPIE's `game_copy` + `play_move` → exact post-move board, cross-sets, cross-scores, anchors, leave, unseen counts matching `zeroberry_as.onnx` inputs!).
  6. **Exact `bag == 0` endgame solver** (calling MAGPIE's `endgame.h` solver directly in WASM with a ~200–500 ms budget, returning exact winning move + exact final spread + principal variation!).
  7. **GCG replay helper** (either wrap MAGPIE's built-in GCG parser or parse `.gcg` in TypeScript and apply moves through WASM with exact legality/scoring verification!).
- Verify WASM build with a fast Node smoke test (`node` loading `zeroberry_wasm.mjs`, running a full game + exact endgame solve + checking blank exchanges & after-state parity against Python!).

### Step 3 — Web Worker Strong-Mode Inference Engine (`web/app/src/engine/`)
- Run WASM + `onnxruntime-web` **inside a Web Worker** so the React UI stays 60fps.
- Backend auto-selection: try **WebGPU** first, seamlessly fall back to **WASM SIMD** CPU (display active backend badge + per-move latency in ms).
- **Single mode ("Strong"):**
  1. If `bag == 0`: run MAGPIE's exact WASM endgame solver → return exact solve + badge.
  2. Otherwise: run `Zeroberry-Q` (1 pass over all legal moves) → take top `K = 16` candidates by `Zeroberry-Q` WP (in Game Analyzer mode, **always force-include the actual played move** into the batch if it wasn't in top-16!) → build `K` after-states in WASM → run `Zeroberry-AS` (1 batched pass of size `K`) → rank by `Zeroberry-AS` win probability (`P(win) + 0.5·P(draw)`, tie-breaking blowouts `|2·wp - 1| > 0.94` by `spread_pred`).
  3. Return rich structured evaluation: top-8 moves with `wp`, `spread`, `score`, `delta_spread` (future equity), `opp_reply_score` (opponent danger!), `q_rank` vs `as_rank`, `spatial_probs[225, 4]`, and `tile_to_board_attn`!

### Step 4 — UI: Play Mode + "Zeroberry's Brain" Interpretability (`web/app/src/`)
Design a crisp, dark/clean modern board-game aesthetic (think Lichess / `autogo.evjang.com` clarity, not cluttered):
- **15×15 Interactive Board:** Classic bonus colors (TW/DW/TL/DL/★), crisp tiles with point values & distinct blank styling, click-or-drag tile placement (plus keyboard typing along H/V arrow cursor!), Exchange & Pass controls, live tile bag / unseen-tile tracker.
- **Right Sidebar — "Zeroberry's Brain" (toggleable during Play, always on in Analyzer):**
  1. **Eval Bar** (vertical Lichess-style Win % bar + predicted final spread).
  2. **Top Candidate Moves Table:** Click/hover any move to preview it on the board, showing:
     - **Immediate pts (`+score`)** vs. **Future Equity (`delta_spread`, e.g. `+12.4 pts` leave/board)**
     - **Win %**
     - **Opponent Danger (`opp_reply_score`, e.g. `48.2 pts`!)** — color-coded green/amber/red so players immediately *see* which moves open up the board!
     - **`Q → AS` Shift Badge** when `Zeroberry-AS`'s post-move cross-check vision overrides `Zeroberry-Q`'s #1 intuition!
     - **`EXACT SOLVE`** badge + PV line when `bag == 0`.
  3. **Board Overlay Toggles:**
     - Off
     - **Threat Heatmap (`opp_reply` / `opp_reply_win`)** — 225-square red/amber overlay of where Zeroberry expects the opponent to strike next
     - **Our Target Squares (`my_placed` / `my_placed_win`)** — blue/teal overlay
     - **Tile Attention Map** — click any letter in the Unseen Pool (e.g. `S`, `?`, `X`) or Rack to highlight which board squares Zeroberry is attending to for that tile!
  4. **Opponent Rack Belief Panel (Rung 6 ready):**
     - Clean 27-tile probability bar chart (`P(opp holds L)`). When `manifest.json` has `capabilities.rack_belief === false` (Rung 5), shows the **unseen-pool uniform prior** with a subtle `"Uniform unseen baseline — learned belief head plugs in here in Rung 6"` note; when `rack_belief === true`, automatically renders the learned posterior + top inferred leaves!

### Step 5 — Game Analyzer Mode + Curated NWL23 Championship Games
- **Mode switcher** in top header: **Play vs. Zeroberry** | **Analyze Game**.
- **Load a game:**
  - Paste raw `.gcg` text or drop/upload a `.gcg` file.
  - Or pick from a built-in **Famous & Recent Championship Games** dropdown (`web/app/src/data/games/`).
  - **Lexicon check (CRITICAL!):** Rung 5 is trained on **NWL23** (North American lexicon). Curate **6–10 famous / recent North American championship games** (e.g., NASPA Scrabble Players Championship / North American Championship finals featuring Nigel Richards, Mack Meller, Will Anderson, Conrad Bassett-Bouchard, David Gibson, etc., sourced from public archives like `cross-tables.com` / `woogles.io` if reachable, and **validate every single `.gcg` through our WASM `NWL23.kwg` engine** during build/test so zero illegal-word errors exist!). Include title, players, tournament/year, and 1-sentence context for each game.
- **Analysis & Chess-Style Move Annotations:**
  - Stream progress bar as the Web Worker analyzes every turn (fast! ~25 turns × ~100 ms ≈ **2–3 seconds per full game**!).
  - For each move, compute **`ΔWP = WP(best) - WP(played)`** (and compare against max-score Greedy's WP for `!!`):
    - **`!!` Brilliant:** `ΔWP ≤ 0.5%` AND beats raw max-score Greedy by `≥ 4.0%` WP (a non-obvious sacrifice, setup, exchange, or defensive gem!).
    - **`!` Best:** `ΔWP ≤ 0.5%` (when the turn had meaningful spread across alternatives).
    - *(plain)* Good: `0.5% < ΔWP ≤ 2.0%`.
    - **`?!` Inaccuracy:** `2.0% < ΔWP ≤ 5.0%`.
    - **`?` Mistake:** `5.0% < ΔWP ≤ 10.0%`.
    - **`??` Blunder:** `ΔWP > 10.0%`.
  - Display **Player Accuracy %** (average WP loss per turn, plus count of `!!`, `!`, `?!`, `?`, `??`), a clickable **Win Probability / Spread Advantage Graph** across all turns, and a clickable annotated move list—selecting any ply loads that exact board, highlights the played move vs. Zeroberry's best move, and populates the full Brain sidebar (danger meter, heatmaps, alternatives).

### Step 6 — Verification
1. **ONNX parity test:** `Zeroberry-Q` and `Zeroberry-AS` ONNX outputs match PyTorch within `1e-3` across random & real game states (including blanks, exchanges, and passes).
2. **WASM unit test (Node):** Full game, blank exchanges, after-state extraction, exact `bag == 0` endgame solve, and 100% validation of every seeded `.gcg` championship game under `NWL23`.
3. **Browser E2E check:** Start `npm run dev` (and verify `npm run build` succeeds cleanly with zero TypeScript errors), load in headless browser / Playwright if available, verify Strong mode plays a move cleanly, Brain overlays render, and analyzing a seeded championship `.gcg` completes with annotations & eval chart.
4. **Opus spot-check** on `scripts/export_web_models.py`, `web/wasm/zeroberry_wasm.c`, and the GCG analyzer/annotation logic.

---

## Model Roles (same as root `AGENTS.md`)

- **Opus spot-check:** Use `claude -p --model opus --no-session-persistence` to review `export_web_models.py`, `zeroberry_wasm.c`, and the analyzer/annotation logic.
- **Auth errors:** Flag to Jez if `claude` CLI auth fails rather than silently skipping.

---

## 3. Upgrade to Zeroberry `v1.0` (Current Task)

The H100 training sprint is complete and `web-demo` has been cleanly rebased onto `master` (`d3b4823`). Zeroberry `v1.0` (`NWL23`) weights are now published at [`huggingface.co/int3/zeroberry`](https://huggingface.co/int3/zeroberry) (`v1.0` beats `macondo-tf` single-pass `51.69% (+3.98σ)` and beats truly uncapped `bestbot-infer` `51.61% ± 0.83% (+3.78σ)` across 8,192 pre-registered held-out games).

Upgrade the browser demo from Rung 5 (`rung5-gen6`, `4.5M 6L AS`) to **`v1.0`**:

### Phase A — Export & Ship `v1.0` Core Models (`Q` + `AS-a` with `playable_cs`) — Do First!
1. **Download `v1.0` weights** (instead of `scp` from H100):
   ```bash
   .venv/bin/python scripts/download_weights.py --revision v1.0
   ```
   Inspect `artifacts/weights/v1.0/nwl23/manifest.json` for the exact checkpoint filenames (`Zeroberry-Q` `1.78M`, primary `Zeroberry-AS` `7.15M 10L` with `use_playable_cs=True`, `Zeroberry-Belief` `3.79M`, and observer `Q`).
2. **Update `scripts/export_web_models.py` for `v1.0`:**
   - Support `--weights-dir artifacts/weights/v1.0/nwl23` (reading the primary `Q` and `AS-a` `7.15M 10L` checkpoints from `manifest.json`).
   - **Check `use_playable_cs=True` in `ZeroBerryASNet`:** All 66 `playable_cs` channels must be computed **inside the ONNX graph** from raw `int32`/`float32` MAGPIE inputs with **WebGPU-safe ops** (no `int64` tensors or bitwise shifts — reuse `_unpack_cross_sets_int32`!).
   - Keep FP16 weight storage (`~3.6 MB` for `Q`, `~14.5 MB` for `AS-a 7.15M`) with FP32 compute, and verify `< 1e-3` numerical parity against PyTorch across real game states (including blanks, exchanges, passes, and `playable_cs`!).
   - Verify whether `as_top_k` should stay `16` or bump to `24` (measure browser WebGPU & WASM latency — keep per-move latency snappy!).
   - Emit updated `web/public/assets/manifest.json` with `version: "v1.0"`, updated model metadata, and `capabilities.playable_cs: true`.
3. **Verify zero-regression in the browser:**
   - Run ONNX parity tests, WASM Node tests, `npm run build`, and live browser check (Play mode, Brain overlays / threat heatmaps / tile attention, and Game Analyzer on seeded championship `.gcg` games).
   - Also check `web/` footer/about copy: make sure licensing note is clean (**Zeroberry code & weights: MIT; MAGPIE-linked WASM build: GPL-3.0**) and update any Rung 5 references to **`v1.0`**.

### Phase B — Wire `Zeroberry-Belief v2` into the Opponent Rack Belief Panel (Follow-up)
Once Phase A is green and verified, inspect how clean it is to wire `Zeroberry-Belief v2` (`3.79M`, `zeroberry/models/belief.py`) into the existing **Opponent Rack Belief Panel** in "Zeroberry's Brain":
- **What it needs:**
  1. Export `zeroberry_belief.onnx` (`~7.5 MB` FP16) + observer `Q` counterfactual features (or reuse `zeroberry_q.onnx` if compatible — check `observer_q_ckpt` in `v1.0`'s `manifest.json`! Remember our bug audit: `Belief v2` expects counterfactual features from its matched `observer_q` checkpoint, not a mismatched `Q`!).
  2. Maintain the public `H = 12` opponent move history buffer in the Web Worker and expose the 27-tile counterfactual movegen helper from `zeroberry_wasm.c` (matching `zeroberry/models/belief.py` / `csrc/magpie_rl.c`!).
  3. Run the tiny `27 × 8` log-space DP in TypeScript (`< 0.5 ms`) to compute exact marginal tile probabilities `P(opp holds L)` (plus top sampled likely leaves) and flip `capabilities.rack_belief: true` in `manifest.json`!
- **Pragmatic gate:** If Phase B's WASM counterfactual export is clean and fast (`< 50 ms`/turn in browser), build and verify it with exact Python↔Browser belief parity (`< 1e-3` on `pi_logits` & `f_keep`) and Opus spot-check. If anything looks messy or heavy, pause after Phase A and report the tradeoff to Jez first!
