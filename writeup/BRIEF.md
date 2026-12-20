# ZeroBerry Technical Write-Up — Build Brief

Create a crisp, publication-grade technical blog post explaining **ZeroBerry** — a zero-prior neural AI for tournament crossword board games trained purely from self-play (no human games, no precomputed leave tables, no hand-crafted heuristics).

> **CRITICAL WORKFLOW RULE — MILESTONE 1 FIRST, THEN STOP:**
> Do **not** write the entire blog post in one shot! For Milestone 1, build **only**:
> 1. The **Thinking-Machines-inspired web page shell** (serif typography, sticky left TOC sidebar, wide-figure rail, optional right-margin sidenotes).
> 2. The **centerpiece visual Model Diagram** (what ZeroBerry's features are and how they flow through `ZeroBerry-Q` and `ZeroBerry-AS`) + concise, HN-level prose walking through it.
> 3. A **brief proposed outline** (`OUTLINE.md` or placeholder headings with 1-sentence pitches) for the rest of the post.
>
> Then **stop and present Milestone 1 to Jez** so he can review the diagram, calibrate the depth/tone, and collaborate interactively on which training stories, charts, and benchmarks are worth adding next.

---

## 1. Zero-Conflict Repo Boundary (IMPORTANT)

This repo (`web-demo` branch) has two other agents working in parallel:
- A browser-demo agent working inside `web/` and `scripts/export_web_models.py`.
- An H100 training agent working on `main` (`zeroberry/`, `csrc/`, `runs/`, `notes/`).

To guarantee zero merge conflicts:
- **Keep ALL write-up files strictly inside `writeup/`.**
- Do **not** edit `web/`, `zeroberry/`, `csrc/`, `scripts/`, `notes/`, `runs/`, or root `.gitignore` / `Makefile`.
- Treat `zeroberry/models/`, `notes/`, and `runs/` as **read-only ground truth** to verify every architectural detail and number.
- **Trademark hygiene:** Brand publicly as **ZeroBerry** ("a zero-prior crossword board game AI", honoring classic ISC.ro `<Something>Berry` bots). Avoid using Hasbro's "Scrabble" trademark in the title, branding, or headings.

### Target Directory Layout

```text
ZeroBerry/
└── writeup/
    ├── .gitignore          # Already created
    ├── BRIEF.md            # This file
    ├── OUTLINE.md          # Short proposed outline for upcoming sections (1-line pitches)
    ├── index.html          # Main article page (zero-build static HTML)
    ├── styles.css          # Thinking-Machines-inspired design system (serif + sticky TOC + sidenotes)
    ├── app.js              # Sticky TOC active tracking, wide-figure TOC collision hide, diagram interactivity
    └── assets/             # Any standalone SVGs / charts / data JSONs added later
```

*(Prefer zero-build static HTML + CSS + vanilla JS + hand-crafted inline SVG so it previews instantaneously via `cd writeup && python3 -m http.server 8080` with zero bundler boilerplate.)*

---

## 2. Audience & Editorial Guardrails (Anti-Bloat)

- **Target reader:** A smart Hacker News reader — software/systems engineer who roughly knows what a Transformer, RL, and MCTS are, **but does not know Q-learning internals, CSR sparse indexing, or crossword-bot jargon** (`KLV2`, `PAT`, `cross-sets`, `after-states`, `CRN`).
- **Dual purpose of Milestone 1:** The Model Diagram is as much for Jez himself to build crystal-clear visual intuition of the architecture as it is for prospective readers.
- **Anti-drowning rule (read this twice!):**
  - The #1 failure mode to avoid is drowning the reader in implementation minutiae, tensor dimensions, and acronym soup.
  - **Intuition before notation:** Explain *why* a component exists in plain English before naming it or showing numbers.
  - **Keep paragraphs short** (2–4 sentences). Let the diagram carry the structural complexity instead of repeating every box in prose.
  - **Offload deeper technical detail to the margins or hover/click states:** Use right-margin Tufte sidenotes (or interactive click-to-inspect details inside the Model Diagram) for exact feature counts, layer dims, and ablation footnotes — keeping the main reading column airy and effortless to read.

---

## 3. Visual & Design Reference (Thinking Machines Aesthetic)

Model the layout and visual craft closely after Thinking Machines' posts (`thinkingmachines.ai/news/inkling-2-mini/` and `inkling-2-small/`):

- **Color palette (clean editorial white, never dark-mode SaaS):**
  - Page background: `#FFFFFF` (pure white); subtle diagram plates / callout tints: `#F3F3F2` or soft `color-mix` washes (e.g., 6–8% cobalt `#0155BF` tint on white).
  - Ink hierarchy: `#282828` primary text, `#504945` secondary, `#676767` muted captions/TOC, `#969696` hairline borders/rules.
  - Restrained semantic accents (strictly for diagrams, charts, and subtle highlights):
    - Cobalt `#0155BF` (primary model / trunk flow)
    - Emerald `#0E9972` (ZeroBerry highlight / win-equity / stage-2 refinement)
    - Amber `#F7A224` (rack / leave / auxiliary heads)
    - Coral-Red `#EF402C` (opponent threat / danger signals)
- **Typography:**
  - **Prose, headings, italic subtitle:** High-craft literary serif — `"Iowan Old Style", "Newsreader", "Source Serif 4", Georgia, serif` (load `Newsreader` from Google Fonts with `Iowan Old Style` first so macOS gets native Iowan and other OSes get crisp Newsreader). Proportional lining numerals in prose (`font-variant-numeric: proportional-nums lining-nums`).
  - **UI chrome, sticky TOC, figure captions (`Figure 1: ...`), tables, and diagram labels:** Clean geometric sans (`"Inter", -apple-system, BlinkMacSystemFont, sans-serif`).
  - **Code / short identifiers:** Clean monospace (`"JetBrains Mono", ui-monospace, monospace`).
- **Page Geometry (3-column editorial grid on desktop, single column on mobile):**
  - **Centered main reading column:** `max-width: 660px`, generous line-height (`1.65`), `margin-bottom: 1.4rem` between paragraphs, clean top header with centered title + italic subtitle + date/byline.
  - **Sticky Left Table of Contents (`.left-toc`):** Positioned in the left margin rail (`position: sticky; top: 2.5rem; width: ~190px`), 2 levels deep, subtle active-section indicator via `IntersectionObserver`. When a **wide figure** (e.g., `920–980px` centered across the rail, like the main Model Diagram) scrolls alongside the TOC, gracefully fade/hide the TOC (`opacity: 0; pointer-events: none`) so it never collides!
  - **Right-margin Sidenotes (`.sidenote`):** Optional numbered Tufte-style margin notes floated into the right rail (`width: ~210px`) on wide viewports, collapsing cleanly into inline expandable notes on narrow screens.
  - **Figures:** Crisp hairline border (`.figure-box`, `1px solid rgba(103,103,103,0.2)`, `border-radius: 4px`, generous internal padding) with clean sans-serif caption below (`Figure 1: ...` with bold `Figure N:` prefix).

---

## 4. Milestone 1 Deliverable: The ZeroBerry Model Diagram

Before drawing anything, read the source of truth directly:
- `zeroberry/models/qnet.py` (`ZeroBerryQNet`, lines 69–275 & `encode_trunk` / `forward_*`)
- `zeroberry/models/afterstate.py` (`ZeroBerryASNet`, lines 37–390)

### What the Diagram Must Communicate Visually (at a Glance!)

ZeroBerry uses a **two-stage neural architecture** because a crossword turn has **300–1,000+ legal moves** (far too many to run a big Transformer separately on every move), yet judging *subtle defensive hooks* requires seeing the exact post-move board.

Design a **clean, publication-grade wide SVG diagram** (plus subtle click/hover interactivity so clicking any stage or token group reveals its exact feature breakdown without cluttering the default view!) showing the full dataflow of a single turn:

1. **Left — Public Game State → 253 Tokens (Pre-Move):**
   Show how one board position turns into **253 fixed tokens** (zero human priors — only public game rules from MAGPIE):
   - **`1` Global State token (`[CLS]`)**: scores, lead, bag count, rack sizes, turn number, consecutive passes (10 scalars).
   - **`225` Board Square tokens (`15×15`)**: placed tile + blank flag + bonus square (`DW`/`TW`/`DL`/`TL`), learned 2D row/col/square position embeddings, plus **MAGPIE's exact precomputed cross-checks** (which letters legally fit vertically/horizontally next to existing tiles and what cross-word points they score — 62 per-square features).
   - **`27` Tile-Type tokens (`?` + `A–Z`)**: how many of each letter are on our rack vs. still unseen in the bag + opponent's rack, and tile point value (7 features per letter).

2. **Middle-Top — Stage 1: `ZeroBerry-Q` ("Score all ~500 moves in one pass"):**
   - **Pre-LN Transformer Trunk** (`1.78M` params: 4 layers, `d=192`, 6 heads) runs **once** on the 253 tokens.
   - Visually show the trunk fanning out into:
     - **Dense Board Intuition (Auxiliary Spatial Head):** 4 heatmaps over the 225 squares predicting *where we will play* and *where the opponent will strike next* (used as training signal & interpretability).
     - **Encode-Once All-Moves Q-Head (shared MLP over all ~500 legal moves):** Clearly illustrate the trick! Instead of re-running the Transformer 500 times, each legal move (word placements *plus* exchanges and pass) just gathers its lightweight fingerprint from the single trunk output:
       - Pooled embeddings of the squares where it places tiles (with letter-square binding so the net knows *which* letter lands on *which* square),
       - The remaining **rack leave** (both static tile counts and contextualized by the trunk's 27 tile tokens),
       - Basic rule scalars (immediate score, tiles played, bingo/exchange/pass flags),
       - Combined with the board's `[CLS]` vector in a shared 2-layer MLP — scoring all ~500 moves in parallel in ~1 ms!
   - **Outputs per move:**
     - **Win / Draw / Loss** probabilities
     - **Predicted Final Spread** via an intuitive **Scoreboard Residual Skip**: `(current lead + move score) + predicted future delta` *(so the net only has to learn future equity, not elementary arithmetic!)*
     - **Opponent Danger Score** (predicted opponent reply points on the very next turn)

3. **Middle-Bottom / Right — Stage 2: `ZeroBerry-AS` ("Look closely at the top 12–16 boards"):**
   - Show the **Top-K Funnel (`K = 12–16` candidates)** coming out of `ZeroBerry-Q`.
   - Explain the concrete visual reason for Stage 2: *Stage 1 never sees the exact new cross-checks opened up by placing your word.*
   - For just those top `K` moves, MAGPIE deterministically applies each move to produce **`K` real post-move boards ("after-states")**, complete with **exact recomputed post-move cross-checks** (and optionally *playable cross-sets*: intersecting legal hooks with tiles still left in the bag/unseen pool — e.g., knowing an `S`-hook is harmless if all four `S`s and both blanks are already gone!).
   - Each after-state becomes **253 post-move tokens** (`1` global + `225` post-move squares + `27` retained-leave/unseen tiles) and runs through **`ZeroBerry-AS`** (`4.50M` params: 6 layers, `d=256`, 8 heads) → final calibrated **Win %**, **Final Spread** (with residual skip), and **Opponent Danger Score**.

4. **Far Right — Decision Output (and subtle hook to what comes next):**
   - Pick the highest Win-% move (with a subtle dashed box/annotation hinting that in the full engine, this feeds into 2-ply neural search, exact `bag == 0/1/2` endgame solvers, and zero-prior opponent rack inference — to be covered in later sections!).

### Diagram Craft Checklist
- **Visual hierarchy over box-and-arrow spaghetti:** Group visually into crisp numbered stages (`1. Encode the Board`, `2. Score Every Legal Move Once`, `3. Inspect the Top K After-States`), using subtle tinted plates (`#F3F3F2` / 7% cobalt / 7% emerald) and clean orthogonal/curved connectors with subtle arrowheads — think Thinking Machines' Figure 5 (`Prelude → Blocks 2&3 → Final block`)!
- **Show a tiny concrete visual motif** inside the diagram where helpful (e.g., a miniature 5×5 patch of a crossword board with a highlighted word + cross-check ticks, and a 7-tile rack splitting into *played tiles* + *kept leave*) — concrete visual anchors make ML diagrams 10× more intuitive for HN readers than abstract rectangles!
- **Interactive inspection (optional bonus, keep clean & unobtrusive):** Clicking or hovering a component in the SVG highlights its connected arrows and updates a compact single-line inspector strip below the diagram with the exact tensor shapes / parameter counts from `qnet.py` and `afterstate.py`. Even with zero interaction (static screenshot / print), the diagram must read completely cleanly on its own!
- **Responsive:** Looks great at `960px` wide desktop AND scales cleanly on narrower screens (horizontal scroll or responsive SVG `viewBox` without tiny unreadable text).

---

## 5. Proposed Outline (for `writeup/OUTLINE.md`)

Draft a short `writeup/OUTLINE.md` listing a proposed 5–7 section arc (1–2 sentences per section, **do not write the prose yet**) so Jez can prune, reorder, or cut sections interactively after reviewing Milestone 1. Rough candidate arc to refine:
1. **Hook & Result:** A zero-prior neural crossword engine trained purely from self-play that beats `macondo-tf` and matches uncapped `BestBot` at an order of magnitude less compute/latency — plus a link to play it in the browser.
2. **Why This Game Is Weirdly Hard for Neural Nets:** Huge legal branching factor (~500+ moves/turn), imperfect information (hidden opponent rack & bag), sharp lexical geometry (cross-checks), and why classic bots rely on hand-tuned static leaves + Monte Carlo simulation.
3. **Architecture (Milestone 1 — already drafted!):** The interactive Model Diagram (`ZeroBerry-Q` encode-once + `ZeroBerry-AS` post-move after-state verifier).
4. **The Progressive Ladder (Greedy → Self-Play → Superhuman):** How we went rung-by-rung from a 33% greedy baseline to beating HastyBot, `macondo-tf`, and matching `BestBot` (only highlighting the 3–4 genuinely surprising insights: spatial aux heads, Common-Random-Numbers distillation, the AS→Q flywheel, and real-outcome calibration).
5. **Equal-Compute Benchmarks:** Clean Thinking-Machines-style Pareto scatter/frontier chart (win rate vs. latency/compute) against `HastyBot`, `macondo-tf`, and `BestBot` (+ exact endgame / rack inference).
6. **What the Network Learned (Interpretability):** Visual snapshots of threat heatmaps, leave equity emergence without leave tables, and opponent danger scoring.

---

## 6. Verification & Model Roles

- **Visual check:** Serve `writeup/` locally (`python3 -m http.server`) and inspect the rendered page in a real browser (or headless screenshot if available) at both desktop (`1440px`) and laptop (`1100px`) / mobile (`390px`) widths to verify:
  - Zero text overlap or clipping inside the SVG Model Diagram.
  - Sticky left TOC tracks active headings and hides cleanly when the wide Model Diagram scrolls past it.
  - Serif typography, margins, and figure captions feel calm, uncluttered, and authentically Thinking-Machines-like.
- **Opus spot-check (required before finishing Milestone 1):**
  Run the `claude` CLI (`claude -p --model opus --no-session-persistence --tools= -- "..."`) to review:
  1. **Technical accuracy** of every architectural claim and number in the diagram + prose against `zeroberry/models/qnet.py` and `zeroberry/models/afterstate.py`.
  2. **Editorial restraint** — ask Opus to aggressively flag any paragraph that reads like jargon soup or drowns a smart HN reader in detail!
  - If `claude` fails with an auth/token error, flag it explicitly to Jez rather than silently skipping the check.
- **Commit policy:** Do **not** commit yet unless Jez asks — or commit cleanly inside `writeup/` only if appropriate; leave `web/` and all other directories untouched.
