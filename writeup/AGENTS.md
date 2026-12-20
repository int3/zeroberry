# Zeroberry Write-Up — Writing & Design Guidelines (`writeup/AGENTS.md`)

Read [BRIEF.md](BRIEF.md) and [OUTLINE.md](OUTLINE.md) before drafting or editing sections. Stay strictly inside `writeup/` (treat `zeroberry/`, `notes/`, and `runs/` as read-only ground truth; never edit `web/`, `csrc/`, `scripts/`, or root files). Never use Hasbro's "Scrabble" trademark in titles, headings, or branding.

---

## Editorial Voice & Patterns (Jez's Preferences)

1. **Framing: Teach transferable RL ideas, not a lab notebook.**
   Zeroberry is framed as an AlphaZero-style AI for crossword board games built as a learning exercise in RL with a team of agents. This essay focuses strictly on the **model architecture and the highest-leverage RL/ML concepts** that moved the needle—deferring low-level C/CSR/GPU systems engineering to a separate post and omitting the playable web demo for now.
   - **Never include internal run IDs, checkpoint codenames (`Q8-S`, `AS7-M`, `AS11-10L`), self-play generation numbers (`Gen 7`, `Gen 8`, `Gen 9–11`), or internal sprint labels (`Rung 5`, `Rung 6`, `Rung 7`, `Rung 8`)**—neither in the main prose nor in sidenotes. Organize by transferable *ideas* ("after-states", "common random numbers", "winner's curse and debiasing"), not by internal project chronology.
   - **Keep sidenotes brief (2–4 sentences max).** Use them for prior-work credits, honest evaluation caveats (endgame solver on/off, bundled changes, hardware conditions), and the handful of numbers that substantiate a claim—never as a dumping ground for hyperparameter logs or methodological trivia.

2. **Understated builder tone: zero filler, zero pseudo-jargon, zero eval boilerplate.**
   - Keep an understated, personal voice ("What I learned building an AlphaZero-style self-play AI")—never marketing hype or throat-clearing phrases (*"structural choices"*, *"outsized leverage"*, *"climbing from a simple score-maximizing baseline..."*).
   - **Trust the reader's intelligence:** Don't define obvious terms (win rate, point margin), don't defend against objections nobody raised (*"independently, so shuffling the move list cannot change any score"*), and skip standard test-set boilerplate (*"pre-registered"*, *"held-out"*, *"strictly disjoint"*) in headline prose. Only surface eval conditions when they materially change interpretation (e.g., endgame solver on/off, bundled changes, hardware speed caveats).
   - **Cut uninterpretable micro-details:** If a detail (like *"with heavier weight"* without showing the loss formula) can't be interpreted without extra scaffolding we aren't showing, leave it out.
   - **Never invent pseudo-jargon, and earn every real ML term.** Avoid casual shorthand that masquerades as technical terminology (*"action-space squeeze"*, *"rule scalars"*). Citing real ML/RL concepts (after-states, common random numbers, expert iteration, winner's curse, empirical-Bayes shrinkage, belief filtering) is great *at the exact point where the problem demands it*—never dump upfront buzzword lists or tangential analogies to methods we didn't actually use.

3. **Plain English paired with canonical ML/RL terminology.**
   Target a smart Hacker News engineer or ML/RL practitioner (not a crossword-bot specialist).
   - Explain mechanics in plain English rather than shorthand: **"global state token"** (not `[CLS]`), **"the same 2-layer MLP scores all ~500 moves in parallel"** (not *"shared MLP"*), **"looks up the Transformer's output vectors"** (not *"cached square embeddings"*), **"layers initialized as pass-throughs"** (not *"zero-initialized depth extension"*).
   - When a mechanism corresponds to a canonical RL/ML concept, name it cleanly and explain the *why* so readers (and interview conversations) see how it transfers beyond board games.
   - Define domain terms (`leave`, `bingo`, `cross-checks`, `after-state`) cleanly on first use.

4. **Citations and supporting stats belong in brief sidenotes, not inline prose.**
   - Credit prior work and inspirations generously (KataGo, AlphaZero, Maven/Macondo, Sutton & Barto / TD-Gammon), **always in sidenotes** rather than inline links or parentheticals.
   - Cut inline parentheticals aggressively. If a detail matters to the average reader, weave it into a clean sentence; otherwise tuck only the essential CIs, `σ` values, or evaluation caveats into a short right-margin sidenote.

5. **Don't plant rabbit holes.**
   Avoid mentioning side anomalies or unexplained counts (*"collapsed to 47.7% from winner's curse"*, *"failed three separate times"*) unless you actually explain them. Every detail in the main column should advance the story rather than raise distracting questions.

6. **Stick to one metric per point.**
   - Use **win rate (`%`)** as the primary metric in prose and progression charts. Only bring in **point margin** when it directly illuminates the mechanism (e.g., defensive score reduction or winning blowouts while losing close games).
   - Never mix `%`, `pts`, `std dev`, and `σ` in the same main-column sentence. Keep `σ` values inside sidenotes and always label which metric they refer to.

7. **Strict dependency order & builder's POV (action → limitation → fix; observation → hypothesis → confirmation).**
   - **Dependency order:** Introduce foundational concepts (like AlphaZero/Expert Iteration, or what a "world" is) *before* using them, and anchor footnotes *after* introducing the concept they substantiate.
   - **Action → limitation → mitigation:** When explaining a design, say what we do first, why it's limited, and how the next piece fixes it.
   - **Observation → hypothesis → confirmation:** Separate a priori hypotheses from proof. Frame diagnoses as hypotheses until the confirming experiment lands (*"Our strongest hypothesis was... Attaching the spatial heads confirmed it..."*).

8. **Explicit logic, honest epistemology, and fair framing of prior work.**
   - Spell out logical bridges explicitly (e.g., *why* feeding MAGPIE's cross-checks saves the Transformer from memorizing a dictionary).
   - Avoid tautologies (don't "explain" leading on margin with a lower win rate by saying *"won fewer games per point of margin"*—explain the actual play behavior, like winning blowouts while dropping close games).
   - Be fair to classic engines: leave tables (`KLV2`) are **precomputed static leave tables** learned from millions of simulated games, not "hand-crafted"; Zeroberry **avoids** them (for Bitter Lesson exploration + context-aware leave valuation) rather than dogmatically "forbidding" them.
   - State evaluation conditions transparently when they materially affect interpretation (e.g., whether an opponent uses an endgame solver, bundled changes, GPU vs. CPU timings), without belaboring standard test-set boilerplate ("pre-registered", "held-out", "strictly disjoint") in headline prose—proper test hygiene is assumed and belongs in brief notes only when needed.

---

## Visual, Layout & Verification Checklist

- **Design system:** Keep the calm editorial white aesthetic (`styles.css`: serif reading column at `660px`, sans-serif UI/diagrams/captions, sticky left TOC that auto-hides over `.wide-figure`, Tufte right-margin sidenotes).
- **Diagrams:** Let inline SVGs carry structural complexity while offloading exact tensor shapes/dims to click-inspectors and sidenotes. Double-check illustrative game examples for consistency (e.g., non-bingo racks when showing a 4-letter play, exact unseen tile counts, accurate cross-check letters).
- **Sidenote placement:** Anchor sidenotes high enough in paragraphs preceding a `.wide-figure` so floated right-margin notes never collide vertically with the figure below them.
- **Browser visual check (required after edits):** Serve locally (`python3 -m http.server 8765 --directory writeup`) and inspect in a real browser at `1440px` (plus `1100px`/`390px` for major layout changes) verifying **0 SVG text overflows/overlaps**, **0 sidenote-to-sidenote or sidenote-to-figure collisions**, clean `.left-toc` auto-hide, and **0 console errors**.
- **Opus accuracy & anti-bloat spot-check (required on new sections):** Run `claude -p --model opus --no-session-persistence --tools= -- "..."` piping the drafted HTML alongside ground-truth source/notes (`runs/index.jsonl`, `zeroberry/models/`, `notes/`) to catch factual slips, confounders, and prose bloat.
