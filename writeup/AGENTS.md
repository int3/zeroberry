# ZeroBerry Write-Up — Writing & Design Guidelines (`writeup/AGENTS.md`)

Read [BRIEF.md](BRIEF.md) and [OUTLINE.md](OUTLINE.md) before drafting or editing sections. Stay strictly inside `writeup/` (treat `zeroberry/`, `notes/`, and `runs/` as read-only ground truth; never edit `web/`, `csrc/`, `scripts/`, or root files). Never use Hasbro's "Scrabble" trademark in titles, headings, or branding.

---

## Editorial Voice & Patterns (Jez's Preferences)

1. **Teach transferable ideas, not a lab notebook.**
   This is a technical essay for smart Hacker News engineers who want RL and systems concepts they can apply to their own work—not a chronological changelog of every training run.
   - **Never include internal run IDs, checkpoint codenames (`Q8-S`, `AS7-M`, `AS11-10L`), self-play generation numbers (`Gen 7`, `Gen 8`, `Gen 9–11`), or internal sprint labels (`Rung 5`, `Rung 6`, `Rung 7`)**—neither in the main prose nor in sidenotes. Organize by transferable *ideas* ("dense spatial supervision", "deepening rollouts from 2 to 4 plies", "adding GPU search and rack belief"), not by internal project chronology.
   - **Keep sidenotes brief (2–4 sentences max).** Use them for prior-work credits, honest evaluation caveats (held-out vs. validation, bundled changes, hardware conditions), and the handful of numbers that substantiate a claim—never as a dumping ground for hyperparameter logs or methodological trivia.

2. **Zero filler or prestige buzzwords.**
   Cut phrases that sound smart without carrying information (*"structural choices"*, *"outsized leverage"*, *"vaulted"*, *"broke wide open"*, *"striking"*). State the concrete mechanism in plain English instead (*"doesn't waste capacity approximating simple addition"*, *"let additional capacity pay off"*).

3. **Plain English over ML/domain shorthand in the main column.**
   Target a smart Hacker News software/systems engineer, not a crossword-bot or RL specialist.
   - Replace ML shorthand with what the component actually does: **"global state token"** (not `[CLS]`), **"the same 2-layer MLP scores all ~500 moves in parallel"** (not *"shared MLP"*), **"looks up the Transformer's output vectors"** (not *"cached square embeddings"*), **"layers initialized as pass-throughs"** (not *"zero-initialized depth extension"*).
   - Define domain terms (`leave`, `bingo`, `cross-checks`, `after-state`) cleanly on first use.

4. **Citations and supporting stats belong in brief sidenotes, not inline prose.**
   - Credit prior work and inspirations generously (KataGo, AlphaZero, Maven/Macondo, Sutton & Barto / TD-Gammon), **always in sidenotes** rather than inline links or parentheticals.
   - Cut inline parentheticals aggressively. If a detail matters to the average reader, weave it into a clean sentence; otherwise tuck only the essential CIs, `σ` values, or evaluation caveats into a short right-margin sidenote.

5. **Don't plant rabbit holes.**
   Avoid mentioning side anomalies or unexplained counts (*"collapsed to 47.7% from winner's curse"*, *"failed three separate times"*) unless you actually explain them. Every detail in the main column should advance the story rather than raise distracting questions.

6. **Define metrics once and stick to one metric per point.**
   - Define **win rate** (`%` of games won, ties = ½ win, `50%` = dead even) and **point margin** (average final score difference) clearly up front.
   - Use **win rate (`%`)** as the primary metric in prose and progression charts. Only bring in **point margin** when it directly illuminates the mechanism (e.g., defensive score reduction or winning blowouts while losing close games).
   - Never mix `%`, `pts`, `std dev`, and `σ` in the same main-column sentence. Keep `σ` values inside sidenotes and always label which metric they refer to.

7. **Write from a builder's point of view (observation → hypothesis → confirmation).**
   Pull the reader into our thought process rather than dropping detached conclusions from above. Use framing like *"We suspected the bottleneck was... Indeed, switching to post-move after-states..."* to connect an initial observation, an idea, and the confirming experiment—avoid detached assertions like *"The likely reason is..."* or *"Our best explanation is..."* that leave the reader wondering what evidence they missed.

8. **Explicit logic, honest epistemology, and fair framing of prior work.**
   - Spell out logical bridges explicitly (e.g., *why* feeding MAGPIE's cross-checks saves the Transformer from memorizing a dictionary).
   - Avoid tautologies (don't "explain" leading on margin with a lower win rate by saying *"won fewer games per point of margin"*—explain the actual play behavior, like winning blowouts while dropping close games).
   - Be fair to classic engines: leave tables (`KLV2`) are **precomputed static leave tables** learned from millions of simulated games, not "hand-crafted"; ZeroBerry **avoids** them (for Bitter Lesson exploration + context-aware leave valuation) rather than dogmatically "forbidding" them.
   - State evaluation conditions transparently (e.g., whether an opponent uses an endgame solver, held-out vs. validation split, bundled changes, GPU vs. CPU timings).

---

## Visual, Layout & Verification Checklist

- **Design system:** Keep the calm editorial white aesthetic (`styles.css`: serif reading column at `660px`, sans-serif UI/diagrams/captions, sticky left TOC that auto-hides over `.wide-figure`, Tufte right-margin sidenotes).
- **Diagrams:** Let inline SVGs carry structural complexity while offloading exact tensor shapes/dims to click-inspectors and sidenotes. Double-check illustrative game examples for consistency (e.g., non-bingo racks when showing a 4-letter play, exact unseen tile counts, accurate cross-check letters).
- **Sidenote placement:** Anchor sidenotes high enough in paragraphs preceding a `.wide-figure` so floated right-margin notes never collide vertically with the figure below them.
- **Browser visual check (required after edits):** Serve locally (`python3 -m http.server 8765 --directory writeup`) and inspect in a real browser at `1440px` (plus `1100px`/`390px` for major layout changes) verifying **0 SVG text overflows/overlaps**, **0 sidenote-to-sidenote or sidenote-to-figure collisions**, clean `.left-toc` auto-hide, and **0 console errors**.
- **Opus accuracy & anti-bloat spot-check (required on new sections):** Run `claude -p --model opus --no-session-persistence --tools= -- "..."` piping the drafted HTML alongside ground-truth source/notes (`runs/index.jsonl`, `zeroberry/models/`, `notes/`) to catch factual slips, confounders, and prose bloat.
