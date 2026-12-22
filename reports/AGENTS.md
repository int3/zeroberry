# Zeroberry Technical Reports — Writing, Design & Publishing Guide (`reports/AGENTS.md`)

`reports/` holds **human-facing technical reports** published to `https://zeroberry.jezng.com/reports/`.
In contrast, `notes/` holds **internal, agent-facing** deep dives, ablation tables, and rung logs storing full technical context. Treat `zeroberry/`, `notes/`, and `runs/` as read-only ground truth when drafting a report—never edit engine/training/web code while authoring a report unless Jez explicitly asks.

Never use Hasbro's "Scrabble" trademark in titles, headings, or branding (a brief parenthetical like `(such as Scrabble)` in body prose is fine only if Jez approves). Always spell the project **`Zeroberry`** (never `ZeroBerry`) and Macondo's strongest opponent **`BestBot + infer`** (never `bestbot-infer`).

---

## Audience, Goal & Framing

- **Target audience:** Smart Hacker News engineers and ML/RL/systems practitioners (not crossword-bot specialists).
- **Broader goal:** Demonstrate deep, transferable engineering and modeling intuition—the kind of clear technical thinking that supports Jez's goal of moving into a role working more closely with models.
- **Framing: Teach transferable ideas, not a lab notebook.**
  Organize each report around transferable concepts (architecture, RL/ML dynamics, profiling & systems tradeoffs) rather than internal project chronology.
  - **Never include internal run IDs, checkpoint codenames (`Q8-S`, `AS7-M`, `AS11-10L`, `R8-Champ-Z4a`), self-play generation numbers (`Gen 7`, `Gen 11`), or internal sprint labels (`Rung 5`, `Rung 7`, `Rung 8`)**—neither in prose nor in sidenotes.
  - **Keep sidenotes brief (2–4 sentences max).** Use them for prior-work credits, honest evaluation caveats (endgame solver on/off, bundled changes, hardware conditions), and the handful of numbers that substantiate a claim—never as a dumping ground for hyperparameter logs or methodological trivia.

---

## Editorial Voice & Patterns (Jez's Preferences)

1. **Understated builder tone: zero filler, zero pseudo-jargon, zero eval boilerplate.**
   - Keep an understated, personal voice—never marketing hype or throat-clearing phrases (*"structural choices"*, *"outsized leverage"*, *"climbing from a simple score-maximizing baseline..."*).
   - **Trust the reader's intelligence:** Don't define obvious terms (win rate, point margin), don't defend against objections nobody raised, and skip standard test-set boilerplate (*"pre-registered"*, *"held-out"*, *"strictly disjoint"*) in headline prose. Only surface eval conditions when they materially change interpretation (e.g., endgame solver on/off, bundled changes, hardware speed caveats).
   - **Cut uninterpretable micro-details:** If a detail can't be interpreted without extra scaffolding we aren't showing, leave it out.
   - **Never invent pseudo-jargon, and earn every real ML/systems term.** Avoid casual shorthand that masquerades as technical terminology (*"action-space squeeze"*, *"rule scalars"*, *"controlled depth check"*). Introduce canonical ML/RL/systems concepts *at the exact point where the problem demands them*—never dump upfront buzzword lists or tangential analogies to methods we didn't actually use.

2. **Plain English paired with canonical terminology.**
   - Explain mechanics in plain English rather than shorthand: **"global state token"** (not `[CLS]`), **"the same 2-layer MLP scores all ~500 moves in parallel"** (not *"shared MLP"*), **"layers initialized as pass-throughs"** (not *"zero-initialized depth extension"*).
   - When a mechanism corresponds to a canonical concept, name it cleanly and explain the *why* so readers (and interview conversations) see how it transfers beyond board games.
   - Define domain terms (`leave`, `bingo`, `cross-checks`, `after-state`) cleanly on first use.

3. **Citations and supporting stats belong in brief sidenotes, not inline prose.**
   - Credit prior work and inspirations generously, **always in sidenotes** rather than inline links or parentheticals.
   - Cut inline parentheticals aggressively. If a detail matters to the average reader, weave it into a clean sentence; otherwise tuck only the essential CIs, `σ` values, or evaluation caveats into a short right-margin sidenote.

4. **Don't plant rabbit holes.**
   - Avoid mentioning side anomalies or unexplained counts unless you actually explain them. Every detail in the main column should advance the story rather than raise distracting questions.

5. **Stick to one metric per point.**
   - Keep headline comparisons focused on one primary metric per claim (e.g., win rate `%` for strength, or wall-clock latency `s`/`ms` for speed). Never cram `%`, `pts`, `std dev`, and `σ` into the same main-column sentence; keep `σ` values inside sidenotes and always label which metric they refer to.

6. **Strict dependency order & builder's POV.**
   - **Dependency order:** Introduce foundational concepts *before* using them, and anchor sidenotes *after* introducing the concept they substantiate.
   - **Action → limitation → fix:** Say what we do first, why it's limited, and how the next piece fixes it.
   - **Observation → hypothesis → confirmation:** Separate a priori hypotheses from proof. Frame diagnoses as hypotheses until the confirming experiment lands.
   - **Don't add "for honesty" disclaimers** about things the reader didn't ask for; include caveats only when they materially affect the takeaway.

7. **Explicit logic, honest epistemology, and fair framing of prior work.**
   - Spell out logical bridges explicitly, avoid tautologies, and be fair to classic engines (e.g., static leave tables like `KLV2` are precomputed from millions of simulated games, not "hand-crafted").
   - State hardware/eval asymmetries transparently when they materially affect interpretation (e.g., GPU cluster vs. consumer Apple Silicon vs. CPU threads).

---

## Directory Layout, Draft Workflow & Publishing

`reports/` is an **Astro** static site (`base: "/reports"`, `site: "https://zeroberry.jezng.com"`) that owns SEO/Open Graph/Twitter Card metadata, canonical URLs, JSON-LD structured data, hashed CSS/JS bundling, RSS (`/reports/feed.xml`), and sitemap (`/reports/sitemap-index.xml`).

```text
reports/
├── AGENTS.md                   # This file (shared across all reports)
├── astro.config.mjs            # Astro config (site, base: "/reports", @astrojs/sitemap)
├── package.json                # astro, @astrojs/sitemap, @astrojs/rss
├── public/                     # Static assets copied verbatim to /reports/
│   ├── zeroberry-logo.svg      # Light-mode-locked berry logo
│   ├── apple-touch-icon.png    # 180×180 iOS home-screen icon
│   ├── og-reports.png          # 1200×630 social preview card for /reports/
│   └── <published-slug>/       # Published report images & 1200×630 og-card.png
├── drafts/                     # Internal notes & unpublished assets (never copied to dist/)
│   └── <slug>/                 # BRIEF.md, OUTLINE.md, pre-publish og-card.png
└── src/
    ├── data/reports.ts         # Single source of truth: metadata, TOC, and `published` flag
    ├── components/             # SEOHead.astro, SiteNav.astro, GoatCounter.astro
    ├── layouts/ReportLayout.astro
    ├── styles/report.css       # Editorial design system (auto-hashed by Astro/Vite)
    ├── scripts/                # report-ui.ts (TOC, collision hide, sidenotes), optional diagram scripts
    ├── content/<slug>.html     # Report body HTML (<section>...</section>), imported via ?raw
    └── pages/
        ├── index.astro         # /reports/ index (published only in prod; badged drafts in dev)
        ├── [slug]/index.astro  # Gated by getStaticPaths(): omits published: false in prod build
        └── feed.xml.ts         # /reports/feed.xml RSS (published reports only)
```

### Drafting without publishing
- **To start a new draft report:**
  1. Put planning docs (`BRIEF.md`, `OUTLINE.md`) and any pre-publish assets (like `og-card.png`) in `reports/drafts/<slug>/` (never in `public/` until ready to publish).
  2. Author the body sections in `reports/src/content/<slug>.html`, register it in `reports/src/data/reports.ts` with `published: false`, and wire the `?raw` import in `reports/src/pages/[slug]/index.astro`.
- **Commit freely to `master`:** GitHub Actions runs `npx astro build --outDir ../web/app/dist/reports`. In production builds (`import.meta.env.DEV === false`), `getStaticPaths()`, `/reports/`, `sitemap-0.xml`, and `feed.xml` physically exclude every report with `published: false`.
- **Preview locally (including drafts):**
  ```bash
  cd reports && npm run dev
  ```
  Then open `http://localhost:8765/reports/` (shows published reports plus `DRAFT`-badged unpublished reports) or `http://localhost:8765/reports/<slug>/`.
- **To publish a finished report:**
  1. Move its `1200×630` PNG social card (and any images) into `reports/public/<slug>/` and point `ogImage` in `reports/src/data/reports.ts` to `/reports/<slug>/og-card.png`.
  2. Set `published: true` (and remove any `Draft` kicker/footer label) in `reports/src/data/reports.ts`.
  3. Run `cd reports && npm run check && npm run build`, verify in Chrome via `npm run preview`, commit, and push to `master`.

---

## Visual, Layout & Verification Checklist

- **Design system:** Use `src/styles/report.css` via `ReportLayout.astro` (calm editorial white, `660px` Newsreader serif prose column, Inter/JetBrains Mono UI/diagrams/captions, sticky left TOC that auto-hides over `.wide-figure`, Tufte right-margin sidenotes, KaTeX `0.16.11` for math). Astro automatically content-hashes CSS and JS bundles.
- **Social cards & SEO:** Every published report must have a crisp `1200×630` PNG `og-card.png` in `public/<slug>/` and a concise 140–160 char `description` in `src/data/reports.ts`. `SEOHead.astro` automatically emits canonical, Open Graph, Twitter `summary_large_image`, JSON-LD `TechArticle`, and RSS discovery links.
- **Diagrams:** Give every wide inline SVG `class="model-diagram-svg"` (which applies `Inter` sans-serif and `min-width: 720px` inside `.diagram-scroll` so mobile users can pan cleanly instead of shrinking text to unreadable sizes). Offload dense specs to click-inspectors or sidenotes, and verify real-data charts directly against eval/probe outputs.
- **Analytics:** `GoatCounter.astro` is included automatically by `ReportLayout.astro` and `index.astro` (`jezng.goatcounter.com` with `window.goatcounter.path = (p) => location.host + p`).
- **Sidenote placement:** Keep `sn-1..sn-N` strictly sequential and anchor sidenotes high enough in paragraphs preceding a `.wide-figure` so floated right-margin notes never collide vertically with the figure below.
- **Browser visual check (required before publishing):** Inspect the built preview (`npm run preview`) in a real browser at **`1440×900`**, **`1100×900`**, and **`390×844`** verifying **0 SVG text overlaps/clips**, **0 sidenote collisions**, **0 KaTeX errors/overflow**, **0 horizontal page overflow**, clean `.left-toc` auto-hide, valid `og:*`/`twitter:*` meta tags, and **0 console/network errors**.
- **Opus accuracy & anti-bloat spot-check (required before publishing):** Extract the report's text/math/labels and run `claude -p --model opus --effort high --no-session-persistence --tools= "..."` alongside ground-truth logs (`runs/index.jsonl`, `notes/`, code) to catch factual slips, confounders, stale terms, and prose bloat.
