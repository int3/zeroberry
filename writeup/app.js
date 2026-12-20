/* ZeroBerry Write-Up Interactivity
 * 1. Sticky left TOC active-section tracking (IntersectionObserver + scroll fallback)
 * 2. Wide-figure TOC collision hide (gracefully fades .left-toc when overlapping any .wide-figure)
 * 3. Model Diagram click/keyboard inspection (highlights connected edges & updates inspector strip)
 * 4. Mobile/tablet inline sidenote toggles
 */

(function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // 1. Sticky Left TOC Active Tracking
  // ---------------------------------------------------------------------------
  const tocLinks = Array.from(document.querySelectorAll(".left-toc a[href^='#']"));
  const sectionIds = tocLinks
    .map((a) => a.getAttribute("href").slice(1))
    .filter(Boolean);
  const headings = sectionIds
    .map((id) => document.getElementById(id))
    .filter(Boolean);

  function setActiveToc(id) {
    tocLinks.forEach((a) => {
      const match = a.getAttribute("href") === "#" + id;
      a.classList.toggle("is-active", match);
      if (match) {
        a.setAttribute("aria-current", "location");
      } else {
        a.removeAttribute("aria-current");
      }
    });
  }

  if (headings.length > 0) {
    const updateActiveHeading = () => {
      const scrollTop = window.scrollY;
      const offset = 130;
      let current = headings[0].id;
      for (const el of headings) {
        const top = el.getBoundingClientRect().top + scrollTop;
        if (top <= scrollTop + offset) {
          current = el.id;
        }
      }
      setActiveToc(current);
    };

    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver(
        () => updateActiveHeading(),
        { rootMargin: "-15% 0px -70% 0px", threshold: [0, 1] }
      );
      headings.forEach((h) => io.observe(h));
    }
    window.addEventListener("scroll", updateActiveHeading, { passive: true });
    updateActiveHeading();
  }

  // ---------------------------------------------------------------------------
  // 2. Wide-Figure TOC Collision Hide
  // ---------------------------------------------------------------------------
  const tocEl = document.querySelector(".left-toc");
  const wideFigures = Array.from(document.querySelectorAll(".wide-figure"));

  function checkTocCollision() {
    if (!tocEl || wideFigures.length === 0) return;
    const style = window.getComputedStyle(tocEl);
    if (style.display === "none") return;

    const tocRect = tocEl.getBoundingClientRect();
    const padX = 16;
    const padY = 20;
    let overlaps = false;

    for (const fig of wideFigures) {
      const figRect = fig.getBoundingClientRect();
      const verticalOverlap =
        figRect.top < tocRect.bottom + padY && figRect.bottom > tocRect.top - padY;
      const horizontalOverlap = figRect.left < tocRect.right + padX;
      if (verticalOverlap && horizontalOverlap) {
        overlaps = true;
        break;
      }
    }
    tocEl.classList.toggle("toc-hidden", overlaps);
  }

  window.addEventListener("scroll", checkTocCollision, { passive: true });
  window.addEventListener("resize", checkTocCollision, { passive: true });
  checkTocCollision();

  // ---------------------------------------------------------------------------
  // 3. Interactive Model Diagram Inspector
  // ---------------------------------------------------------------------------
  const svg = document.getElementById("model-diagram");
  const inspectorBadge = document.getElementById("inspector-badge");
  const inspectorText = document.getElementById("inspector-text");
  const inspectorReset = document.getElementById("inspector-reset");

  const DEFAULT_INSPECTOR = {
    badge: "Interactive Diagram",
    tone: "tone-neutral",
    html:
      "Click any block above to trace its dataflow and inspect exact tensor shapes and parameter counts.",
  };

  // Verified against zeroberry/models/qnet.py, afterstate.py, and frozen Rung 5 champions.
  const NODE_SPECS = {
    "node-cls": {
      badge: "Token 0 · Global State",
      tone: "tone-neutral",
      edges: ["edge-input-q"],
      neighbors: ["node-q-trunk"],
      html:
        "<code>[B, 1, d]</code> — BERT/ViT-style <code>[CLS]</code> summary token (<code>cls_base</code> + <code>Linear(10 &rarr; d)</code>) over public scalars: my/opp scores, lead, bag size, <code>bag==0</code>, <code>bag&ge;7</code>, rack sizes, consecutive passes, turn&nbsp;#.",
    },
    "node-board": {
      badge: "Tokens 1..225 · Board",
      tone: "tone-cobalt",
      edges: ["edge-input-q"],
      neighbors: ["node-q-trunk"],
      html:
        "<code>[B, 225, d]</code> — tile emb (27) + static bonus emb (5) + row/col/2D pos embs + <code>Linear(62 &rarr; d)</code>: blank &amp; occupied flags (2), H/V anchors (2), cross-scores (2), H/V cross-check bitmasks (54) &amp; popcounts (2).",
    },
    "node-tiles": {
      badge: "Tokens 226..252 · Tiles",
      tone: "tone-amber",
      edges: ["edge-input-q"],
      neighbors: ["node-q-trunk"],
      html:
        "<code>[B, 27, d]</code> for <code>?</code> + <code>A&ndash;Z</code> — learned tile token + <code>Linear(7 &rarr; d)</code>: rack count/7, <code>rack&gt;0</code>, <code>rack&ge;2</code>, unseen/init, unseen/12, tile points/10, initial tile count/12.",
    },
    "node-q-trunk": {
      badge: "Stage 1 · Trunk",
      tone: "tone-cobalt",
      edges: ["edge-input-q", "edge-trunk-aux", "edge-trunk-qhead"],
      neighbors: ["node-cls", "node-board", "node-tiles", "node-spatial-aux", "node-q-head"],
      html:
        "<code>ZeroBerryQNet</code> Pre-LN Transformer (<code>4L, d=192, 6 heads, d_ff=576</code>; <strong>1,784,809</strong> total params). Runs <strong>once</strong> per board on all 253 tokens, outputting contextual vectors for the global state, 225 squares, and 27 tile types.",
    },
    "node-spatial-aux": {
      badge: "Train-Time Aux",
      tone: "tone-amber",
      edges: ["edge-trunk-aux"],
      neighbors: ["node-q-trunk"],
      html:
        "<code>Linear(192 &rarr; 4)</code> on the 225 square tokens predicting <code>[my_placed, opp_reply, my_placed|win, opp_reply|opp_win]</code> via masked BCE. Dense board supervision; zero inference cost.",
    },
    "node-q-head": {
      badge: "Stage 1 · Q-Head",
      tone: "tone-cobalt",
      edges: ["edge-trunk-qhead", "edge-qhead-qout"],
      neighbors: ["node-q-trunk", "node-q-out"],
      html:
        "Same 2-layer MLP (<code>d=256</code>) scores all ~500 moves in parallel: looks up placed-square vectors (<code>2&times;64</code> mean/max with letter&times;square binding, <code>d=32</code>) + <code>leave_static</code> (<code>128</code>) + contextual leave from the 27 tile vectors (<code>32</code>) + 9 rule scalars, added to the global state vector.",
    },
    "node-q-out": {
      badge: "Stage 1 · Outputs",
      tone: "tone-cobalt",
      edges: ["edge-qhead-qout", "edge-topk-funnel", "edge-fast-bypass"],
      neighbors: ["node-q-head", "node-afterstate", "node-decision"],
      html:
        "Per-move <code>wdl_logits [T, 3]</code> and <code>spread_pred [T]</code> with residual skip <code>(lead + score)/100 + &Delta;</code>, plus train-only <code>opp_reply_score [T]</code> aux head. Single-stream end-to-end: <code>6.8 ms</code> p50 (1&times;H100, 32 concurrent games).",
    },
    "node-afterstate": {
      badge: "Stage 2 · After-States",
      tone: "tone-emerald",
      edges: ["edge-topk-funnel", "edge-as-trunk"],
      neighbors: ["node-q-out", "node-as-trunk"],
      html:
        "MAGPIE applies the top <code>K = 12</code> moves in C before any tile draw: <code>12 &times; 253</code> post-move tokens with <code>19</code> post-move scalars, <code>63</code> square features (adding <code>newly_placed</code> + exact new cross-checks), and <code>27</code> retained-leave/unseen tokens.",
    },
    "node-as-trunk": {
      badge: "Stage 2 · AS Trunk",
      tone: "tone-emerald",
      edges: ["edge-as-trunk", "edge-as-out"],
      neighbors: ["node-afterstate", "node-as-out"],
      html:
        "<code>ZeroBerryASNet</code> Pre-LN Transformer (<code>6L, d=256, 8 heads, d_ff=768</code>; <strong>4,501,893</strong> params). Readout pools <code>[global, leave_pool, newly_placed_pool]</code> into a <code>768 &rarr; 384 &rarr; 384</code> 2-layer MLP.",
    },
    "node-as-out": {
      badge: "Stage 2 · Outputs",
      tone: "tone-emerald",
      edges: ["edge-as-out", "edge-as-decision"],
      neighbors: ["node-as-trunk", "node-decision"],
      html:
        "Per-candidate <code>WP = P(win) + &frac12;P(draw)</code> and residual final spread <code>lead_after/100 + V_res</code> (plus train-only opponent reply aux). Zero-search mode + exact <code>bag==0</code> solver: <code>14.4 ms</code> p50 end-to-end (1&times;H100, 32 concurrent games).",
    },
    "node-decision": {
      badge: "Move Selection",
      tone: "tone-emerald",
      edges: ["edge-as-decision", "edge-fast-bypass", "edge-decision-next"],
      neighbors: ["node-as-out", "node-q-out", "node-next"],
      html:
        "Picks highest expected win probability <code>WP</code> (with smooth spread tie-breaking in blowouts where <code>|2&middot;WP &minus; 1| &gt; 0.94</code>). In matched zero-endgame-solver play, our final three-model 10-layer ensemble scores <code>51.7% &plusmn; 0.8%</code> vs. <code>macondo-tf</code> over 8,000 test games.",
    },
    "node-next": {
      badge: "Full Engine",
      tone: "tone-neutral",
      edges: ["edge-decision-next"],
      neighbors: ["node-decision"],
      html:
        "In the full engine, these networks power GPU lookahead search, exact solvers for the last 0/1/2 tiles in the bag, and a learned zero-prior rack-belief model — beating uncapped <code>bestbot-infer</code> (<code>51.6% &plusmn; 0.8%</code> over 8,192 pre-registered held-out games).",
    },
  };

  let activeNodeId = null;

  function renderInspector(spec, showReset) {
    if (!inspectorBadge || !inspectorText) return;
    inspectorBadge.textContent = spec.badge;
    inspectorBadge.className = "inspector-badge " + spec.tone;
    inspectorText.innerHTML = spec.html;
    if (inspectorReset) {
      inspectorReset.hidden = !showReset;
    }
  }

  function applySelection(nodeId) {
    if (!svg) return;
    activeNodeId = nodeId;
    const nodes = svg.querySelectorAll(".diag-node");
    const edges = svg.querySelectorAll(".diag-edge");

    nodes.forEach((n) => n.classList.remove("is-selected", "is-connected"));
    edges.forEach((e) => e.classList.remove("is-connected"));

    if (!nodeId || !NODE_SPECS[nodeId]) {
      svg.classList.remove("has-selection");
      renderInspector(DEFAULT_INSPECTOR, false);
      return;
    }

    const spec = NODE_SPECS[nodeId];
    svg.classList.add("has-selection");

    const selectedEl = svg.querySelector("#" + nodeId);
    if (selectedEl) selectedEl.classList.add("is-selected");

    (spec.neighbors || []).forEach((nid) => {
      const el = svg.querySelector("#" + nid);
      if (el) el.classList.add("is-connected");
    });

    (spec.edges || []).forEach((eid) => {
      const el = svg.querySelector("#" + eid);
      if (el) el.classList.add("is-connected");
    });

    renderInspector(spec, true);
  }

  if (svg) {
    const nodes = svg.querySelectorAll(".diag-node");
    nodes.forEach((node) => {
      node.setAttribute("tabindex", "0");
      node.setAttribute("role", "button");

      node.addEventListener("click", (e) => {
        e.stopPropagation();
        const id = node.id;
        applySelection(activeNodeId === id ? null : id);
      });

      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          const id = node.id;
          applySelection(activeNodeId === id ? null : id);
        }
      });
    });

    svg.addEventListener("click", () => {
      if (activeNodeId) applySelection(null);
    });
  }

  if (inspectorReset) {
    inspectorReset.addEventListener("click", () => applySelection(null));
  }

  // ---------------------------------------------------------------------------
  // 4. Inline Sidenote Toggles on Narrow Screens (< 1240px)
  // ---------------------------------------------------------------------------
  const sidenoteBtns = Array.from(document.querySelectorAll(".sidenote-ref"));
  sidenoteBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.getAttribute("aria-controls");
      const note = targetId ? document.getElementById(targetId) : null;
      if (!note) return;
      const expanded = note.classList.toggle("is-open");
      btn.setAttribute("aria-expanded", String(expanded));
    });
  });
})();
