# ZeroBerry Technical Write-Up — Proposed Outline

*Target audience:* Smart Hacker News systems/ML readers (familiar with Transformers, RL, and search, not crossword-bot internals).  
*Editorial discipline:* Intuition before notation, short paragraphs (2–4 sentences), visual diagrams carrying structural weight, exact dims/ablations tucked into margin sidenotes.

---

## Proposed 6-Section Arc

1. **Hook & Headline Result** *(To draft)*  
   Introduce ZeroBerry—a strictly zero-prior crossword board game AI trained purely from self-play with no human games or precomputed static leave tables. With no midgame search plus a rules-only empty-bag endgame solver, a compact single `6.28M` two-stage pair (top-24 reranking) beats `9.6M` `macondo-tf` (`51.6% ± 0.9%` over 8,000 held-out test games; `52.0%` ensemble; `53.3%` ensemble on validation after deepening the teacher to 4 plies). Adding GPU search, exact pre-endgame solvers, and a learned zero-prior opponent-rack belief model beats uncapped `BestBot` on validation (`52.4%`) and edges ahead of truly uncapped `Macondo v1.0.2 bestbot-infer` (`50.9% ± 1.2%` directional WR, `+2.1 ± 2.1` pts over 4,096 held-out test games; `7.8×` faster median latency, 8×H100 GPUs under load vs. single-threaded CPU)—plus a link to play it in the browser.

2. **Why Crossword Board Games Are Weirdly Hard for Neural Nets** *(To draft)*  
   Explain the three properties that break off-the-shelf game-playing recipes—500+ legal moves per turn, hidden information (unseen bag and opponent rack), and sharp lexical geometry—and contrast that with how classic bots rely on precomputed static leave tables and Monte Carlo simulation.

3. **Two-Stage Architecture: `ZeroBerry-Q` + `ZeroBerry-AS`** *(Drafted in Milestone 1 — `writeup/index.html`)*  
   Centerpiece interactive Model Diagram and concise walkthrough: 253 zero-prior rule tokens, the encode-once `1.78M` `ZeroBerry-Q` proposal scorer (with scoreboard residual skip and train-time spatial heatmaps), and the `4.50M` `ZeroBerry-AS` post-move after-state verifier that sees exact newly opened cross-checks for the top 12 moves.

4. **The Self-Play Ladder: From Greedy's 33% to Beating `macondo-tf`** *(Drafted in `writeup/index.html`)*  
   Tell the rung-by-rung climb around five transferable RL ideas rather than a lab log: dense spatial auxiliary supervision (breaking the noisy-outcome plateau), Common-Random-Numbers multi-move distillation (canceling tile-draw variance), post-move after-states & the `AS → Q` flywheel (why pre-move capacity saturates), real-outcome calibration + empty-bag solving (fixing margin-vs-win conversion), and the teacher-horizon ceiling (why scaling a student past a 2-ply teacher goes flat until you deepen the teacher to 4 plies + exact pre-endgames and add playable cross-sets). Include a focused visual explaining how CRN cuts rollout variance.

5. **Equal-Compute Benchmarks, Pure-Rules Search & Opponent Rack Belief** *(To draft)*  
   Present a clean win-rate vs. latency Pareto frontier comparing ZeroBerry's modes (single-pass Q, zero-search AS + exact `bag == 0`, GPU search + exact `bag == 0/1/2` solvers, and learned zero-prior `ZeroBerry-Belief` opponent-rack inference) against HastyBot, `macondo-tf`, uncapped `BestBot`, and truly uncapped `bestbot-infer`—with honest hardware accounting.

6. **What the Network Learned (Interpretability & Concept Emergence)** *(To draft)*  
   Show visual evidence of strategy emerging from zero priors: linear probes showing classic leave equity emerging spontaneously (`R² = 0.84` vs. Macondo's precomputed static leave table in Rung 2 `2026-12-10-r2-01-spatial-aux` without ever seeing it), pre-move spatial threat heatmaps, and concrete board examples where `ZeroBerry-AS` catches subtle defensive hooks that `ZeroBerry-Q` misses.

---

## Open Calibration Questions for Review

- **CRN visual in Section 4:** Opus seconded giving Common Random Numbers (scoring all candidate moves against the *same* sampled opponent racks) its own compact diagram—should we include that as Figure 2 alongside the progression curve?
- **Playable demo link:** Once the `web/` demo lands, should Section 1 open with a clean "Play ZeroBerry in your browser" button above the fold, or link at the end of the intro?
- **Interpretability visuals in Section 6:** Would you like real board-state heatmap renders exported from the frozen Rung 5 checkpoints (e.g., an iconic defensive hook where `ZeroBerry-Q` and `ZeroBerry-AS` disagree)?
