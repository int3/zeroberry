# Zeroberry Write-Up — RL Concepts Outline

**Scope & Positioning:** Focus on the model architecture and the highest-leverage reinforcement learning / ML concepts behind **Zeroberry**—how a zero-prior engine climbed from a 33% greedy baseline to beating Macondo's `bestbot-infer`, and then compressed its test-time compute ~4.5× without losing strength. Low-level systems/infra engineering (C/pthread MAGPIE wrapper, CSR ragged batching, multi-GPU orchestration) is intentionally deferred to a separate post.

**Workflow:** Draft and refine one section at a time, confirming clear intuition (and interview-ready mastery of every mechanism) before moving on.

---

## 1. Introduction *(Drafted)*
- **Hook:** AlphaZero-style AI for crossword board games (such as Scrabble), built as an RL learning exercise with a team of coding and research agents—trained from scratch with no precomputed tile-leave tables or hand-crafted heuristics to beat Macondo's `bestbot-infer`.
- **Why this game is a revealing RL testbed:** Combines three hard properties at once—large combinatorial action spaces (~300–1,000+ legal moves/turn), heavy environmental stochasticity (blind tile draws), and hidden information (the opponent's rack).
- **Roadmap & scope:** Covers the two-stage neural architecture and the highest-leverage RL ideas; defers the C/GPU systems stack and concept-emergence probes to future posts.

---

## 2. Action-Space Factorization & After-States
- **Core RL/ML concepts:**
  - **Two-stage retrieve-and-rerank for large action spaces:** Encode-once bi-encoder (`Zeroberry-Q`, `1.78M`) scores all ~500 legal moves in a single board pass; cross-encoder (`Zeroberry-AS`) inspects only the top-`K` resulting boards.
  - **After-state value functions (Sutton & Barto §6.8 / TD-Gammon):** Evaluating the deterministic post-move board *before* the random tile draw separates action effects from chance outcomes.
  - **Rule-derived legality features & inductive biases:** Feeding exact board cross-checks and a scoreboard residual skip so the Transformer spends capacity on positional judgment rather than memorizing a dictionary or simple arithmetic.
- **Visuals:** Interactive Figure 1 (Two-stage architecture diagram) + Figure 2 (Win-conditioned opponent threat map).
- **Interview checkpoint:** Why a single pass over 500 moves beats 500 full board passes; why after-states reduce variance vs. standard `Q(s, a)` or `V(s)` in stochastic MDPs; permutation invariance over unordered move lists.

---

## 3. Breaking the Variance Wall: Dense Auxiliary Supervision & Common Random Numbers (CRN)
- **Core RL/ML concepts:**
  - **Why outcome-only RL stalls (~48% vs. HastyBot):** One scalar win/loss at the end of ~24 turns is drowned out by tile-draw variance (high-variance Monte Carlo credit assignment).
  - **Dense auxiliary supervision (representation shaping):** Predicting a win-conditioned per-square opponent threat map gives dense spatial gradients every turn without leaking domain heuristics (discarded at inference time).
  - **Common Random Numbers (CRN) variance reduction:** Evaluating multiple candidate moves under the *exact same* sampled opponent racks and future tile draws cancels environmental luck in the differences `Q(s, a_i) - Q(s, a_j)`.
  - **Modern RL connection:** Directly analogous to **group-relative advantage estimation (GRPO / RLOO)** in LLM post-training—comparing actions within a shared context/rollout group so gradients track action quality instead of noise.
- **Visuals:** Figure 3 (Held-out progression ladder vs. HastyBot) + Figure 4 (CRN paired-rollout diagram).
- **Interview checkpoint:** Variance of a difference $\operatorname{Var}(X - Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) - 2\operatorname{Cov}(X, Y)$; why paired CRN rollouts dramatically raise signal-to-noise; how auxiliary heads shape representations even when unused at test time.

---

## 4. Expert Iteration, Value Calibration & Teacher Horizon Ceilings
- **Core RL/ML concepts:**
  - **Expert Iteration (ExIt / AlphaZero flywheel):** Distilling a slower multi-move rollout teacher into a fast single-pass after-state network (`Zeroberry-AS`), then plugging that stronger network back in as the rollout policy/scorer for the next round.
  - **Objective mismatch & value calibration:** Why pure rollout distillation drifted on endgames and blowouts (a classic proxy-objective failure), and how mixing terminal game outcomes (with a training-time-only exact empty-bag solver) fixed calibration.
  - **Teacher horizon ceilings & unlocking depth:** Once the student matched its 2-ply rollout teacher, extra training stalled—showing the ceiling was teacher myopia, not model capacity. Deepening rollouts from 2 to 4 plies, adding rule-derived playable cross-sets, and scaling to 10 layers pushed pure single-pass neural play past `macondo-tf` (`51.7%`).
- **Interview checkpoint:** Why distillation targets cap student strength at the teacher's horizon; on-policy vs. replay mixing; why expected point spread and win probability diverge sharply when ahead or behind.

---

## 5. Test-Time Search, Winner's Curse & Empirical-Bayes Shrinkage
- **Core RL/ML concepts:**
  - **Lookahead search + exact endgames:** GPU-batched Monte Carlo simulation paired with exact solvers once hidden randomness collapses (`bag = 0/1/2`).
  - **Winner's curse / maximization bias ($\mathbb{E}[\max_a \hat{Q}] > \max_a \mathbb{E}[\hat{Q}]$):** Selecting top candidates and estimating their final values from the *same* noisy rollouts systematically inflates lucky moves (the same statistical bias behind Double Q-learning). Splitting Stage-1 screening from completely fresh, unbiased Stage-2 worlds fixes it.
  - **Empirical-Bayes shrinkage ($\hat{\tau}$):** Deciding how much to trust finite-sample noisy rollouts versus the static neural prior across game phases via split-half covariance ($\frac{\tau^2}{\tau^2 + s^2}$)—plus an honest post-mortem on a subtle statistical trap we caught during audit (split-half covariance cancels Monte Carlo noise, *not* shared rollout-policy bias).
- **Interview checkpoint:** Maximization bias / Double Q-learning intuition; why empirical-Bayes shrinkage adapts automatically to sample size and game phase; the bias-variance decomposition of split-half covariance $\mathbb{E}[D_1 D_2] = \mathbb{E}[(\delta + \beta)^2]$.

---

## 6. Imperfect Information: Learned Rack Belief Without Domain Heuristics
- **Core RL/ML concepts:**
  - **Bayes filtering in imperfect-information games:** Why naive uniform sampling of unseen tiles fails—an opponent's past plays leak strong evidence about what they kept (e.g., fishing for a 7-letter bingo or holding an awkward tile).
  - **Modeling multisets without replacement:** How `Zeroberry-Belief` (`3.8M`) factors rack probabilities via a 27-step dynamic-programming mixture conditioned on public game history and counterfactual observer `Q`-values.
  - **Audit & negative results:** Catching subtle target-leakage bugs during audit, rejecting a later belief iteration when paired validation showed no gain, and noting honestly that belief's standalone online delta hasn't yet been isolated.
- **Interview checkpoint:** Why imperfect-information games need belief states (connection to ReBeL/Pluribus); sampling without replacement vs. i.i.d. factorization; guarding against information leakage in history-conditioned models.

---

## 7. Asymmetric Test-Time Compute: Distilling Search Back Into Speed
- **Core RL/ML concepts (incorporating Rung 8 results):**
  - **The compute problem:** Initial full search beat `bestbot-infer` (`51.6%` over 8,192 games), but took `~87 s` median per move on an Apple M4 Mac Mini (96% of time running the 10-layer Transformer ensemble across thousands of rollout boards).
  - **Asymmetric compute allocation inside search:** Distilling a tiny `1.3M` 4-layer model (`~10 ms` single-pass on M4) to play fast, accurate replies *inside* lookahead rollouts while reserving the heavy `10L` model for the final leaves.
  - **Board-cached late-fusion world evaluation (`CachedVLeaf`):** Running the frozen `10L` trunk *once* per candidate board, caching its K/V projections, and scoring `256` sampled hidden-information worlds in milliseconds with a tiny 2-layer cross-attention residual head—enabling fast Stage-1 screening with completely fresh, unpooled Stage-2 rollouts.
  - **Result:** Cut M4 median latency **4.5×** (`~87 s → ~20 s` p50) while matching full strength (`51.57% ± 0.81%`, `z = +3.78`, `0/68,453` truncations) over an 8,192-game test match.
- **Interview checkpoint:** Asymmetric student distillation (policy inside rollouts vs. value at leaves); KV-cached late fusion for conditioning a heavy backbone on many lightweight world samples; navigating the test-time compute Pareto frontier.

---

## 8. Eval Discipline, Steering Agents & What's Next
- **Scientific & agent-steering lessons:**
  - How to run a heavily agent-assisted RL project without fooling yourself: paired-seed evaluation (variance reduction on the benchmark itself), catching subtle baseline confounds (timeout and CPU contention), and ruthlessly rejecting hypotheses that looked promising on small samples (`Z2` aggressive pruning, `Belief v4`, unfloored power-law $\tau$).
- **What comes next:**
  - Open-source code (`github.com/int3/zeroberry`) and MIT weights (`huggingface.co/int3/zeroberry`).
  - Two planned follow-ups: (1) the systems & infra stack (C/pthread MAGPIE wrapper, CSR batching, GPU search orchestration, and consumer-hardware deployment) and (2) concept emergence across self-play training.
